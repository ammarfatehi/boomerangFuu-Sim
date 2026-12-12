#!/usr/bin/env python3
"""Live Steam Boomerang Fu runner speaking the BfuBridge TCP JSON protocol.

Connects to `BfuBridge` (`127.0.0.1:17777` by default), loads up to 6 submitted
agents (`.onnx`, CPU `.pt`, `.npz`, Python `module:Class`, `file.py[:Class]`, or
built-in bots), converts live 60 Hz Unity tick snapshots into canonical `float32(179,)`
observations via `training/bridge_obs.py`, executes agent inference with `< 5.0 ms`
latency telemetry, and sends `BfuBridge` action commands.

Includes `--mock-bridge` to run an in-process TCP `BfuBridge` server backed by
`bfu_sim.env.BoomerangFuEnv` for full end-to-end verification on macOS/Linux/Windows
without launching Steam.
"""

from __future__ import annotations

import argparse
import json
import math
import select
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.agents import ACTION_HIGH, ACTION_LOW, load_agent
from training.bridge_obs import (
    PLAYER_DIAMETER_WU,
    BridgeObsConverter,
    bridge_tick_to_replay_frame,
    load_arena_dict,
    load_game_constants,
    resolve_arena_id,
    resolve_scene_name,
    sim_action_to_bridge_cmd,
)


class BridgeTcpClient:
    """Line-delimited JSON TCP client compatible with `BfuBridge/BridgeServer.cs`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 17777, timeout: float = 5.0) -> None:
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.rfile = self.sock.makefile("r", encoding="utf-8")
        self.wfile = self.sock.makefile("w", encoding="utf-8")

    def send(self, payload: dict[str, Any]) -> None:
        self.wfile.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self.wfile.flush()

    def recv(self) -> dict[str, Any] | None:
        line = self.rfile.readline()
        if not line:
            return None
        return json.loads(line)

    def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.send(payload)
        while True:
            msg = self.recv()
            if msg is None:
                raise ConnectionError("BfuBridge closed the connection unexpectedly.")
            # Skip any unsolicited broadcast tick lines while waiting for a command reply.
            if msg.get("type") != "tick":
                return msg

    def close(self) -> None:
        for handle in (self.wfile, self.rfile, self.sock):
            try:
                handle.close()
            except OSError:
                pass


@dataclass
class SlotTelemetry:
    slot: int
    label: str
    obs_ms: list[float] = field(default_factory=list)
    infer_ms: list[float] = field(default_factory=list)
    actions_sent: int = 0
    over_budget_ticks: int = 0

    def summary(self, budget_ms: float) -> dict[str, Any]:
        if self.infer_ms:
            inf = np.asarray(self.infer_ms, dtype=np.float64)
            obs = np.asarray(self.obs_ms, dtype=np.float64)
            mean_inf = float(np.mean(inf))
            p50_inf = float(np.percentile(inf, 50))
            p95_inf = float(np.percentile(inf, 95))
            max_inf = float(np.max(inf))
            mean_obs = float(np.mean(obs))
            p95_obs = float(np.percentile(obs, 95))
        else:
            mean_inf = p50_inf = p95_inf = max_inf = mean_obs = p95_obs = 0.0
        return {
            "slot": self.slot,
            "agent": self.label,
            "actions_sent": self.actions_sent,
            "obs_mean_ms": round(mean_obs, 4),
            "obs_p95_ms": round(p95_obs, 4),
            "infer_mean_ms": round(mean_inf, 4),
            "infer_p50_ms": round(p50_inf, 4),
            "infer_p95_ms": round(p95_inf, 4),
            "infer_max_ms": round(max_inf, 4),
            "over_budget_ticks": self.over_budget_ticks,
            "within_budget": (mean_inf < budget_ms and p95_inf < budget_ms),
        }


class MockBfuBridgeServer:
    """In-process TCP server speaking the exact BfuBridge protocol backed by `bfu_sim`."""

    def __init__(
        self,
        *,
        default_arena: str = "rooms",
        seed: int = 42,
        pace_hz: float = 0.0,
    ) -> None:
        from bfu_sim import bots as bfu_bots
        from bfu_sim.env import BoomerangFuEnv

        self._env_cls = BoomerangFuEnv
        self._bot_factories = [
            bfu_bots.ChaserBot,
            bfu_bots.BoomerangSpammerBot,
            bfu_bots.RandomBot,
        ]
        self._default_arena = default_arena
        self._seed = seed
        self._pace_dt = (1.0 / pace_hz) if pace_hz > 0.0 else 0.0

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self.host, self.port = self._sock.getsockname()
        self._sock.listen(4)
        self._sock.settimeout(0.1)

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._serve, name="MockBfuBridge", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._sock.close()
        except OSError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _serve(self) -> None:
        while not self._stop_event.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._handle_client(conn)

    def _snapshot_to_bridge_tick(
        self,
        snap: dict[str, Any],
        *,
        tick: int,
        round_num: int,
        scene_name: str,
        active_players: int,
        controlled_slots: set[int],
    ) -> dict[str, Any]:
        wu = PLAYER_DIAMETER_WU
        players_payload: list[dict[str, Any]] = []
        for p in snap.get("players", [])[:active_players]:
            pid = int(p["id"])
            facing = float(p.get("facing", 0.0))
            players_payload.append(
                {
                    "slot": pid,
                    "id": pid,
                    "is_bot": pid not in controlled_slots,
                    "state": "Alive" if p.get("alive", False) else "Dead",
                    "pos": [round(float(p["x"]) * wu, 5), round(float(p["y"]) * wu, 5)],
                    "vel": [round(float(p["vx"]) * wu, 5), round(float(p["vy"]) * wu, 5)],
                    "rot_z": round(math.degrees(facing) - 90.0, 3),
                    "up": [round(math.cos(facing), 5), round(math.sin(facing), 5)],
                    "has_discs": int(p.get("boomerangs_held", 0)) > 0,
                    "boomerangs_held": int(p.get("boomerangs_held", 0)),
                    "is_dashing": bool(p.get("dashing", False)),
                    "is_attacking": bool(p.get("slashing", False)),
                    "melee_timer": round(float(p.get("slash_timer", 0.0)), 5),
                    "is_aiming": bool(p.get("charging", False)),
                    "aim_power": round(float(p.get("charge_level", 0.0)), 5),
                    "is_shielded": bool(p.get("shield", False)),
                    "powerups": list(p.get("powerups", [])),
                    "kills": int(p.get("kills", 0)),
                    "dash_cd": 0.0,
                    "attack_cd": 0.0,
                }
            )

        discs_payload: list[dict[str, Any]] = []
        for b in snap.get("boomerangs", []):
            state_str = str(b.get("state", "flying")).lower()
            if b.get("returning", False) or state_str == "returning":
                movement = "Returning"
            elif state_str == "dropped":
                movement = "Dropped"
            else:
                movement = "Throwing"
            discs_payload.append(
                {
                    "id": int(b["id"]),
                    "owner_id": int(b["owner_id"]),
                    "movement": movement,
                    "pos": [round(float(b["x"]) * wu, 5), round(float(b["y"]) * wu, 5)],
                    "vel": [round(float(b["vx"]) * wu, 5), round(float(b["vy"]) * wu, 5)],
                    "spin_angle": round(float(b.get("spin_angle", 0.0)), 5),
                    "explosive": bool(b.get("explosive", False)),
                }
            )

        powerups_payload = [
            {
                "id": int(bk["id"]),
                "pos": [round(float(bk["x"]) * wu, 5), round(float(bk["y"]) * wu, 5)],
                "kind": str(bk["kind"]),
            }
            for bk in snap.get("powerups", [])
        ]

        return {
            "type": "tick",
            "tick": tick,
            "round": round_num,
            "scene": scene_name,
            "game_state": "Playing",
            "round_timer": round(tick / 60.0, 4),
            "time_scale": 1.0,
            "fixed_dt": 0.01667,
            "zone_radius": round(float(snap.get("zone_radius", 25.0)) * wu, 5),
            "players": players_payload,
            "discs": discs_payload,
            "powerups": powerups_payload,
            "broken_prop_ids": list(snap.get("broken_prop_ids", [])),
            "events": list(snap.get("events", [])),
        }

    def _handle_client(self, conn: socket.socket) -> None:
        conn.setblocking(False)
        recv_buf = bytearray()

        def send(obj: dict[str, Any]) -> None:
            data = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
            conn.sendall(data)

        def read_lines(timeout_s: float) -> tuple[list[str], bool]:
            """Wait up to `timeout_s` for complete newline-delimited lines. Returns `(lines, eof)`."""
            lines: list[str] = []
            ready, _, _ = select.select([conn], [], [], timeout_s)
            if ready:
                try:
                    chunk = conn.recv(65536)
                except BlockingIOError:
                    chunk = b""
                if not chunk:
                    return lines, True
                recv_buf.extend(chunk)
            while True:
                nl = recv_buf.find(b"\n")
                if nl < 0:
                    break
                raw_line = bytes(recv_buf[:nl]).decode("utf-8", errors="replace").strip()
                del recv_buf[: nl + 1]
                if raw_line:
                    lines.append(raw_line)
            return lines, False

        arena_id = self._default_arena
        scene_name = resolve_scene_name(arena_id)
        active_players = 6
        subscribed = False
        match_started = False
        controlled_slots: set[int] = set()
        delay_ticks = 0
        action_queues: dict[int, deque[dict[str, Any]]] = {}
        last_action: dict[int, np.ndarray] = {}
        env: Any = None
        observations: dict[str, np.ndarray] = {}
        filler_bots: dict[str, Any] = {}
        current_tick = 0
        round_num = 1

        def start_env(req_arena: str, req_bots: int) -> None:
            nonlocal env, observations, filler_bots, arena_id, scene_name, active_players
            nonlocal current_tick, match_started
            arena_id = resolve_arena_id(req_arena)
            scene_name = resolve_scene_name(arena_id)
            active_players = max(2, min(6, int(req_bots)))
            if env is not None and hasattr(env, "close"):
                env.close()
            env = self._env_cls(arena_id=arena_id, active_players=active_players)
            observations, _ = env.reset(seed=self._seed + round_num * 37)
            filler_bots = {
                f"player_{i}": self._bot_factories[i % len(self._bot_factories)]()
                for i in range(6)
            }
            for b in filler_bots.values():
                if hasattr(b, "reset"):
                    b.reset()
            current_tick = 0
            match_started = True
            action_queues.clear()
            last_action.clear()

        def process_command(msg: dict[str, Any]) -> None:
            nonlocal subscribed, match_started, delay_ticks
            cmd = str(msg.get("cmd", ""))
            if cmd == "ping":
                send(
                    {
                        "type": "pong",
                        "version": "0.1.0-mock",
                        "game_state": "Playing" if match_started else "Menu",
                        "scene": scene_name,
                        "tick": current_tick,
                        "round": round_num,
                        "players": active_players,
                        "controlled_slots": sorted(controlled_slots),
                        "delay_ticks": delay_ticks,
                    }
                )
            elif cmd == "start_match":
                req_map = str(msg.get("map") or arena_id)
                req_bots = int(msg.get("bots") or 6)
                start_env(req_map, req_bots)
                send(
                    {
                        "type": "ok",
                        "cmd": "start_match",
                        "bots": active_players,
                        "map": scene_name,
                    }
                )
            elif cmd == "stop_match":
                match_started = False
                send({"type": "ok", "cmd": "stop_match"})
            elif cmd == "take_control":
                if "delay_ticks" in msg:
                    delay_ticks = max(0, min(30, int(msg["delay_ticks"])))
                for s in msg.get("slots", []):
                    si = int(s)
                    controlled_slots.add(si)
                    action_queues[si] = deque()
                    last_action[si] = np.zeros(5, dtype=np.float32)
                send(
                    {
                        "type": "ok",
                        "cmd": "take_control",
                        "controlled_slots": sorted(controlled_slots),
                        "delay_ticks": delay_ticks,
                    }
                )
            elif cmd == "release_control":
                slots = msg.get("slots")
                if not slots:
                    controlled_slots.clear()
                else:
                    for s in slots:
                        controlled_slots.discard(int(s))
                send(
                    {
                        "type": "ok",
                        "cmd": "release_control",
                        "controlled_slots": sorted(controlled_slots),
                    }
                )
            elif cmd == "subscribe":
                subscribed = True
                send({"type": "ok", "cmd": "subscribe"})
            elif cmd == "unsubscribe":
                subscribed = False
                send({"type": "ok", "cmd": "unsubscribe"})
            elif cmd == "action":
                slot = int(msg.get("slot", 0))
                base_t = int(msg.get("tick", current_tick))
                dly = int(msg.get("delay_ticks", delay_ticks))
                mv = msg.get("move", [0.0, 0.0])
                act_vec = np.array(
                    [
                        float(mv[0]),
                        float(mv[1]),
                        1.0 if msg.get("throw_held", False) else 0.0,
                        1.0 if msg.get("dash", False) else 0.0,
                        1.0 if msg.get("attack", False) else 0.0,
                    ],
                    dtype=np.float32,
                )
                action_queues.setdefault(slot, deque()).append(
                    {"apply_tick": max(current_tick, base_t + dly), "vec": act_vec}
                )
            else:
                send({"type": "error", "error": f"unknown cmd: {cmd}"})

        try:
            while not self._stop_event.is_set():
                wait_s = 0.0 if (subscribed and match_started) else 0.02
                lines, eof = read_lines(wait_s)
                for line in lines:
                    process_command(json.loads(line))
                if eof:
                    return

                if subscribed and match_started and env is not None:
                    snap = env.get_snapshot()
                    tick_payload = self._snapshot_to_bridge_tick(
                        snap,
                        tick=current_tick,
                        round_num=round_num,
                        scene_name=scene_name,
                        active_players=active_players,
                        controlled_slots=controlled_slots,
                    )
                    send(tick_payload)

                    # Wait briefly for controlled slot action replies for this tick
                    if controlled_slots:
                        deadline = time.perf_counter() + 0.05
                        received_actions = 0
                        while (
                            received_actions < len(controlled_slots)
                            and time.perf_counter() < deadline
                            and not self._stop_event.is_set()
                        ):
                            rem = max(0.0, deadline - time.perf_counter())
                            reply_lines, eof = read_lines(min(rem, 0.01))
                            for line in reply_lines:
                                reply_msg = json.loads(line)
                                if reply_msg.get("cmd") == "action":
                                    received_actions += 1
                                process_command(reply_msg)
                            if eof:
                                return

                    # Step simulation
                    actions: dict[str, np.ndarray] = {}
                    for agent_id in env.agents:
                        slot_i = int(agent_id.split("_")[1])
                        if slot_i in controlled_slots:
                            q = action_queues.get(slot_i)
                            act_v = last_action.get(slot_i, np.zeros(5, dtype=np.float32)).copy()
                            # Clear edge-triggered buttons if no fresh packet arrived
                            act_v[3] = 0.0
                            act_v[4] = 0.0
                            while q and q[0]["apply_tick"] <= current_tick:
                                act_v = q.popleft()["vec"]
                            last_action[slot_i] = act_v
                            actions[agent_id] = np.clip(act_v, ACTION_LOW, ACTION_HIGH)
                        else:
                            actions[agent_id] = filler_bots[agent_id].act(observations[agent_id])

                    observations, _, terms, truncs, _ = env.step(actions)
                    current_tick += 1

                    if (not env.agents) or all(
                        terms.get(a, False) or truncs.get(a, False) for a in env.possible_agents
                    ):
                        round_num += 1
                        observations, _ = env.reset(seed=self._seed + round_num * 37)
                        for b in filler_bots.values():
                            if hasattr(b, "reset"):
                                b.reset()
                        current_tick = 0

                    if self._pace_dt > 0.0:
                        time.sleep(self._pace_dt)
        except OSError:
            pass
        finally:
            if env is not None and hasattr(env, "close"):
                env.close()
            try:
                conn.close()
            except OSError:
                pass


def run_live_session(
    *,
    host: str,
    port: int,
    map_name: str,
    agent_specs: list[str],
    slots: list[int] | None = None,
    total_players: int = 6,
    difficulty: str = "hard",
    delay_ticks: int = 3,
    start_match: bool = True,
    powerups: bool = False,
    homing: bool = True,
    max_ticks: int = 0,
    save_replay_path: Path | None = None,
    latency_budget_ms: float = 5.0,
    mock_bridge: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Connect to BfuBridge (or mock server), drive controlled agents, and report telemetry."""
    if not agent_specs:
        raise ValueError("Provide at least one agent spec via `--agents`.")
    if len(agent_specs) > 6:
        raise ValueError(f"At most 6 agents can be controlled simultaneously, got {len(agent_specs)}.")

    assigned_slots = slots if slots is not None else list(range(len(agent_specs)))
    if len(assigned_slots) != len(agent_specs):
        raise ValueError("Length of `--slots` must match length of `--agents`.")

    constants = load_game_constants()
    arena_id = resolve_arena_id(map_name)
    scene_name = resolve_scene_name(arena_id)
    arena_dict = load_arena_dict(arena_id)
    converter = BridgeObsConverter(arena_dict, constants_dict=constants)

    agents_by_slot: dict[int, Any] = {}
    telemetry: dict[int, SlotTelemetry] = {}
    prev_states: dict[int, dict[str, Any]] = {}
    for slot, spec in zip(assigned_slots, agent_specs, strict=True):
        agent = load_agent(spec)
        if hasattr(agent, "reset") and callable(agent.reset):
            agent.reset()
        agents_by_slot[slot] = agent
        telemetry[slot] = SlotTelemetry(slot=slot, label=spec)
        prev_states[slot] = {"dash": False, "attack": False, "throw_held": False}

    mock_server: MockBfuBridgeServer | None = None
    if mock_bridge:
        mock_server = MockBfuBridgeServer(default_arena=arena_id, seed=seed)
        mock_server.start()
        host = mock_server.host
        port = mock_server.port

    client = BridgeTcpClient(host=host, port=port, timeout=10.0)
    replay_frames: list[dict[str, Any]] = []
    ticks_processed = 0
    current_scene = scene_name

    try:
        pong = client.call({"cmd": "ping"})
        print(
            f"Connected to BfuBridge ({host}:{port}) | version={pong.get('version')} | "
            f"state={pong.get('game_state')} | scene={pong.get('scene')}"
        )

        if start_match:
            res = client.call(
                {
                    "cmd": "start_match",
                    "bots": max(len(assigned_slots), min(6, total_players)),
                    "difficulty": difficulty,
                    "map": scene_name,
                    "powerups": powerups,
                    "homing": homing,
                    "score_goal": 99,
                    "record": False,
                }
            )
            print(f"start_match -> {res}")

        ctrl_res = client.call(
            {
                "cmd": "take_control",
                "slots": assigned_slots,
                "delay_ticks": delay_ticks,
            }
        )
        print(f"take_control -> {ctrl_res}")
        sub_res = client.call({"cmd": "subscribe"})
        print(f"subscribe -> {sub_res}")

        last_tick_num = -1
        while max_ticks <= 0 or ticks_processed < max_ticks:
            msg = client.recv()
            if msg is None:
                print("Bridge stream closed by server.")
                break
            if msg.get("type") != "tick":
                continue

            tick = int(msg.get("tick", 0))
            msg_scene = str(msg.get("scene") or "")
            if msg_scene and msg_scene != current_scene:
                try:
                    new_aid = resolve_arena_id(msg_scene)
                    arena_id = new_aid
                    arena_dict = load_arena_dict(new_aid)
                    converter = BridgeObsConverter(arena_dict, constants_dict=constants)
                    current_scene = msg_scene
                except ValueError:
                    current_scene = msg_scene

            if tick == 0 and last_tick_num > 0:
                for slot, agent in agents_by_slot.items():
                    if hasattr(agent, "reset") and callable(agent.reset):
                        agent.reset()
                    prev_states[slot] = {"dash": False, "attack": False, "throw_held": False}
            last_tick_num = tick

            if save_replay_path is not None:
                replay_frames.append(bridge_tick_to_replay_frame(msg, converter))

            for slot, agent in agents_by_slot.items():
                t0 = time.perf_counter_ns()
                obs = converter.build_obs(msg, slot)
                t1 = time.perf_counter_ns()
                action = agent.act(obs)
                t2 = time.perf_counter_ns()

                obs_ms = (t1 - t0) / 1e6
                inf_ms = (t2 - t1) / 1e6
                tel = telemetry[slot]
                tel.obs_ms.append(obs_ms)
                tel.infer_ms.append(inf_ms)
                tel.actions_sent += 1
                if inf_ms >= latency_budget_ms:
                    tel.over_budget_ticks += 1

                cmd = sim_action_to_bridge_cmd(
                    action,
                    slot=slot,
                    tick=tick,
                    prev_state=prev_states[slot],
                    delay_ticks=delay_ticks,
                )
                client.send(cmd)

            ticks_processed += 1

    except KeyboardInterrupt:
        print("\nInterrupted by user; releasing control cleanly...")
    finally:
        try:
            client.send({"cmd": "unsubscribe"})
            client.send({"cmd": "release_control", "slots": assigned_slots})
        except OSError:
            pass
        client.close()
        if mock_server is not None:
            mock_server.stop()

        if save_replay_path is not None and replay_frames:
            from bfu_sim.replay import build_replay_dict, save_replay

            replay_dict = build_replay_dict(
                seed=seed,
                arena_id=arena_id,
                arena=arena_dict,
                frames=replay_frames,
                winner_id=None,
            )
            save_replay(replay_dict, save_replay_path)
            print(f"Saved Replay JSON v1 ({len(replay_frames)} frames) to {save_replay_path}")

    slot_summaries = [telemetry[s].summary(latency_budget_ms) for s in assigned_slots]
    return {
        "mode": "mock-bridge" if mock_bridge else "live-bridge",
        "arena_id": arena_id,
        "scene": current_scene,
        "ticks_processed": ticks_processed,
        "latency_budget_ms": latency_budget_ms,
        "slots": slot_summaries,
        "replay_saved": str(save_replay_path) if (save_replay_path and replay_frames) else None,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run trained/submitted Boomerang Fu models live via BfuBridge TCP."
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="BfuBridge TCP host.")
    parser.add_argument("--port", type=int, default=17777, help="BfuBridge TCP port.")
    parser.add_argument(
        "--map",
        type=str,
        default="LevelRooms",
        help="Unity scene name (`LevelRooms`) or arena id (`rooms`).",
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        required=True,
        help="1 to 6 agent specs (`module:Class`, `file.py`, `.onnx`, `.pt`, `.npz`, `bot:chaser`).",
    )
    parser.add_argument(
        "--slots",
        nargs="*",
        type=int,
        default=None,
        help="Optional player slot indices to control (defaults to 0..len(agents)-1).",
    )
    parser.add_argument(
        "--bots",
        type=int,
        default=6,
        help="Total players in the Steam match when issuing start_match (2..6, default 6).",
    )
    parser.add_argument(
        "--difficulty",
        type=str,
        default="hard",
        help="Difficulty for any non-controlled built-in Steam bots (default hard).",
    )
    parser.add_argument(
        "--delay-ticks",
        type=int,
        default=3,
        help="Input delay in ticks passed to take_control/action (default 3 = 50ms at 60Hz).",
    )
    parser.add_argument(
        "--no-start-match",
        action="store_true",
        help="Attach to an already-running match without issuing start_match.",
    )
    parser.add_argument(
        "--powerups",
        action="store_true",
        help="Enable powerups in start_match (default False).",
    )
    parser.add_argument(
        "--no-homing",
        action="store_true",
        help="Disable boomerang homing in start_match.",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=0,
        help="Stop after N ticks (0 = run until match ends or Ctrl-C).",
    )
    parser.add_argument(
        "--save-replay",
        type=str,
        default=None,
        help="Optional path to save the live match as a Replay JSON v1 file for viewer/.",
    )
    parser.add_argument(
        "--latency-budget-ms",
        type=float,
        default=5.0,
        help="Per-tick CPU inference latency budget in ms (default 5.0).",
    )
    parser.add_argument(
        "--mock-bridge",
        action="store_true",
        help="Spin up an in-process mock BfuBridge TCP server backed by bfu_sim.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for mock-bridge / replay.")
    parser.add_argument("--json", action="store_true", help="Print JSON telemetry summary.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = run_live_session(
            host=args.host,
            port=args.port,
            map_name=args.map,
            agent_specs=list(args.agents),
            slots=args.slots,
            total_players=args.bots,
            difficulty=args.difficulty,
            delay_ticks=0 if args.mock_bridge and args.delay_ticks == 3 else args.delay_ticks,
            start_match=not args.no_start_match,
            powerups=args.powerups,
            homing=not args.no_homing,
            max_ticks=args.ticks,
            save_replay_path=Path(args.save_replay) if args.save_replay else None,
            latency_budget_ms=args.latency_budget_ms,
            mock_bridge=args.mock_bridge,
            seed=args.seed,
        )
    except (ValueError, OSError, ConnectionError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"\n=== BfuBridge Session Summary ({summary['mode']}, scene={summary['scene']}, "
            f"ticks={summary['ticks_processed']}) ==="
        )
        for row in summary["slots"]:
            status = "PASS" if row["within_budget"] else "OVER-BUDGET"
            print(
                f"  slot {row['slot']} ({row['agent']}): actions={row['actions_sent']} | "
                f"obs={row['obs_mean_ms']:.3f}ms (p95={row['obs_p95_ms']:.3f}ms) | "
                f"infer={row['infer_mean_ms']:.3f}ms (p95={row['infer_p95_ms']:.3f}ms, "
                f"max={row['infer_max_ms']:.3f}ms) [{status}]"
            )
    all_ok = all(row["within_budget"] for row in summary["slots"])
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
