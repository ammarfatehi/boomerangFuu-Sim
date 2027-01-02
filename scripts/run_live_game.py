#!/usr/bin/env python3
"""Live Steam Boomerang Fu runner speaking the BfuBridge TCP JSON protocol.

Connects to `BfuBridge` (`127.0.0.1:17777` by default), loads up to 6 submitted
agents (`.onnx`, CPU `.pt`, `.npz`, Python `module:Class`, `file.py[:Class]`, or
built-in bots), converts live 60 Hz Unity tick snapshots into v1 or v2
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

from training.agents import ACTION_HIGH, ACTION_LOW, agent_obs_version, load_agent
from training.bridge_obs import (
    PLAYER_DIAMETER_WU,
    BridgeObsConverter,
    arena_pos_to_unity_wu,
    arena_vec_to_unity,
    bridge_tick_to_replay_frame,
    get_arena_unity_transform,
    load_arena_dict,
    load_game_constants,
    resolve_arena_id,
    resolve_scene_name,
    sim_action_to_bridge_cmd,
    unity_vec_to_arena,
)
from training.map_info import (
    build_map_info,
    call_round_start,
    map_state_from_bridge_tick,
    wants_map_state,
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
    late_actions: int = 0
    stale_actions: int = 0
    move_mag_sum: float = 0.0
    move_active_count: int = 0
    throw_hold_count: int = 0
    dash_sent_count: int = 0
    attack_sent_count: int = 0
    raw_dash_count: int = 0
    raw_attack_count: int = 0

    def record_action(
        self,
        action: np.ndarray,
        cmd: dict[str, Any],
        *,
        is_late: bool = False,
        is_stale: bool = False,
    ) -> None:
        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        mx = float(arr[0]) if arr.size > 0 and math.isfinite(float(arr[0])) else 0.0
        my = float(arr[1]) if arr.size > 1 and math.isfinite(float(arr[1])) else 0.0
        mag = math.hypot(mx, my)
        self.move_mag_sum += min(mag, 1.0)
        if mag > 0.05:
            self.move_active_count += 1
        if cmd.get("throw_held", False):
            self.throw_hold_count += 1
        if cmd.get("dash", False):
            self.dash_sent_count += 1
        if cmd.get("attack", False):
            self.attack_sent_count += 1
        if arr.size > 3 and float(arr[3]) >= 0.5:
            self.raw_dash_count += 1
        if arr.size > 4 and float(arr[4]) >= 0.5:
            self.raw_attack_count += 1
        if is_late:
            self.late_actions += 1
        if is_stale:
            self.stale_actions += 1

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
        n = max(1, self.actions_sent)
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
            "late_actions": self.late_actions,
            "stale_actions": self.stale_actions,
            "action_rates": {
                "move_mag_mean": round(self.move_mag_sum / n, 4),
                "move_active_rate": round(self.move_active_count / n, 4),
                "throw_hold_rate": round(self.throw_hold_count / n, 4),
                "dash_rate": round(self.dash_sent_count / n, 4),
                "attack_rate": round(self.attack_sent_count / n, 4),
                "raw_dash_rate": round(self.raw_dash_count / n, 4),
                "raw_attack_rate": round(self.raw_attack_count / n, 4),
            },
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

    @staticmethod
    def _prop_center_pd(shape: dict[str, Any]) -> tuple[float, float]:
        st = str(shape.get("type", "")).lower()
        if st in ("obb", "circle"):
            return float(shape["cx"]), float(shape["cy"])
        verts = shape.get("vertices", [])
        if not verts:
            return 0.0, 0.0
        n = len(verts)
        return sum(float(v["x"]) for v in verts) / n, sum(float(v["y"]) for v in verts) / n

    @staticmethod
    def _obstacles_payload(snap: dict[str, Any], arena_dict: dict[str, Any], wu: float) -> list[dict[str, Any]]:
        """MovingObstacles in the level's order: sliding and spinning ones share one list."""
        out: dict[int, dict[str, Any]] = {}
        defs = arena_dict.get("moving_walls") or []
        for j, m in enumerate(snap.get("moving_walls", [])):
            out[int(defs[j].get("mo", j)) if j < len(defs) else j] = {
                "name": f"moving_wall_{m['wall_index']}",
                "pos": [round(v, 5) for v in arena_pos_to_unity_wu(float(m["x"]), float(m["y"]), arena_dict, wu_per_pd=wu)],
                "state": str(m.get("state", "")),
                "move_percent": round(float(m.get("move_percent", 0.0)), 5),
            }
        for j, (d, r) in enumerate(zip(arena_dict.get("rotators") or [], snap.get("rotators", []), strict=False)):
            out[int(d.get("mo", j))] = {
                "name": f"rotator_{d['wall_index']}",
                "pos": list(arena_pos_to_unity_wu(float(d["cx"]), float(d["cy"]), arena_dict, wu_per_pd=wu)),
                "rot_z": float(d.get("rot_deg", 0.0)) + math.degrees(float(r["angle"])),
                "state": "Moving",
                "move_percent": 0.0,
            }
        return [out[k] for k in sorted(out)]

    @classmethod
    def snapshot_to_bridge_tick(
        cls,
        snap: dict[str, Any],
        arena_dict: dict[str, Any],
        *,
        tick: int,
        round_num: int,
        scene_name: str,
        active_players: int,
        controlled_slots: set[int],
        wu_per_pd: float = PLAYER_DIAMETER_WU,
    ) -> dict[str, Any]:
        """Convert a `SimCore.get_snapshot()` dict into a Unity-frame BfuBridge `tick` message.

        Applies `+box_rot_deg` and `+box_center_wu` transforms so mock-bridge tests exercise
        rotated and offset arenas identically to live Unity `StateSnapshot.cs`.
        """
        wu = float(wu_per_pd)
        _, _, box_rot_deg, _, _ = get_arena_unity_transform(arena_dict)

        players_payload: list[dict[str, Any]] = []
        for p in snap.get("players", [])[:active_players]:
            pid = int(p["id"])
            facing = float(p.get("facing", 0.0))
            px_u, py_u = arena_pos_to_unity_wu(float(p["x"]), float(p["y"]), arena_dict, wu_per_pd=wu)
            vx_u, vy_u = arena_vec_to_unity(float(p["vx"]) * wu, float(p["vy"]) * wu, box_rot_deg)
            up_x, up_y = arena_vec_to_unity(math.cos(facing), math.sin(facing), box_rot_deg)
            rot_z_deg = math.degrees(math.atan2(up_y, up_x)) - 90.0

            held = int(p.get("boomerangs_held", 0))
            dash_cd = float(p.get("dash_cd", 0.0))
            attack_cd = float(p.get("slash_cd", p.get("attack_cd", 0.0)))
            aim_timer = float(p.get("aim_timer", p.get("charge_timer", 0.0)))

            players_payload.append(
                {
                    "slot": pid,
                    "id": pid + 1,  # the game's Player.playerID is 1-based (slot 0 -> id 1)
                    "is_bot": pid not in controlled_slots,
                    "state": ("Falling" if p.get("is_falling", False) else "Alive") if p.get("alive", False) else "Dead",
                    "pos": [px_u, py_u],
                    "vel": [round(vx_u, 5), round(vy_u, 5)],
                    "rot_z": round(rot_z_deg, 3),
                    "up": [round(up_x, 5), round(up_y, 5)],
                    "has_discs": held,
                    "boomerangs_held": held,
                    "is_dashing": bool(p.get("dashing", False)),
                    "is_attacking": bool(p.get("slashing", False)),
                    "is_lunging": bool(p.get("is_lunging", False)),
                    "is_stunned": bool(p.get("is_stunned", False)),
                    "is_out_of_bounds": bool(p.get("out_of_bounds", False)),
                    "melee_timer": round(float(p.get("slash_timer", 0.0)), 5),
                    "is_aiming": bool(p.get("is_aiming", p.get("charging", False))),
                    "aim_timer": round(aim_timer, 5),
                    "aim_power": round(float(p.get("charge_level", 0.0)), 5),
                    "is_shielded": bool(p.get("shield", False)),
                    "active_powerups": list(p.get("powerups", [])),
                    "kills": int(p.get("kills", 0)),
                    "dash_cd": round(dash_cd, 5),
                    "attack_cd": round(attack_cd, 5),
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
            bx_u, by_u = arena_pos_to_unity_wu(float(b["x"]), float(b["y"]), arena_dict, wu_per_pd=wu)
            bvx_u, bvy_u = arena_vec_to_unity(float(b["vx"]) * wu, float(b["vy"]) * wu, box_rot_deg)
            discs_payload.append(
                {
                    "id": int(b["id"]),
                    "owner_id": int(b["owner_id"]) + 1 if int(b["owner_id"]) >= 0 else -1,
                    "movement": movement,
                    "pos": [round(bx_u, 5), round(by_u, 5)],
                    "vel": [round(bvx_u, 5), round(bvy_u, 5)],
                    "spin_angle": round(float(b.get("spin_angle", 0.0)), 5),
                    "explosive": bool(b.get("explosive", False)),
                }
            )

        books_payload: list[dict[str, Any]] = []
        for bk in snap.get("powerups", []):
            kx_u, ky_u = arena_pos_to_unity_wu(float(bk["x"]), float(bk["y"]), arena_dict, wu_per_pd=wu)
            books_payload.append(
                {
                    "id": int(bk["id"]),
                    "pos": [round(kx_u, 5), round(ky_u, 5)],
                    "kind": str(bk["kind"]),
                    "state": "Collected" if bk.get("collected") else "Active",
                }
            )

        prop_lookup: dict[str, tuple[float, float]] = {}
        for prop in arena_dict.get("breakable_props", []):
            pid_s = str(prop.get("id", ""))
            if pid_s and "shape" in prop:
                pcx, pcy = cls._prop_center_pd(prop["shape"])
                prop_lookup[pid_s] = arena_pos_to_unity_wu(pcx, pcy, arena_dict, wu_per_pd=wu)

        broken_props_payload: list[dict[str, Any]] = []
        for bpid in snap.get("broken_prop_ids", []):
            pid_s = str(bpid)
            if pid_s in prop_lookup:
                pwx, pwy = prop_lookup[pid_s]
                broken_props_payload.append(
                    {"name": pid_s, "pos": [round(pwx, 5), round(pwy, 5)]}
                )
            else:
                broken_props_payload.append({"id": pid_s})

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
            # Unity LevelManager.isLevelBoundaryShrinking (the sim's sd_shrinking), and the live
            # level-boundary BoxCollider2D center/size like StateSnapshot.cs.
            "is_shrinking": bool(snap.get("boundary_shrinking", snap.get("is_shrinking", False))),
            **cls._live_bounds_payload(snap, arena_dict, wu),
            "players": players_payload,
            "discs": discs_payload,
            "books": books_payload,
            "broken_props": broken_props_payload,
            "moving_obstacles": cls._obstacles_payload(snap, arena_dict, wu),
            "moving_floors": [
                {"pos": list(arena_pos_to_unity_wu(float(m["x"]), float(m["y"]), arena_dict, wu_per_pd=wu)),
                 "rot_z": float(f["rot_deg"]) + math.degrees(float(m["angle"]))}
                for f, m in zip(arena_dict.get("moving_floors") or [], snap.get("moving_floors", []), strict=False)
            ],
            "falling_floors": [int(t[0]) for t in snap.get("falling_tiles", [])],
            "switches": [{"cooldown": round(float(c), 5)} for c in snap.get("switch_cooldowns", [])],
            "events": list(snap.get("events", [])),
        }

    @staticmethod
    def _live_bounds_payload(snap: dict[str, Any], arena_dict: dict[str, Any], wu: float) -> dict[str, Any]:
        lb = snap.get("live_bounds")
        if not lb:
            return {}
        cx, cy = 0.5 * (lb[0] + lb[2]), 0.5 * (lb[1] + lb[3])
        ux, uy = arena_pos_to_unity_wu(cx, cy, arena_dict, wu_per_pd=wu)
        return {
            "boundary_center": [round(ux, 5), round(uy, 5)],
            "boundary_size": [round((lb[2] - lb[0]) * wu, 5), round((lb[3] - lb[1]) * wu, 5)],
        }

    def _snapshot_to_bridge_tick(
        self,
        snap: dict[str, Any],
        *,
        arena_dict: dict[str, Any],
        tick: int,
        round_num: int,
        scene_name: str,
        active_players: int,
        controlled_slots: set[int],
    ) -> dict[str, Any]:
        return self.snapshot_to_bridge_tick(
            snap,
            arena_dict,
            tick=tick,
            round_num=round_num,
            scene_name=scene_name,
            active_players=active_players,
            controlled_slots=controlled_slots,
        )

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
        arena_dict = load_arena_dict(arena_id)
        active_players = 6
        powerups_enabled = False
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
        # game-like match state: scores per slot, a pause between rounds until continue_round
        scores = [0] * 6
        score_goal = 99
        victory = "kills"
        between_rounds = False
        match_winners: list[int] = []

        def start_env(req_arena: str, req_bots: int, req_powerups: bool = False) -> None:
            nonlocal env, observations, filler_bots, arena_id, scene_name, arena_dict
            nonlocal active_players, powerups_enabled, current_tick, match_started
            nonlocal scores, between_rounds, match_winners, round_num
            arena_id = resolve_arena_id(req_arena)
            scene_name = resolve_scene_name(arena_id)
            arena_dict = load_arena_dict(arena_id)
            active_players = max(2, min(6, int(req_bots)))
            powerups_enabled = bool(req_powerups)
            if env is not None and hasattr(env, "close"):
                env.close()
            env = self._env_cls(
                arena_id=arena_id,
                active_players=active_players,
                powerups_enabled=powerups_enabled,
                merged_dash_slash=False,
            )
            observations, _ = env.reset(seed=self._seed + round_num * 37)
            bot_rng = np.random.default_rng(self._seed + round_num * 997)
            filler_bots = {
                f"player_{i}": self._bot_factories[i % len(self._bot_factories)](
                    seed=int(bot_rng.integers(0, 2**31 - 1))
                )
                for i in range(6)
            }
            for b in filler_bots.values():
                if hasattr(b, "reset"):
                    b.reset()
            current_tick = 0
            match_started = True
            scores = [0] * 6
            between_rounds = False
            match_winners = []
            round_num = 1
            action_queues.clear()
            last_action.clear()

        def next_round() -> None:
            nonlocal round_num, observations, current_tick, between_rounds
            round_num += 1
            observations, _ = env.reset(seed=self._seed + round_num * 37)
            for b in filler_bots.values():
                if hasattr(b, "reset"):
                    b.reset()
            current_tick = 0
            between_rounds = False
            # Apply ticks are round-local. Discard held inputs and pending commands.
            action_queues.clear()
            last_action.clear()

        def process_command(msg: dict[str, Any]) -> None:
            nonlocal subscribed, match_started, delay_ticks, score_goal, victory, between_rounds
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
                        "scores": scores[:active_players],
                        "match_winners": list(match_winners),
                    }
                )
            elif cmd == "continue_round":
                if between_rounds and not match_winners:
                    next_round()
                send({"type": "ok", "cmd": "continue_round"})
            elif cmd == "skip_round":
                if match_started and not between_rounds:
                    next_round()
                send({"type": "ok", "cmd": "skip_round"})
            elif cmd == "start_match":
                score_goal = int(msg.get("score_goal") or 99)
                victory = "survival" if msg.get("victory") == "survival" else "kills"
                # the real mod takes a comma-separated playlist; the mock plays its first map
                req_map = str(msg.get("map") or arena_id).split(",")[0].strip()
                req_bots = int(msg.get("bots") or 6)
                req_powerups = bool(msg.get("powerups", False))
                start_env(req_map, req_bots, req_powerups)
                send(
                    {
                        "type": "ok",
                        "cmd": "start_match",
                        "bots": active_players,
                        "map": scene_name,
                        "powerups": powerups_enabled,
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
                # Rotate Unity-frame move vector back into canonical arena frame (`-box_rot_deg`)
                amx, amy = unity_vec_to_arena(float(mv[0]), float(mv[1]), arena_dict, scale=1.0)
                act_vec = np.array(
                    [
                        float(amx),
                        float(amy),
                        1.0 if msg.get("throw_held", False) else 0.0,
                        1.0 if msg.get("dash", False) else 0.0,
                        1.0 if msg.get("attack", False) else 0.0,
                    ],
                    dtype=np.float32,
                )
                if base_t <= current_tick:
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

                if subscribed and match_started and env is not None and not between_rounds:
                    step_controlled = set(controlled_slots)
                    snap = env.get_snapshot()
                    tick_payload = self._snapshot_to_bridge_tick(
                        snap,
                        arena_dict=arena_dict,
                        tick=current_tick,
                        round_num=round_num,
                        scene_name=scene_name,
                        active_players=active_players,
                        controlled_slots=step_controlled,
                    )
                    send(tick_payload)

                    # Wait briefly for controlled slot action replies for this tick
                    if step_controlled:
                        deadline = time.perf_counter() + 0.05
                        received_actions = 0
                        while (
                            received_actions < len(step_controlled)
                            and time.perf_counter() < deadline
                            and not self._stop_event.is_set()
                        ):
                            rem = max(0.0, deadline - time.perf_counter())
                            reply_lines, eof = read_lines(min(rem, 0.01))
                            for line in reply_lines:
                                reply_msg = json.loads(line)
                                if (
                                    reply_msg.get("cmd") == "action"
                                    and int(reply_msg.get("tick", current_tick)) <= current_tick
                                ):
                                    received_actions += 1
                                process_command(reply_msg)
                            if eof:
                                return

                    # Step simulation
                    actions: dict[str, np.ndarray] = {}
                    for agent_id in env.agents:
                        slot_i = int(agent_id.split("_")[1])
                        if slot_i in step_controlled:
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
                    if victory == "kills":
                        for ev in env.get_snapshot().get("events", []):
                            k, vct = ev.get("killer_id"), ev.get("victim_id")
                            if ev.get("type") == "kill" and isinstance(k, int) and 0 <= k < 6 and k != vct:
                                scores[k] += 1

                    if (not env.agents) or all(
                        terms.get(a, False) or truncs.get(a, False) for a in env.possible_agents
                    ):
                        # Broadcast the final (round-ending) state before resetting, like the real
                        # game does during its victory pose, so clients can see who died last.
                        send(
                            self._snapshot_to_bridge_tick(
                                env.get_snapshot(),
                                arena_dict=arena_dict,
                                tick=current_tick,
                                round_num=round_num,
                                scene_name=scene_name,
                                active_players=active_players,
                                controlled_slots=controlled_slots,
                            )
                        )
                        if victory == "survival":
                            surv = [int(p["id"]) for p in env.get_snapshot().get("players", []) if p.get("alive")]
                            if len(surv) == 1:
                                scores[surv[0]] += 1
                        top = max(scores[:active_players])
                        if top >= score_goal and scores[:active_players].count(top) == 1:
                            match_winners[:] = [scores.index(top)]
                        if score_goal < 99:
                            # a real match (score goal set): like the game, hold on the scoreboard
                            # until continue_round; endless sessions (goal 99) roll straight on
                            between_rounds = True
                        else:
                            next_round()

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
    delay_ticks: int = 1,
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
    if len(set(assigned_slots)) != len(assigned_slots):
        raise ValueError("Each agent must control a distinct slot.")
    if start_match and not 2 <= total_players <= 6:
        raise ValueError("Total players must be between 2 and 6.")
    slot_count = total_players if start_match else 6
    if any(slot < 0 or slot >= slot_count for slot in assigned_slots):
        raise ValueError(f"Player slots must be in the range 0..{slot_count - 1}.")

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
    replay_paths: list[str] = []

    def flush_round() -> None:
        if save_replay_path is None or not replay_frames:
            return
        from bfu_sim.replay import build_replay_dict, save_replay

        path = save_replay_path
        if replay_paths:
            path = path.with_name(f"{path.stem}_round{len(replay_paths) + 1:03d}{path.suffix}")
        replay = build_replay_dict(
            seed=seed, arena_id=arena_id, arena=arena_dict, frames=replay_frames, winner_id=None
        )
        save_replay(replay, path)
        replay_paths.append(str(path))
        replay_frames.clear()

    ticks_processed = 0
    current_scene = scene_name
    tick_rtt_ms: list[float] = []
    tick_gaps = 0
    missed_ticks = 0
    stale_ticks = 0
    frame_budget_ms = max(1, int(delay_ticks)) * (1000.0 / 60.0)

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
                    "bots": total_players,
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
        last_round = None
        need_map_info = True
        map_info = build_map_info(arena_dict, constants)
        while max_ticks <= 0 or ticks_processed < max_ticks:
            msg = client.recv()
            t_tick_start = time.perf_counter_ns()
            if msg is None:
                print("Bridge stream closed by server.")
                break
            if msg.get("type") != "tick":
                continue

            tick = int(msg.get("tick", 0))
            round_id = msg.get("round")
            msg_scene = str(msg.get("scene") or current_scene)
            next_arena = arena_id
            if msg_scene != current_scene:
                try:
                    next_arena = resolve_arena_id(msg_scene)
                except ValueError:
                    # Never label an unknown scene with the previous arena's geometry.
                    continue
            # The first packet of a round can arrive after tick zero.
            is_round_reset = (
                (tick == 0 and last_tick_num > 0)
                or (round_id is not None and last_round is not None and round_id != last_round)
                or next_arena != arena_id
            )
            if last_tick_num >= 0 and not is_round_reset:
                if tick <= last_tick_num:
                    stale_ticks += 1
                    continue
                if tick > last_tick_num + 1:
                    tick_gaps += 1
                    missed_ticks += tick - last_tick_num - 1

            last_round = round_id
            current_scene = msg_scene
            if is_round_reset:
                # The previous frames still belong to the old arena.
                flush_round()
                if next_arena != arena_id:
                    arena_id = next_arena
                    arena_dict = load_arena_dict(arena_id)
                    map_info = build_map_info(arena_dict, constants)
                converter = BridgeObsConverter(arena_dict, constants_dict=constants)
                for slot, agent in agents_by_slot.items():
                    if hasattr(agent, "reset") and callable(agent.reset):
                        agent.reset()
                    prev_states[slot] = {"dash": False, "attack": False, "throw_held": False}
                need_map_info = True
            last_tick_num = tick
            if need_map_info:
                for agent in agents_by_slot.values():
                    call_round_start(agent, map_info)
                need_map_info = False
            map_state: dict[str, Any] | None = None

            if save_replay_path is not None:
                replay_frames.append(bridge_tick_to_replay_frame(msg, converter))

            for slot, agent in agents_by_slot.items():
                t0 = time.perf_counter_ns()
                version = agent_obs_version(agent)
                obs = converter.build_obs(msg, slot, obs_version=version)
                if wants_map_state(agent):
                    if map_state is None:
                        zone = converter.last_zone_radius_norm
                        map_state = map_state_from_bridge_tick(msg, map_info, converter, zone)
                    agent.observe_map(map_state)
                t1 = time.perf_counter_ns()
                action = agent.act(obs)
                t2 = time.perf_counter_ns()

                cmd = sim_action_to_bridge_cmd(
                    action,
                    slot=slot,
                    tick=tick,
                    prev_state=prev_states[slot],
                    delay_ticks=delay_ticks,
                    box_rot_deg=converter.box_rot_deg,
                    # sim-trained policies expect sim_core's level-triggered dash/slash
                    edge_trigger=False,
                )
                client.send(cmd)
                t3 = time.perf_counter_ns()

                obs_ms = (t1 - t0) / 1e6
                inf_ms = (t2 - t1) / 1e6
                slot_elapsed_ms = (t3 - t_tick_start) / 1e6
                tel = telemetry[slot]
                tel.obs_ms.append(obs_ms)
                tel.infer_ms.append(inf_ms)
                tel.actions_sent += 1
                if inf_ms >= latency_budget_ms:
                    tel.over_budget_ticks += 1
                tel.record_action(
                    action,
                    cmd,
                    is_late=(slot_elapsed_ms >= frame_budget_ms),
                )

            tick_rtt_ms.append((time.perf_counter_ns() - t_tick_start) / 1e6)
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

        flush_round()
        if replay_paths:
            print(f"Saved {len(replay_paths)} replay(s), starting at {replay_paths[0]}")

    slot_summaries = [telemetry[s].summary(latency_budget_ms) for s in assigned_slots]
    if tick_rtt_ms:
        rtt_arr = np.asarray(tick_rtt_ms, dtype=np.float64)
        rtt_mean = round(float(np.mean(rtt_arr)), 4)
        rtt_p95 = round(float(np.percentile(rtt_arr, 95)), 4)
        rtt_max = round(float(np.max(rtt_arr)), 4)
    else:
        rtt_mean = rtt_p95 = rtt_max = 0.0
    late_actions_total = sum(telemetry[s].late_actions for s in assigned_slots)
    stale_actions_total = sum(telemetry[s].stale_actions for s in assigned_slots)

    return {
        "mode": "mock-bridge" if mock_bridge else "live-bridge",
        "arena_id": arena_id,
        "scene": current_scene,
        "ticks_processed": ticks_processed,
        "latency_budget_ms": latency_budget_ms,
        "telemetry": {
            "tick_rtt_mean_ms": rtt_mean,
            "tick_rtt_p95_ms": rtt_p95,
            "tick_rtt_max_ms": rtt_max,
            "tick_gaps": tick_gaps,
            "missed_ticks": missed_ticks,
            "stale_ticks": stale_ticks,
            "late_actions": late_actions_total,
            "stale_actions": stale_actions_total,
        },
        "slots": slot_summaries,
        "replay_saved": replay_paths[0] if replay_paths else None,
        "replay_paths": replay_paths,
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
        default=1,
        help="Input delay in ticks passed to take_control/action (default 1 = act on the next tick, the sim's timing).",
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
            delay_ticks=0 if args.mock_bridge and args.delay_ticks == 1 else args.delay_ticks,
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
        tel_sum = summary.get("telemetry", {})
        print(
            f"\n=== BfuBridge Session Summary ({summary['mode']}, scene={summary['scene']}, "
            f"ticks={summary['ticks_processed']}) ==="
        )
        print(
            f"  tick_rtt: mean={tel_sum.get('tick_rtt_mean_ms', 0.0):.3f}ms "
            f"(p95={tel_sum.get('tick_rtt_p95_ms', 0.0):.3f}ms, max={tel_sum.get('tick_rtt_max_ms', 0.0):.3f}ms) | "
            f"gaps={tel_sum.get('tick_gaps', 0)} (missed={tel_sum.get('missed_ticks', 0)}) | "
            f"late_act={tel_sum.get('late_actions', 0)} | stale_act={tel_sum.get('stale_actions', 0)}"
        )
        for row in summary["slots"]:
            status = "PASS" if row["within_budget"] else "OVER-BUDGET"
            rates = row.get("action_rates", {})
            print(
                f"  slot {row['slot']} ({row['agent']}): actions={row['actions_sent']} | "
                f"obs={row['obs_mean_ms']:.3f}ms (p95={row['obs_p95_ms']:.3f}ms) | "
                f"infer={row['infer_mean_ms']:.3f}ms (p95={row['infer_p95_ms']:.3f}ms, "
                f"max={row['infer_max_ms']:.3f}ms) | "
                f"rates(mv={rates.get('move_active_rate', 0.0):.2f}, th={rates.get('throw_hold_rate', 0.0):.2f}, "
                f"d={rates.get('dash_rate', 0.0):.2f}, a={rates.get('attack_rate', 0.0):.2f}) [{status}]"
            )
    all_ok = all(row["within_budget"] for row in summary["slots"])
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
