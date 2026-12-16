"""Play one round of Boomerang Fu between loaded agents, in the Rust sim or the live game.

A backend's `play_round(agents, arena_id, seed)` puts `agents[i]` in seat/slot `i` (every seat is
a tournament bot; no filler) and returns a `RoundResult`. Matches (several rounds) and scoring live
in `tournament/runner.py`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from training.agents import ACTION_HIGH, ACTION_LOW, agent_obs_version
from training.map_info import build_map_info, call_round_start, map_state_from_bridge_tick, wants_map_state


@dataclass
class RoundResult:
    winner_seat: int | None  # None = draw / timeout with several alive
    elimination_order: list[int]  # seats in the order they died (first out first)
    alive_at_end: list[int]
    kills: list[int]  # per seat
    ticks: int
    timed_out: bool = False
    infer_ms_max: list[float] = field(default_factory=list)
    replay: dict[str, Any] | None = None

    def placements(self, n: int) -> list[int]:
        """1-based placement per seat. Survivors share 1st (or 1st alone if winner); dead rank by death order."""
        place = [0] * n
        survivors = self.alive_at_end
        for s in survivors:
            place[s] = 1
        for rank_from_last, seat in enumerate(reversed(self.elimination_order)):
            place[seat] = len(survivors) + rank_from_last + 1
        return place


def _reset_agent(agent: Any, seed: int) -> None:
    reset = getattr(agent, "reset", None)
    if not callable(reset):
        return
    try:
        reset(seed=seed)
    except TypeError:
        reset()


def _clean_action(raw: Any) -> np.ndarray:
    act = np.asarray(raw, dtype=np.float32).reshape(-1)
    if act.shape[0] != 5:
        act = np.zeros(5, dtype=np.float32)
    act = np.nan_to_num(act, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(act, ACTION_LOW, ACTION_HIGH).astype(np.float32)


class SimBackend:
    name = "sim"

    def __init__(self, *, max_ticks: int = 5400, powerups: bool = False, record_replays: bool = True) -> None:
        from bfu_sim.env import BoomerangFuEnv

        self._env_cls = BoomerangFuEnv
        self.max_ticks = max_ticks
        self.powerups = powerups
        self.record_replays = record_replays
        self._env: Any = None

    def play_round(self, agents: list[Any], arena_id: str, seed: int) -> RoundResult:
        n = len(agents)
        if self._env is None:
            self._env = self._env_cls(arena_id=arena_id, active_players=n, powerups_enabled=self.powerups)
        env = self._env
        obs, _ = env.reset(
            seed=seed,
            options={
                "arena_id": arena_id,
                "active_players": n,
                "powerups_enabled": self.powerups,
                "record_replay": self.record_replays,
            },
        )
        map_info = env.get_map_info()
        rng = np.random.default_rng(seed + 17)
        for a in agents:
            _reset_agent(a, int(rng.integers(0, 2**31 - 1)))
            call_round_start(a, map_info)

        alive = [True] * n
        elim: list[int] = []
        kills = [0] * n
        infer_max = [0.0] * n
        winner: int | None = None
        ticks = 0
        while env.agents and ticks < self.max_ticks:
            need_state = any(wants_map_state(a) for a in agents)
            map_state = env.get_map_state(map_info) if need_state else None
            by_version: dict[int, dict[str, np.ndarray]] = {}
            actions: dict[str, np.ndarray] = {}
            for seat, agent in enumerate(agents):
                aid = f"player_{seat}"
                if aid not in env.agents:
                    continue
                o = obs[aid]
                v = agent_obs_version(agent)
                if v != 1:
                    by_version.setdefault(v, env.get_observations_version(v))
                    o = by_version[v][aid]
                if map_state is not None and wants_map_state(agent):
                    agent.observe_map(map_state)
                t0 = time.perf_counter()
                actions[aid] = _clean_action(agent.act(np.asarray(o, dtype=np.float32)))
                infer_max[seat] = max(infer_max[seat], (time.perf_counter() - t0) * 1e3)
            obs, _, terms, truncs, infos = env.step(actions)
            ticks += 1
            snap = env.get_snapshot()
            for ev in snap.get("events", []):
                k, v = ev.get("killer_id"), ev.get("victim_id")
                if ev.get("type") == "kill" and isinstance(k, int) and 0 <= k < n and k != v:
                    kills[k] += 1
            for p in snap.get("players", []):
                pid = int(p.get("id", -1))
                if 0 <= pid < n and alive[pid] and not p.get("alive", False):
                    alive[pid] = False
                    elim.append(pid)
            for info in infos.values():
                if isinstance(info, dict) and info.get("winner_id") is not None:
                    winner = int(info["winner_id"])
            if all(terms.get(a, False) or truncs.get(a, False) for a in env.possible_agents[:n]):
                break

        survivors = [s for s in range(n) if alive[s]]
        if winner is None and len(survivors) == 1:
            winner = survivors[0]
        return RoundResult(
            winner_seat=winner,
            elimination_order=elim,
            alive_at_end=survivors,
            kills=kills,
            ticks=ticks,
            timed_out=ticks >= self.max_ticks,
            infer_ms_max=[round(x, 3) for x in infer_max],
            replay=env.get_replay_dict() if self.record_replays else None,
        )

    def end_match(self) -> None:
        pass

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None


_DEAD_STATES = {"Dead", "Falling"}


class LiveBackend:
    """Drives the Steam game through BfuBridge. Every slot is controlled by a tournament bot.

    A match is one `start_match` (score_goal 99) kept running across rounds; the RoundEnd menu is
    dismissed with `continue_round`. `end_match()` sends `stop_match`.
    """

    name = "live"

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 17777,
        delay_ticks: int = 3,
        powerups: bool = False,
        homing: bool = True,
        max_round_seconds: float = 120.0,
        settle_ticks: int = 45,
        mock: bool = False,
        seed: int = 0,
        record_replays: bool = True,
    ) -> None:
        from scripts.run_live_game import BridgeTcpClient, MockBfuBridgeServer

        self._client_cls = BridgeTcpClient
        self.mock_server = None
        if mock:
            self.mock_server = MockBfuBridgeServer(seed=seed)
            self.mock_server.start()
            host, port = self.mock_server.host, self.mock_server.port
        self.host, self.port = host, port
        self.delay_ticks = 0 if mock else delay_ticks
        self.powerups = powerups
        self.homing = homing
        self.max_round_seconds = max_round_seconds
        self.settle_ticks = settle_ticks
        self.record_replays = record_replays
        self.client: Any = None
        self._match_key: tuple[str, int] | None = None
        self._last_round_seen: int | None = None

    # -- connection / match lifecycle --------------------------------------------------------
    def _connect(self) -> None:
        if self.client is None:
            self.client = self._client_cls(host=self.host, port=self.port, timeout=15.0)
            pong = self.client.call({"cmd": "ping"})
            print(f"[live] connected to BfuBridge {self.host}:{self.port} version={pong.get('version')}")

    def _start_match(self, scene: str, n: int) -> None:
        self.client.call(
            {
                "cmd": "start_match",
                "bots": n,
                "difficulty": "hard",
                "map": scene,
                "powerups": self.powerups,
                "homing": self.homing,
                "score_goal": 99,
                "record": False,
                "showcase": False,
            }
        )
        self.client.call({"cmd": "take_control", "slots": list(range(n)), "delay_ticks": self.delay_ticks})
        self.client.call({"cmd": "subscribe"})
        self._last_round_seen = None

    def end_match(self) -> None:
        if self.client is None:
            return
        try:
            self.client.send({"cmd": "unsubscribe"})
            self.client.send({"cmd": "release_control"})
            self.client.send({"cmd": "stop_match"})
        except OSError:
            pass
        self.client.close()
        self.client = None
        self._match_key = None
        time.sleep(0.5 if self.mock_server else 3.0)

    def close(self) -> None:
        self.end_match()
        if self.mock_server is not None:
            self.mock_server.stop()

    # -- one round ----------------------------------------------------------------------------
    def play_round(self, agents: list[Any], arena_id: str, seed: int) -> RoundResult:
        from training.bridge_obs import (
            BridgeObsConverter,
            bridge_tick_to_replay_frame,
            load_arena_dict,
            load_game_constants,
            resolve_scene_name,
            sim_action_to_bridge_cmd,
        )

        n = len(agents)
        scene = resolve_scene_name(arena_id)
        key = (arena_id, n)
        if self._match_key != key:
            self.end_match()
            self._connect()
            self._start_match(scene, n)
            self._match_key = key

        constants = load_game_constants()
        arena = load_arena_dict(arena_id)
        conv = BridgeObsConverter(arena, constants_dict=constants)
        map_info = build_map_info(arena, constants)
        rng = np.random.default_rng(seed + 17)
        for a in agents:
            _reset_agent(a, int(rng.integers(0, 2**31 - 1)))

        prev = [{"dash": False, "attack": False, "throw_held": False} for _ in range(n)]
        alive = [True] * n
        elim: list[int] = []
        infer_max = [0.0] * n
        frames: list[dict[str, Any]] = []
        round_no: int | None = None
        started = False
        over_for = 0
        last_continue = 0.0
        last_tick = -1
        t_start = time.time()
        ticks = 0
        timed_out = False

        while True:
            if time.time() - t_start > self.max_round_seconds + (0 if started else 60):
                timed_out = True
                break
            msg = self.client.recv()
            if msg is None:
                raise ConnectionError("BfuBridge closed the connection mid-round")
            if msg.get("type") != "tick":
                continue
            players = {int(p["slot"]): p for p in msg.get("players", []) if "slot" in p}
            live_states = [players.get(s, {}).get("state", "Dead") for s in range(n)]
            playing = msg.get("game_state", "Playing") == "Playing"
            tick = int(msg.get("tick", 0))
            r = msg.get("round")

            if not started:
                # Wait for a fresh round: everyone alive, playing, and a round number we haven't scored.
                fresh = playing and all(st == "Alive" for st in live_states) and r != self._last_round_seen
                if not fresh:
                    if time.time() - last_continue > 2.0 and (not playing or tick == last_tick):
                        self.client.send({"cmd": "continue_round"})
                        last_continue = time.time()
                    last_tick = tick
                    continue
                started, round_no = True, r
                for a in agents:
                    call_round_start(a, map_info)
            elif r != round_no or (tick == 0 and last_tick > 0):
                break  # game moved on to the next round before we saw it settle
            last_tick = tick

            if self.record_replays:
                frames.append(bridge_tick_to_replay_frame(msg, conv))
            for s in range(n):
                if alive[s] and live_states[s] in _DEAD_STATES:
                    alive[s] = False
                    elim.append(s)

            map_state = None
            for s, agent in enumerate(agents):
                if not alive[s]:
                    # neutral input keeps the bridge's per-tick action wait short
                    self.client.send(sim_action_to_bridge_cmd(
                        np.zeros(5, np.float32), slot=s, tick=tick, prev_state=prev[s],
                        delay_ticks=self.delay_ticks, box_rot_deg=conv.box_rot_deg))
                    continue
                obs = conv.build_obs(msg, s, obs_version=agent_obs_version(agent))
                if wants_map_state(agent):
                    if map_state is None:
                        map_state = map_state_from_bridge_tick(msg, map_info, conv, float(obs[178]))
                    agent.observe_map(map_state)
                t0 = time.perf_counter()
                act = _clean_action(agent.act(obs))
                infer_max[s] = max(infer_max[s], (time.perf_counter() - t0) * 1e3)
                self.client.send(
                    sim_action_to_bridge_cmd(
                        act, slot=s, tick=tick, prev_state=prev[s],
                        delay_ticks=self.delay_ticks, box_rot_deg=conv.box_rot_deg,
                    )
                )
            ticks += 1

            if sum(alive) <= 1:
                over_for += 1
                if over_for >= self.settle_ticks:  # let simultaneous trades resolve
                    break
            else:
                over_for = 0
            if time.time() - t_start > self.max_round_seconds:
                timed_out = True
                break

        self._last_round_seen = round_no
        survivors = [s for s in range(n) if alive[s]]
        replay = None
        if self.record_replays and frames:
            from bfu_sim.replay import build_replay_dict

            replay = build_replay_dict(seed=seed, arena_id=arena_id, arena=arena, frames=frames,
                                       winner_id=survivors[0] if len(survivors) == 1 else None)
        return RoundResult(
            winner_seat=survivors[0] if len(survivors) == 1 else None,
            elimination_order=elim,
            alive_at_end=survivors,
            kills=[0] * n,  # bridge has no kill attribution; placements/wins carry the scoring
            ticks=ticks,
            timed_out=timed_out,
            infer_ms_max=[round(x, 3) for x in infer_max],
            replay=replay,
        )
