"""Play one round of Boomerang Fu between loaded agents, in the Rust sim or the live game.

A backend's `play_round(agents, arena_id, seed)` puts `agents[i]` in seat/slot `i` (every seat is
a tournament bot; no filler) and returns a `RoundResult`. Matches (several rounds) and scoring live
in `tournament/runner.py`.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from training.agents import ACTION_HIGH, ACTION_LOW, agent_obs_version
from training.map_info import (
    call_round_start,
    wants_map_state,
)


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

    def __init__(self, *, max_ticks: int = 5400, powerups: bool = False, record_replays: bool = True,
                 combat_delay_at_start_s: float = 1.2, spawn_jitter: float = 1.5) -> None:
        from bfu_sim.env import BoomerangFuEnv

        self._env_cls = BoomerangFuEnv
        self.max_ticks = max_ticks
        self.powerups = powerups
        self.record_replays = record_replays
        self._env: Any = None
        self.combat_delay = combat_delay_at_start_s  # the real game's start-of-round disarm (1.2 s)
        # Random offset (arena units) from each spawn point: without it a duel only has 2 spawn
        # pairings and deterministic bots replay the same rounds (see bfu_sim.spawn_jitter). 0 = off.
        self.spawn_jitter = float(spawn_jitter)

    def play_round(self, agents: list[Any], arena_id: str, seed: int, *, scorer: Any = None,
                   absent: list[int] | tuple[int, ...] = ()) -> RoundResult:
        """`scorer` (bfu_sim.scoring.DeathMatchScore, indexed by seat) scores deaths as they happen and
        stops the round when it decides the match; `absent` seats sit the round out (tiebreaker)."""
        n = len(agents)
        if self._env is None:
            self._env = self._env_cls(arena_id=arena_id, active_players=n, powerups_enabled=self.powerups,
                                      combat_delay_at_start_s=self.combat_delay)
        env = self._env
        obs, _ = env.reset(
            seed=seed,
            options={
                "arena_id": arena_id,
                "active_players": n,
                "powerups_enabled": self.powerups,
                "record_replay": self.record_replays,
                "spawn_jitter": self.spawn_jitter,
                "absent_seats": list(absent),
                "shield_seats": scorer.shielded_seats() if scorer is not None else [],
                "round_end_delay_s": 1.45,  # the game ends a round 1.45 s after the last death
            },
        )
        map_info = env.get_map_info()
        rng = np.random.default_rng(seed + 17)
        for a in agents:
            _reset_agent(a, int(rng.integers(0, 2**31 - 1)))
            call_round_start(a, map_info)

        alive = [s not in absent for s in range(n)]
        elim: list[int] = []
        kills = [0] * n
        decided = False
        infer_max = [0.0] * n
        winner: int | None = None
        ticks = 0
        sim_timeout = False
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
                    if v not in by_version:
                        by_version[v] = env.get_observations_version(v)
                    o = by_version[v][aid]
                t0 = time.perf_counter()
                if map_state is not None and wants_map_state(agent):
                    agent.observe_map(map_state)
                actions[aid] = _clean_action(agent.act(np.asarray(o, dtype=np.float32)))
                infer_max[seat] = max(infer_max[seat], (time.perf_counter() - t0) * 1e3)
            obs, _, terms, truncs, infos = env.step(actions)
            sim_timeout = any(truncs.values())
            ticks += 1
            snap = env.get_snapshot()
            for ev in snap.get("events", []):
                k, v = ev.get("killer_id"), ev.get("victim_id")
                if ev.get("type") == "kill" and isinstance(k, int) and 0 <= k < n and k != v:
                    kills[k] += 1
            if scorer is not None:
                pl = {int(p.get("id", -1)): p for p in snap.get("players", [])}
                cel = [bool(pl.get(s, {}).get("alive")) and not pl.get(s, {}).get("is_falling") for s in range(n)]
                decided = scorer.process_events(snap.get("events", []), alive, cel)
            for p in snap.get("players", []):
                pid = int(p.get("id", -1))
                if 0 <= pid < n and alive[pid] and not p.get("alive", False):
                    alive[pid] = False
                    elim.append(pid)
            for info in infos.values():
                if isinstance(info, dict) and info.get("winner_id") is not None:
                    winner = int(info["winner_id"])
            if decided or all(terms.get(a, False) or truncs.get(a, False) for a in env.agents):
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
            timed_out=sim_timeout or (ticks >= self.max_ticks and len(survivors) > 1),
            infer_ms_max=[round(x, 3) for x in infer_max],
            replay=env.get_replay_dict() if self.record_replays else None,
        )

    def end_match(self) -> None:
        pass

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None


class LiveBackend:
    """Plays whole matches in the Steam game (BfuBridge) through the same code as the viewer's
    Bot Match tab (`scripts/botmatch_server._live_match`): the game runs its own match (score goal,
    scoreboard, next map, READY/GO) and is the authority on points; every slot is a tournament bot,
    each in its own worker process.
    """

    name = "live"
    whole_matches = True

    def __init__(self, *, host: str = "127.0.0.1", port: int = 17777, powerups: bool = False,
                 victory: str = "kills", sudden_death: float | None = None, round_cap: float = 100.0,
                 mock: bool = False, seed: int = 0, extra_paths: list[str] | None = None) -> None:
        from scripts.run_live_game import MockBfuBridgeServer

        self.mock_server = None
        if mock:
            self.mock_server = MockBfuBridgeServer(seed=seed)
            self.mock_server.start()
            host, port = self.mock_server.host, self.mock_server.port
        self.host, self.port = host, port
        self.powerups, self.victory = powerups, victory
        self.sudden_death, self.round_cap = sudden_death, round_cap
        self.extra_paths = list(extra_paths or [])

    def play_match(self, specs: list[str], names: list[str], arena_id: str, score_goal: int) -> dict[str, Any]:
        """Returns {"rounds": [round_end messages], "scores": [...], "winner": seat or None}."""
        import asyncio

        sys.path += [p for p in self.extra_paths if p not in sys.path]  # after the repo, never before
        from scripts import botmatch_server as bm

        cfg = {"players": specs, "names": names, "arenas": [arena_id], "score_goal": score_goal,
               "backend": "live", "powerups": self.powerups, "victory": self.victory,
               "bridge_host": self.host, "bridge_port": self.port, "mock": self.mock_server is not None,
               "sudden_death": self.sudden_death, "round_cap": self.round_cap}
        rounds: list[dict] = []
        end: dict[str, Any] = {}

        async def send(m: dict[str, Any]) -> None:
            if m.get("type") == "round_end":
                rounds.append(m)
                tag = names[m["winner"]] if m.get("winner") is not None else "no survivor"
                print(f"  round {m.get('round')}: {tag} | scores {m.get('scores')} ({m.get('seconds')} s)", flush=True)
            elif m.get("type") == "match_end":
                end.update(m)

        class _NoInbox:
            def poll(self) -> None:
                return None

            async def wait_for(self, *types: str) -> None:
                return None

        asyncio.run(bm._live_match(cfg, send, _NoInbox()))
        if not end:
            raise RuntimeError("live match ended without a winner (bridge closed?)")
        return {"rounds": rounds, "scores": end["scores"], "winner": end["winner"]}

    def end_match(self) -> None:
        pass

    def close(self) -> None:
        if self.mock_server is not None:
            self.mock_server.stop()
