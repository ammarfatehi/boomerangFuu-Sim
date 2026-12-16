"""Run live-game agents in parallel worker processes, one per controlled slot.

Why: on the real game a tick arrives every 16.7 ms. Building v2 observations and running a Python
policy takes ~7 ms per agent, so three agents in one process (~20 ms/tick, p95 80 ms) fall behind
the tick stream and then act on ever older states. Each worker owns its agent and its own
BridgeObsConverter, builds its observation from the raw tick and returns an action; the slowest
agent, not the sum, sets the per-tick cost.

Usage:
    pool = LiveAgentPool(specs, slots=[0, 1, 2], extra_paths=[...])
    pool.set_arena("maze")             # on scene change (also does round_start)
    pool.reset()                       # new round
    actions = pool.act(tick_msg, alive_mask)   # list of float32(5,) per slot (zeros when dead)
    pool.close()
"""

from __future__ import annotations

import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def _worker(conn: Any, spec: str, slot: int, extra_paths: list[str]) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    for p in extra_paths:  # after the repo: a bot's repo may carry its own stale copies of our packages
        if p not in sys.path:
            sys.path.append(p)
    from training.agents import ACTION_HIGH, ACTION_LOW, agent_obs_version, load_agent
    from training.bridge_obs import BridgeObsConverter, load_arena_dict, load_game_constants
    from training.map_info import build_map_info, call_round_start, map_state_from_bridge_tick, wants_map_state

    constants = load_game_constants()
    agent = load_agent(spec)
    version = agent_obs_version(agent)
    conv = None
    map_info = None
    conn.send(("ready", version))
    while True:
        try:
            cmd, arg = conn.recv()
        except EOFError:
            return
        if cmd == "close":
            return
        if cmd == "arena":
            arena = load_arena_dict(arg)
            conv = BridgeObsConverter(arena, constants_dict=constants)
            map_info = build_map_info(arena, constants)
            call_round_start(agent, map_info)
            conn.send(("ok", None))
        elif cmd == "reset":
            reset = getattr(agent, "reset", None)
            if callable(reset):
                try:
                    reset(seed=arg) if arg is not None else reset()
                except TypeError:
                    reset()
            if map_info is not None:
                call_round_start(agent, map_info)
            conn.send(("ok", None))
        elif cmd == "act":
            act = np.zeros(5, dtype=np.float32)
            if conv is not None:
                obs = conv.build_obs(arg, slot, obs_version=version)
                if wants_map_state(agent):
                    agent.observe_map(map_state_from_bridge_tick(arg, map_info, conv, float(obs[178] if version == 1 else 1.0)))
                raw = np.asarray(agent.act(obs), dtype=np.float32).reshape(-1)
                if raw.shape[0] == 5:
                    act = np.clip(np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=-1.0), ACTION_LOW, ACTION_HIGH)
            conn.send(("act", act))


class LiveAgentPool:
    def __init__(self, specs: list[str], slots: list[int] | None = None, extra_paths: list[str] | None = None) -> None:
        ctx = mp.get_context("spawn")
        self.slots = list(slots) if slots is not None else list(range(len(specs)))
        self._conns = []
        self._procs = []
        for spec, slot in zip(specs, self.slots, strict=True):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, spec, slot, list(extra_paths or [])), daemon=True)
            proc.start()
            self._conns.append(parent)
            self._procs.append(proc)
        self.obs_versions = [c.recv()[1] for c in self._conns]

    def _all(self, cmd: str, args: list[Any]) -> list[Any]:
        for c, a in zip(self._conns, args, strict=True):
            c.send((cmd, a))
        return [c.recv()[1] for c in self._conns]

    def set_arena(self, arena_id: str) -> None:
        self._all("arena", [arena_id] * len(self._conns))

    def reset(self, seeds: list[int | None] | None = None) -> None:
        self._all("reset", seeds or [None] * len(self._conns))

    def act(self, tick_msg: dict[str, Any], alive: list[bool] | None = None) -> list[np.ndarray]:
        """Actions for every slot from one tick, computed in parallel. Dead slots get zeros (not sent)."""
        live = [alive is None or alive[i] for i in range(len(self._conns))]
        for c, on in zip(self._conns, live, strict=True):
            if on:
                c.send(("act", tick_msg))
        out = []
        for c, on in zip(self._conns, live, strict=True):
            out.append(c.recv()[1] if on else np.zeros(5, dtype=np.float32))
        return out

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(("close", None))
            except (OSError, BrokenPipeError):
                pass
        for p in self._procs:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
