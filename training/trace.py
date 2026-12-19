"""Opt-in per-tick trace of what a bot sees and does (sim/live parity debugging).

Set BFU_TRACE_DIR=<folder> and every agent `load_agent` returns is wrapped: each `act()` records
the observation and the action, each `observe_map()` the map state, and each round start the
map info. One file per agent instance: <dir>/<label>_<pid>_<n>.npz, rewritten every 300 steps
and at exit, so a killed process still leaves most of its trace.

    obs      float32 (T, obs_dim)   observation passed to act()
    act      float32 (T, 5)         action returned
    round    int32   (T,)           round index (counts on_round_start / reset calls)
    map      object  (T,)           JSON of the map state given just before that act() (or "")
    rounds   object  (R,)           JSON summary of each on_round_start map_info
"""

from __future__ import annotations

import atexit
import itertools
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

_COUNTER = itertools.count()


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.round(4).tolist() if x.size <= 4096 else f"<array {x.shape}>"
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x][:512]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)[:200]


class TraceAgent:
    def __init__(self, agent: Any, label: str, out_dir: Path) -> None:
        self._agent = agent
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[-40:]
        self._path = out_dir / f"{safe}_{os.getpid()}_{next(_COUNTER)}.npz"
        self._obs: list[np.ndarray] = []
        self._act: list[np.ndarray] = []
        self._round: list[int] = []
        self._map: list[str] = []
        self._rounds: list[str] = []
        self._pending_map = ""
        self._r = 0
        atexit.register(self.flush)

    def __getattr__(self, name: str) -> Any:  # obs_version, wants hooks, etc.
        return getattr(self._agent, name)

    def reset(self, *a: Any, **k: Any) -> Any:
        self._r += 1
        fn = getattr(self._agent, "reset", None)
        return fn(*a, **k) if callable(fn) else None

    def on_round_start(self, map_info: dict) -> Any:
        self._rounds.append(json.dumps(_jsonable({k: v for k, v in map_info.items() if k not in ("grid", "walkable")})))
        fn = getattr(self._agent, "on_round_start", None)
        return fn(map_info) if callable(fn) else None

    def act(self, obs: Any) -> Any:
        a = self._agent.act(obs)
        self._obs.append(np.asarray(obs, dtype=np.float32).reshape(-1).copy())
        self._act.append(np.asarray(a, dtype=np.float32).reshape(-1)[:5].copy())
        self._round.append(self._r)
        self._map.append(self._pending_map)
        self._pending_map = ""
        if len(self._act) % 300 == 0:
            self.flush()
        return a

    def flush(self) -> None:
        if not self._act:
            return
        try:
            np.savez_compressed(self._path, obs=np.stack(self._obs), act=np.stack(self._act),
                                round=np.asarray(self._round, np.int32), map=np.asarray(self._map, dtype=object),
                                rounds=np.asarray(self._rounds, dtype=object))
        except Exception:  # noqa: BLE001 - tracing must never break a match
            pass


def _observe_map(self: TraceAgent, map_state: dict) -> Any:
    self._pending_map = json.dumps(_jsonable(map_state))
    return self._agent.observe_map(map_state)


def maybe_trace(agent: Any, label: str) -> Any:
    d = os.environ.get("BFU_TRACE_DIR")
    if not d:
        return agent
    out = Path(d)
    out.mkdir(parents=True, exist_ok=True)
    t = TraceAgent(agent, label, out)
    if callable(getattr(agent, "observe_map", None)):
        # only expose observe_map when the agent has it (wants_map_state checks for it)
        t.observe_map = _observe_map.__get__(t)  # type: ignore[attr-defined]
    return t
