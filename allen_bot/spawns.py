"""Round-start conditions that match the tournament harness (D83).

The tournament (`tournament/backends.py`, `scripts/party_recap.py`) starts every round with
`combat_delay_at_start_s = 1.2` (players get their disc after 1.2 s) and `spawn_jitter = 1.5` (each
player starts up to 1.5 units from its spawn point, `bfu_sim.spawn_jitter`). Training used neither
until D83, and nets trained that way lost most of their edge in the real harness.

`spawn_alts` precomputes, per arena and spawn point, a fixed table of valid start positions drawn with
the harness's own rule (uniform in the disc, accepted by `SpawnChecker.path_ok`). The Rust sim picks one
per player on every reset (`VecSimCore.set_spawn_alts`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from bfu_sim import spawn_jitter
from bfu_sim.spawn_jitter import SpawnChecker
from training import map_info
from training.map_info import build_map_info

TOURNAMENT_COMBAT_DELAY_S = 1.2
TOURNAMENT_SPAWN_JITTER = 1.5
TOURNAMENT_ROUND_END_DELAY_S = 1.45  # D86: tournament/backends.py `round_end_delay_s`
N_ALTS = 48


def _kept(*key) -> Path:
    """Where the start positions of one arena are kept: 4 s of Python for six maps, in every process of every run. The name holds all they depend on, this code too."""
    h = hashlib.sha1(repr(key).encode())
    for f in (__file__, spawn_jitter.__file__, map_info.__file__):
        h.update(Path(f).read_bytes())
    return Path(os.environ.get("ALLEN_CACHE") or Path.home() / ".cache/allen_bot") / f"spawns_{h.hexdigest()}.json"


@lru_cache(maxsize=256)
def _alts_for(arena_json: str, const_json: str, radius: float, n: int) -> tuple:
    f = _kept(arena_json, const_json, radius, n)
    try:
        return tuple(tuple((x, y) for x, y in sp) for sp in json.loads(f.read_text()))
    except (OSError, ValueError):
        pass
    out = _work_out(arena_json, const_json, radius, n)
    try:  # whole or not at all: several workers start at once
        f.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=f.parent, delete=False) as t:
            t.write(json.dumps(out))
        os.replace(t.name, f)
    except OSError:
        pass
    return out


def _work_out(arena_json: str, const_json: str, radius: float, n: int) -> tuple:
    arena = json.loads(arena_json)
    chk = SpawnChecker(build_map_info(arena, json.loads(const_json)))
    seed = int.from_bytes(hashlib.sha1(arena_json.encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    out = []
    for sp in arena.get("player_spawns", []):
        sx, sy = (float(sp["x"]), float(sp["y"])) if isinstance(sp, dict) else (float(sp[0]), float(sp[1]))
        pts: list[tuple[float, float]] = []
        for _ in range(n * 12):  # the harness tries 12 points and otherwise stays on the spawn point
            if len(pts) >= n:
                break
            ang = rng.uniform(0, 2 * math.pi)
            d = radius * math.sqrt(rng.uniform(0.0, 1.0))
            x, y = sx + d * math.cos(ang), sy + d * math.sin(ang)
            if chk.path_ok(sx, sy, x, y):
                pts.append((x, y))
        out.append(tuple(pts) if pts else ((sx, sy),))
    return tuple(out)


def spawn_alts(arena_jsons: list[str], const_dict: dict, radius: float, n: int = N_ALTS) -> list[list[list[tuple[float, float]]]]:
    """[arena][spawn point] -> list of (x, y) start positions within `radius` of that spawn point."""
    full = json.dumps(const_dict, sort_keys=True)
    return [[list(p) for p in _alts_for(j, full, float(radius), int(n))] for j in arena_jsons]
