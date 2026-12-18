"""D60: solo zone drills on the REAL maps (training only).

Each drill = one real arena json + a `scenario` block (sim: fixed sudden-death target, early start, round ends at
`max_s` with the survivor as winner) and a single spawn chosen far from the target by WALKING distance, preferring
spots where walls make the walk much longer than the straight line (so pushing straight at the zone fails).
"""
from __future__ import annotations

import json
import math

import numpy as np

from allen_bot.nav import CELL, walkable_grid
from allen_bot.zonenav import _field

FINAL_HALF = 5.0 / 1.7556  # sim: shrunk box is 10 wu wide (same as scenarios.py)


def make_drill(base: dict, mi: dict, rng: np.random.Generator, max_s: float = 30.0) -> dict | None:
    ok, x0, y0 = walkable_grid(mi)
    from allen_bot.zonenav import ZoneNav  # D61: never spawn on/against an intact crate (sim wedges the player)
    _zn = ZoneNav([mi])
    for _b in _zn.crates[0]:
        if _b is not None:
            ok = ok & ~_b
    cells = np.argwhere(ok)
    if len(cells) < 20:
        return None
    b = mi["bounds"]
    for _ in range(20):
        t = cells[rng.integers(len(cells))]
        tx, ty = x0 + (t[0] + 0.5) * CELL, y0 + (t[1] + 0.5) * CELL
        # final box as the sim clamps it inside the level
        hx = min(FINAL_HALF, 0.5 * (b["max_x"] - b["min_x"]))
        hy = min(FINAL_HALF, 0.5 * (b["max_y"] - b["min_y"]))
        cx = min(max(tx, b["min_x"] + hx), b["max_x"] - hx)
        cy = min(max(ty, b["min_y"] + hy), b["max_y"] - hy)
        xs = x0 + (np.arange(ok.shape[0]) + 0.5) * CELL
        ys = y0 + (np.arange(ok.shape[1]) + 0.5) * CELL
        tgt = (np.abs(xs[:, None] - cx) <= hx - 0.5) & (np.abs(ys[None, :] - cy) <= hy - 0.5)
        if not (tgt & ok).any():
            continue
        f = _field(ok, tgt)
        fin = np.isfinite(f) & ok & (f > 6.0)
        # D61: never spawn within 1.5 pd of the arena edge (outside the zone from the first sudden-death frame)
        inb = ((xs[:, None] >= b["min_x"] + 1.5) & (xs[:, None] <= b["max_x"] - 1.5)
               & (ys[None, :] >= b["min_y"] + 1.5) & (ys[None, :] <= b["max_y"] - 1.5))
        fin &= inb
        if fin.sum() < 5:
            continue
        idx = np.argwhere(fin)
        fd = f[fin]
        eu = np.hypot(xs[idx[:, 0]] - cx, ys[idx[:, 1]] - cy)
        far = fd >= np.quantile(fd, 0.5)
        twisty = far & (fd >= 1.25 * eu)
        pick = twisty if (twisty.any() and rng.random() < 0.7) else far
        k = rng.choice(np.nonzero(pick)[0])
        sx, sy = xs[idx[k, 0]], ys[idx[k, 1]]
        d = dict(base)
        d["player_spawns"] = [{"x": float(sx), "y": float(sy)}]
        d["scenario"] = {"sd_start_s": float(rng.uniform(1.0, 3.0)), "target_x": float(tx), "target_y": float(ty),
                         "max_s": float(max_s)}
        d["id"] = f"{base.get('id', 'map')}_drill"
        d["_meta"] = {"kind": "drill", "walk": float(fd[k]), "straight": float(eu[k]), "target": [cx, cy]}
        return d
    return None


def zone_drill_jsons(n: int = 120, seed: int = 0) -> list[str]:
    from allen_bot.env import load_world
    from training.map_info import build_map_info

    const, jsons, _ = load_world()
    cd = json.loads(const)
    rng = np.random.default_rng(seed)
    bases = [json.loads(j) for j in jsons]
    mis = [build_map_info(b, cd) for b in bases]
    out: list[str] = []
    i = 0
    while len(out) < n and i < 20 * n:
        a = i % len(bases)
        d = make_drill(bases[a], mis[a], rng)
        if d is not None:
            d["id"] = f"{d['id']}_{len(out)}"
            out.append(json.dumps(d))
        i += 1
    return out
