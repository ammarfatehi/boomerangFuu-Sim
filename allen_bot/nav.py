"""Walking-distance (around walls) between any two points of an arena, for reward shaping and eval (D46).

Each arena is rasterized to a CELL-unit grid. A cell is walkable if its centre is on the floor, not inside a lethal
hazard, and at least PLAYER_R away from every solid wall. All-pairs 8-connected shortest paths (in metres) are
precomputed once per set of arenas with scipy and kept in `~/.cache/allen_bot/nav_*.npz` (or $ALLEN_CACHE).

    nav = NavTable.load_or_build(arena_infos)
    d = nav.path_dist(arena_idx, p_xy, q_xy)   # (M,) metres, np.inf if unreachable
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

CELL = 1.0
PLAYER_R = 0.5
UNREACH = np.float16(np.inf)


def _point_seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / max(L2, 1e-9), 0.0, 1.0)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _obb_verts(w: dict[str, Any]) -> list[tuple[float, float]]:
    cx, cy, hw, hh = float(w["cx"]), float(w["cy"]), float(w["half_w"]), float(w["half_h"])
    a = float(w.get("angle_rad", 0.0))
    ca, sa = math.cos(a), math.sin(a)
    ux, uy, vx, vy = hw * ca, hw * sa, -hh * sa, hh * ca
    return [(cx - ux - vx, cy - uy - vy), (cx + ux - vx, cy + uy - vy), (cx + ux + vx, cy + uy + vy),
            (cx - ux + vx, cy - uy + vy)]


def _inside_shape(px, py, w: dict[str, Any], pad: float = 0.0) -> np.ndarray:
    t = w.get("type")
    if t == "circle":
        return np.hypot(px - float(w["cx"]), py - float(w["cy"])) < float(w["radius"]) + pad
    if t == "obb":
        a = float(w.get("angle_rad", 0.0))
        ca, sa = math.cos(a), math.sin(a)
        dx, dy = px - float(w["cx"]), py - float(w["cy"])
        lx, ly = dx * ca + dy * sa, -dx * sa + dy * ca
        return (np.abs(lx) < float(w["half_w"]) + pad) & (np.abs(ly) < float(w["half_h"]) + pad)
    if t == "polygon":
        pts = _poly_pts(w)
        inside = np.zeros_like(px, dtype=bool)
        j = len(pts) - 1
        for i in range(len(pts)):
            xi, yi = pts[i]
            xj, yj = pts[j]
            cond = ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi)
            inside ^= cond
            j = i
        return inside
    return np.zeros_like(px, dtype=bool)


def _poly_pts(w: dict[str, Any]) -> list[tuple[float, float]]:
    raw = w.get("vertices") or w.get("points") or []
    return [(float(p[0]), float(p[1])) if isinstance(p, (list, tuple)) else (float(p["x"]), float(p["y"])) for p in raw]


def walkable_grid(mi: dict[str, Any]) -> tuple[np.ndarray, float, float]:
    b = mi["bounds"]
    x0, y0 = float(b["min_x"]), float(b["min_y"])
    nx = int(math.ceil((float(b["max_x"]) - x0) / CELL))
    ny = int(math.ceil((float(b["max_y"]) - y0) / CELL))
    xs = x0 + (np.arange(nx) + 0.5) * CELL
    ys = y0 + (np.arange(ny) + 0.5) * CELL
    px, py = np.meshgrid(xs, ys, indexing="ij")  # (nx, ny)
    floors = mi.get("floor_shapes") or []
    ok = np.zeros_like(px, dtype=bool) if floors else np.ones_like(px, dtype=bool)
    for f in floors:
        ok |= _inside_shape(px, py, f)
    for h in mi.get("lethal_hazards") or []:
        ok &= ~_inside_shape(px, py, h.get("shape", h), pad=PLAYER_R * 0.5)
    for w in mi.get("solid_walls") or []:
        if w.get("is_oob"):
            continue
        if w.get("type") == "circle":
            ok &= ~_inside_shape(px, py, w, pad=PLAYER_R)
        elif w.get("type") in ("obb", "polygon"):
            ok &= ~_inside_shape(px, py, w)
            v = _obb_verts(w) if w["type"] == "obb" else _poly_pts(w)
            for i in range(len(v)):
                (ax, ay), (bx, by) = v[i], v[(i + 1) % len(v)]
                ok &= _point_seg_dist(px, py, ax, ay, bx, by) >= PLAYER_R
    return ok, x0, y0


def all_pairs(ok: np.ndarray) -> np.ndarray:
    """All-sources 8-connected shortest paths by synchronous relaxation (numpy only). -> (cells, cells) float16."""
    nx, ny = ok.shape
    cells = np.argwhere(ok)
    n = len(cells)
    full = np.full((ok.size, ok.size), np.inf, dtype=np.float16)
    if n == 0:
        return full
    D = np.full((n, nx + 2, ny + 2), np.inf, dtype=np.float32)  # padded border = blocked
    D[np.arange(n), cells[:, 0] + 1, cells[:, 1] + 1] = 0.0
    wall = ~np.pad(ok, 1, constant_values=False)
    steps = [(dx, dy, CELL * math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    for _ in range(4 * (nx + ny)):
        best = D.copy()
        for dx, dy, w in steps:
            src = D[:, 1 - dx:nx + 1 - dx, 1 - dy:ny + 1 - dy] + w
            np.minimum(best[:, 1:nx + 1, 1:ny + 1], src, out=best[:, 1:nx + 1, 1:ny + 1])
        best[:, wall] = np.inf
        if np.array_equal(best, D):
            break
        D = best
    inner = D[:, 1:nx + 1, 1:ny + 1].reshape(n, -1)  # (n_src, all cells)
    flat = np.ravel_multi_index(cells.T, ok.shape)
    full[flat] = inner.astype(np.float16)
    return full


class NavTable:
    def __init__(self, grids: list[np.ndarray], origins: np.ndarray, dists: list[np.ndarray]):
        self.grids, self.origins, self.dists = grids, origins, dists
        self.shapes = np.asarray([g.shape for g in grids], dtype=np.int64)
        # nearest walkable cell for every cell (so a player hugging a wall still maps somewhere sane)
        self.snap = []
        for g in grids:
            cells = np.argwhere(g)
            allc = np.argwhere(np.ones_like(g))
            if len(cells) == 0:
                self.snap.append(np.zeros(g.size, dtype=np.int64))
                continue
            dd = ((allc[:, None, :] - cells[None, :, :]) ** 2).sum(-1)
            near = cells[dd.argmin(1)]
            self.snap.append(np.ravel_multi_index(near.T, g.shape))
        # flat tables for one vectorized gather across arenas
        sizes = np.asarray([g.size for g in grids], dtype=np.int64)
        self.n_cells = sizes
        self.d_off = np.concatenate([[0], np.cumsum(sizes * sizes)[:-1]]).astype(np.int64)
        self.s_off = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        self.d_flat = np.concatenate([d.reshape(-1) for d in dists])
        self.snap_flat = np.concatenate(self.snap).astype(np.int64)

    @classmethod
    def build(cls, arena_infos: list[dict[str, Any]]) -> "NavTable":
        grids, origins, dists = [], [], []
        for mi in arena_infos:
            ok, x0, y0 = walkable_grid(mi)
            grids.append(ok)
            origins.append((x0, y0))
            dists.append(all_pairs(ok))
        return cls(grids, np.asarray(origins, dtype=np.float32), dists)

    @classmethod
    def load_or_build(cls, arena_infos: list[dict[str, Any]], path: str | Path | None = None) -> "NavTable":
        """The name of the file holds all it depends on (every wall of the arenas and this code), so runs with other maps do not write over each other, and a changed map is a new file. It is there whole or not at
        all: one file for everybody, written in place, broke RW_64's start (a worker read what another was still writing)."""
        h = hashlib.sha1(json.dumps(arena_infos, sort_keys=True, default=lambda x: np.asarray(x).tolist()).encode()); h.update(Path(__file__).read_bytes())
        path = Path(path) if path else Path(os.environ.get("ALLEN_CACHE") or Path.home() / ".cache/allen_bot") / f"nav_{h.hexdigest()}.npz"
        n = len(arena_infos)
        try:
            with np.load(path) as z:
                return cls([z[f"g{i}"] for i in range(n)], z["origins"], [z[f"d{i}"] for i in range(n)])
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            pass
        t = cls.build(arena_infos)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
                np.savez_compressed(f, origins=t.origins, **{f"g{i}": g for i, g in enumerate(t.grids)}, **{f"d{i}": d for i, d in enumerate(t.dists)})
            os.replace(f.name, path)
        except OSError:
            pass
        return t

    def _cell(self, a: int, xy: np.ndarray) -> np.ndarray:
        g = self.grids[a]
        ij = np.floor((xy - self.origins[a]) / CELL).astype(np.int64)
        ij[:, 0] = np.clip(ij[:, 0], 0, g.shape[0] - 1)
        ij[:, 1] = np.clip(ij[:, 1], 0, g.shape[1] - 1)
        return self.snap[a][np.ravel_multi_index(ij.T, g.shape)]

    def path_dist(self, arena_idx: np.ndarray, p: np.ndarray, q: np.ndarray) -> np.ndarray:
        """arena_idx (M,), p/q (M, 2) arena-frame metres -> (M,) walking distance in metres (inf = unreachable)."""
        a = np.asarray(arena_idx, dtype=np.int64)
        org = self.origins[a]
        sh = self.shapes[a]

        def cell(xy):
            ij = np.floor((np.asarray(xy, dtype=np.float32) - org) / CELL).astype(np.int64)
            i = np.clip(ij[:, 0], 0, sh[:, 0] - 1)
            j = np.clip(ij[:, 1], 0, sh[:, 1] - 1)
            return self.snap_flat[self.s_off[a] + i * sh[:, 1] + j]

        return self.d_flat[self.d_off[a] + cell(p) * self.n_cells[a] + cell(q)].astype(np.float32)
