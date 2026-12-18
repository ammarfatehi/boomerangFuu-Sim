"""D58: walking route to the live (sudden-death) zone.

Per arena a 1 pd walkable raster (nav.walkable_grid, static walls + hazards; gates ignored). For the live rect, a
distance field "walking metres to the nearest walkable cell inside the rect" is computed by 8-connected
relaxation and cached by (arena, rect in cells). Per agent:

    feats (4): active, dir_x, dir_y, dist/DIST_CAP     (active = the rect is smaller than the arena)
    dir   = unit vector to the lowest-distance cell in the 5x5 cells around the agent (the next waypoint)
    dist  = walking distance; on a floor island that cannot walk to the rect (canals, lanes): straight line to it,
            and the returned dist is np.inf so no shaping reward is paid there

Same code in training (vectorized over agents) and in the submission (M = 1), so features match exactly.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any

import numpy as np

from allen_bot.nav import CELL, walkable_grid

PATH_DIM = 4
DIST_CAP = 40.0
WIN = 2  # 5x5 window for the waypoint
_STEPS = [(dx, dy, CELL * math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def _field(ok: np.ndarray, target: np.ndarray) -> np.ndarray:
    """ok/target (nx, ny) bool -> walking distance to the target set (inf where unreachable)."""
    nx, ny = ok.shape
    D = np.full((nx + 2, ny + 2), np.inf, np.float32)
    D[1:-1, 1:-1][target & ok] = 0.0
    blocked = ~np.pad(ok, 1, constant_values=False)
    inner = D[1:-1, 1:-1]
    for _ in range(4 * (nx + ny)):
        best = inner.copy()
        for dx, dy, w in _STEPS:
            np.minimum(best, D[1 - dx:nx + 1 - dx, 1 - dy:ny + 1 - dy] + w, out=best)
        best[blocked[1:-1, 1:-1]] = np.inf
        if np.array_equal(best, inner):
            break
        inner[...] = best
    return inner.copy()


class ZoneNav:
    def __init__(self, map_infos: list[dict[str, Any]], cache_size: int = 4096):
        self.ok, org = [], []
        for mi in map_infos:
            ok, x0, y0 = walkable_grid(mi)
            self.ok.append(ok)
            org.append((x0, y0))
        self.org = np.asarray(org, np.float32)
        self.shape = np.asarray([g.shape for g in self.ok], np.int64)
        self.centers = np.asarray([mi["center"] for mi in map_infos], np.float32)
        self.half = np.asarray([[mi["size"][0] * 0.5, mi["size"][1] * 0.5] for mi in map_infos], np.float32)
        self.cell_xy = []  # cell centres per arena, (nx, ny, 2)
        for g, (x0, y0) in zip(self.ok, org):
            xs = x0 + (np.arange(g.shape[0]) + 0.5) * CELL
            ys = y0 + (np.arange(g.shape[1]) + 0.5) * CELL
            self.cell_xy.append(np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).astype(np.float32))
        self.cache: OrderedDict = OrderedDict()
        self.cache_size = cache_size
        off = np.arange(-WIN, WIN + 1)
        self.win = np.stack(np.meshgrid(off, off, indexing="ij"), -1).reshape(-1, 2)  # (25, 2)

    def _get(self, a: int, key: tuple) -> np.ndarray:
        f = self.cache.get(key)
        if f is not None:
            self.cache.move_to_end(key)
            return f
        i0, i1, j0, j1 = key[1:]
        ok = self.ok[a]
        tgt = np.zeros_like(ok)
        if i1 >= i0 and j1 >= j0:
            tgt[i0:i1 + 1, j0:j1 + 1] = True
        if not (tgt & ok).any():  # rect has no walkable cell centre: nearest walkable cell to its middle
            cells = np.argwhere(ok)
            if len(cells):
                c = np.array([(i0 + i1) * 0.5, (j0 + j1) * 0.5])
                k = cells[((cells - c) ** 2).sum(1).argmin()]
                tgt[k[0], k[1]] = True
        f = _field(ok, tgt)
        self.cache[key] = f
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return f

    def feats(self, ai: np.ndarray, obs277: np.ndarray, alive: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """ai (M,), raw obs (M, 277) -> feats (M, 4), dist (M,) metres (0 when inactive, inf if unreachable)."""
        o = np.asarray(obs277, np.float32)
        ai = np.asarray(ai, np.int64)
        M = len(ai)
        out = np.zeros((M, PATH_DIM), np.float32)
        dist = np.zeros(M, np.float32)
        hw = 0.5 * (o[:, 273] - o[:, 271])
        hh = 0.5 * (o[:, 274] - o[:, 272])
        act = ((hw < 0.995) | (hh < 0.995) | (o[:, 275] > 0.5))
        if alive is not None:
            act &= np.asarray(alive, bool)
        idx = np.nonzero(act)[0]
        for m in idx:  # few agents are in sudden death at once; per-agent work is tiny with the cache
            a = int(ai[m])
            c, h = self.centers[a], self.half[a]
            pos = o[m, 0:2] * h + c
            rx0, ry0 = o[m, 271] * h[0] + c[0], o[m, 272] * h[1] + c[1]
            rx1, ry1 = o[m, 273] * h[0] + c[0], o[m, 274] * h[1] + c[1]
            x0, y0 = self.org[a]
            nx, ny = self.shape[a]
            # cells whose centre is inside the rect
            i0 = max(int(math.ceil((rx0 - x0) / CELL - 0.5)), 0)
            i1 = min(int(math.floor((rx1 - x0) / CELL - 0.5)), nx - 1)
            j0 = max(int(math.ceil((ry0 - y0) / CELL - 0.5)), 0)
            j1 = min(int(math.floor((ry1 - y0) / CELL - 0.5)), ny - 1)
            f = self._get(a, (a, i0, i1, j0, j1))
            pi = min(max(int((pos[0] - x0) // CELL), 0), nx - 1)
            pj = min(max(int((pos[1] - y0) // CELL), 0), ny - 1)
            wi = np.clip(pi + self.win[:, 0], 0, nx - 1)
            wj = np.clip(pj + self.win[:, 1], 0, ny - 1)
            fw = f[wi, wj]
            d0 = f[pi, pj]
            if not np.isfinite(d0):  # standing in a wall/hazard cell: use the best walkable neighbour
                fin = np.isfinite(fw)
                d0 = float((fw[fin] + np.hypot(wi[fin] - pi, wj[fin] - pj)).min()) if fin.any() else np.inf
            if not np.isfinite(d0):  # separate floor island (canal, road lanes): straight line to the rect
                qx = min(max(pos[0], rx0), rx1)
                qy = min(max(pos[1], ry0), ry1)
                v0, v1 = qx - pos[0], qy - pos[1]
                n = float(math.hypot(v0, v1))
                dist[m] = np.inf  # no shaping reward here
                out[m] = (1.0, v0 / n if n > 1e-6 else 0.0, v1 / n if n > 1e-6 else 0.0, min(n, DIST_CAP) / DIST_CAP)
                continue
            dist[m] = d0
            k = int(np.argmin(fw))
            if fw[k] >= d0 or d0 <= 0.0:
                dx = dy = 0.0
            else:
                tgt = self.cell_xy[a][wi[k], wj[k]]
                v = tgt - pos
                n = float(np.hypot(v[0], v[1]))
                dx, dy = (float(v[0] / n), float(v[1] / n)) if n > 1e-6 else (0.0, 0.0)
            # direction in the obs frame (arena-centred, half-size normalized axes keep the same sign)
            out[m] = (1.0, dx, dy, min(d0, DIST_CAP) / DIST_CAP)
        return out, dist
