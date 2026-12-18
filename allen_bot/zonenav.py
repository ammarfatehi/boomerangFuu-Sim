"""D58: walking route to the live (sudden-death) zone.

Per arena a 1 pd walkable raster (nav.walkable_grid, static walls + hazards; gates ignored). D60: the target is the
FINAL sudden-death box (exact, inferred from the shrinking rect), not the current rect; a
distance field "walking metres to the nearest walkable cell inside that box" is computed by 8-connected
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
FINAL_HALF = 5.0 / 1.7556  # sim: LEVEL_BOUNDARY_SHRUNK_WIDTH_WU 10 / player diameter 1.7556 wu, halved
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
        self.bounds = np.asarray([[mi["bounds"][k] for k in ("min_x", "min_y", "max_x", "max_y")] for mi in map_infos], np.float32)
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

    def _final_box(self, a: int, r) -> tuple | None:
        """D60: sim shrinks every edge with the same t from the arena bounds to a fixed box (half FINAL_HALF,
        clamped to the arena): t from the width, then the box. None while t is too small to invert."""
        b = self.bounds[a]
        best = None
        for lo, hi, s0, s1 in ((r[0], r[2], b[0], b[2]), (r[1], r[3], b[1], b[3])):
            sw = s1 - s0
            fw = min(2.0 * FINAL_HALF, sw)
            if sw - fw > 1.0:
                t = (sw - (hi - lo)) / (sw - fw)
                if best is None or sw - fw > best[1]:
                    best = (t, sw - fw)
        if best is None:
            return tuple(r)
        t = min(best[0], 1.0)
        if t < 0.02:
            return None
        return (b[0] + (r[0] - b[0]) / t, b[1] + (r[1] - b[1]) / t, b[2] + (r[2] - b[2]) / t, b[3] + (r[3] - b[3]) / t)

    def _waypoint(self, a, f, pos, wi, wj, fw, d0):
        """Unit vector to the lowest-distance window cell that has a clear straight line (no corner snags)."""
        dx = dy = 0.0
        if d0 > 0.0:
            ok = self.ok[a]
            x0, y0 = self.org[a]
            nx, ny = self.shape[a]
            for k in np.argsort(fw, kind="stable"):
                if not fw[k] < d0:
                    break
                tgt = self.cell_xy[a][wi[k], wj[k]]
                ts = np.linspace(0.15, 1.0, 6)
                sx = ((pos[0] + (tgt[0] - pos[0]) * ts - x0) // CELL).astype(np.int64).clip(0, nx - 1)
                sy = ((pos[1] + (tgt[1] - pos[1]) * ts - y0) // CELL).astype(np.int64).clip(0, ny - 1)
                if ok[sx, sy].all():
                    v = tgt - pos
                    n = float(np.hypot(v[0], v[1]))
                    if n > 1e-6:
                        dx, dy = float(v[0] / n), float(v[1] / n)
                    break
        return dx, dy

    def _cell_field(self, a: int, i: int, j: int) -> np.ndarray:
        key = (a, "cell", i, j)
        f = self.cache.get(key)
        if f is not None:
            self.cache.move_to_end(key)
            return f
        ok = self.ok[a]
        tgt = np.zeros_like(ok)
        if ok[i, j]:
            tgt[i, j] = True
        else:  # enemy hugging a wall: nearest walkable cell
            cells = np.argwhere(ok)
            if len(cells):
                k = cells[((cells - np.array([i, j])) ** 2).sum(1).argmin()]
                tgt[k[0], k[1]] = True
        f = _field(ok, tgt)
        self.cache[key] = f
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return f

    def enemy_feats(self, ai: np.ndarray, obs277: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """D61: walking route to the NEAREST (by walking) visible enemy for the given row indices.
        -> feats (M, 4) [active, dir_x, dir_y, dist/DIST_CAP] and dist (M,) (0 inactive / inf unreachable)."""
        o = np.asarray(obs277, np.float32)
        M = len(ai)
        out = np.zeros((M, PATH_DIM), np.float32)
        dist = np.zeros(M, np.float32)
        for m in rows:
            a = int(ai[m])
            c, h = self.centers[a], self.half[a]
            pos = o[m, 0:2] * h + c
            x0, y0 = self.org[a]
            nx, ny = self.shape[a]
            pi = min(max(int((pos[0] - x0) // CELL), 0), nx - 1)
            pj = min(max(int((pos[1] - y0) // CELL), 0), ny - 1)
            wi = np.clip(pi + self.win[:, 0], 0, nx - 1)
            wj = np.clip(pj + self.win[:, 1], 0, ny - 1)
            best = None
            for s_ in range(5):
                b = 15 + 16 * s_
                if o[m, b + 4] <= 0.5:
                    continue
                q = pos + o[m, b:b + 2] * 2.0 * h
                qi = min(max(int((q[0] - x0) // CELL), 0), nx - 1)
                qj = min(max(int((q[1] - y0) // CELL), 0), ny - 1)
                f = self._cell_field(a, qi, qj)
                fw = f[wi, wj]
                d0 = f[pi, pj]
                if not np.isfinite(d0):
                    fin = np.isfinite(fw)
                    d0 = float((fw[fin] + np.hypot(wi[fin] - pi, wj[fin] - pj)).min()) if fin.any() else np.inf
                straight = float(np.hypot(*(q - pos)))
                key = d0 if np.isfinite(d0) else 1e6 + straight
                if best is None or key < best[0]:
                    best = (key, d0, f, fw, q, straight)
            if best is None:
                continue
            _, d0, f, fw, q, straight = best
            if not np.isfinite(d0):  # other floor island: straight line, no shaping
                v = q - pos
                dist[m] = np.inf
                out[m] = (1.0, v[0] / straight if straight > 1e-6 else 0.0, v[1] / straight if straight > 1e-6 else 0.0,
                          min(straight, DIST_CAP) / DIST_CAP)
                continue
            dist[m] = d0
            dx, dy = self._waypoint(a, f, pos, wi, wj, fw, d0)
            out[m] = (1.0, dx, dy, min(d0, DIST_CAP) / DIST_CAP)
        return out, dist

    def biased_feats(self, ai: np.ndarray, obs277: np.ndarray, alive: np.ndarray | None = None):
        """D61 'biased direction': route to the zone while sudden death is shrinking, else to the nearest enemy.
        -> feats (M, 4), zone dist (M,), enemy dist (M,)."""
        z, zd = self.feats(ai, obs277, alive)
        rows = np.nonzero(z[:, 0] < 0.5)[0]
        if alive is not None:
            rows = rows[np.asarray(alive, bool)[rows]]
        e, ed = self.enemy_feats(np.asarray(ai, np.int64), obs277, rows)
        out = np.where(z[:, :1] > 0.5, z, e)
        return out, zd, ed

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
            r = (o[m, 271] * h[0] + c[0], o[m, 272] * h[1] + c[1], o[m, 273] * h[0] + c[0], o[m, 274] * h[1] + c[1])
            T = self._final_box(a, r)
            if T is None:  # shrink has barely started: no reliable target yet
                continue
            tx0, ty0, tx1, ty1 = T
            x0, y0 = self.org[a]
            nx, ny = self.shape[a]
            # cells whose centre is inside the FINAL box (D60: the place to be, known as soon as the shrink starts)
            i0 = max(int(math.ceil((tx0 - x0) / CELL - 0.5)), 0)
            i1 = min(int(math.floor((tx1 - x0) / CELL - 0.5)), nx - 1)
            j0 = max(int(math.ceil((ty0 - y0) / CELL - 0.5)), 0)
            j1 = min(int(math.floor((ty1 - y0) / CELL - 0.5)), ny - 1)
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
            if not np.isfinite(d0):  # separate floor island (canal, road lanes): straight line to the box
                qx = min(max(pos[0], tx0), tx1)
                qy = min(max(pos[1], ty0), ty1)
                v0, v1 = qx - pos[0], qy - pos[1]
                n = float(math.hypot(v0, v1))
                dist[m] = np.inf  # no shaping reward here
                out[m] = (1.0, v0 / n if n > 1e-6 else 0.0, v1 / n if n > 1e-6 else 0.0, min(n, DIST_CAP) / DIST_CAP)
                continue
            dist[m] = d0
            dx, dy = self._waypoint(a, f, pos, wi, wj, fw, d0)
            # direction in the obs frame (arena-centred, half-size normalized axes keep the same sign)
            out[m] = (1.0, dx, dy, min(d0, DIST_CAP) / DIST_CAP)
        return out, dist
