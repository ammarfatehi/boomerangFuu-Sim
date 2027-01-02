"""D58/D60/D61: the route ("biased direction") input.

Per arena a 1 pd walkable raster of the STATIC map (walls + lethal hazards; gates and crates handled separately).
Per agent and decision:

    feats (5): active, dir_x, dir_y, dist/DIST_CAP, slash_hint

Target (D61 "biased direction"): while sudden death is shrinking, the FINAL sudden-death box (D60, inferred exactly
from the shrinking rect); otherwise the nearest visible enemy by walking distance. `feats` = zone only (D58/D60).

Map objects (D61):
  * gates (moving walls) block at their CURRENT position
  * intact crates are passable at a cost (CRATE_COST per cell, ~4 pd per crate): the route goes through a crate
    when that is clearly shorter, and slash_hint = 1 when an intact crate is right ahead on the route
  * if the target can't be reached with the gates as they are, but can be after hitting a switch, the route goes
    to that switch first and slash_hint = 1 when standing at it
dir = unit vector to the next waypoint (lowest-distance cell in the 5x5 window with a clear line). On a separate
floor island: straight line to the target and dist = inf (no shaping there).

Same code in training (vectorized over agents) and in the submission (M = 1), so features match exactly.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any

import numpy as np

from allen_bot import portals
from allen_bot.nav import CELL, walkable_grid

PATH_DIM = 5
FINAL_HALF = 5.0 / 1.7556  # sim: LEVEL_BOUNDARY_SHRUNK_WIDTH_WU 10 / player diameter 1.7556 wu, halved
DIST_CAP = 40.0
WIN = 2  # 5x5 window for the waypoint
CRATE_COST = 1.5  # extra pd per crate-margin cell crossed (a crate margin is ~2-3 cells)
HINT_AHEAD = (0.7, 1.3)  # pd ahead along the route checked for an intact crate
SWITCH_REACH = 1.4
ENEMY_K = 2  # route only the 2 straight-line-nearest enemies (latency)
BLOCK = 3  # enemy target = its 3x3-cell block
BOX_MARGIN = 0.9  # D61: target cells this far inside the final box (cell half + player radius)  # pd from the switch face to count as "at the switch"
HALF = 0.5  # D67: waypoint cache resolution (pd)
_TS = np.linspace(0.15, 1.0, 6)
_STEPS = [(dx, dy, CELL * math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def _field(ok: np.ndarray, target: np.ndarray, pen: np.ndarray | None = None, begin: np.ndarray | None = None) -> np.ndarray:
    """ok/target (nx, ny) bool, pen (nx, ny) extra cost to stand in a cell -> walking distance (inf unreachable). begin: no more than this from each cell (D318)"""
    nx, ny = ok.shape
    D = np.full((nx + 2, ny + 2), np.inf, np.float32)
    D[1:-1, 1:-1][target & ok] = 0.0
    if begin is not None:
        np.minimum(D[1:-1, 1:-1], begin, out=D[1:-1, 1:-1])
    blocked = ~np.pad(ok, 1, constant_values=False)
    inner = D[1:-1, 1:-1]
    for _ in range(8 * (nx + ny)):
        best = inner.copy()
        for dx, dy, w in _STEPS:
            src = D[1 - dx:nx + 1 - dx, 1 - dy:ny + 1 - dy] + w
            if pen is not None:
                src = src + pen
            np.minimum(best, src, out=best)
        best[blocked[1:-1, 1:-1]] = np.inf
        if np.array_equal(best, inner):
            break
        inner[...] = best
    return inner.copy()


def _far(ok: np.ndarray, pen: np.ndarray, tmask: np.ndarray, doors: tuple = ()) -> np.ndarray:
    """Walking distance from each cell to the cells `tmask`; doors: (the cell in front of a mouth, the one in front of the mouth he comes out of), or none"""
    tgt = tmask & ok
    if not tgt.any():  # no walkable target cell: nearest walkable cell to the target's middle
        cells = np.argwhere(ok)
        tc = np.argwhere(tmask)
        if len(cells) and len(tc):
            c = tc.mean(0)
            k = cells[((cells - c) ** 2).sum(1).argmin()]
            tgt = np.zeros_like(ok)
            tgt[k[0], k[1]] = True
    f = _field(ok, tgt, pen)
    while doors:  # from the cell in front of a mouth it is as far as from the one in front of the other, and a step; again for each portal on the way
        less = np.full_like(f, np.inf)
        for at, to in doors:
            less[at] = f[to] + np.float32(portals.STEP)
        less = np.minimum(f, np.where(ok, less, np.inf)).astype(np.float32)
        if np.array_equal(less, f):
            break
        f = _field(ok, tgt, pen, less)
    return f


def _block_fields(ok: np.ndarray, pen: np.ndarray, doors: tuple) -> tuple[list, np.ndarray]:
    """-> the blocks somebody can stand in, and how far it is to each. A hundred fields, always the same for a map: kept on the disk in training, checks and tests (keep.py)"""
    nx, ny = ok.shape
    at, fs = [], []
    for bi in range((nx + BLOCK - 1) // BLOCK):
        for bj in range((ny + BLOCK - 1) // BLOCK):
            tmask = np.zeros((nx, ny), bool)
            tmask[bi * BLOCK:(bi + 1) * BLOCK, bj * BLOCK:(bj + 1) * BLOCK] = True
            if (tmask & ok).any():
                at.append((bi, bj))
                fs.append(_far(ok, pen, tmask, doors))
    return at, np.array(fs, np.float32).reshape(-1, nx, ny)


def _mask(mi: dict, shape: dict) -> np.ndarray:
    """Cells a player can't stand in because of one shape (with the player radius margin)."""
    g, _, _ = walkable_grid({"bounds": mi["bounds"], "solid_walls": [shape]})
    return ~g


def true_routes(map_infos: list[dict]) -> list[dict]:
    """D243: the same maps with a note for ZoneNav: the way starts on my side of the wall (for the nets with `map_truth`)."""
    return [dict(mi, own_side=True) for mi in map_infos]


def _own_side(walls: list[dict], shape: tuple[int, int], x0: float, y0: float, win: np.ndarray) -> np.ndarray:
    """D243: (2 nx, 2 ny) int64, by half-cell of the player: bit k = no wall stands between its middle and that of window cell k. Who leans on a wall stands in a cell
    that nobody can walk in, and the best cell of the window around it may lie behind that wall. Moving walls are not looked at."""
    from allen_bot.mapgrid import _pts_in_shape
    nx, ny = shape
    F = 8  # points per unit
    m = 2 * WIN + 1  # cells of picture around the map: nobody looks further
    x, y = ((np.arange((n + 2 * m) * F) + 0.5) / F - m + o for n, o in ((nx, x0), (ny, y0)))
    X, Y = np.meshgrid(x.astype(np.float32), y.astype(np.float32), indexing="ij")
    solid = np.zeros(X.shape, bool)
    for w in walls:
        solid |= _pts_in_shape(X, Y, w)
    hx, hy = np.meshgrid((np.arange(2 * nx) + 0.5) * HALF, (np.arange(2 * ny) + 0.5) * HALF, indexing="ij")  # from the corner of the map
    out = np.zeros((2 * nx, 2 * ny), np.int64)
    s = np.linspace(0.0, 1.0, 33)[:, None, None]
    for k, (di, dj) in enumerate(win):
        tx = np.clip(hx.astype(np.int64) + di, 0, nx - 1) + 0.5
        ty = np.clip(hy.astype(np.int64) + dj, 0, ny - 1) + 0.5
        hit = solid[((hx + (tx - hx) * s + m) * F).astype(np.int64), ((hy + (ty - hy) * s + m) * F).astype(np.int64)]
        out |= (~hit.any(0)).astype(np.int64) << k
    return out


class ZoneNav:
    def __init__(self, map_infos: list[dict[str, Any]], cache_size: int = 32768):
        self.mis = map_infos
        self.ok, org = [], []
        self.gates, self.switches, self.crates = [], [], []
        for mi in map_infos:
            walls = mi.get("solid_walls") or []
            mv = mi.get("moving_walls") or []
            moving = {int(m["wall_index"]) for m in mv}
            static = dict(mi)
            static["solid_walls"] = [w for i, w in enumerate(walls) if i not in moving]
            ok, x0, y0 = walkable_grid(static)
            self.ok.append(ok)
            org.append((x0, y0))
            gl = []
            for m in mv:
                w = walls[int(m["wall_index"])]
                pos = [(float(p["x"]), float(p["y"])) for p in m.get("positions", [])] or [(float(w["cx"]), float(w["cy"]))]
                gl.append({"shape": w, "home": (float(w["cx"]), float(w["cy"])), "positions": pos})
            self.gates.append(gl)
            sl = []
            for s in mi.get("switches") or []:
                sl.append({"pt": (float(s["x"]), float(s["y"])), "targets": [int(t) for t in s.get("targets", [])]})
            self.switches.append(sl)
            self.crates.append([_mask(mi, pr.get("shape", pr)) if pr.get("blocks_movement", True) else None
                                for pr in mi.get("breakable_props") or []])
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
        self._wpc: dict = {}  # D67 waypoint cache
        self._gmask: OrderedDict = OrderedDict()
        self._cfgs: OrderedDict = OrderedDict()
        self.cache: OrderedDict = OrderedDict()
        self.cache_size = cache_size
        off = np.arange(-WIN, WIN + 1)
        self.win = np.stack(np.meshgrid(off, off, indexing="ij"), -1).reshape(-1, 2)  # (25, 2)
        self.side = []  # D243
        for a, mi in enumerate(map_infos):
            moving = {int(m["wall_index"]) for m in mi.get("moving_walls") or []}
            self.side.append(_own_side([w for i, w in enumerate(mi.get("solid_walls") or []) if i not in moving], self.ok[a].shape, *org[a], self.win) if mi.get("own_side") else None)

        self.through = False  # D318, set by every call: does the way lead through the portals. MickBot has rules of its own for them and says no
        self.doors = []  # the cell in front of each mouth, the one in front of the mouth he comes out of
        for a, mi in enumerate(map_infos):
            P = portals.cells(mi, org[a], self.ok[a].shape, self.cell_xy[a], self.ok[a], True)
            self.doors.append([(P.mouth[k], P.mouth[d.to]) for k, d in enumerate(P.doors)])

    # ---- map configuration (gates where they are now, which crates are intact) --------------------------------
    def _gate_mask(self, a: int, g: int, c: tuple) -> np.ndarray:
        key = (a, g, c)
        m = self._gmask.get(key)
        if m is None:
            sh = dict(self.gates[a][g]["shape"])
            sh["cx"], sh["cy"] = c
            m = _mask(self.mis[a], sh)
            self._gmask[key] = m
            if len(self._gmask) > 1024:
                self._gmask.popitem(last=False)
        return m

    def _cfg(self, a: int, gate_c: tuple, crate_bits: int) -> tuple:
        """-> (field key, ok (hard walls incl. gates), pen (cost of ALL crates), crate (cells of INTACT crates)).
        Fields ignore which crates are broken (keyed by gates only) so they stay cached all round; the slash hint
        uses the live crate state."""
        key = (a, gate_c, crate_bits)
        v = self._cfgs.get(key)
        if v is None:
            base = self._cfgs.get((a, gate_c, "base"))
            if base is None:
                ok = self.ok[a].copy()
                for g, c in enumerate(gate_c):
                    ok &= ~self._gate_mask(a, g, c)
                allc = np.zeros_like(ok)
                for b in self.crates[a]:
                    if b is not None:
                        allc |= b
                base = (ok, np.where(allc, np.float32(CRATE_COST), np.float32(0.0)).astype(np.float32))
                self._cfgs[(a, gate_c, "base")] = base
            crate = np.zeros_like(base[0])
            for k, b in enumerate(self.crates[a]):
                if b is not None and crate_bits >> k & 1:
                    crate |= b
            v = ((a, gate_c), base[0], base[1], crate)
            self._cfgs[key] = v
            if len(self._cfgs) > 2048:
                self._cfgs.popitem(last=False)
        return v

    def warm(self, a: int = 0, through: bool = False) -> int:
        """Precompute every enemy-block field for the starting gate layout (submission: on_round_start)."""
        self.through = through
        gate_c, bits = self._state(a, None, None)
        cfg = self._cfg(a, gate_c, bits)
        doors = self._doors(cfg)
        at, fs = _block_fields(cfg[1], cfg[2], doors)
        for (bi, bj), f in zip(at, fs):
            self._put((cfg[0], ("blk", bi, bj), bool(doors)), f)
        return len(at)

    def _doors(self, cfg: tuple) -> tuple:
        return tuple((tuple(map(int, at)), tuple(map(int, to))) for at, to in self.doors[cfg[0][0]]) if self.through else ()

    def _put(self, key: tuple, f: np.ndarray) -> None:
        self.cache[key] = f
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)

    def _state(self, a: int, pb_row, mw_row) -> tuple:
        bits = 0
        for k, b in enumerate(self.crates[a]):
            if b is not None and (pb_row is None or k >= len(pb_row) or pb_row[k] < 0.5):
                bits |= 1 << k
        gc = []
        for g, gate in enumerate(self.gates[a]):
            c = gate["home"]
            if mw_row is not None and g < len(mw_row) and np.isfinite(mw_row[g]).all() and np.abs(mw_row[g]).sum() > 0:
                c = (float(mw_row[g][0]), float(mw_row[g][1]))
            gc.append((round(c[0] * 4) / 4, round(c[1] * 4) / 4))  # 0.25 pd buckets
        return tuple(gc), bits

    def _field_for(self, cfg: tuple, tkey: tuple, tmask: np.ndarray) -> np.ndarray:
        key = (cfg[0], tkey, bool(self.through and self.doors[cfg[0][0]]))
        f = self.cache.get(key)
        if f is not None:
            self.cache.move_to_end(key)
            return f
        f = _far(cfg[1], cfg[2], tmask, self._doors(cfg))
        self._put(key, f)
        return f

    def _cellij(self, a: int, p) -> tuple[int, int]:
        x0, y0 = self.org[a]
        nx, ny = self.shape[a]
        return min(max(int((p[0] - x0) // CELL), 0), nx - 1), min(max(int((p[1] - y0) // CELL), 0), ny - 1)

    def _d_at(self, a, f, pos):
        pi, pj = self._cellij(a, pos)
        nx, ny = self.shape[a]
        wi = np.clip(pi + self.win[:, 0], 0, nx - 1)
        wj = np.clip(pj + self.win[:, 1], 0, ny - 1)
        fw = f[wi, wj]
        d0 = float(f[pi, pj])
        if self.side[a] is not None:
            x0, y0 = self.org[a]
            see = self.side[a][min(max(int((pos[0] - x0) // HALF), 0), 2 * nx - 1), min(max(int((pos[1] - y0) // HALF), 0), 2 * ny - 1)] >> np.arange(len(fw)) & 1 > 0
            if (see & np.isfinite(fw)).any():  # else as before
                fw = np.where(see, fw, np.inf).astype(np.float32)
        if not np.isfinite(d0):  # standing in a wall/crate margin cell: best walkable neighbour
            fin = np.isfinite(fw)
            d0 = float((fw[fin] + np.hypot(wi[fin] - pi, wj[fin] - pj)).min()) if fin.any() else np.inf
        return d0, wi, wj, fw

    def _waypoint(self, a, ok, f, pos, wi, wj, fw, d0, fkey=None):
        """Unit vector to the lowest-distance window cell that has a clear straight line (no corner snags).
        D67: the chosen target cell is cached per (field, half-cell of the agent); the line check runs from that
        half-cell's centre, and the returned direction is from the exact position to the cached target."""
        if not d0 > 0.0:
            return 0.0, 0.0
        x0, y0 = self.org[a]
        key = None
        if fkey is not None:
            key = (fkey, self.through, int((pos[0] - x0) // HALF), int((pos[1] - y0) // HALF))
            t = self._wpc.get(key)
            if t is not None:
                return self._dir_to(a, pos, t)
        q = np.array([x0 + (key[2] + 0.5) * HALF, y0 + (key[3] + 0.5) * HALF], np.float32) if key else pos
        nx, ny = self.shape[a]
        pi0, pj0 = self._cellij(a, q)
        t = (-1, -1)
        for k in np.argsort(fw, kind="stable"):
            if not fw[k] < d0:
                break
            tgt = self.cell_xy[a][wi[k], wj[k]]
            sx = ((q[0] + (tgt[0] - q[0]) * _TS - x0) // CELL).astype(np.int64).clip(0, nx - 1)
            sy = ((q[1] + (tgt[1] - q[1]) * _TS - y0) // CELL).astype(np.int64).clip(0, ny - 1)
            own = (sx == pi0) & (sy == pj0)  # the agent's own cell may be inside a wall/crate margin
            if (ok[sx, sy] | own).all():
                t = (int(wi[k]), int(wj[k]))
                break
        if t == (-1, -1):  # no clear line: step to the best finite window cell anyway
            k = int(np.argmin(fw))
            if np.isfinite(fw[k]):
                t = (int(wi[k]), int(wj[k]))
        if key is not None:
            self._wpc[key] = t
            if len(self._wpc) > 200000:
                self._wpc.clear()
        return self._dir_to(a, pos, t)

    def _dir_to(self, a, pos, t):
        if t[0] < 0:
            return 0.0, 0.0
        v = self.cell_xy[a][t[0], t[1]] - pos
        n = float(np.hypot(v[0], v[1]))
        return (float(v[0] / n), float(v[1] / n)) if n > 1e-6 else (0.0, 0.0)

    def _crate_ahead(self, a, crate, pos, dx, dy) -> bool:
        if not crate.any() or (dx == 0.0 and dy == 0.0):
            return False
        for r in HINT_AHEAD:
            i, j = self._cellij(a, (pos[0] + dx * r, pos[1] + dy * r))
            if crate[i, j]:
                return True
        return False

    def _switch_mask(self, a: int, cfg, s: int) -> tuple[tuple, np.ndarray]:
        px, py = self.switches[a][s]["pt"]
        xy = self.cell_xy[a]
        m = (np.hypot(xy[..., 0] - px, xy[..., 1] - py) <= SWITCH_REACH) & cfg[1]
        if not m.any():
            m = np.hypot(xy[..., 0] - px, xy[..., 1] - py) <= SWITCH_REACH + 1.0
        return ("sw", s), m

    def _toggled(self, a: int, gate_c: tuple, s: int) -> tuple:
        """Gate centres after switch s moves its target gates to their next position."""
        gc = list(gate_c)
        for t in self.switches[a][s]["targets"]:
            if t >= len(gc):
                continue
            ps = self.gates[a][t]["positions"]
            far = max(ps, key=lambda p: (p[0] - gc[t][0]) ** 2 + (p[1] - gc[t][1]) ** 2)
            if len(ps) > 2:  # D320 (the map "moving"): the one that comes after the nearest
                far = ps[(min(range(len(ps)), key=lambda i: (ps[i][0] - gc[t][0]) ** 2 + (ps[i][1] - gc[t][1]) ** 2) + 1) % len(ps)]
            gc[t] = (round(far[0] * 4) / 4, round(far[1] * 4) / 4)
        return tuple(gc)

    def _route(self, a: int, pos, gate_c: tuple, bits: int, tkey: tuple, tmask: np.ndarray):
        """-> (dx, dy, dist, hint). dist = inf when the target is on another floor island."""
        cfg = self._cfg(a, gate_c, bits)
        f = self._field_for(cfg, tkey, tmask)
        d0, wi, wj, fw = self._d_at(a, f, pos)
        if np.isfinite(d0):
            dx, dy = self._waypoint(a, cfg[1], f, pos, wi, wj, fw, d0, (cfg[0], tkey))
            return dx, dy, d0, float(self._crate_ahead(a, cfg[3], pos, dx, dy))
        best = None  # gates in the way: is there a switch that opens a route?
        for s in range(len(self.switches[a])):
            skey, smask = self._switch_mask(a, cfg, s)
            fs = self._field_for(cfg, skey, smask)
            ds, swi, swj, sfw = self._d_at(a, fs, pos)
            if not np.isfinite(ds):
                continue
            cfg_t = self._cfg(a, self._toggled(a, gate_c, s), bits)
            ft = self._field_for(cfg_t, tkey, tmask)
            sp = self.switches[a][s]["pt"]
            dt, *_ = self._d_at(a, ft, sp)
            if not np.isfinite(dt):
                continue
            if best is None or ds + dt < best[0]:
                best = (ds + dt, s, fs, ds, swi, swj, sfw)
        if best is not None:
            tot, s, fs, ds, swi, swj, sfw = best
            sp = self.switches[a][s]["pt"]
            if math.hypot(sp[0] - pos[0], sp[1] - pos[1]) <= SWITCH_REACH:  # at the switch: face it and slash
                v0, v1 = sp[0] - pos[0], sp[1] - pos[1]
                n = math.hypot(v0, v1)
                return (v0 / n if n > 1e-6 else 0.0), (v1 / n if n > 1e-6 else 0.0), tot, 1.0
            dx, dy = self._waypoint(a, cfg[1], fs, pos, swi, swj, sfw, ds, (cfg[0], ("sw", s)))
            return dx, dy, tot, float(self._crate_ahead(a, cfg[3], pos, dx, dy))
        return None

    def _straight(self, pos, q):
        v0, v1 = q[0] - pos[0], q[1] - pos[1]
        n = math.hypot(v0, v1)
        return (v0 / n if n > 1e-6 else 0.0), (v1 / n if n > 1e-6 else 0.0), n

    # ---- zone target ------------------------------------------------------------------------------------------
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

    def feats(self, ai: np.ndarray, obs277: np.ndarray, alive: np.ndarray | None = None, pb: np.ndarray | None = None,
              mw: np.ndarray | None = None, through: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Zone route. ai (M,), raw obs (M, 277) -> feats (M, 5), dist (M,) (0 when inactive, inf if unreachable).
        through: D318, a way may lead through the portals"""
        self.through = through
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
        for m in np.nonzero(act)[0]:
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
            m_ = BOX_MARGIN if min(tx1 - tx0, ty1 - ty0) > 2 * BOX_MARGIN + 1.0 else 0.0  # whole body inside the box
            i0 = max(int(math.ceil((tx0 + m_ - x0) / CELL - 0.5)), 0)
            i1 = min(int(math.floor((tx1 - m_ - x0) / CELL - 0.5)), nx - 1)
            j0 = max(int(math.ceil((ty0 + m_ - y0) / CELL - 0.5)), 0)
            j1 = min(int(math.floor((ty1 - m_ - y0) / CELL - 0.5)), ny - 1)
            tmask = np.zeros((nx, ny), bool)
            if i1 >= i0 and j1 >= j0:
                tmask[i0:i1 + 1, j0:j1 + 1] = True
            else:
                tmask[self._cellij(a, (0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1)))] = True
            gate_c, bits = self._state(a, None if pb is None else pb[m], None if mw is None else mw[m])
            rt = self._route(a, pos, gate_c, bits, ("box", i0, i1, j0, j1), tmask)
            if rt is None:  # separate floor island: straight line to the box, no shaping
                q = (min(max(pos[0], tx0), tx1), min(max(pos[1], ty0), ty1))
                dx, dy, n = self._straight(pos, q)
                out[m] = (1.0, dx, dy, min(n, DIST_CAP) / DIST_CAP, 0.0)
                dist[m] = np.inf
                continue
            dx, dy, d0, hint = rt
            dist[m] = d0
            out[m] = (1.0, dx, dy, min(d0, DIST_CAP) / DIST_CAP, hint)
        return out, dist

    # ---- enemy target -----------------------------------------------------------------------------------------
    def enemy_feats(self, ai: np.ndarray, obs277: np.ndarray, rows, pb: np.ndarray | None = None,
                    mw: np.ndarray | None = None, through: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """D61: route to the nearest (by walking) visible enemy for the given rows -> feats (M, 5), dist (M,)."""
        self.through = through
        o = np.asarray(obs277, np.float32)
        M = len(ai)
        out = np.zeros((M, PATH_DIM), np.float32)
        dist = np.zeros(M, np.float32)
        for m in rows:
            a = int(ai[m])
            c, h = self.centers[a], self.half[a]
            pos = o[m, 0:2] * h + c
            nx, ny = self.shape[a]
            gate_c, bits = self._state(a, None if pb is None else pb[m], None if mw is None else mw[m])
            cands = []
            for s_ in range(5):
                b = 15 + 16 * s_
                if o[m, b + 4] <= 0.5:
                    continue
                q = pos + o[m, b:b + 2] * 2.0 * h
                cands.append((float(np.hypot(*(q - pos))), q))
            if not cands:
                continue
            best = None
            for _, q in sorted(cands, key=lambda x: x[0])[:ENEMY_K]:
                qi, qj = self._cellij(a, q)
                bi, bj = qi // BLOCK, qj // BLOCK  # target = the enemy's BLOCKxBLOCK block (cache reuse while it moves)
                tmask = np.zeros((nx, ny), bool)
                tmask[bi * BLOCK:(bi + 1) * BLOCK, bj * BLOCK:(bj + 1) * BLOCK] = True
                rt = self._route(a, pos, gate_c, bits, ("blk", bi, bj), tmask)
                if rt is not None and (best is None or rt[2] < best[2]):
                    best = rt
            if best is None:  # every enemy on another floor island: straight line to the nearest
                dx, dy, n = self._straight(pos, sorted(cands, key=lambda x: x[0])[0][1])
                out[m] = (1.0, dx, dy, min(n, DIST_CAP) / DIST_CAP, 0.0)
                dist[m] = np.inf
                continue
            dx, dy, d0, hint = best
            dist[m] = d0
            out[m] = (1.0, dx, dy, min(d0, DIST_CAP) / DIST_CAP, hint)
        return out, dist

    def biased_feats(self, ai: np.ndarray, obs277: np.ndarray, alive: np.ndarray | None = None,
                     pb: np.ndarray | None = None, mw: np.ndarray | None = None, through: bool = False):
        """D61 'biased direction': route to the zone while sudden death is shrinking, else to the nearest enemy.
        -> feats (M, 5), zone dist (M,), enemy dist (M,)."""
        z, zd = self.feats(ai, obs277, alive, pb, mw, through)
        rows = np.nonzero(z[:, 0] < 0.5)[0]
        if alive is not None:
            rows = rows[np.asarray(alive, bool)[rows]]
        e, ed = self.enemy_feats(np.asarray(ai, np.int64), obs277, rows, pb, mw, through)
        out = np.where(z[:, :1] > 0.5, z, e)
        return out, zd, ed
