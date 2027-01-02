"""D270: the way to walk to a disc, every step of it wide enough for his body.

zonenav.py looks between its cells with a point: its way can lead into a corner or a gap where he sticks for good (walked out from random places: 4 to 6% of the ways on rooms, maze and square).
Here two cells are neighbours only if a body gets from one to the other, and the next cell to walk to is one his body reaches from where he stands now. So each step makes the way that is left
shorter by its own length, and he cannot get stuck or go in circles.
D272: `route` is the same for the arrow to the enemy and to the area that stays (bodyroute.py), and the navigator's tables stand on these steps too (routes.py, body=True).

Same cells as nav.py (1 unit, not over water). Gates stand where they are now, pots that are whole are walls. If that leaves no way: through the switch that opens one; then through pots.

Speed 22: for a LiveMap that is asked in Rust, `clear`, `_disc` and `_next` run there too (allen_ways.rs). The numpy code here is what they have to say (test_fastways.py); ALLEN_FAST_WAYS=0 runs it."""
from __future__ import annotations

import heapq
import os
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np

from allen_bot import portals
from allen_bot.rustcore import core
from allen_bot.nav import CELL, _inside_shape, _obb_verts, _point_seg_dist, _poly_pts

PICKUP = 1.2  # a disc is picked up from 1.239 away (sim.rs: PLAYER_PICKUP_R_WU + DISC_TRIGGER_R_WU), whatever is between
BODY = 0.48  # his radius is .5: a little less, for he may lean on a wall
FINE, SHORE = 0.1, 2  # the picture of the water: its dots, and how many of them he keeps away from where he would fall
STEPS = [(1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1), (-1, -1), (-1, 1)]  # number k + 4 is number k backwards
SAMPLE, LINE = np.linspace(0.0, 1.0, 13), np.linspace(0.0, 1.0, 25)
WIN = np.stack(np.meshgrid(np.arange(-2, 3), np.arange(-2, 3), indexing="ij"), -1).reshape(-1, 2)
SWITCH_REACH, INF = 1.4, np.float32(np.inf)
POT, AHEAD = 4.0, 1.3  # `route`: a way through pots has to be this much shorter than the one around; so close in front of him there is something to slash
GRAIN = 4  # places of discs are rounded to 1 / GRAIN: off by .177 at most
REACH = PICKUP - 0.177
TOLD = 4096  # states of the maps that Rust keeps
F32, I64 = np.float32, np.int64


def _near(x: np.ndarray, y: np.ndarray, s: dict) -> np.ndarray:
    """Would a body at x, y touch this shape?"""
    if s.get("type") == "circle":
        return np.hypot(x - float(s["cx"]), y - float(s["cy"])) < float(s["radius"]) + BODY
    v = _obb_verts(s) if s.get("type") == "obb" else _poly_pts(s)
    out = np.zeros(x.shape, bool)
    if len(v) < 3:
        return out
    (x0, y0), (x1, y1) = np.min(v, 0) - BODY, np.max(v, 0) + BODY
    i = np.nonzero((x > x0) & (x < x1) & (y > y0) & (y < y1))
    if len(i[0]):
        px, py = x[i], y[i]
        t = _inside_shape(px, py, s)
        for a, b in zip(v, v[1:] + v[:1]):
            t |= _point_seg_dist(px, py, *a, *b) < BODY
        out[i] = t
    return out


def water(floor: tuple, n: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(1 + SHORE, x, y): where he falls, and that with 1 .. SHORE dots around it. floor: of LiveMap; x (x, y, 2): the middles of the dots"""
    from allen_bot.livemap import PLAYER_R, LiveMap
    p = x.reshape(-1, 2)
    off, wall = LiveMap._around(SimpleNamespace(ai=np.array([0]), floors=[floor]), np.zeros(len(p), np.int64), p, PLAYER_R * 1.15)
    w = (off.sum(1) + (off[:, :1] & wall)[:, 1:].sum(1) > 8).reshape(n)  # LiveMap.over_hazard
    big = np.pad(w, SHORE)
    return np.stack([np.any([big[SHORE + i:SHORE + i + n[0], SHORE + j:SHORE + j + n[1]] for i in range(-k, k + 1) for j in range(-k, k + 1)], 0) for k in range(1 + SHORE)])


def _field(edges: np.ndarray, goal: list) -> np.ndarray:
    """edges (nx, ny) uint8: bit k = from here one can step STEPS[k]; goal: (flat index of a cell, how far it still is from there) -> how far it is from each cell"""
    fast = getattr(getattr(core(), "AllenFeat", None), "walk_field", None)
    if fast is not None:
        return fast(np.ascontiguousarray(edges), [c for c, _ in goal], [r for _, r in goal])
    nx, ny = edges.shape
    e, D = edges.reshape(-1).tolist(), [np.inf] * (nx * ny)
    heap = [(r, c) for c, r in goal]
    for r, c in heap:
        D[c] = r
    heapq.heapify(heap)
    jump = [(k, dx * ny + dy, 2.0 ** 0.5 if dx and dy else 1.0) for k, (dx, dy) in enumerate(STEPS)]
    while heap:
        d, c = heapq.heappop(heap)
        if d > D[c]:
            continue
        for k, j, w in jump:
            if e[c] >> k & 1 and d + w < D[c + j]:
                D[c + j] = d + w
                heapq.heappush(heap, (d + w, c + j))
    return np.array(D, np.float32).reshape(nx, ny)


class Ways:
    """Belongs to a ZoneNav (its cells, gates, switches and pots; maps by its numbers) and the floors of a LiveMap with the same maps."""

    def __init__(self, nav, walls) -> None:
        self.nav, self.floors, self.infos = nav, walls.floors, walls.infos
        self.base, self.gate, self.cfgs, self.goals, self.fields, self.states, self.pics, self.bare = {}, OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict(), None
        self.org, self.shape = np.asarray(nav.org, np.float32), np.asarray(nav.shape, np.int64)
        self.core, self.told = None, {}  # the same in Rust, once it is asked for; what it was told
        self.arrow = None  # bodyroute.put_route in Rust
        self.shut, self.fronts, self.mouths, self.near, self.doors, self.legs = [], [], [], [], [], []  # D318: portals.Cells, its cells as numbers; portals.legs
        for a, mi in enumerate(nav.mis):
            P = portals.cells(mi, self.org[a], tuple(self.shape[a]), nav.cell_xy[a], nav.ok[a]); flat = lambda c: [i * int(self.shape[a][1]) + j for i, j in c]
            self.shut.append(P.shut); self.fronts.append(flat(P.at)); self.mouths.append(flat(P.mouth)); self.near.append(P.near); self.doors.append(P.doors); self.legs.append(portals.legs(P.doors))
        self.dots = ((self.shape + 2) / FINE).astype(np.int64)
        self.has = np.array([f is not None for f in self.floors])
        self.wet = np.zeros((len(self.floors), 1 + SHORE, *self.dots.max(0)), bool)
        for a in np.nonzero(self.has)[0]:
            self.wet[a][:, :self.dots[a][0], :self.dots[a][1]] = self._water(a)

    @staticmethod
    def _keep(d: OrderedDict, k, v, n: int):
        d[k] = v
        if len(d) > n:
            d.popitem(last=False)
        return v

    # ---- the same in Rust ---------------------------------------------------------------------------------------
    def rust(self, walls):
        """AllenWays for a LiveMap that is asked in Rust itself, else None: numpy"""
        if walls.fast is None or os.environ.get("ALLEN_FAST_WAYS") == "0":
            return None
        if self.core is None:
            make = getattr(core(), "AllenWays", None)
            org, shape, dots = ([tuple(x) for x in y[:len(self.has)].tolist()] for y in (self.org, self.shape, self.dots))  # a ZoneNav may have more maps than there are floors
            self.core = make is not None and (hasattr(make, "legs") or not any(self.doors)) and CELL == 1 and SHORE == 2 and make(org, shape, dots, self.has.tolist(), self.wet, [np.ascontiguousarray(x) for x in self.nav.cell_xy[:len(org)]], LINE.tolist(), (FINE, BODY, REACH, float(GRAIN)))
            for a in range(len(org)) if self.core else ():
                for c, m, near, d in zip(self.fronts[a], self.mouths[a], self.near[a], self.doors[a]):
                    self.core.door(a, c, m, tuple(d.front.tolist()), self.fronts[a][d.to], near, portals.STEP + self.near[a][d.to])
                self.core.legs(a, [(*f.tolist(), *o.tolist(), far) for f, o, far in self.legs[a]])
        return self.core or None

    def rust_arrow(self, walls):
        """Speed 33: AllenArrow, all of bodyroute.put_route for most rows, or None"""
        if self.rust(walls) is None or os.environ.get("ALLEN_FAST_ARROW") == "0":
            return None
        if self.arrow is None:
            from allen_bot import zonenav as Z
            make, n = getattr(core(), "AllenArrow", None), len(self.has)
            self.arrow = make is not None and make(*(np.ascontiguousarray(x[:n], F32) for x in (self.nav.centers, self.nav.half, self.nav.bounds)), [bool(s) for s in self.nav.switches[:n]],
                                                   dict(final_half=Z.FINAL_HALF, margin=Z.BOX_MARGIN, cap=Z.DIST_CAP, pot=POT, ahead=AHEAD, body=BODY))
        return self.arrow or None

    def _pic(self, k, p: np.ndarray) -> int:
        if k not in self.told:
            self.told[k] = self.core.pic(np.ascontiguousarray(p))
        return self.told[k]

    def _cfg(self, a: int, gates: tuple, bits: int) -> int:
        """The number Rust has for this map with its gates and pots like this"""
        k = self.told.get((a, gates, bits))
        if k is None:
            _, _, _, still, pots = self._map(a)
            pics = [self._pic(("map", a), still)] + [self._pic(("pot", a, i), p) for i, p in enumerate(pots) if p is not None and bits >> i & 1] + [self._pic(("gate", a, g, c), self._gate_dots(a, g, c)) for g, c in enumerate(gates)]
            k = self.told[a, gates, bits] = self.core.cfg(a, self._edges(a, gates, bits)[1], pics)
        return k

    def _ids(self, ai, pb, mw) -> tuple:
        """The numbers Rust has for these rows as they stand, and with every pot broken (-2: none stands)"""
        if len(self.told) > TOLD:
            self.core.forget()
            self.told.clear()
        pb, mw = np.ascontiguousarray(pb, F32), np.ascontiguousarray(mw, F32)
        full, bare = self.core.ids(np.ascontiguousarray(ai, I64), pb, mw)
        for m in np.nonzero(full < 0)[0].tolist():
            a = int(ai[m])
            gates, bits = self._now(a, pb[m], mw[m])
            full[m], bare[m] = self._cfg(a, gates, bits), self._cfg(a, gates, 0) if bits else -2
            self.core.tell(a, pb[m], mw[m], int(full[m]), int(bare[m]))
        return full, bare

    def _way(self, walls, rows, ids, me, q) -> tuple:
        """_disc and _next in Rust -> direction, length, near"""
        at, area = np.zeros((len(ids), 2), F32), np.full((len(ids), 4), -1, I64)
        for m, x in enumerate(q):
            if isinstance(x, tuple):
                area[m] = x
            else:
                at[m] = x
        return self.core.way(walls.fast.core, ids, np.ascontiguousarray(rows, I64), np.ascontiguousarray(me, F32), at, area)

    # ---- can he walk there in a straight line -------------------------------------------------------------------
    def _places(self, a: int) -> np.ndarray:
        """(x, y, 2): the middles of the dots"""
        return np.stack(np.meshgrid(*(self.org[a][k] - 1 + (np.arange(self.dots[a][k]) + 0.5) * FINE for k in (0, 1)), indexing="ij"), -1).astype(np.float32)

    def _dot(self, a, p: np.ndarray) -> tuple:
        i = np.minimum(np.maximum(((p - self.org[a] + 1) / FINE).astype(np.int64), 0), self.dots[a] - 1)
        return i[..., 0], i[..., 1]

    def _water(self, a: int) -> np.ndarray:
        """(1 + SHORE, x, y): where he falls, and that with 1 .. SHORE dots around it"""
        return water(self.floors[a], self.dots[a], self._places(a))

    def _falls(self, a, p: np.ndarray, near) -> np.ndarray:
        """near: 0 = would he fall at p, up to SHORE = is he that many dots from it. a: the map, or the map of each place"""
        return self.wet[(a, near, *self._dot(a, p))]

    def clear(self, ai, walls, rows, p, u, far) -> np.ndarray:
        """(K,) can a body walk from p (K, 2) the length far (K,) in direction u (K, 2)? walls: LiveMap, rows (K,) of it, on maps ai (K,)."""
        p, u, far = np.ascontiguousarray(p, F32), np.ascontiguousarray(u, F32), np.ascontiguousarray(far, F32)
        fast = self.rust(walls)
        if fast is not None:
            return fast.clear(walls.fast.core, np.ascontiguousarray(ai, I64), np.ascontiguousarray(rows, I64), p, u, far)
        free = far <= 0
        i = np.nonzero(~free)[0]
        if i.size == 0:
            return free
        hit, *_ = walls.cast(rows[i], p[i, 0], p[i, 1], u[i, 0], u[i, 1], far[i], BODY)
        free[i] = ~hit
        i = i[~hit]
        j = i[self.has[ai[i]]]
        if j.size:
            n = np.ceil(far[j] / FINE).astype(np.int64)
            q = np.repeat(np.arange(j.size), n)
            k = np.arange(len(q)) - np.repeat(np.cumsum(n) - n, n) + 1
            at = p[j[q]] + u[j[q]] * np.minimum(k * FINE, far[j[q]])[:, None]
            near = sum(~self._falls(ai[j], p[j], k + 1) for k in range(SHORE)).astype(np.int64)  # who stands at the shore already may walk along it, but no nearer to the water (D272)
            free[j[q[self._falls(ai[j[q]], at, near[q])]]] = False
        return free

    def straight(self, ai, walls, rows, me, off) -> np.ndarray:
        """(K,) can he walk straight on from me until he reaches the disc that lies off (K, 2) from him?"""
        d = np.linalg.norm(off, axis=-1)
        return self.clear(ai, walls, rows, me, off / np.maximum(d, 1e-5)[:, None], d - PICKUP)

    # ---- the cells and how far they are -------------------------------------------------------------------------
    def _shut(self, a: int, shapes: list[dict]) -> np.ndarray:
        """(nx, ny, 4): the steps 0 to 3 on which he would touch one of them"""
        P = self.base[a][0]
        return np.any([_near(P[..., 0], P[..., 1], s).any(-1) for s in shapes] + [np.zeros(P.shape[:3], bool)], 0)

    def _map(self, a: int):
        if a not in self.base:
            from allen_bot.livemap import LiveMap
            nav, mi = self.nav, self.nav.mis[a]
            ok, d = nav.ok[a] & ~self.shut[a], np.array(STEPS[:4], np.float32)
            P = nav.cell_xy[a][:, :, None, None] + d[None, None, :, None] * SAMPLE[None, None, None, :, None].astype(np.float32) * CELL  # (nx, ny, 4, samples, 2)
            self.base[a] = (P,)
            moving = {int(m["wall_index"]) for m in mi.get("moving_walls") or []}
            to = np.pad(ok, 1)
            can = np.stack([ok & to[1 + dx:to.shape[0] - 1 + dx, 1 + dy:to.shape[1] - 1 + dy] for dx, dy in STEPS[:4]], -1)
            still = [w for i, w in enumerate(mi.get("solid_walls") or []) if i not in moving]
            can &= ~self._shut(a, still)
            if self.has[a]:
                p = P.reshape(-1, 2)
                off, _ = LiveMap._around(SimpleNamespace(ai=np.array([a]), floors=self.floors), np.zeros(len(p), np.int64), p, 0.5)
                can &= ~(off[:, 0] | self._falls(a, p, SHORE)).reshape(P.shape[:4]).any(-1)  # the middle of his body stays on the floor
            shapes = [q.get("shape", q) if q.get("blocks_movement", True) else None for q in mi.get("breakable_props") or []]
            x = self._places(a)
            touch = [None if s is None else _near(x[..., 0], x[..., 1], s) for s in shapes]
            self.base[a] = (P, can, [None if s is None else self._shut(a, [s]) for s in shapes], np.any([self.wet[a, SHORE, :x.shape[0], :x.shape[1]]] + [_near(x[..., 0], x[..., 1], s) for s in still], 0), touch)
        return self.base[a]

    def _edges(self, a: int, gates: tuple, bits: int) -> tuple:
        """-> (key, edges as _field wants them)"""
        key = (a, gates, bits)
        e = self.cfgs.get(key)
        if e is None:
            _, can, pots, _, _ = self._map(a)
            can = can.copy()
            for k, p in enumerate(pots):
                if p is not None and bits >> k & 1:
                    can &= ~p
            for g, c in enumerate(gates):
                s = self.gate.get((a, g, c))
                if s is None:
                    s = self._keep(self.gate, (a, g, c), self._shut(a, [self._moved(a, g, c)]), 1024)
                can &= ~s
            e = np.zeros(can.shape[:2], np.uint8)
            nx, ny = e.shape
            for k, (dx, dy) in enumerate(STEPS[:4]):
                i, j = np.nonzero(can[..., k])
                e[i, j] |= 1 << k
                e[i + dx, j + dy] |= 1 << k + 4
            self._keep(self.cfgs, key, e, 2048)
        return key, e

    def _full(self, key: tuple) -> np.ndarray:
        """(x, y): where the middle of his body can't be, or he is about to fall"""
        full = self.pics.get(key)
        if full is None:
            a, gates, bits = key
            _, _, _, still, pots = self._map(a)
            full = still.copy()
            for k, p in enumerate(pots):
                if p is not None and bits >> k & 1:
                    full |= p
            for g, c in enumerate(gates):
                full |= self._gate_dots(a, g, c)
            self._keep(self.pics, key, full, 128)
        return full

    def _gate_dots(self, a: int, g: int, c: tuple) -> np.ndarray:
        """(x, y): where the middle of his body can't be for gate g when it stands at c"""
        p = self.gate.get((a, g, c, "dots"))
        if p is None:
            x = self._places(a)
            p = self._keep(self.gate, (a, g, c, "dots"), _near(x[..., 0], x[..., 1], self._moved(a, g, c)), 1024)
        return p

    def _moved(self, a: int, g: int, c: tuple) -> dict:
        return dict(self.nav.gates[a][g]["shape"], cx=c[0], cy=c[1])

    def _to(self, key: tuple, e: np.ndarray, goal: list) -> np.ndarray:
        """How far it is to this goal, as _field takes it: flat, with two cells of nothing around the map, so that the window needs no look at the edge"""
        k = (key, tuple(goal))
        f = self.fields.get(k)
        if f is None:
            f = np.full((e.shape[0] + 4, e.shape[1] + 4), INF)
            f[2:-2, 2:-2] = _field(e, goal)
            f = self._keep(self.fields, k, f.reshape(-1), 8192)
        else:
            self.fields.move_to_end(k)
        return f

    def _disc(self, key: tuple, e: np.ndarray, q) -> np.ndarray:
        """How far it is to a disc at q, and the nearest cell to it if he can't pick it up from any (else -1). q a tuple (i0, i1, j0, j1): to any of these cells"""
        if isinstance(q, tuple):
            f = self.goals.get((key, q))
            if f is None:
                on = np.zeros(e.shape, bool)
                on[q[0]:q[1] + 1, q[2]:q[3] + 1] = True
                if not (on & (e > 0)).any():  # filled up by a gate (Square, always): the cells nearest to it
                    i, j = np.indices(e.shape)
                    d = np.where(e > 0, np.hypot(np.maximum(np.maximum(q[0] - i, i - q[1]), 0), np.maximum(np.maximum(q[2] - j, j - q[3]), 0)), np.inf)
                    on = d <= d.min()
                f = self._keep(self.goals, (key, q), (self._through(key, e, [(int(c), 0.0) for c in np.flatnonzero(on & (e > 0))]), -1), 32768)
            return f
        k = (key, round(float(q[0]) * GRAIN), round(float(q[1]) * GRAIN))
        f = self.goals.get(k)
        if f is None:
            goal = self._goal(key, e, np.array(k[1:], np.float32) / GRAIN)
            f = self._keep(self.goals, k, (self._through(key, e, [g[:2] for g in goal]), goal[0][0] if goal and len(goal[0]) == 3 else -1), 32768)
        return f

    def _through(self, key: tuple, e: np.ndarray, goal: list) -> np.ndarray:
        """D318: `_to`, and a way may lead through the portals: from the front of a mouth it is as far as from that of the other, and STEP. Through the same pair once is enough: who comes back is where he was. With more pairs he may take one after the other"""
        f, a, D = self._to(key, e, goal), key[0], self.doors[key[0]]
        if not D:
            return f
        flat = lambda c: (c // e.shape[1] + 2) * (e.shape[1] + 4) + c % e.shape[1] + 2
        at = lambda f, d: float(np.round(float(f[flat(self.fronts[a][d.to])]), 3))  # from the cell before the door he comes out of
        out = [portals.STEP + self.near[a][d.to] for d in D]
        rest = [at(f, d) for d in D]
        for _ in range(len(D) // 2 - 1):
            for k, d in enumerate(D):
                rest[k] = min([rest[k]] + [at(self._to(key, e, [(self.fronts[a][i], 0.0)]), d) + (self.near[a][i] + out[i]) + rest[i] for i in range(len(D)) if i not in (k, d.to)])
        more = [(c, r + o + near) for c, near, r, o in zip(self.fronts[a], self.near[a], rest, out) if np.isfinite(r)]
        f = (self._to(key, e, goal + more) if more else f).copy()
        for m, r, o in zip(self.mouths[a], rest, out):
            f[flat(m)] = r + o
        return f

    def inside(self, a: int, me, cells: tuple, pb, mw) -> bool:
        """Is he in one of these cells, or as near to them as one can get?"""
        i, j = self.nav._cellij(a, me)
        if cells[0] <= i <= cells[1] and cells[2] <= j <= cells[3]:
            return True
        key, e = self._edges(a, *self._now(a, pb, mw))
        return bool(self._disc(key, e, cells)[0].reshape(e.shape[0] + 4, -1)[i + 2, j + 2] == 0)

    def _goal(self, key: tuple, e: np.ndarray, q: np.ndarray) -> list:
        """The cells to go to for a disc at q: those from which he reaches it; else those from which he can walk straight to it; else (it lies in the water) the nearest one."""
        a, (nx, ny) = key[0], e.shape
        qx, qy = float(q[0] - self.org[a][0]) / CELL, float(q[1] - self.org[a][1]) / CELL
        i0, j0 = max(int(qx) - 3, 0), max(int(qy) - 3, 0)
        w = e[i0:max(int(qx) + 4, 0), j0:max(int(qy) + 4, 0)]  # the cells up to 3 away
        x, y = np.arange(i0, i0 + w.shape[0]) + 0.5 - qx, np.arange(j0, j0 + w.shape[1]) + 0.5 - qy
        d = np.where(w > 0, np.sqrt(x[:, None] ** 2 + y[None] ** 2) * CELL, np.inf)
        i, j = np.nonzero(d <= REACH)
        if not len(i):
            i, j = np.nonzero(d <= 3.0)
            if len(i):
                r = d[i, j]
                v = np.stack([x[i], y[j]], -1) * CELL  # from the disc to the cell
                go = r[:, None] - np.maximum(r - REACH, 0)[:, None] * LINE  # from the cell to where he reaches it
                k = ~self._full(key)[self._dot(a, q + (v / r[:, None])[:, None] * go[..., None])].any(1)
                i, j = i[k], j[k]
        if len(i):
            return list(zip(((i + i0) * ny + j + j0).tolist(), np.round(np.maximum(d[i, j] - REACH, 0), 3).tolist()))
        xy = self.nav.cell_xy[a]
        d = np.where(e > 0, np.hypot(xy[..., 0] - q[0], xy[..., 1] - q[1]), np.inf)
        k = int(d.argmin())
        return [(k, round(float(d.flat[k]), 3), None)] if np.isfinite(d.flat[k]) else []  # None: he can't pick it up from there

    def _next(self, walls, rows, ai, me, F) -> tuple[np.ndarray, np.ndarray]:
        """The cell to walk to next, by the fields F (a list, from _to) -> direction (K, 2), length of the way (K,), inf = none"""
        K = len(rows)
        n = self.shape[ai]
        at = np.clip(np.floor((me - self.org[ai]) / CELL).astype(np.int64), 0, n - 1)[:, None] + WIN[None]  # (K, 25, 2)
        i = (at[..., 0] + 2) * (n[:, 1:] + 4) + at[..., 1] + 2
        f = np.stack([x[j] for x, j in zip(F, i)]) if K else np.zeros((0, 25), np.float32)
        v = (self.org[ai][:, None] + (at + np.float32(0.5)) * np.float32(CELL)).astype(np.float32) - me[:, None]
        for a in np.unique(ai) if any(self.doors) else ():
            for c, d in zip(self.mouths[a], self.doors[a]):  # D318: right up to the mouth
                m, w = np.nonzero((ai[:, None] == a) & (at[..., 0] == c // self.shape[a][1]) & (at[..., 1] == c % self.shape[a][1]))
                v[m, w] = d.front - me[m]
        d = np.linalg.norm(v, axis=-1)
        s = np.where(d > 0.02, f + 0.98 * d, INF)  # of two ways as long as each other, the one with the longer step
        o = np.argsort(s, 1, kind="stable")
        u, far, todo = np.zeros((K, 2), np.float32), np.full(K, INF), np.arange(K)
        for lo, hi in ((0, 5), (5, 25)):
            if todo.size == 0:
                break
            k = o[todo, lo:hi]
            m, n = np.nonzero(np.isfinite(s[todo[:, None], k]))
            if m.size == 0:
                break
            r, w = todo[m], k[m, n]
            go = np.zeros(k.shape, bool)
            go[m, n] = self.clear(ai[r], walls, rows[r], me[r], v[r, w] / d[r, w][:, None], d[r, w])
            got = go.any(1)
            r, w = todo[got], k[got, go[got].argmax(1)]
            u[r], far[r] = v[r, w] / d[r, w][:, None], f[r, w] + d[r, w]
            todo = todo[~got]
        return u, far

    def route(self, ai, me, q, pb, mw, walls, rows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """D272: as `to` (q: places or tuples of cells), but through a pot where that is clearly shorter -> direction, length, is there something to slash right in front of him: a switch he needs or a pot"""
        slash = np.zeros(len(ai), bool)
        b = self.no_pots(walls)
        ids = self._ids(ai, pb, mw) if self.rust(walls) is not None and self.rust(b) is not None else None
        u, far = self.to(ai, me, q, pb, mw, walls, rows, slash, ids)
        some = np.nonzero(ids[1] >= 0)[0] if ids else np.array([m for m, a in enumerate(ai.tolist()) if self.nav.crates[a] and self._now(a, pb[m], mw[m])[1]], np.int64)
        if some.size == 0:
            return u, far, slash
        if ids:
            u2, far2, near = self._way(b, rows[some], ids[1][some], me[some], [q[m] for m in some.tolist()])
        else:
            F, near = zip(*(self._disc(*self._edges(int(ai[m]), self._now(int(ai[m]), pb[m], mw[m])[0], 0), q[m]) for m in some))
            u2, far2 = self._next(b, rows[some], ai[some], me[some], F)
        k = np.isfinite(far2) & (np.array(near) < 0) & (far2 + POT < far[some])
        u[some[k]], far[some[k]], slash[some[k]] = u2[k], far2[k], False
        k = some[np.isfinite(far[some]) & ~slash[some]]
        if k.size:
            o = (rows[k], me[k, 0], me[k, 1], u[k, 0], u[k, 1], np.full(k.size, AHEAD, np.float32), BODY)
            slash[k] = walls.cast(*o)[0] & ~b.cast(*o)[0]
        return u, far, slash

    def _now(self, a: int, pb, mw) -> tuple:
        """How the gates and pots stand: ZoneNav._state"""
        k = (a, pb.tobytes(), mw.tobytes())
        return self.states.get(k) or self._keep(self.states, k, self.nav._state(a, pb, mw), 4096)

    @staticmethod
    def no_pots(walls):
        """The same rows of the same maps with every pot broken"""
        b = getattr(walls, "bare", None)
        if b is None:
            from allen_bot.livemap import LiveMap
            b = walls.bare = LiveMap(walls.infos, walls.M)
        if walls.fast is not None and b.fast is None:  # also when the match bot attached Rust only after this one was made
            from allen_bot import fastpath
            fastpath.attach(b)
        return b.sync(np.maximum(walls.ai, 0), walls.mw, np.ones((b.M, b.n_pr), np.float32))

    def to(self, ai, me, q, pb, mw, walls, rows, slash=None, ids=None) -> tuple[np.ndarray, np.ndarray]:
        """The way from me (K, 2) to a disc at q (K, 2) on maps ai (K,), gates mw and broken pots pb as they are now; walls: LiveMap, of which these are rows
        -> direction (K, 2), length (K,): inf = no way. slash (K,): set where he stands at the switch he needs. ids: from _ids, if they are there already"""
        if self.rust(walls) is not None:
            u, far, near = self._way(walls, rows, (ids or self._ids(ai, pb, mw))[0], me, q)
            st = {m: self._now(int(ai[m]), pb[m], mw[m]) for m in np.nonzero(~np.isfinite(far))[0].tolist()}
        else:
            st, F, near = [], [], np.zeros(len(ai), np.int64)
            for m, a in enumerate(ai.tolist()):
                s = self._now(a, pb[m], mw[m])
                st.append(s)
                f, near[m] = self._disc(*self._edges(a, *s), q[m])
                F.append(f)
            u, far = self._next(walls, rows, ai, me, F)
        left = [m for m in np.nonzero(~np.isfinite(far))[0] if self.nav.switches[ai[m]]]
        if left:
            left = np.array(left)
            G, stand = zip(*(self._by_switch(int(ai[m]), *st[m], q[m]) for m in left))
            u[left], far[left] = self._next(walls, rows[left], ai[left], me[left], G)
            for m, s in zip(left.tolist(), stand):
                for p, rest in s:
                    off = p - me[m]
                    n = float(np.hypot(*off))
                    if n <= SWITCH_REACH and rest <= far[m] + SWITCH_REACH:  # he stands at it: towards it
                        u[m], far[m] = off / max(n, 1e-5), rest
                        if slash is not None:
                            slash[m] = True
        left = np.array([m for m in np.nonzero(~np.isfinite(far))[0] if st[m][1]], np.int64)
        if left.size:  # only pots shut him off: through them
            if self.bare is None or self.bare.M < left.size:
                from allen_bot.livemap import LiveMap
                self.bare = LiveMap(self.infos, left.size)
            r, b = np.arange(left.size), self.bare
            on = np.zeros(b.M, np.int64)
            on[r] = ai[left]
            at = b.home[on]
            at[r] = mw[left][:, :b.n_mw]
            b.sync(on, at, np.ones((b.M, b.n_pr)))
            u[left], far[left] = self._next(b, r, ai[left], me[left], [self._disc(*self._edges(int(ai[m]), st[m][0], 0), q[m])[0] for m in left])
        for m in np.nonzero((near >= 0) & np.isfinite(far))[0]:  # out on the water or off the map, and he stands where it is nearest: no walk helps
            if np.hypot(*(self.nav.cell_xy[ai[m]].reshape(-1, 2)[near[m]] - me[m])) < CELL:
                far[m] = np.inf
        return u, far

    def _by_switch(self, a: int, gates: tuple, bits: int, q) -> tuple:
        """For a disc behind a gate -> how far it is by way of a switch (as _to), [(where the switch is, how far it is from there)]"""
        key, e = self._edges(a, gates, bits)
        k = ("switch", key, q) if isinstance(q, tuple) else ("switch", key, round(float(q[0]) * GRAIN), round(float(q[1]) * GRAIN))
        f = self.goals.get(k)
        if f is None:
            goal, stand = {}, []
            for s, sw in enumerate(self.nav.switches[a]):
                p = np.array(sw["pt"], np.float32)
                cells = np.flatnonzero((e > 0) & (np.hypot(*np.moveaxis(self.nav.cell_xy[a] - p, -1, 0)) <= SWITCH_REACH))
                after = self.nav._toggled(a, gates, s)
                if not cells.size or after == gates:
                    continue
                k2, e2 = self._edges(a, after, bits)
                rest = self._disc(k2, e2, q)[0].reshape(e.shape[0] + 4, -1)[2:-2, 2:-2].reshape(-1)[cells].min()
                if np.isfinite(rest):
                    stand.append((p, float(rest)))
                    for c in cells.tolist():
                        goal[c] = min(goal.get(c, np.inf), round(float(rest), 3))
            f = self._keep(self.goals, k, (self._through(key, e, sorted(goal.items())), stand), 32768)
        return f
