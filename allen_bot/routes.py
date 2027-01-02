"""D182: the navigator Allen asked for: the way there through the whole map, with water jumps, crates and levers.

Shortest route over (where he is, how the gates stand). Four kinds of step:
  walk   to the next point in sight
  jump   a dash over water: only where the game lets a dash go, also 22.5 degrees off to either side (the menu's dashes are that coarse)
  crate  through a crate or pot: costs CRATE walks, and there is something to slash while it still stands
  lever  at a lever: a slash moves the gates it is wired to, and the route goes on with them there
Everything is worked out once per arena; a decision only looks it up. The training env and the match bot use the same tables.
Which crates are broken changes only the "slash now" flag, not the route (all states would be 2^9 tables on Pinball; a crate costs CRATE walks at most).
D272, body=True: every step is as wide as his body (ways.py): here cells are neighbours when their middles are free, so a route could lead through a gap or along a corner where he sticks.
Then `first` says where to walk now: to a point his body reaches from where he really stands, not from the middle of his cell.
D318: and the cell in front of a portal is next to the one in front of its other mouth (portals.py)."""
from __future__ import annotations

import itertools
import math
import os

import numpy as np

from allen_bot import portals
from allen_bot.nav import CELL, PLAYER_R, _inside_shape, walkable_grid

COVER = os.environ.get("ALLEN_COVER", "1") != "0"  # D328: cover is where a disc cannot fly; 0: where he cannot walk straight, as before. goals.kept() has it in the name of the table

WALK_, JUMP, CRATE_, LEVER = range(4)
LOOK = 3.0  # the next point is at most this far
JUMP_COST, LEVER_COST, CRATE_COST = 4.5, 3.0, 2.0  # in walking units
D_SAFE, D_FULL = 9.45 / 1.7556, 11.06 / 1.7556  # Actor.dashDistanceInvulnerable, dashDistance: both ends and the middle have to be ground
DIRS, OFF = 16, math.pi / 8
LEVER_REACH = 1.4
MAX_CFG = 16  # ways the gates can stand: maze_2 starts each of its four gates at random (D320)


def _shape_mask(mi, shape):
    g, _, _ = walkable_grid({"bounds": mi["bounds"], "solid_walls": [shape]})
    return ~g


class Routes:
    """One arena. Cells are those he can stand on in any state of the gates."""

    def __init__(self, mi: dict, walk_only: bool = False, body: bool = False):
        """walk_only: no jumps and no levers, to compare with. body: D272."""
        walls = mi.get("solid_walls") or []; mv = mi.get("moving_walls") or []
        moving = {int(m["wall_index"]) for m in mv}
        base, x0, y0 = walkable_grid(dict(mi, solid_walls=[w for i, w in enumerate(walls) if i not in moving]))
        self.org, self.shape = np.array([x0, y0], np.float32), base.shape
        # how the gates can stand
        self.gate_pos = []
        for m in mv:
            w = walls[int(m["wall_index"])]; home = (float(w["cx"]), float(w["cy"]))
            ps = [(float(p["x"]), float(p["y"])) for p in m.get("positions") or []] or [home]
            k = min(range(len(ps)), key=lambda i: math.dist(ps[i], home)); self.gate_pos.append(np.array(ps[k:] + ps[:k], np.float32))  # 0 = as the map shows it; a hit sends it to the next one (sim.rs, toggle_moving_wall)
        gm = [[_shape_mask(mi, dict(walls[int(m["wall_index"])], cx=float(p[0]), cy=float(p[1]))) for p in g] for m, g in zip(mv, self.gate_pos)]
        self.levers = [(np.array([float(s["x"]), float(s["y"])], np.float32), [int(t) for t in s.get("targets") or [] if int(t) < len(mv)]) for s in ([] if walk_only else mi.get("switches") or [])]
        cfgs = sorted(itertools.product(*(range(len(p)) if m.get("random_start") else (0,) for m, p in zip(mv, self.gate_pos))))[:MAX_CFG]; self.flip = []  # all it can start with
        if walk_only and mv:  # it still has to know where the gates are
            for s in mi.get("switches") or []:
                c = tuple(int(i in (s.get("targets") or [])) for i in range(len(mv)))
                if c not in cfgs: cfgs.append(c)
        for c in cfgs:  # grows while it runs
            row = []
            for _, ts in self.levers:
                n = tuple((v + 1) % len(self.gate_pos[i]) if i in ts else v for i, v in enumerate(c))
                if n not in cfgs and len(cfgs) < MAX_CFG:
                    cfgs.append(n)
                row.append(cfgs.index(n) if n in cfgs else -1)
            self.flip.append(row)
        self.cfgs = np.array(cfgs, np.int64).reshape(len(cfgs), len(mv)); C = len(cfgs)
        ok = np.stack([base & ~np.any([gm[g][c[g]] for g in range(len(mv))], axis=0) if mv else base for c in cfgs])  # (C, nx, ny)
        self.body, go = body, None
        if body:
            go = self._body_steps(mi, ok)
            ok = ok & (go > 0)
        self.crates = [(np.array([float(p["shape"]["cx"]), float(p["shape"]["cy"])], np.float32), float(p["shape"].get("radius") or max(p["shape"].get("half_w", .5), p["shape"].get("half_h", .5))), k)
                       for k, p in enumerate(mi.get("breakable_props") or []) if p.get("blocks_movement", True)]
        cm = [_shape_mask(mi, (mi["breakable_props"][k]["shape"])) for _, _, k in self.crates]
        self.up = [np.array([float(x.get("up_x", 0)), float(x.get("up_y", 0))]) for x in ([] if walk_only else mi.get("switches") or [])]
        crate = np.any(cm, axis=0) if cm else np.zeros_like(base)
        W = self._ways if body else None; can = ok.any(0); mouth = np.zeros_like(can)  # D318: the mouth of a portal is a point he can walk to as well, in the place of a cell nobody can stand in
        some = [k for k, d in enumerate(W.doors[0]) if can.flat[W.fronts[0][k]] and can.flat[W.fronts[0][d.to]]] if body else []
        mouth.flat[[W.mouths[0][k] for k in some]] = True
        at = np.argwhere(can | mouth); n = len(at); self.n, self.at = n, at
        self.cells = (self.org + (at + 0.5) * CELL).astype(np.float32)
        gid = np.full(base.shape, -1); gid[at[:, 0], at[:, 1]] = np.arange(n)
        self.doors = [(int(gid.flat[W.mouths[0][k]]), int(gid.flat[W.mouths[0][W.doors[0][k].to]])) for k in some]  # (a mouth, the one he comes out of)
        self.front = [(int(gid.flat[W.fronts[0][k]]), W.near[0][k]) for k in some]  # of each: the cell before it, how far that is
        out = {f: (z, near) for (f, _), (z, near) in zip(self.doors, self.front)}; self.beyond = [(out[t][0], portals.STEP + out[t][1]) for _, t in self.doors]  # of each: the cell he then is next to, what it costs from the mouth
        V = np.array([f for f, _ in self.doors], np.int64); self.cells[V] = np.array([W.doors[0][k].front for k in some], np.float32).reshape(-1, 2)
        self.ok = ok[:, at[:, 0], at[:, 1]]; self.ok[:, V] = True  # (C, n)
        gap = np.linalg.norm(self.cells[:, None] - self.cells[None], axis=-1).astype(np.float32); self.gap = gap
        # one crate is crossed in about 2 to 3 cells: its cost is spread over them
        pen = np.where(crate[at[:, 0], at[:, 1]], CRATE_COST / 2.5, 0.0).astype(np.float32); self.in_crate = pen > 0
        self.pic = np.zeros(base.shape, np.float32); self.pic[at[:, 0], at[:, 1]] = pen
        self.S = self._shots() if body and COVER else np.stack([self._sight(g) for g in ok])
        self.fits = self._body_sight(self.ok) if body else self.S
        jumps = np.full((n, DIRS), -1) if walk_only else self._jumps(mi, base, x0, y0, walls, moving, crate)  # landing cell or -1
        jumps[V] = -1
        self.D = np.ascontiguousarray(self._dist(at, ok, pen, jumps, go))
        for (f, _), (z, near), (o, far) in zip(self.doors, self.front, self.beyond):  # from a mouth: back, or through
            self.D[:, f] = np.minimum(self.D[:, z] + np.float32(near), self.D[:, o] + np.float32(far))
        self.D[:, :, V] = np.inf; self.D[:, V, V] = 0.0  # nobody is sent to stand in one: he would be gone
        self._steps(gap, pen, jumps)
        real = self.ok.copy(); real[:, V] = False
        near = np.where(real[:, None], np.linalg.norm(self._grid_xy()[None, :, None] - self.cells[None, None], axis=-1), np.inf)
        self.of = near.argmin(-1)  # (C, grid cells) -> nearest cell he can stand on
        self.hits = np.stack([self._at_lever(s) for s in range(len(self.levers))]) if self.levers else np.zeros((0, n), bool)
        if body:
            self.back = np.ascontiguousarray(self.D.transpose(0, 2, 1)); self._around(np.zeros((1, 2), np.float32))  # for Rust: the goal first
        main = np.isfinite(self.D[0]).sum(1) > 0.5 * n
        self.mid = int(np.where(main & self.ok[0], np.hypot(*self.cells.T), 99.0).argmin()); self.spots = self._spots(main)
        if self.doors:
            bare = Routes({k: v for k, v in mi.items() if k != "teleportals"}, walk_only, body); free = np.ones(n, bool); free[[f for f, _ in self.doors]] = False
            self.mid, *self.spots = [int(np.where(free, np.linalg.norm(self.cells - bare.cells[x], axis=-1), np.inf).argmin()) for x in (bare.mid, *bare.spots)]

    def _spots(self, main, k: int = 3) -> list:
        """The key spots of this map: the cells most shortest ways go through (doorways, crossings), at least 5 apart and 3 from the middle."""
        c = np.nonzero(main & self.ok[0])[0]; g = np.random.default_rng(0); D = self.D[0].astype(np.float32); s, e = g.choice(c, min(120, len(c)), replace=False), g.choice(c, min(120, len(c)), replace=False)
        n = np.zeros(self.n)
        for i in s:
            t = e[D[i, e] > 6]; n += (D[i][None] + D[:, t].T <= D[i, t][:, None] + 0.3).sum(0)
        n[~(main & self.ok[0])] = -1; n[self.gap[self.mid] < 3] = -1; out = []
        for _ in range(k):
            out.append(int(n.argmax())); n[self.gap[out[-1]] < 5] = -1
        return out

    def _at_lever(self, s):
        """Cells from which a slash hits it: near, and on its own side of the wall it hangs on."""
        v = self.cells - self.levers[s][0]
        return (np.linalg.norm(v, axis=-1) <= LEVER_REACH) & ((v * self.up[s]).sum(-1) >= 0.0)

    def _grid_xy(self):
        nx, ny = self.shape; i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        return self.org + (np.stack([i, j], -1).reshape(-1, 2) + 0.5).astype(np.float32) * CELL

    def _sight(self, g):
        S = np.ones((self.n, self.n), bool); a, b = np.triu_indices(self.n, 1); good = np.ones(len(a), bool); q = (self.cells - self.org) / CELL
        for t in np.linspace(0, 1, int(float(self.gap.max()) / 0.4)):  # each pair once
            k = np.nonzero(good)[0]; p = (q[a[k]] * np.float32(1 - t) + q[b[k]] * np.float32(t)).astype(np.int32); good[k] = g[p[:, 0], p[:, 1]]
        S[a, b] = S[b, a] = good
        return S

    def _jumps(self, mi, base, x0, y0, walls, moving, crate):
        haz = [h.get("shape", h) for h in mi.get("lethal_hazards") or []]; out = np.full((self.n, DIRS), -1)
        if not haz:
            return out
        floors = mi.get("floor_shapes") or []

        def ground(p):  # the game asks that less than half of him is over water (is_position_over_hazard); a little to spare
            good = np.ones(p.shape[:-1], bool)
            for k in range(8):
                q = p + 0.15 * np.array([math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)]); x, y = q[..., 0], q[..., 1]
                good &= np.any([_inside_shape(x, y, f) for f in floors], axis=0) if floors else True
                for h in haz:
                    good &= ~_inside_shape(x, y, h)
            return good

        def wet(p):
            return np.any([_inside_shape(p[..., 0], p[..., 1], h) for h in haz], axis=0)
        solid = walkable_grid({"bounds": mi["bounds"], "solid_walls": [w for w in walls if not w.get("is_oob")]})[0] & ~crate  # gates in their starting place count as walls here
        a = np.arange(DIRS) * 2 * math.pi / DIRS
        good = np.ones((self.n, DIRS), bool)
        for da in (-OFF, 0.0, OFF):
            u = np.stack([np.cos(a + da), np.sin(a + da)], -1)
            for d in (D_SAFE, 0.5 * (D_SAFE + D_FULL), D_FULL):
                good &= ground(self.cells[:, None] + u[None] * d)
            for d in np.arange(0.4, D_FULL + 0.3, 0.4):
                ij = np.floor((self.cells[:, None] + u[None] * d - self.org) / CELL).astype(np.int64)
                good &= (ij >= 0).all(-1) & (ij[..., 0] < self.shape[0]) & (ij[..., 1] < self.shape[1])
                good &= solid[ij[..., 0].clip(0, self.shape[0] - 1), ij[..., 1].clip(0, self.shape[1] - 1)]
        u = np.stack([np.cos(a), np.sin(a)], -1)
        over = np.any([wet(self.cells[:, None] + u[None] * d) for d in np.arange(0.5, D_SAFE, 0.5)], axis=0)
        land = self.cells[:, None] + u[None] * 0.5 * (D_SAFE + D_FULL)
        k = np.linalg.norm(land[:, :, None] - self.cells[None, None], axis=-1); k[:, :, [f for f, _ in self.doors]] = np.inf
        good &= over & (k.min(-1) < 0.8)
        out[good] = k.argmin(-1)[good]
        return out

    # ---- D272: as wide as his body
    def __getstate__(self):
        """For the disk (goals.kept): `body_world` makes these again"""
        return {k: v for k, v in vars(self).items() if k not in ("_ways", "_live", "_core")}

    def body_world(self, mi):
        """The walls and the water of this map for `_clear` and `_holds`, every pot broken, a row for each state of the gates -> (ZoneNav, where the gates are in each state)"""
        from allen_bot.livemap import LiveMap
        from allen_bot.ways import Ways
        from allen_bot.zonenav import ZoneNav
        C = len(self.cfgs); nav, live = ZoneNav([mi]), LiveMap([mi], C); mw = np.repeat(live.home, C, 0)
        for g, ps in enumerate(self.gate_pos):
            mw[:, g] = ps[np.minimum(self.cfgs[:, g], len(ps) - 1)]
        live.sync(np.zeros(C, np.int64), mw, np.ones((C, live.n_pr))); self._ways, self._live = Ways(nav, live), live
        return nav, mw

    def _body_steps(self, mi, ok):
        """(C, nx, ny) uint8: ways._edges with every pot broken and the gates as in each state"""
        C = len(self.cfgs); nav, mw = self.body_world(mi)
        return np.stack([self._ways._edges(0, nav._state(0, None, mw[c, :len(self.gate_pos)])[0], 0)[1] for c in range(C)])

    def _shots(self):
        """D328: (C, n, n): does a disc fly straight from one cell to the other? Cover is where it does not. Before (ALLEN_COVER=0) it was where he could not WALK straight, so water and the strip along a wall counted as
        cover: a third of the covers he was sent to lay open. Pots count as broken: the first throw takes them away"""
        from allen_bot.physics import DISC_CAST_R
        S = np.ones((len(self.ok), self.n, self.n), bool); a, b = np.triu_indices(self.n, 1); v = self.cells[b] - self.cells[a]; l = np.maximum(self.gap[a, b], np.float32(1e-6)); u = v / l[:, None]
        for c in range(len(S)):
            for x in range(0, len(a), 1 << 17):
                x = slice(x, x + (1 << 17)); hit, *_ = self._live.cast(np.full(len(a[x]), c, np.int64), *self.cells[a[x]].T, *u[x].T, l[x], DISC_CAST_R); S[c, a[x], b[x]] = S[c, b[x], a[x]] = ~hit
        return S

    def _body_sight(self, ok):
        """(C, n, n): can his body walk from the middle of one cell straight to that of another, at most LOOK away"""
        S = np.zeros((len(ok), self.n, self.n), bool); a, b = np.nonzero(np.triu(self.gap <= LOOK, 1)); v = self.cells[b] - self.cells[a]; l = self.gap[a, b]
        for c in range(len(ok)):
            k = np.nonzero(ok[c, a] & ok[c, b])[0]; k = k[self._ways.clear(np.zeros(len(k), np.int64), self._live, np.full(len(k), c), self.cells[a[k]], v[k] / l[k][:, None], l[k])]; S[c, a[k], b[k]] = S[c, b[k], a[k]] = True
        S[:, np.arange(self.n), np.arange(self.n)] = True
        return S

    def _rust(self, live):
        """Speed 22: `stand`, `meet` and `first` in Rust (allen_ways.rs) for a LiveMap that is asked there too -> (AllenSteps, AllenWays, AllenPath), else None: the numpy code, which is what it has to say"""
        w = self._ways.rust(live)
        if w is None:
            return None
        if not hasattr(self, "_core"):
            from allen_bot.rustcore import core
            mean = np.where(np.arange(256)[:, None] >> np.arange(8) & 1, np.float32(CRATE_COST / 2.5), np.float32(0)).mean(-1)
            make = core().AllenSteps; back = (np.ascontiguousarray(self.back),) if hasattr(make, "SHARED") else ()  # a build of Speed 22 makes its own
            self._core = make(tuple(self.org.tolist()), self.shape, *(np.ascontiguousarray(x) for x in (self.cells, self.ok, self.D, self.S, self.way, self.kind, self._win, self.of, self.pic > 0, self.in_crate)), mean.tolist(), *back)
        return self._core, w, live.fast.core

    def _around(self, p):
        """The 25 cells around places p (K, 2): numbers (K, 25), n = there is none"""
        if not hasattr(self, "_win"):
            from allen_bot.ways import WIN
            nx, ny = self.shape; g = np.full((nx + 4, ny + 4), self.n); ij = self.at; g[ij[:, 0] + 2, ij[:, 1] + 2] = np.arange(self.n)
            i, j = np.indices((nx, ny)).reshape(2, -1, 1); self._win = g[i + 2 + WIN[:, 0], j + 2 + WIN[:, 1]]
        ij = np.floor((p - self.org) / CELL).astype(np.int64)
        return self._win[ij[:, 0].clip(0, self.shape[0] - 1) * self.shape[1] + ij[:, 1].clip(0, self.shape[1] - 1)]

    def _clear(self, live, rows, p, q, short=0.0):
        """(K,) can his body walk straight from p to q (K, 2), or until it is `short` from there"""
        v = q - p; l = np.linalg.norm(v, axis=-1)
        return self._ways.clear(np.zeros(len(p), np.int64), live, rows, p, v / np.maximum(l, 1e-6)[:, None], l - short)

    def _best(self, s, live, rows, p, k, lines):
        """s (K, 25, G), is written on: what the way to each of G places costs by each of the 25 cells k around p; -> (K, G) the cheapest one his body can walk straight to, -1 = none; and what it costs.
        lines: (which of the 25 were looked at already, which of them are free), both (K, 25), kept up to date here: a look costs time"""
        K, G = len(p), s.shape[2]; known, free = lines; s[known & ~free] = np.inf; b, v = np.empty((K, G), np.int64), np.empty((K, G), np.float32); R = np.arange(K); g = np.arange(G)[None]
        while len(R):
            x = s if len(R) == K else s[R]; w = x.argmin(1); b[R] = w; v[R] = y = x[np.arange(len(R))[:, None], w, g]
            ask = np.zeros((len(R), 25), bool); ask[np.nonzero(np.isfinite(y))[0], w[np.isfinite(y)]] = True
            if len(R) <= 4: ask |= np.isfinite(x).any(2)  # a match: all at once is as fast as one
            i, w = np.nonzero(ask & ~known[R]); i = R[i]; known[i, w] = True
            no = ~self._clear(live, rows[i], p[i], self.cells[k[i, w]]) if len(i) else np.zeros(0, bool); free[i, w] = ~no; s[i[no], w[no]] = np.inf; R = np.unique(i[no])
        return np.where(np.isfinite(v), b, -1), v

    def stand(self, c, live, rows, me):
        """D272: (K,) the cell he stands in: the nearest one his body can walk straight to; and the lines looked at, for `first`. live: LiveMap with every pot broken"""
        f = self._rust(live)
        if f: i, *lines = f[0].stand(f[1], f[2], np.ascontiguousarray(c, np.int64), np.ascontiguousarray(rows, np.int64), np.ascontiguousarray(me, np.float32)); return i, tuple(lines)
        k = self._around(me); q = np.minimum(k, self.n - 1); s = np.where((k < self.n) & self.ok[c[:, None], q], np.linalg.norm(self.cells[q] - me[:, None], axis=-1), np.inf)
        lines = np.zeros(k.shape, bool), np.zeros(k.shape, bool); b, _ = self._best(s[..., None].astype(np.float32), live, rows, me, q, lines)
        return np.where(b[:, 0] >= 0, q[np.arange(len(me)), b[:, 0]], self.cell(c, me)), lines

    def meet(self, c, i, live, rows, q, reach):
        """D272: (K,) the cell to walk to from cell i for a thing at q (K, 2): the nearest by walking from which he is within reach of it, or can walk straight on until he is; else as before"""
        f = self._rust(live)
        if f: return f[0].meet(f[1], f[2], np.ascontiguousarray(c, np.int64), np.ascontiguousarray(i, np.int64), np.ascontiguousarray(rows, np.int64), np.ascontiguousarray(q, np.float32), reach)
        k = self._around(q); z = np.minimum(k, self.n - 1); far = np.linalg.norm(self.cells[z] - q[:, None], axis=-1); own = np.where((k < self.n) & self.ok[c[:, None], z], self.D[c[:, None], i[:, None], z], np.inf)
        s = np.where(far <= reach, own + far, np.inf); out = np.where(np.isfinite(s.min(1)), z[np.arange(len(q)), s.argmin(1)], -1); r = np.nonzero(out < 0)[0]
        if len(r):
            a, b = np.nonzero(np.isfinite(own[r]) & (far[r] <= LOOK)); a = r[a]; y = self._clear(live, rows[a], self.cells[z[a, b]], q[a], reach); s = np.full(k.shape, np.inf); s[a[y], b[y]] = (own + far)[a[y], b[y]]
            s = s[r]; out[r] = np.where(np.isfinite(s.min(1)), z[r, s.argmin(1)], self.cell(c[r], q[r]))
        return out

    def sides(self, c, i, f, live, me, foe, chosen, calm, reach):
        """The places that depend on where he (cell f, at foe) stands -> cells (K, 5) and is there one (K, 5): cover, a clear shot, away from him, away to the left and to the right (Goals.refresh has the numpy code), None: ask there"""
        r = self._rust(live) if me.dtype == foe.dtype == np.float32 else None
        return r and r[0].sides(*(np.ascontiguousarray(x, np.int64) for x in (c, i, f)), np.ascontiguousarray(me), np.ascontiguousarray(foe), np.ascontiguousarray(chosen, np.int64), np.ascontiguousarray(calm, bool), reach)

    def first(self, c, i, live, rows, me, to, on, lines):
        """D272: from where he stands, me (K, 2) in cell i, to the cells to (K, G), where on (K, G) -> the next point (K, G, 2), its kind, how far it is in all. As _steps, but every step is one his body
        can take from here: what is left gets shorter by each step he takes, so he never sticks. A jump only from where it holds; else to the middle of his cell first."""
        return self._jump_first(c, i, live, rows, me, to, on, *self._first(c, i, live, rows, me, to, on, lines))

    def walk(self, c, i, live, rows, me, to, lines):
        """D326: how far it is to the cells to (K, G) from where he stands, not from the middle of his cell: it shrinks by every step he takes the way `first` tells him, so the nearest of several stays the nearest"""
        return self._first(c, i, live, rows, me, to, np.ones(to.shape, bool), lines)[2]

    def _first(self, c, i, live, rows, me, to, on, lines):
        """`first` without a look at the jumps -> the point, its kind, how far in all from where he stands, and from the middle of his cell"""
        f = self._rust(live)
        if f:
            return f[0].first(f[1], f[2], *(np.ascontiguousarray(x, np.int64) for x in (c, i, rows)), np.ascontiguousarray(me, np.float32), np.ascontiguousarray(to, np.int64), np.ascontiguousarray(on, bool), *lines)
        n, K, G = self.n, *to.shape; C, I = c[:, None], i[:, None]; k = self._around(me); z = np.minimum(k, n - 1); d = np.linalg.norm(self.cells[z] - me[:, None], axis=-1)
        D = np.where(((k < n) & self.ok[C, z])[..., None], self.D[c[:, None, None], z[..., None], to[:, None]], np.inf)
        s = (0.98 * d + self._through(me, z)).astype(np.float32)[..., None] + D; s[(d < 0.02)[..., None] & (D > 0)] = np.inf; s = np.where(on[:, None], s, np.inf).astype(np.float32)
        b, cost = self._best(s, live, rows, me, z, lines); p = self.cells[np.where(b >= 0, np.take_along_axis(z, np.maximum(b, 0), 1), self.way[C, I, to])].copy(); kind = self.kind[C, I, to].copy()
        return p, kind, np.where(b >= 0, cost, self.D[C, I, to]), self.D[C, I, to]

    def _jump_first(self, c, i, live, rows, me, to, on, p, kind, cost, far):
        """The jumps of `first`"""
        r, g = np.nonzero((kind == JUMP) & on)
        if len(r):
            land = self.cells[self.way[c[r], i[r], to[r, g]]]; y = (np.linalg.norm(self.cells[i[r]] - me[r], axis=-1) < 0.25) | self._holds(live, rows[r], me[r], land)
            p[r, g] = np.where(y[:, None], land, self.cells[i[r]]); kind[r[~y], g[~y]] = WALK_
        return p, kind, np.where(kind == WALK_, cost, far)

    def _through(self, p, z):
        """What the crates cost on the straight lines from p (K, 2) to the cells z (K, 25): in body mode a crate costs by the length walked in its cells, in the tables too: so what is left only shrinks as he walks"""
        out = np.zeros(z.shape, np.float32); r = np.nonzero(self.in_crate[z].any(1))[0] if self.crates else []
        if len(r):
            t = (np.arange(8) + 0.5) / 8; v = self.cells[z[r]] - p[r][:, None]; q = np.floor((p[r][:, None, None] + v[:, :, None] * t[:, None] - self.org) / CELL).astype(np.int64)
            out[r] = self.pic[q[..., 0].clip(0, self.shape[0] - 1), q[..., 1].clip(0, self.shape[1] - 1)].mean(-1) * np.linalg.norm(v, axis=-1)
        return out

    def _holds(self, live, rows, p, land):
        """(K,) does a dash from p towards land end on ground, also OFF to either side"""
        v = land - p; a = np.arctan2(v[:, 1], v[:, 0]); good = np.ones(len(p), bool); far = np.full(len(p), D_FULL, np.float32); p = p.astype(np.float32)
        for da in (-OFF, 0.0, OFF):
            u = np.stack([np.cos(a + da), np.sin(a + da)], -1).astype(np.float32); good &= ~live.cast(rows, p[:, 0], p[:, 1], u[:, 0], u[:, 1], far, 0.48)[0]
            for d in (D_SAFE, 0.5 * (D_SAFE + D_FULL), D_FULL):
                good &= ~self._ways._falls(0, p + u * np.float32(d), 1)
        return good

    def _dist(self, at, ok, pen, jumps, go=None):
        """-> (C, n, n): how far from a cell with the gates as in C to a cell, however the gates stand then. go (C, nx, ny): the steps his body can take."""
        C, n = len(ok), self.n; nx, ny = self.shape
        D = np.full((n, C, nx + 2, ny + 2), np.inf, np.float32)  # one map per destination
        D[np.arange(n)[:, None], np.arange(C)[None], at[:, 0, None] + 1, at[:, 1, None] + 1] = np.where(self.ok.T, 0.0, np.inf)
        wall = ~np.pad(ok, ((0, 0), (1, 1), (1, 1))); pg = np.zeros((nx, ny), np.float32); pg[at[:, 0], at[:, 1]] = pen
        steps = [(dx, dy, CELL * math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]; shut = {}
        if go is not None:
            from allen_bot.ways import STEPS
            shut = {(-dx, -dy): np.where(go >> k & 1, 0.5 * CELL * math.hypot(dx, dy) * (pg + np.pad(pg, 1)[1 + dx:nx + 1 + dx, 1 + dy:ny + 1 + dy]), np.inf).astype(np.float32) for k, (dx, dy) in enumerate(STEPS)}  # a step here looks at the cell (-dx, -dy) from his
        jc, jd = np.nonzero(jumps >= 0); jl = at[jumps[jc, jd]] if len(jc) else np.zeros((0, 2), int)
        lev = [(np.nonzero(self._at_lever(s))[0], s) for s, (p, _) in enumerate(self.levers)]
        for _ in range(6 * (nx + ny)):
            best = D.copy(); inner = best[..., 1:-1, 1:-1]
            for dx, dy, w in steps:
                np.minimum(inner, D[..., 1 - dx:nx + 1 - dx, 1 - dy:ny + 1 - dy] + w + (shut[dx, dy] if shut else pg), out=inner)
            if len(jc):
                v = D[:, :, jl[:, 0] + 1, jl[:, 1] + 1] + JUMP_COST
                np.minimum.at(best, (slice(None), slice(None), at[jc, 0] + 1, at[jc, 1] + 1), v)
            for cs, s in lev:
                for c in range(C):
                    f = self.flip[c][s]
                    if f >= 0 and f != c and len(cs):
                        i, j = at[cs, 0] + 1, at[cs, 1] + 1; best[:, c, i, j] = np.minimum(best[:, c, i, j], D[:, f, i, j] + LEVER_COST)
            for (z, near), (o, far) in zip(self.front, self.beyond):
                i, j = at[z] + 1; best[:, :, i, j] = np.minimum(best[:, :, i, j], D[:, :, at[o, 0] + 1, at[o, 1] + 1] + np.float32(near + far))
            best[:, wall] = np.inf
            if np.array_equal(best, D):
                break
            D = best
        return D[:, :, at[:, 0] + 1, at[:, 1] + 1].transpose(1, 2, 0)

    def _steps(self, gap, pen, jumps):
        """What to do next from each cell to each destination: way (C, n, n) the next point, kind (C, n, n), lever (C, n) which one is in reach."""
        C, n, D = len(self.cfgs), self.n, self.D
        self.way, self.kind = np.zeros((C, n, n), np.int32), np.zeros((C, n, n), np.int8)
        reach = [self._at_lever(s) for s in range(len(self.levers))]
        self.lever = np.full((C, n), -1)
        for c in range(C):
            for i in np.nonzero(self.ok[c])[0]:
                k = np.nonzero(((gap[i] <= LOOK) & self.fits[c, i] | (gap[i] < 1.5 * CELL) & (not self.body)) & self.ok[c])[0]
                v = 0.98 * gap[i, k][:, None] + self._pen_between(i, k, pen)[:, None] + D[c, k]
                stay = v[k == i].copy(); v[k == i] = np.inf; v[k == i, i] = stay[:, i]; b = v.argmin(0)  # standing still is never the way
                way, cost, kind = k[b], v[b, np.arange(n)], np.zeros(n, np.int8)
                js = np.unique(jumps[i][jumps[i] >= 0])
                if len(js):
                    v = JUMP_COST + D[c, js]; b = v.argmin(0); u = np.isfinite(D[c, i]) & (v[b, np.arange(n)] <= D[c, i] + 0.05)  # the shortest way starts with it
                    way, cost, kind = np.where(u, js[b], way), np.where(u, v[b, np.arange(n)], cost), np.where(u, JUMP, kind)
                for s, r in enumerate(reach):
                    f = self.flip[c][s]
                    if r[i] and f >= 0 and f != c and self.ok[f, i]:
                        v = LEVER_COST + D[f, i]; u = np.isfinite(D[c, i]) & (v <= D[c, i] + 0.05)
                        way, cost, kind = np.where(u, i, way), np.where(u, v, cost), np.where(u, LEVER, kind)
                        self.lever[c, i] = s
                for (f, _), (o, far) in zip(self.doors, self.beyond):  # D318: he stands in front of the mouth: on, into it, where that is the shorter way
                    if f == i:
                        v = far + D[c, o]; u = np.isfinite(v) & (v <= D[c, i] + 0.05); way, kind = np.where(u, i, way), np.where(u, WALK_, kind)
                self.way[c, i], self.kind[c, i] = way, kind

    def _pen_between(self, i, k, pen):
        """What the crates on the straight line from cell i to cells k cost."""
        if not pen.any():
            return np.zeros(len(k), np.float32)
        out = np.zeros(len(k), np.float32); T = 6
        for t in (np.arange(T) + 1) / T:
            p = self.cells[i] * (1 - t) + self.cells[k] * t
            j = np.abs(p[:, None] - self.cells[None]).max(-1).argmin(1); out += pen[j]
        return out / T * np.maximum(self.gap[i, k], 1.0)

    # ---- in play
    def cfg_of(self, mw) -> np.ndarray:
        """mw (B, gates, 2) where the gates are now -> which state that is (the nearest stop while they move)."""
        G = len(self.gate_pos); B = len(mw)
        if not G:
            return np.zeros(B, np.int64)
        known = np.isfinite(mw[:, :G]).all((1, 2)) & (np.abs(mw[:, :G]).sum((1, 2)) > 0)
        s = np.stack([np.linalg.norm(mw[:, g, None] - p[None], axis=-1).argmin(-1) for g, p in enumerate(self.gate_pos)], 1); e = (self.cfgs[None] != s[:, None]).sum(-1)
        return np.where(known, e.argmin(1), 0)

    def cell(self, c, p):
        ij = np.floor((p - self.org) / CELL).astype(np.int64)
        return self.of[c, ij[:, 0].clip(0, self.shape[0] - 1) * self.shape[1] + ij[:, 1].clip(0, self.shape[1] - 1)]

    def crate_ahead(self, me, to, pb) -> np.ndarray:
        """Is a crate that still stands on the first 2 units of the way there. me (B, 2), to (B, 2) or (B, G, 2): G places at once, pb (B, props) 1 = broken."""
        if to.ndim == 2:
            return self.crate_ahead(me, to[:, None], pb)[:, 0]
        v = to - me[:, None]; l = np.linalg.norm(v, axis=-1); u = v / np.maximum(l, 1e-6)[..., None]; hit = np.zeros(l.shape, bool); far = np.minimum(2.0, l)
        for c, r, k in self.crates:
            w = c - me; i = np.nonzero(~(pb[:, k] > 0.5) & (np.abs(w).max(-1) < 2.1 + 2 * r + PLAYER_R))[0]  # only who is near it: one further away is out of reach either way
            if len(i):
                x, y, a, b = w[i, 0, None], w[i, 1, None], u[i, :, 0], u[i, :, 1]; along = x * a + y * b
                hit[i] |= (along > -0.2) & (along < far[i] + r) & (np.abs(x * b - y * a) < r + 0.9 * PLAYER_R)
        return hit & (l > 1e-3)


    def crate_touched(self, me, to, pb, walls, bare, rows) -> np.ndarray:
        """D272: does he meet one that still stands on the first 2 units, a corner of it too (crate_ahead takes them for round). walls, bare: LiveMap with the pots and without, rows (B,) of them"""
        v = to - me; l = np.linalg.norm(v, axis=-1); near = np.any([(pb[:, k] < 0.5) & (np.linalg.norm(c - me, axis=-1) < 1.5 * r + 2.5) for c, r, k in self.crates], 0); i = np.nonzero(near & (l > 1e-3))[0]
        if len(i):
            u = v[i] / l[i][:, None]; o = (rows[i], me[i, 0], me[i, 1], u[:, 0].astype(np.float32), u[:, 1].astype(np.float32), np.minimum(l[i], 2.0).astype(np.float32), 0.48); near[i] = walls.cast(*o)[0] & ~bare.cast(*o)[0]
        return near & (l > 1e-3)


class Gates:
    """Which way the gates are set, one row per player. A gate waits .2 s and then takes up to 1.2 s to get there; a second hit in that time sends it
    back. So a hit counts at once (the lever's cooldown jumps up), and where the gates stand has the last word when nothing has moved for a while."""

    REST = 12  # decisions without a hit or a moving gate

    def __init__(self, M: int):
        self.cfg, self.cd, self.mw, self.still = np.zeros(M, np.int64), None, None, np.zeros(M, np.int64)

    def update(self, r: Routes, rows, mw, sw, new) -> np.ndarray:
        """rows: the players on r's arena; mw, sw, new are for all players: gate centres, lever cooldowns, True = a new round."""
        if self.cd is None:
            self.cd, self.mw = np.zeros_like(sw), np.array(mw)
        k, L = rows, len(r.levers); seen = r.cfg_of(mw[k]); c = np.where(new[k], seen, self.cfg[k])
        hit = (sw[k, :L] > self.cd[k, :L] + 1e-3) & ~new[k][:, None]
        for s in range(L):
            f = np.array([row[s] for row in r.flip]); c = np.where(hit[:, s] & (f[c] >= 0), f[c], c)
        moved = (np.abs(mw[k] - self.mw[k]) > 1e-3).any((1, 2)) | hit.any(1)
        self.still[k] = np.where(moved & ~new[k], 0, self.still[k] + 1); c = np.where(self.still[k] > self.REST, seen, c)
        self.cfg[k], self.cd[k], self.mw[k] = c, sw[k], mw[k]
        return c
