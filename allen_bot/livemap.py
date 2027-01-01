"""D148: the map as it stands now, for the predictions of --true-inputs: gates where they are, pots until they break, portals, floor.

The old predictions used the walls of the round's start: gates never moved, and pots were not there at all.
One row per agent (training: M, match bot: 1); a row is rewritten only when its map, a gate or a pot changed.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from allen_bot.mapgrid import _pts_in_shape
from allen_bot.physics import PLAYER_R, WORLD_SCALE, ArenaWalls, _stack_circle_cast, _WallStack

FIELDS = ("seg_a", "seg_dir", "seg_len", "seg_n", "seg_inter", "seg_aabb", "cir_c", "cir_r", "cir_inter")
RES, MARGIN = 0.1, 3.0
GONE = 1e9
CHUNK = 1000


def floor_picture(mi: dict[str, Any]) -> tuple:
    """(x, y) of its corner, where there is floor, where a wall stands"""
    b = mi["bounds"]
    ox, oy = b["min_x"] - MARGIN, b["min_y"] - MARGIN
    gx, gy = np.meshgrid(np.arange(ox + RES / 2, b["max_x"] + MARGIN, RES), np.arange(oy + RES / 2, b["max_y"] + MARGIN, RES))
    fl = mi.get("floor_shapes", [])
    floor = np.any([_pts_in_shape(gx, gy, s) for s in fl], 0) if fl else ~np.any(
        [_pts_in_shape(gx, gy, h["shape"]) for h in mi["lethal_hazards"] if h.get("kills_player", True)], 0)
    wall = np.any([_pts_in_shape(gx, gy, s) for s in mi.get("solid_walls", [])] + [np.zeros(gx.shape, bool)], 0)
    return ox, oy, floor, wall


class LiveMap:
    fast = None  # training: the same in Rust (fastpath.py)

    def __init__(self, map_infos: list[dict[str, Any]], M: int) -> None:
        A, self.M, self.infos = len(map_infos), int(M), map_infos
        self.n_mw = max([len(mi.get("moving_walls", [])) for mi in map_infos] + [1])  # as MapGrid pads them
        self.n_pr = max([len(mi.get("breakable_props", [])) for mi in map_infos] + [1])
        self.home = np.zeros((A, self.n_mw, 2), np.float32)
        joined, sobj, cobj = [], [], []
        for a, mi in enumerate(map_infos):
            walls = mi.get("solid_walls", [])
            gates = [int(m["wall_index"]) for m in mi.get("moving_walls", [])]
            parts = [(0, [w for i, w in enumerate(walls) if i not in gates])]
            for i, wi in enumerate(gates):
                self.home[a, i] = walls[wi]["cx"], walls[wi]["cy"]
                parts.append((1 + i, [walls[wi]]))
            for i, p in enumerate(mi.get("breakable_props", [])):
                parts.append((1 + self.n_mw + i, [dict(p["shape"], is_interactive=True)]))
            made = [(k, ArenaWalls.from_map_info({"solid_walls": w})) for k, w in parts]
            joined.append(ArenaWalls(**{f: np.concatenate([getattr(w, f) for _, w in made]) for f in FIELDS}))
            sobj.append(np.concatenate([np.full(len(w.seg_a), k) for k, w in made]))
            cobj.append(np.concatenate([np.full(len(w.cir_c), k) for k, w in made]))
        self.tmpl = _WallStack(joined)
        self.real = [(len(w.seg_a), len(w.cir_c)) for w in joined]  # the rest of a map's rows is filling
        pad = lambda rows, n: np.stack([np.pad(r, (0, n - len(r))) for r in rows]).astype(np.int64)
        self.sobj, self.cobj = pad(sobj, self.tmpl.seg_a.shape[1]), pad(cobj, self.tmpl.cir_c.shape[1])
        self._lay_out()
        self.mw, self.pb = np.zeros((self.M, self.n_mw, 2), np.float32), np.zeros((self.M, self.n_pr), bool)
        self.exact = np.zeros(self.M, bool)  # D243: rows with map_truth, during their transform: portals have round corners, and a disc stops for the tick in which it meets a wall

        # portals: box centre, half sizes, angle, then where one comes out and which way
        P = max([len(mi.get("teleportals", [])) for mi in map_infos] + [1])
        self.portal = np.zeros((A, P, 10), np.float32)
        self.portal[:, :, :2] = GONE
        for a, mi in enumerate(map_infos):
            for i, t in enumerate(mi.get("teleportals", [])):
                s = t["shape"]
                ang = s.get("angle_rad", 0.0)
                self.portal[a, i] = (s["cx"], s["cy"], s["half_w"], s["half_h"], np.cos(ang), np.sin(ang), t["exit_x"], t["exit_y"], t["exit_up_x"], t["exit_up_y"])
        self.thick = float(next((t["exit_thickness"] for mi in map_infos for t in mi.get("teleportals", [])), 0.55)) / WORLD_SCALE
        self.has_portal = np.array([bool(mi.get("teleportals")) for mi in map_infos])

        # floor: a fine picture per map (nothing drawn outside it counts as floor or wall)
        self.has_hazard = np.array([bool(mi.get("lethal_hazards")) for mi in map_infos])
        self.floors: list[tuple | None] = []
        for a, mi in enumerate(map_infos):
            self.floors.append(floor_picture(mi) if self.has_hazard[a] else None)

    def _lay_out(self) -> None:
        self.st = _WallStack.__new__(_WallStack)
        for f in FIELDS:
            setattr(self.st, f, getattr(self.tmpl, f)[np.zeros(self.M, np.int64)].copy())
        self.ai = np.full(self.M, -1, np.int64)

    def only(self, seg: np.ndarray, cir: np.ndarray) -> "LiveMap":
        """D243: keeps these lines (A, S) and circles (A, C) of each map, in their order: a cast costs as much as there are. Before the first sync and before fastpath.attach."""
        for who, keep in (("sobj", seg), ("cobj", cir)):
            n = keep.sum(1)
            at = np.argsort(~keep, 1, kind="stable")[:, :max(1, int(n.max()))]
            gone = np.arange(at.shape[1]) >= n[:, None]
            row = np.arange(len(n))[:, None]
            setattr(self, who, np.where(gone, 0, getattr(self, who)[row, at]))
            for f in (f for f in FIELDS if f.startswith("seg" if who == "sobj" else "cir")):
                x = getattr(self.tmpl, f)[row, at]
                x[gone] = {"seg_aabb": np.array([1e9, -1e9, 1e9, -1e9], np.float32), "cir_c": 1e9}.get(f, 0)  # as _WallStack fills up
                setattr(self.tmpl, f, x)
        self.real = list(zip(seg.sum(1).tolist(), cir.sum(1).tolist()))
        self._lay_out()
        if self.fast is not None:  # attached already (fastpath.whole_process): Rust held on to the arrays from before
            self.fast = type(self.fast)(self)
        return self

    def sync(self, ai: np.ndarray, mw: np.ndarray, pb: np.ndarray) -> "LiveMap":
        """Map index (M,), gate centres (M, W, 2), broken pots (M, P): as VecSimCore.get_map_dynamic / MapGrid.dyn_from_map_state give them."""
        if self.fast is not None and self.fast.sync is not None:
            c = np.ascontiguousarray
            self.fast.sync.sync(c(ai, np.int64), c(mw, np.float32), c(pb, np.float32))
            return self
        ai, mw, pb = np.asarray(ai, np.int64), np.asarray(mw, np.float32)[:, :self.n_mw], np.asarray(pb)[:, :self.n_pr] > 0.5
        r = np.nonzero((ai != self.ai) | (mw != self.mw).any((1, 2)) | (pb != self.pb).any(1))[0]
        if r.size == 0:
            return self
        self.ai[r], self.mw[r], self.pb[r] = ai[r], mw[r], pb[r]
        a = ai[r]
        off = np.zeros((r.size, 1 + self.n_mw + self.n_pr, 2), np.float32)
        off[:, 1:1 + self.n_mw] = mw[r] - self.home[a]
        off[:, 1 + self.n_mw:] = pb[r][:, :, None] * GONE
        k = np.arange(r.size)[:, None]
        so, co = off[k, self.sobj[a]], off[k, self.cobj[a]]
        for f in FIELDS:
            getattr(self.st, f)[r] = getattr(self.tmpl, f)[a]
        self.st.seg_a[r] += so
        self.st.seg_aabb[r] += np.repeat(so, 2, -1)
        self.st.cir_c[r] += co
        return self

    def cast(self, rows, ox, oy, dx, dy, max_dist, radius):
        K = ox.shape[0]
        if K == 0:
            z = np.zeros(0, np.float32)
            return np.zeros(0, bool), z, z, z, np.zeros(0, bool)
        if self.fast is not None:
            return self.fast.cast(rows, ox, oy, dx, dy, max_dist, radius)
        if K <= CHUNK:
            return _stack_circle_cast(self.st, rows, ox, oy, dx, dy, max_dist, radius)
        out = [_stack_circle_cast(self.st, *(x[i:i + CHUNK] for x in (rows, ox, oy, dx, dy, max_dist)), radius) for i in range(0, K, CHUNK)]
        return tuple(np.concatenate(x) for x in zip(*out))

    def through_portal(self, rows: np.ndarray, p0: np.ndarray, p1: np.ndarray, r: float, r_out: float):
        """Who meets a portal on the way p0 -> p1 (K, 2): (hit (K,), where they come out (K, 2))."""
        hit, out = np.zeros(len(p0), bool), p1.copy()
        q = np.nonzero(self.has_portal[self.ai[rows]])[0]
        if q.size == 0:
            return hit, out
        g = self.portal[self.ai[rows[q]]]  # (Q, P, 10)
        c, s = g[..., 4], g[..., 5]
        a, b = p0[q, None] - g[..., :2], p1[q, None] - g[..., :2]
        a, b = (np.stack([v[..., 0] * c + v[..., 1] * s, v[..., 1] * c - v[..., 0] * s], -1) for v in (a, b))
        h = g[..., 2:4] + r
        d = b - a
        d = np.where(np.abs(d) < 1e-7, 1e-7, d)
        t0, t1 = (-h - a) / d, (h - a) / d
        near, far = np.minimum(t0, t1).max(-1), np.maximum(t0, t1).min(-1)
        ok = (near <= far) & (near >= 0.0) & (near <= 1.0)  # one that starts inside doesn't go through
        x = self.exact[rows[q]]
        if x.any():
            ok = np.where(x[:, None], self._round(a, b, g[..., 2:4], r), ok)
        i = ok.argmax(-1)
        w = ok.any(-1)
        g = g[np.arange(q.size), i]
        hit[q] = w
        out[q[w]] = g[w, 6:8] + g[w, 8:10] * (r_out + self.thick)
        return hit, out

    @staticmethod
    def _round(a: np.ndarray, b: np.ndarray, h: np.ndarray, r: float) -> np.ndarray:
        """Does a body of radius r on its way a -> b (.., 2) meet the box of half sizes h around 0, and did it not touch it at a?"""
        gap = lambda p: np.maximum(np.abs(p) - h, 0.0)
        far2 = lambda p: p[..., 0] * p[..., 0] + p[..., 1] * p[..., 1]
        d = b - a
        d = np.where(np.abs(d) < 1e-7, 1e-7, d)
        t0, t1 = (-h - a) / d, (h - a) / d
        near, far = np.minimum(t0, t1).max(-1), np.maximum(t0, t1).min(-1)
        r2, from_a = np.float32(r) * np.float32(r), far2(gap(a))
        hit = ((near <= far) & (far >= 0.0) & (near <= 1.0)) | (far2(gap(b)) <= r2)
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            c = np.stack([h[..., 0] * sx, h[..., 1] * sy], -1) - a
            t = np.clip((c[..., 0] * d[..., 0] + c[..., 1] * d[..., 1]) / far2(d), 0.0, 1.0)
            hit |= far2(c - d * t[..., None]) <= r2
        return hit & (from_a > r2)

    def _around(self, rows, p, r):
        """9 points of the body (K, 9): off the floor?, in a wall?"""
        k = r * np.sqrt(0.5)
        x = p[:, 0:1] + np.array([0, 0, k, r, k, 0, -k, -r, -k], np.float32)
        y = p[:, 1:2] + np.array([0, 1.25 * r, k, 0, -k, -r, -k, 0, k], np.float32)
        off, wall = np.zeros(x.shape, bool), np.zeros(x.shape, bool)
        a = self.ai[rows]
        for m in np.unique(a):
            if self.floors[m] is None:
                continue
            ox, oy, fl, wl = self.floors[m]
            i = np.nonzero(a == m)[0]
            cx, cy = ((x[i] - ox) / RES).astype(np.int64), ((y[i] - oy) / RES).astype(np.int64)
            ok = (cx >= 0) & (cy >= 0) & (cx < fl.shape[1]) & (cy < fl.shape[0])
            cx, cy = np.where(ok, cx, 0), np.where(ok, cy, 0)
            off[i], wall[i] = ~fl[cy, cx] & ok, wl[cy, cx] & ok
        return off, wall

    def over_hazard(self, rows, p):
        if self.fast is not None:
            return self.fast.over_hazard(rows, p)
        off, wall = self._around(rows, p, PLAYER_R * 1.15)
        return off.sum(1) + (off[:, :1] & wall)[:, 1:].sum(1) > 8

    def about_to_fall(self, rows, p, v, dt):
        """Actor.ActorWillMoveIntoHazard."""
        off, _ = self._around(rows, p + v * dt, PLAYER_R * 0.95)
        here, wall = self._around(rows, p, PLAYER_R * 0.95)
        u = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
        return off.any(1) & (here.sum(1) + (here[:, :1] & wall)[:, 1:].sum(1) < 8) & self.over_hazard(rows, p + u * 2.0 * PLAYER_R)
