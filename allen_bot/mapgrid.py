"""D51: egocentric map grids (numpy, vectorized over M agents; M=1 in the submission).

Two axis-aligned grids centred on the agent (arena units, pd = player diameter):
  near  15 x 15 cells of 1 pd  (+-7.5 pd: a dash plus a slash)
  far   11 x 11 cells of 4 pd  (+-22 pd: the arena layout)
Channels:
  0 wall    static solid walls + moving walls (gates) at their CURRENT position
  1 box     intact breakable props
  2 switch  1 = ready, 0.5 = cooling down
  3 hazard  lethal hazards (water, cliffs, ...)
  4 oob     outside the live (sudden-death) rectangle or outside the arena

Static channels (wall without gates, hazard) come from per-arena rasters at 0.5 pd, box-filtered to the
cell size and sampled at the cell centre, so thin walls still show in the coarse grid. Dynamic objects
(gates, boxes, switches) are point clouds (0.25 pd spacing) moved to where they are now and scattered
into the cells with max.  Gate positions come from `observe_map` / `VecSimCore.get_map_dynamic`.

D318 (Allen: "It shouldn't even show the portal. It should just show what's past the portal. It's all virtual"): a portal is a window. What lies behind its mouth, seen from where he stands, is not the
wall it hangs on but the place one comes out at, with its walls, gates, boxes, switches and the border there. For nets with map_truth; ALLEN_PORTAL_MAP=0: as before.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from allen_bot.physics import WORLD_SCALE

N_CH = 5
NEAR_N, NEAR_CELL = 15, 1.0
FAR_N, FAR_CELL = 11, 4.0
GRID_DIM = N_CH * (NEAR_N * NEAR_N + FAR_N * FAR_N)  # 1730
RES = 0.5  # static raster resolution (pd)
PT = 0.25  # dynamic point-cloud spacing (pd)
MARGIN = FAR_N * FAR_CELL * 0.5 + 2.0


BEYOND = os.environ.get("ALLEN_PORTAL_MAP") != "0"
DEEP = FAR_CELL / 2 + RES  # so far behind a mouth the picture itself is the other side: a cell is a mean over its square, and would see the wall behind the mouth in it


def windows(mi: dict[str, Any]) -> np.ndarray:
    """(n, 7) for a map marked `beyond`: middle of a mouth's face x, y, which way it looks x, y, half its width, and how far one is moved who goes in x, y (speed and direction stay: sim.rs, teleport_target).
    A pair that does not look at each other is left out: one would come out facing it."""
    T = (mi.get("teleportals") or []) if mi.get("beyond") else []
    face = {int(t["exit"]): np.array([t["exit_up_x"], t["exit_up_y"]], np.float64) for t in T}  # which way a mouth looks is told by the one that leads to it
    out = []
    for k, t in enumerate(T if sorted(face) == list(range(len(T))) else []):
        f, up, s = face[k], face[int(t["exit"])], t["shape"]
        if f @ up < -0.99:
            mid = np.array([s["cx"], s["cy"]]) + f * s["half_h"]
            out.append([*mid, *f, s["half_w"], *(np.array([t["exit_x"], t["exit_y"]]) + up * (0.5 + t["exit_thickness"] / WORLD_SCALE) - mid - f * 0.5)])
    return np.array(out, np.float32).reshape(-1, 7)


def through(w: np.ndarray, x0, y0, x1, y1) -> np.ndarray:
    """Does the line from (x0, y0) to (x1, y1) go into this mouth? float32 in this order, as in allen_feat.rs"""
    a, b = (x0 - w[0]) * w[2] + (y0 - w[1]) * w[3], (x1 - w[0]) * w[2] + (y1 - w[1]) * w[3]
    yes = (a > 0) & (b < 0)
    t = a / np.where(yes, a - b, np.float32(1))
    return yes & (np.abs((y0 + (y1 - y0) * t - w[1]) * w[2] - (x0 + (x1 - x0) * t - w[0]) * w[3]) <= w[4])


def _pts_in_shape(px: np.ndarray, py: np.ndarray, s: dict[str, Any]) -> np.ndarray:
    t = s.get("type")
    if t == "circle":
        return (px - s["cx"]) ** 2 + (py - s["cy"]) ** 2 <= s["radius"] ** 2
    if t == "obb":
        c, sn = np.cos(s.get("angle_rad", 0.0)), np.sin(s.get("angle_rad", 0.0))
        dx, dy = px - s["cx"], py - s["cy"]
        lx, ly = dx * c + dy * sn, -dx * sn + dy * c
        return (np.abs(lx) <= s["half_w"]) & (np.abs(ly) <= s["half_h"])
    if t == "polygon":
        v = np.asarray([[q["x"], q["y"]] for q in s["vertices"]], dtype=np.float64)
        if np.size(px) <= 2048:  # a few points: all corners in one go; a whole picture of the map does that 20 times slower
            (xi, yi), (xj, yj) = v.T, np.roll(v, 1, 0).T
            px, py = np.asarray(px)[..., None], np.asarray(py)[..., None]
            with np.errstate(divide="ignore", invalid="ignore"):
                xint = (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi
            return np.logical_xor.reduce(((yi > py) != (yj > py)) & (px < xint), -1)
        inside = np.zeros(px.shape, dtype=bool)
        (x0, y0), (x1, y1) = v.min(0) - 1e-6, v.max(0) + 1e-6
        near = (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)  # the others are outside
        if near.mean() < 0.5:
            inside[near] = _pts_in_shape(px[near], py[near], s)
            return inside
        j = len(v) - 1
        for i in range(len(v)):
            xi, yi, xj, yj = v[i, 0], v[i, 1], v[j, 0], v[j, 1]
            cond = (yi > py) != (yj > py)
            with np.errstate(divide="ignore", invalid="ignore"):
                xint = (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi
            inside ^= cond & (px < xint)
            j = i
        return inside
    return np.zeros(px.shape, dtype=bool)


CRACK = 0.1  # units: two floor pieces that come this close to each other are one (rooms: up to .08 between its halves; one falls where 1.1 units are missing)


def on_floor(floors: list[dict[str, Any]], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """D243: is there floor at these points? In a crack that narrow: yes."""
    at = lambda u, v: np.any([_pts_in_shape(u, v, s) for s in floors], 0)
    out = at(x, y)
    miss = np.nonzero(~out)  # only these can be in a crack
    if not miss[0].size:  # nearly always: it was four of five tests for nobody (Speed 28)
        return out
    x, y = x[miss], y[miss]
    out[miss] = (at(x - CRACK, y) & at(x + CRACK, y)) | (at(x, y - CRACK) & at(x, y + CRACK))
    return out


def _shape_aabb(s: dict[str, Any]) -> tuple[float, float, float, float]:
    t = s.get("type")
    if t == "circle":
        r = s["radius"]
        return s["cx"] - r, s["cy"] - r, s["cx"] + r, s["cy"] + r
    if t == "obb":
        r = float(np.hypot(s["half_w"], s["half_h"]))
        return s["cx"] - r, s["cy"] - r, s["cx"] + r, s["cy"] + r
    if t == "polygon":
        v = np.asarray([[q["x"], q["y"]] for q in s["vertices"]])
        return v[:, 0].min(), v[:, 1].min(), v[:, 0].max(), v[:, 1].max()
    return 0.0, 0.0, 0.0, 0.0


def _cloud(s: dict[str, Any]) -> np.ndarray:
    x0, y0, x1, y1 = _shape_aabb(s)
    xs = np.arange(x0 + PT * 0.5, x1, PT)
    ys = np.arange(y0 + PT * 0.5, y1, PT)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((0, 2), np.float32)
    gx, gy = np.meshgrid(xs, ys)
    m = _pts_in_shape(gx, gy, s)
    pts = np.stack([gx[m], gy[m]], -1)
    if len(pts) == 0:  # tiny shape: keep its centre
        pts = np.asarray([[(x0 + x1) * 0.5, (y0 + y1) * 0.5]])
    return pts.astype(np.float32)


def _box_filter(a: np.ndarray, k: int) -> np.ndarray:
    """Mean over a k x k window centred on each pixel (k in pixels), same shape."""
    if k <= 1:
        return a.astype(np.float32)
    p = np.pad(a.astype(np.float64), ((0, 0), (k, k), (k, k)))
    c = p.cumsum(1).cumsum(2)
    c = np.pad(c, ((0, 0), (1, 0), (1, 0)))
    h0 = k // 2
    H, W = a.shape[1], a.shape[2]
    ys = np.arange(H) + k - h0
    xs = np.arange(W) + k - h0
    y0, y1 = ys[:, None], ys[:, None] + k
    x0, x1 = xs[None, :], xs[None, :] + k
    s = c[:, y1, x1] - c[:, y0, x1] - c[:, y1, x0] + c[:, y0, x0]
    return np.clip(s / (k * k) * 4.0, 0.0, 1.0).astype(np.float32)  # thin walls still read as walls


def raster(mi: dict[str, Any]) -> np.ndarray:
    """(4, H, W): near wall, near hazard, far wall, far hazard of one map"""
    b = mi["bounds"]
    ox, oy = b["min_x"] - MARGIN, b["min_y"] - MARGIN
    W = int(np.ceil((b["max_x"] - b["min_x"] + 2 * MARGIN) / RES))
    H = int(np.ceil((b["max_y"] - b["min_y"] + 2 * MARGIN) / RES))
    gx, gy = np.meshgrid(ox + (np.arange(W) + 0.5) * RES, oy + (np.arange(H) + 0.5) * RES)
    moving_idx = {int(m["wall_index"]) for m in mi.get("moving_walls", [])}
    wall = np.zeros((H, W), bool)
    for i, s in enumerate(mi.get("solid_walls", [])):
        if i in moving_idx or s.get("is_oob"):
            continue
        x0, y0, x1, y1 = _shape_aabb(s)
        c0, c1 = max(int((x0 - ox) / RES) - 1, 0), min(int((x1 - ox) / RES) + 2, W)
        r0, r1 = max(int((y0 - oy) / RES) - 1, 0), min(int((y1 - oy) / RES) + 2, H)
        if c1 > c0 and r1 > r0:
            wall[r0:r1, c0:c1] |= _pts_in_shape(gx[r0:r1, c0:c1], gy[r0:r1, c0:c1], s)
    haz = np.zeros((H, W), bool)
    if mi.get("hazard_is_no_floor"):  # D243 (maptruth.floor_infos): where one falls, also outside the border
        haz = ~on_floor(mi["floor_shapes"], gx, gy)
    for hz in [] if mi.get("hazard_is_no_floor") else mi.get("lethal_hazards", []):
        s = hz.get("shape", hz)
        x0, y0, x1, y1 = _shape_aabb(s)
        c0, c1 = max(int((x0 - ox) / RES) - 1, 0), min(int((x1 - ox) / RES) + 2, W)
        r0, r1 = max(int((y0 - oy) / RES) - 1, 0), min(int((y1 - oy) / RES) + 2, H)
        if c1 > c0 and r1 > r0:
            haz[r0:r1, c0:c1] |= _pts_in_shape(gx[r0:r1, c0:c1], gy[r0:r1, c0:c1], s)
    st = np.stack([wall, haz]); was = st.copy()
    for w in windows(mi):
        b, side = (gx - w[0]) * w[2] + (gy - w[1]) * w[3], (gy - w[1]) * w[2] - (gx - w[0]) * w[3]
        r, c = np.nonzero((b < RES / 2) & (b > -DEEP) & (np.abs(side) <= w[4]))
        st[:, r, c] = was[:, np.clip(((gy[r, c] + w[6] - oy) / RES).astype(int), 0, H - 1), np.clip(((gx[r, c] + w[5] - ox) / RES).astype(int), 0, W - 1)]
    return np.concatenate([_box_filter(st, int(NEAR_CELL / RES)), _box_filter(st, int(FAR_CELL / RES))]).astype(np.float16)  # as `static` keeps them


class MapGrid:
    """Built once per arena list (training: all arenas of the env; submission: one map_info per round)."""

    def __init__(self, map_infos: list[dict[str, Any]]):
        self.A = len(map_infos)
        self.win = [windows(mi) for mi in map_infos]  # D318
        rasters, origins = [], []
        mw_pts, mw_c0, prop_pts, sw_pts, sw_cd = [], [], [], [], []
        for mi in map_infos:
            b = mi["bounds"]
            ox, oy = b["min_x"] - MARGIN, b["min_y"] - MARGIN
            rasters.append(raster(mi))
            # `_box_filter` with an even window looks around the lower corner of a pixel, not its middle: everything drawn from the raster stood a quarter unit too far up and right,
            # against gates, boxes and switches, which are drawn as points. Nets have learned it that way; right for those with map_truth (D243)
            half = RES / 2 if mi.get("centred") else 0.0
            origins.append((ox - half, oy - half))
            walls = mi.get("solid_walls", [])
            mw_pts.append([_cloud(walls[int(m["wall_index"])]) for m in mi.get("moving_walls", [])])
            mw_c0.append([(walls[int(m["wall_index"])]["cx"], walls[int(m["wall_index"])]["cy"]) for m in mi.get("moving_walls", [])])
            prop_pts.append([_cloud(p["shape"]) for p in mi.get("breakable_props", [])])
            sw_pts.append([_cloud(s["shape"]) for s in mi.get("switches", [])])
            sw_cd.append([float(s.get("cooldown", 0.5)) for s in mi.get("switches", [])])
        Hm = max(r.shape[1] for r in rasters)
        Wm = max(r.shape[2] for r in rasters)
        self.static = np.zeros((self.A, 4, Hm, Wm), np.float16)  # near wall, near haz, far wall, far haz
        for a, r in enumerate(rasters):
            self.static[a, :, : r.shape[1], : r.shape[2]] = r
        self.static_flat = self.static.astype(np.float32).ravel()  # D54: one flat gather per grid in build()
        self.HW = np.asarray([(r.shape[1], r.shape[2]) for r in rasters], np.int64)
        self.origin = np.asarray(origins, np.float32)
        self.bounds = np.asarray([[mi["bounds"][k] for k in ("min_x", "min_y", "max_x", "max_y")] for mi in map_infos], np.float32)
        self.centers = np.asarray([mi["center"] for mi in map_infos], np.float32)
        self.half = np.asarray([[mi["size"][0] * 0.5, mi["size"][1] * 0.5] for mi in map_infos], np.float32)

        # Padded dynamic point clouds: (A, Q, 2) coords, kind (0 gate, 1 box, 2 switch), object index
        self.n_mw = max([len(x) for x in mw_pts] + [1])
        self.n_sw = max([len(x) for x in sw_pts] + [1])
        self.n_pr = max([len(x) for x in prop_pts] + [1])
        clouds = []
        for a in range(self.A):
            rows = []
            for i, (p, c0) in enumerate(zip(mw_pts[a], mw_c0[a])):
                rows.append((p - np.asarray(c0, np.float32), 0, i))
            for i, p in enumerate(prop_pts[a]):
                rows.append((p, 1, i))
            for i, p in enumerate(sw_pts[a]):
                rows.append((p, 2, i))
            clouds.append(rows)
        Q = max([sum(len(r[0]) for r in rows) for rows in clouds] + [1])
        self.Q = Q
        self.q_xy = np.zeros((self.A, Q, 2), np.float32)
        self.q_kind = np.full((self.A, Q), -1, np.int64)
        self.q_obj = np.zeros((self.A, Q), np.int64)
        for a, rows in enumerate(clouds):
            k = 0
            for p, kind, i in rows:
                n = len(p)
                self.q_xy[a, k:k + n], self.q_kind[a, k:k + n], self.q_obj[a, k:k + n] = p, kind, i
                k += n
        # D54: unpadded (ragged) point lists per arena for build(): arena a owns rows q_off[a]:q_off[a+1]
        q_len = np.asarray([sum(len(r[0]) for r in rows) for rows in clouds], np.int64)
        self.q_off = np.concatenate([[0], np.cumsum(q_len)]).astype(np.int64)
        self.q_len = q_len
        self.r_xy = np.concatenate([self.q_xy[a, : q_len[a]] for a in range(self.A)] + [np.zeros((0, 2), np.float32)])
        self.r_kind = np.concatenate([self.q_kind[a, : q_len[a]] for a in range(self.A)] + [np.zeros(0, np.int64)])
        self.r_obj = np.concatenate([self.q_obj[a, : q_len[a]] for a in range(self.A)] + [np.zeros(0, np.int64)])
        self.sw_cd = np.ones((self.A, self.n_sw), np.float32)
        for a, cds in enumerate(sw_cd):
            self.sw_cd[a, : len(cds)] = np.maximum(cds, 1e-3)
        self.prop_ids = [[str(p["id"]) for p in mi.get("breakable_props", [])] for mi in map_infos]
        self.mw_index = [[int(m["wall_index"]) for m in mi.get("moving_walls", [])] for mi in map_infos]
        self.mw_home = np.zeros((self.A, self.n_mw, 2), np.float32)
        for a_, c0 in enumerate(mw_c0):
            if c0:
                self.mw_home[a_, : len(c0)] = c0

        off_n = (np.arange(NEAR_N) - (NEAR_N - 1) / 2) * NEAR_CELL
        off_f = (np.arange(FAR_N) - (FAR_N - 1) / 2) * FAR_CELL
        self.off_n = np.stack(np.meshgrid(off_n, off_n), -1).reshape(-1, 2).astype(np.float32)  # (225, 2) x, y
        self.off_f = np.stack(np.meshgrid(off_f, off_f), -1).reshape(-1, 2).astype(np.float32)

    # ---- dynamic state helpers -------------------------------------------------------------------
    def dyn_from_map_state(self, a: int, map_state: dict[str, Any] | None):
        """Submission path: (mw centers (W,2), switch cd (S,), prop broken (P,)) for arena `a`."""
        mw = self.mw_home[a].copy()
        sw = np.zeros(self.n_sw, np.float32)
        pb = np.zeros(self.n_pr, np.float32)
        if map_state is not None:
            by_wi = {int(m["wall_index"]): (m["x"], m["y"]) for m in map_state.get("moving_walls", []) if m.get("wall_index") is not None}
            for i, wi in enumerate(self.mw_index[a]):
                if wi in by_wi:
                    mw[i] = by_wi[wi]
            cds = map_state.get("switch_cooldowns", [])
            sw[: min(len(cds), self.n_sw)] = cds[: self.n_sw]
            broken = set(map_state.get("broken_prop_ids", []))
            for i, pid in enumerate(self.prop_ids[a]):
                pb[i] = 1.0 if pid in broken else 0.0
        return mw, sw, pb

    # ---- main entry ------------------------------------------------------------------------------
    def build(self, ai: np.ndarray, obs277: np.ndarray, mw: np.ndarray | None, sw: np.ndarray | None,
              pb: np.ndarray | None, alive: np.ndarray | None = None) -> np.ndarray:
        """ai (M,), raw obs (M, 277), dynamic (M, W, 2)/(M, S)/(M, P) per agent's env -> (M, GRID_DIM)."""
        M = len(ai)
        o = np.asarray(obs277, np.float32)
        pos = o[:, 0:2] * self.half[ai] + self.centers[ai]  # (M, 2) arena pd
        rect = np.stack([o[:, 271] * self.half[ai, 0] + self.centers[ai, 0], o[:, 272] * self.half[ai, 1] + self.centers[ai, 1],
                         o[:, 273] * self.half[ai, 0] + self.centers[ai, 0], o[:, 274] * self.half[ai, 1] + self.centers[ai, 1]], -1)
        out_n = np.zeros((M, N_CH, NEAR_N * NEAR_N), np.float32)
        out_f = np.zeros((M, N_CH, FAR_N * FAR_N), np.float32)
        Hm, Wm = self.static.shape[2], self.static.shape[3]
        b = self.bounds[ai]
        r = np.stack([np.maximum(rect[:, 0], b[:, 0]), np.maximum(rect[:, 1], b[:, 1]),
                      np.minimum(rect[:, 2], b[:, 2]), np.minimum(rect[:, 3], b[:, 3])], -1)
        org = self.origin[ai]
        for out, off, ch0 in ((out_n, self.off_n, 0), (out_f, self.off_f, 2)):
            p = pos[:, None, :] + off[None]  # (M, K, 2)
            for m in [m for m in range(M) if len(self.win[ai[m]])]:
                x, y = p[m, :, 0].copy(), p[m, :, 1].copy(); free = np.ones(len(x), bool)
                for w in self.win[ai[m]]:
                    k = through(w, pos[m, 0], pos[m, 1], x, y) & free
                    p[m, k] += w[5:7]; free &= ~k
            ix = np.floor((p[..., 0] - org[:, 0:1]) * (1.0 / RES)).astype(np.int64)
            iy = np.floor((p[..., 1] - org[:, 1:2]) * (1.0 / RES)).astype(np.int64)
            ok = (ix >= 0) & (iy >= 0) & (ix < self.HW[ai, 1:2]) & (iy < self.HW[ai, 0:1])
            np.clip(ix, 0, Wm - 1, out=ix)
            np.clip(iy, 0, Hm - 1, out=iy)
            base = ((ai[:, None] * 4 + ch0) * Hm + iy) * Wm + ix  # channel ch0, then ch0 + 1 is +Hm*Wm
            v = self.static_flat[np.stack([base, base + Hm * Wm], 1)]  # (M, 2, K)
            v *= ok[:, None, :]
            out[:, 0] = v[:, 0]
            out[:, 3] = v[:, 1]
            out[:, 4] = ((p[..., 0] < r[:, 0:1]) | (p[..., 0] > r[:, 2:3]) | (p[..., 1] < r[:, 1:2]) | (p[..., 1] > r[:, 3:4]))
        if mw is not None and self.Q > 0:
            # D54: ragged gather - agent i gets its arena's points only (no padding to the largest arena)
            ln = self.q_len[ai]
            tot = int(ln.sum())
            rr = np.repeat(np.arange(M), ln)
            start = np.repeat(self.q_off[ai] - np.concatenate([[0], np.cumsum(ln)[:-1]]), ln)
            qi = start + np.arange(tot)
            kind, obj = self.r_kind[qi], self.r_obj[qi]
            px, py = self.r_xy[qi, 0].copy(), self.r_xy[qi, 1].copy()
            val = np.ones(tot, np.float32)
            ch = np.minimum(kind, 2)  # gate -> channel 0, box 1, switch 2
            g = kind == 0
            if g.any():
                o_ = np.minimum(obj[g], mw.shape[1] - 1)
                px[g] += mw[rr[g], o_, 0]
                py[g] += mw[rr[g], o_, 1]
            bx = kind == 1
            if bx.any():
                val[bx] = 1.0 - pb[rr[bx], np.minimum(obj[bx], pb.shape[1] - 1)]
            sm = kind == 2
            if sm.any():
                val[sm] = np.where(sw[rr[sm], np.minimum(obj[sm], sw.shape[1] - 1)] <= 1e-4, 1.0, 0.5)
            live = val > 0
            rr, vl, cl = rr[live], val[live], ch[live]
            px, py = px[live], py[live]
            if any(len(self.win[a]) for a in np.unique(ai)):
                part, keep = [], np.ones(len(rr), bool)
                for m in range(M):
                    j, W_ = np.nonzero(rr == m)[0], self.win[ai[m]]
                    for i, w in enumerate(W_):
                        keep[j] &= ~through(w, pos[m, 0], pos[m, 1], px[j], py[j])  # hidden behind what the mouth shows
                        x, y = px[j] - w[5], py[j] - w[6]
                        k = through(w, pos[m, 0], pos[m, 1], x, y)
                        for v in W_[:i]:
                            k &= ~through(v, pos[m, 0], pos[m, 1], x, y)
                        part.append((x[k], y[k], rr[j[k]], vl[j[k]], cl[j[k]]))
                px, py, rr, vl, cl = (np.concatenate([x[keep], *y]) for x, y in zip((px, py, rr, vl, cl), zip(*part)))
            relx = px - pos[rr, 0]
            rely = py - pos[rr, 1]
            # Values are 0.5 (cooling switch) or 1.0 and channels 1-2 have no static part, so "max" = write the
            # 0.5s first, then the 1.0s (ufunc.at is ~10x slower).
            for out, n, cell in ((out_n, NEAR_N, NEAR_CELL), (out_f, FAR_N, FAR_CELL)):
                cx = np.floor(relx * (1.0 / cell) + n / 2).astype(np.int64)
                cy = np.floor(rely * (1.0 / cell) + n / 2).astype(np.int64)
                m = (cx >= 0) & (cy >= 0) & (cx < n) & (cy < n)
                if m.any():
                    flat = out.reshape(M, -1)
                    r_, fi, v = rr[m], cl[m] * n * n + cy[m] * n + cx[m], vl[m]
                    h = v < 1.0
                    if h.any():
                        flat[r_[h], fi[h]] = np.maximum(flat[r_[h], fi[h]], 0.5)
                    flat[r_[~h], fi[~h]] = 1.0
        g = np.concatenate([out_n.reshape(M, -1), out_f.reshape(M, -1)], -1)
        if alive is not None:
            g[~np.asarray(alive, bool)] = 0.0
        return g
