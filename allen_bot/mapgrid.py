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
"""
from __future__ import annotations

from typing import Any

import numpy as np

N_CH = 5
NEAR_N, NEAR_CELL = 15, 1.0
FAR_N, FAR_CELL = 11, 4.0
GRID_DIM = N_CH * (NEAR_N * NEAR_N + FAR_N * FAR_N)  # 1730
RES = 0.5  # static raster resolution (pd)
PT = 0.25  # dynamic point-cloud spacing (pd)
MARGIN = FAR_N * FAR_CELL * 0.5 + 2.0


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
        inside = np.zeros(px.shape, dtype=bool)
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


class MapGrid:
    """Built once per arena list (training: all arenas of the env; submission: one map_info per round)."""

    def __init__(self, map_infos: list[dict[str, Any]]):
        self.A = len(map_infos)
        rasters, origins = [], []
        mw_pts, mw_c0, prop_pts, sw_pts, sw_cd = [], [], [], [], []
        for mi in map_infos:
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
            for hz in mi.get("lethal_hazards", []):
                s = hz.get("shape", hz)
                x0, y0, x1, y1 = _shape_aabb(s)
                c0, c1 = max(int((x0 - ox) / RES) - 1, 0), min(int((x1 - ox) / RES) + 2, W)
                r0, r1 = max(int((y0 - oy) / RES) - 1, 0), min(int((y1 - oy) / RES) + 2, H)
                if c1 > c0 and r1 > r0:
                    haz[r0:r1, c0:c1] |= _pts_in_shape(gx[r0:r1, c0:c1], gy[r0:r1, c0:c1], s)
            st = np.stack([wall, haz])
            rasters.append(np.concatenate([_box_filter(st, int(NEAR_CELL / RES)), _box_filter(st, int(FAR_CELL / RES))]))
            origins.append((ox, oy))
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
            by_wi = {int(m["wall_index"]): (m["x"], m["y"]) for m in map_state.get("moving_walls", [])}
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
        for out, off, ch0 in ((out_n, self.off_n, 0), (out_f, self.off_f, 2)):
            p = pos[:, None, :] + off[None]  # (M, K, 2)
            ix = np.floor((p[..., 0] - self.origin[ai, 0:1]) / RES).astype(np.int64)
            iy = np.floor((p[..., 1] - self.origin[ai, 1:2]) / RES).astype(np.int64)
            ok = (ix >= 0) & (iy >= 0) & (ix < self.HW[ai, 1:2]) & (iy < self.HW[ai, 0:1])
            ixc, iyc = np.clip(ix, 0, self.static.shape[3] - 1), np.clip(iy, 0, self.static.shape[2] - 1)
            aa = np.broadcast_to(ai[:, None], ix.shape)
            out[:, 0] = np.where(ok, self.static[aa, ch0, iyc, ixc], 0.0)
            out[:, 3] = np.where(ok, self.static[aa, ch0 + 1, iyc, ixc], 0.0)
            b = self.bounds[ai]
            r = np.stack([np.maximum(rect[:, 0], b[:, 0]), np.maximum(rect[:, 1], b[:, 1]),
                          np.minimum(rect[:, 2], b[:, 2]), np.minimum(rect[:, 3], b[:, 3])], -1)
            out[:, 4] = ((p[..., 0] < r[:, 0:1]) | (p[..., 0] > r[:, 2:3]) | (p[..., 1] < r[:, 1:2]) | (p[..., 1] > r[:, 3:4]))
        if mw is not None and self.Q > 0:
            kind, obj = self.q_kind[ai], self.q_obj[ai]  # (M, Q)
            xy = self.q_xy[ai].copy()
            rows = np.arange(M)[:, None]
            g = kind == 0
            xy[g] += mw[rows, np.clip(obj, 0, mw.shape[1] - 1)][g]
            val = np.zeros(kind.shape, np.float32)
            ch = np.zeros(kind.shape, np.int64)
            val[g] = 1.0
            bx = kind == 1
            val[bx] = 1.0 - pb[rows, np.clip(obj, 0, pb.shape[1] - 1)][bx]
            ch[bx] = 1
            s = kind == 2
            cd = sw[rows, np.clip(obj, 0, sw.shape[1] - 1)]
            val[s] = np.where(cd[s] <= 1e-4, 1.0, 0.5)
            ch[s] = 2
            rel = xy - pos[:, None, :]
            # Values are 0.5 (cooling switch) or 1.0 and channels 1-2 have no static part, so "max" = write the
            # 0.5s first, then the 1.0s (ufunc.at is ~10x slower).
            for out, n, cell in ((out_n, NEAR_N, NEAR_CELL), (out_f, FAR_N, FAR_CELL)):
                cx = np.floor(rel[..., 0] / cell + n / 2).astype(np.int64)
                cy = np.floor(rel[..., 1] / cell + n / 2).astype(np.int64)
                m = (kind >= 0) & (val > 0) & (cx >= 0) & (cy >= 0) & (cx < n) & (cy < n)
                if m.any():
                    rr = np.broadcast_to(rows, kind.shape)[m]
                    flat = out.reshape(M, -1)
                    fi = ch[m] * n * n + cy[m] * n + cx[m]
                    v = val[m]
                    h = v < 1.0
                    if h.any():
                        flat[rr[h], fi[h]] = np.maximum(flat[rr[h], fi[h]], 0.5)
                    flat[rr[~h], fi[~h]] = 1.0
        g = np.concatenate([out_n.reshape(M, -1), out_f.reshape(M, -1)], -1)
        if alive is not None:
            g[~np.asarray(alive, bool)] = 0.0
        return g
