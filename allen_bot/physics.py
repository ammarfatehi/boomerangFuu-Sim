"""Pure-numpy disc and dash physics rollouts using sim_core constants and map_info walls (D26, D30).

Designed to run identically in:
  - vectorized training (`AllenVecEnv` / `FeatureExtractor`, grouped by arena)
  - single-agent tournament submission (`< 1 ms` CPU latency budget)

Physics constants match `sim_core/src/sim.rs` and `data/game_constants.json`:
  - Disc drag: `DISC_DRAG = 2.8`, wall cast radius `0.5 / 1.7556`, restitution `0.8`,
    interactive wall damping `0.8x` above `15.0 / 1.7556`, drop/lethal threshold `10.0 / 1.7556`,
    return thrust `(190.0 / 1.7556) / 0.6`.
  - Dash: `DASH_FORCE = 660.0 / 1.7556`, duration `0.20 s`, `ease_in = 1 - cos(pi/2 * t)`,
    `PLAYER_DRAG = 11.0`, speed cap `2 * 40.0 / 1.7556`, player radius `0.5`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

WORLD_SCALE = 1.7556
DT = 0.0166660007  # exact constants.meta.source_fixed_delta_time

# Disc physics (sim_core/src/sim.rs)
DISC_MASS = 0.6
DISC_DRAG = 2.8
DISC_DM = 1.0 - DISC_DRAG * DT  # 0.9533333
DISC_CAST_R = 0.5 / WORLD_SCALE  # 0.284803 pd
DISC_LETHAL_R = 1.46 / WORLD_SCALE  # 0.8316 pd (empirical kill radius)
DISC_HIT_MARGIN = 0.5 + 0.4058 + 0.15  # player_r + disc_r + small safety margin
DISC_RESTITUTION = 0.8
INTERACTIVE_DAMP_SPD = 15.0 / WORLD_SCALE  # 8.5441 pd/s
DISC_DROP_SPD = 10.0 / WORLD_SCALE  # 5.6961 pd/s
DISC_BASE_THROW_FORCE = 190.0 / WORLD_SCALE  # 108.2251 pd/s^2
DISC_BASE_SPEED_LIMIT = 45.0 / WORLD_SCALE  # 25.6323 pd/s
DISC_WALL_STALL_EPS = 0.001 / WORLD_SCALE
FREE_LERP_T = min(max(DT * 20.0, 0.0), 1.0)  # 1/3

# Dash physics (sim_core/src/sim.rs)
PLAYER_R = 0.5
PLAYER_DRAG = 11.0
PLAYER_DM = 1.0 - PLAYER_DRAG * DT  # 0.8166667
ACTOR_SPEED_LIMIT = 40.0 / WORLD_SCALE  # 22.7842 pd/s
DASH_SPEED_CAP = 2.0 * ACTOR_SPEED_LIMIT  # 45.5685 pd/s
DASH_FORCE = 660.0 / WORLD_SCALE  # 375.9398 pd/s^2
DASH_DUR_S = 0.20
DASH_COLLIDE_EPS = 0.01 / WORLD_SCALE

DISC_HORIZON_TICKS = 30  # 0.50 s
DISC_HORIZON_S = DISC_HORIZON_TICKS * DT
DASH_HORIZON_TICKS = 13  # 13 ticks because 12 * 0.016666 < 0.20 s

DISC_PHYS_W = 8
OPP_PHYS_W = 6
SELF_PHYS_W = 4


def _build_disc_luts(H: int = DISC_HORIZON_TICKS):
    """Precompute exact speed/distance LUTs for Freeform, Throwing, and post-bounce curves."""
    ks = np.arange(H + 1, dtype=np.float32)
    # Freeform coasting: v[k] = v0 * DM^k
    free_v = (DISC_DM ** ks).astype(np.float32)
    free_s = np.zeros(H + 1, dtype=np.float32)
    free_s[1:] = np.cumsum(free_v[1:] * DT)

    # Post-bounce Freeform (exact sim_core: fs0 = 0.8 * v0, 2x CalculateFreeform + DM drag)
    pf_v = np.zeros(H + 1, dtype=np.float32)
    pf_s = np.zeros(H + 1, dtype=np.float32)
    vb = 1.0
    fs = DISC_RESTITUTION
    pf_v[0] = 1.0
    sb = 0.0
    for k in range(1, H + 1):
        fs *= (1.0 - FREE_LERP_T)
        vb += fs * (1.0 / DISC_MASS) * DT
        fs *= (1.0 - FREE_LERP_T)
        vb = (vb + fs * (1.0 / DISC_MASS) * DT) * DISC_DM
        sb += vb * DT
        pf_v[k] = vb
        pf_s[k] = sb

    # Throwing normalized curve (reference speed = DISC_BASE_SPEED_LIMIT = 25.6323)
    dv_thrust = DISC_BASE_THROW_FORCE * (1.0 / DISC_MASS) * DT
    throw_v = np.zeros(H + 1, dtype=np.float32)
    throw_s = np.zeros(H + 1, dtype=np.float32)
    vt = DISC_BASE_SPEED_LIMIT
    st = 0.0
    throw_v[0] = 1.0
    for k in range(1, H + 1):
        ease_rem = math.cos(0.5 * math.pi * min(k / 24.0, 1.0))
        vt = min((vt + dv_thrust * ease_rem) * DISC_DM, DISC_BASE_SPEED_LIMIT)
        st += vt * DT
        throw_v[k] = vt / DISC_BASE_SPEED_LIMIT
        throw_s[k] = st / DISC_BASE_SPEED_LIMIT

    # Post-bounce Throwing re-acceleration curve (starts at 0.8 * cap, thrusts back up to 1.0 * cap)
    pt_v = np.zeros(H + 1, dtype=np.float32)
    pt_s = np.zeros(H + 1, dtype=np.float32)
    vp = DISC_BASE_SPEED_LIMIT * DISC_RESTITUTION
    sp = 0.0
    pt_v[0] = DISC_RESTITUTION
    for k in range(1, H + 1):
        ease_rem = math.cos(0.5 * math.pi * min((k + 8) / 24.0, 1.0))
        vp = min((vp + dv_thrust * ease_rem) * DISC_DM, DISC_BASE_SPEED_LIMIT)
        sp += vp * DT
        pt_v[k] = vp / DISC_BASE_SPEED_LIMIT
        pt_s[k] = sp / DISC_BASE_SPEED_LIMIT

    return free_v, free_s, pf_v, pf_s, throw_v, throw_s, pt_v, pt_s


(
    _FREE_V_LUT,
    _FREE_S_LUT,
    _POST_FREE_V_LUT,
    _POST_FREE_S_LUT,
    _THROW_V_LUT,
    _THROW_S_LUT,
    _POST_THROW_V_LUT,
    _POST_THROW_S_LUT,
) = _build_disc_luts(DISC_HORIZON_TICKS)


def _build_dash_luts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference tick-by-tick speed and remaining displacement for an open-space dash."""
    v = ACTOR_SPEED_LIMIT * 1.5
    ts = []
    vs = []
    t = 0.0
    for _ in range(DASH_HORIZON_TICKS):
        ease_in = 1.0 - math.cos(0.5 * math.pi * min(t / DASH_DUR_S, 1.0))
        v = min((v + DASH_FORCE * (1.0 - ease_in) * DT) * PLAYER_DM, DASH_SPEED_CAP)
        t += DT
        ts.append(t)
        vs.append(v)
    ts_a = np.asarray(ts, dtype=np.float32)
    vs_a = np.asarray(vs, dtype=np.float32)
    # Cumulative displacement from tick 0..12
    cum_s = np.zeros(DASH_HORIZON_TICKS + 1, dtype=np.float32)
    cum_s[1:] = np.cumsum(vs_a * DT)
    return ts_a, vs_a, cum_s


_DASH_LUT_T, _DASH_LUT_V, _DASH_LUT_CUM_S = _build_dash_luts()


@dataclass
class ArenaWalls:
    """Flat contiguous numpy representation of an arena's solid walls for fast vectorized circle-casts."""

    seg_a: np.ndarray        # (S, 2) float32
    seg_dir: np.ndarray      # (S, 2) float32 unit tangent a->b
    seg_len: np.ndarray      # (S,) float32
    seg_n: np.ndarray        # (S, 2) float32 unit normal (-dir_y, dir_x)
    seg_inter: np.ndarray    # (S,) bool is_interactive
    seg_aabb: np.ndarray     # (S, 4) float32 [min_x, max_x, min_y, max_y]

    cir_c: np.ndarray        # (C, 2) float32 (includes both circle walls and segment endpoints!)
    cir_r: np.ndarray        # (C,) float32 (0.0 for endpoints)
    cir_inter: np.ndarray    # (C,) bool

    @classmethod
    def from_map_info(cls, map_info: dict[str, Any]) -> "ArenaWalls":
        segs_a: list[tuple[float, float]] = []
        segs_b: list[tuple[float, float]] = []
        segs_inter: list[bool] = []
        cirs_c: list[tuple[float, float]] = []
        cirs_r: list[float] = []
        cirs_inter: list[bool] = []

        for w in map_info.get("solid_walls", []):
            wtype = w.get("type")
            inter = bool(w.get("is_interactive", False))
            if wtype == "circle":
                cirs_c.append((float(w["cx"]), float(w["cy"])))
                cirs_r.append(float(w["radius"]))
                cirs_inter.append(inter)
            elif wtype == "obb":
                cx, cy = float(w["cx"]), float(w["cy"])
                hw, hh = float(w["half_w"]), float(w["half_h"])
                ang = float(w.get("angle_rad", 0.0))
                ca, sa = math.cos(ang), math.sin(ang)
                ux, uy = hw * ca, hw * sa
                vx, vy = -hh * sa, hh * ca
                verts = [
                    (cx - ux - vx, cy - uy - vy),
                    (cx + ux - vx, cy + uy - vy),
                    (cx + ux + vx, cy + uy + vy),
                    (cx - ux + vx, cy - uy + vy),
                ]
                for i in range(4):
                    a, b = verts[i], verts[(i + 1) % 4]
                    segs_a.append(a)
                    segs_b.append(b)
                    segs_inter.append(inter)
                    cirs_c.append(a)
                    cirs_r.append(0.0)
                    cirs_inter.append(inter)
            elif wtype == "polygon":
                raw_v = w.get("vertices", [])
                verts = [(float(p["x"]), float(p["y"])) for p in raw_v]
                n = len(verts)
                if n >= 3:
                    for i in range(n):
                        a, b = verts[i], verts[(i + 1) % n]
                        segs_a.append(a)
                        segs_b.append(b)
                        segs_inter.append(inter)
                        cirs_c.append(a)
                        cirs_r.append(0.0)
                        cirs_inter.append(inter)

        if segs_a:
            sa_arr = np.asarray(segs_a, dtype=np.float32)
            sb_arr = np.asarray(segs_b, dtype=np.float32)
            ab = sb_arr - sa_arr
            slen = np.linalg.norm(ab, axis=-1)
            valid = slen > 1e-6
            sa_arr = sa_arr[valid]
            sb_arr = sb_arr[valid]
            ab = ab[valid]
            slen = slen[valid]
            sdir = ab / slen[:, None]
            sn = np.stack([-sdir[:, 1], sdir[:, 0]], axis=-1)
            sinter = np.asarray(segs_inter, dtype=bool)[valid]
            saabb = np.stack(
                [
                    np.minimum(sa_arr[:, 0], sb_arr[:, 0]),
                    np.maximum(sa_arr[:, 0], sb_arr[:, 0]),
                    np.minimum(sa_arr[:, 1], sb_arr[:, 1]),
                    np.maximum(sa_arr[:, 1], sb_arr[:, 1]),
                ],
                axis=-1,
            )
        else:
            sa_arr = np.zeros((0, 2), dtype=np.float32)
            sdir = np.zeros((0, 2), dtype=np.float32)
            slen = np.zeros((0,), dtype=np.float32)
            sn = np.zeros((0, 2), dtype=np.float32)
            sinter = np.zeros((0,), dtype=bool)
            saabb = np.zeros((0, 4), dtype=np.float32)

        if cirs_c:
            cc = np.asarray(cirs_c, dtype=np.float32)
            cr = np.asarray(cirs_r, dtype=np.float32)
            ci = np.asarray(cirs_inter, dtype=bool)
            # Deduplicate identical endpoint circles (r == 0) to cut circle-cast cost in half on polygon walls
            if cc.shape[0] > 1:
                keys = np.round(np.column_stack([cc[:, 0], cc[:, 1], cr]), 3)
                _, uniq_idx = np.unique(keys, axis=0, return_index=True)
                uniq_idx.sort()
                cc, cr, ci = cc[uniq_idx], cr[uniq_idx], ci[uniq_idx]
        else:
            cc = np.zeros((0, 2), dtype=np.float32)
            cr = np.zeros((0,), dtype=np.float32)
            ci = np.zeros((0,), dtype=bool)

        return cls(
            seg_a=np.ascontiguousarray(sa_arr),
            seg_dir=np.ascontiguousarray(sdir),
            seg_len=np.ascontiguousarray(slen),
            seg_n=np.ascontiguousarray(sn),
            seg_inter=np.ascontiguousarray(sinter),
            seg_aabb=np.ascontiguousarray(saabb),
            cir_c=np.ascontiguousarray(cc),
            cir_r=np.ascontiguousarray(cr),
            cir_inter=np.ascontiguousarray(ci),
        )

    def crop_aabb(self, min_x: float, max_x: float, min_y: float, max_y: float) -> "ArenaWalls":
        """Return a lightweight view containing only segments/circles overlapping the given AABB."""
        if self.seg_a.shape[0] > 0:
            ms = (
                (self.seg_aabb[:, 1] >= min_x)
                & (self.seg_aabb[:, 0] <= max_x)
                & (self.seg_aabb[:, 3] >= min_y)
                & (self.seg_aabb[:, 2] <= max_y)
            )
            sa, sdir, slen, sn, sinter, saabb = (
                self.seg_a[ms], self.seg_dir[ms], self.seg_len[ms],
                self.seg_n[ms], self.seg_inter[ms], self.seg_aabb[ms],
            )
        else:
            sa, sdir, slen, sn, sinter, saabb = (
                self.seg_a, self.seg_dir, self.seg_len, self.seg_n, self.seg_inter, self.seg_aabb
            )
        if self.cir_c.shape[0] > 0:
            mc = (
                (self.cir_c[:, 0] + self.cir_r >= min_x)
                & (self.cir_c[:, 0] - self.cir_r <= max_x)
                & (self.cir_c[:, 1] + self.cir_r >= min_y)
                & (self.cir_c[:, 1] - self.cir_r <= max_y)
            )
            cc, cr, ci = self.cir_c[mc], self.cir_r[mc], self.cir_inter[mc]
        else:
            cc, cr, ci = self.cir_c, self.cir_r, self.cir_inter
        return ArenaWalls(sa, sdir, slen, sn, sinter, saabb, cc, cr, ci)

    def circle_cast(
        self,
        ox: np.ndarray,
        oy: np.ndarray,
        dx: np.ndarray,
        dy: np.ndarray,
        max_dist: np.ndarray,
        radius: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized swept circle cast for K rays against all arena segments and circles.

        Matches `sim_core/src/geom.rs::circle_cast_shape` with `start_in_colliders = false`.
        Returns: (hit_mask, hit_dist, hit_nx, hit_ny, hit_interactive), each shape (K,).
        """
        K = ox.shape[0]
        best_t = np.full(K, np.inf, dtype=np.float32)
        best_nx = np.zeros(K, dtype=np.float32)
        best_ny = np.zeros(K, dtype=np.float32)
        best_inter = np.zeros(K, dtype=bool)
        if K == 0:
            return np.zeros(0, dtype=bool), best_t, best_nx, best_ny, best_inter

        r = float(radius)
        eps = 1e-4

        # Swept ray bounding box per query for fast rejection
        ex = ox + dx * max_dist
        ey = oy + dy * max_dist
        q_min_x = np.minimum(ox, ex) - (r + 1e-3)
        q_max_x = np.maximum(ox, ex) + (r + 1e-3)
        q_min_y = np.minimum(oy, ey) - (r + 1e-3)
        q_max_y = np.maximum(oy, ey) + (r + 1e-3)

        # --- 1. Segment faces (both sides +/- normal)
        if self.seg_a.shape[0] > 0:
            if K == 1:
                cand = (
                    (self.seg_aabb[:, 1] >= q_min_x[0])
                    & (self.seg_aabb[:, 0] <= q_max_x[0])
                    & (self.seg_aabb[:, 3] >= q_min_y[0])
                    & (self.seg_aabb[:, 2] <= q_max_y[0])
                )
                si = np.nonzero(cand)[0]
                if si.size > 0:
                    sa = self.seg_a[si]
                    sn = self.seg_n[si]
                    base_sd = (ox[0] - sa[:, 0]) * sn[:, 0] + (oy[0] - sa[:, 1]) * sn[:, 1]
                    base_den = dx[0] * sn[:, 0] + dy[0] * sn[:, 1]
                    sign = np.where(base_sd >= 0.0, 1.0, -1.0).astype(np.float32)
                    sd = base_sd * sign
                    den = base_den * sign
                    valid = (sd >= r - eps) & (den < -1e-6)
                    if valid.any():
                        si_v = si[valid]
                        t = np.maximum((r - sd[valid]) / den[valid], 0.0)
                        in_r = t <= max_dist[0]
                        if in_r.any():
                            si_v = si_v[in_r]
                            t = t[in_r]
                            sign_v = sign[valid][in_r]
                            cx = ox[0] + dx[0] * t
                            cy = oy[0] + dy[0] * t
                            sa_v = self.seg_a[si_v]
                            sdir_v = self.seg_dir[si_v]
                            proj = (cx - sa_v[:, 0]) * sdir_v[:, 0] + (cy - sa_v[:, 1]) * sdir_v[:, 1]
                            hit = (proj >= 0.0) & (proj <= self.seg_len[si_v])
                            if hit.any():
                                ht = t[hit]
                                j = int(np.argmin(ht))
                                best_t[0] = ht[j]
                                s_id = int(si_v[hit][j])
                                sg = float(sign_v[hit][j])
                                best_nx[0] = self.seg_n[s_id, 0] * sg
                                best_ny[0] = self.seg_n[s_id, 1] * sg
                                best_inter[0] = bool(self.seg_inter[s_id])
            else:
                g_min_x, g_max_x = float(q_min_x.min()), float(q_max_x.max())
                g_min_y, g_max_y = float(q_min_y.min()), float(q_max_y.max())
                cand = (
                    (self.seg_aabb[:, 1] >= g_min_x)
                    & (self.seg_aabb[:, 0] <= g_max_x)
                    & (self.seg_aabb[:, 3] >= g_min_y)
                    & (self.seg_aabb[:, 2] <= g_max_y)
                )
                if cand.any():
                    sa = self.seg_a[cand]
                    sdir = self.seg_dir[cand]
                    slen = self.seg_len[cand]
                    sn = self.seg_n[cand]
                    sinter = self.seg_inter[cand]
                    saabb = self.seg_aabb[cand]

                    pair_ok = (
                        (saabb[None, :, 1] >= q_min_x[:, None])
                        & (saabb[None, :, 0] <= q_max_x[:, None])
                        & (saabb[None, :, 3] >= q_min_y[:, None])
                        & (saabb[None, :, 2] <= q_max_y[:, None])
                    )
                    ki, si = np.nonzero(pair_ok)
                    if ki.size > 0:
                        snx = sn[si, 0]
                        sny = sn[si, 1]
                        base_sd = (ox[ki] - sa[si, 0]) * snx + (oy[ki] - sa[si, 1]) * sny
                        base_den = dx[ki] * snx + dy[ki] * sny
                        sign = np.where(base_sd >= 0.0, 1.0, -1.0).astype(np.float32)
                        sd = base_sd * sign
                        den = base_den * sign
                        valid = (sd >= r - eps) & (den < -1e-6)
                        if valid.any():
                            ki_v = ki[valid]
                            si_v = si[valid]
                            t = np.maximum((r - sd[valid]) / den[valid], 0.0)
                            in_r = t <= max_dist[ki_v]
                            if in_r.any():
                                ki_v = ki_v[in_r]
                                si_v = si_v[in_r]
                                t = t[in_r]
                                sign_v = sign[valid][in_r]
                                cx = ox[ki_v] + dx[ki_v] * t
                                cy = oy[ki_v] + dy[ki_v] * t
                                proj = (cx - sa[si_v, 0]) * sdir[si_v, 0] + (cy - sa[si_v, 1]) * sdir[si_v, 1]
                                hit = (proj >= 0.0) & (proj <= slen[si_v])
                                if hit.any():
                                    hk = ki_v[hit]
                                    hs = si_v[hit]
                                    ht = t[hit]
                                    hsign = sign_v[hit]
                                    order = np.argsort(-ht)
                                    hk, hs, ht, hsign = hk[order], hs[order], ht[order], hsign[order]
                                    best_t[hk] = ht
                                    best_nx[hk] = sn[hs, 0] * hsign
                                    best_ny[hk] = sn[hs, 1] * hsign
                                    best_inter[hk] = sinter[hs]

        # --- 2. Circles & segment endpoints
        if self.cir_c.shape[0] > 0:
            cc_all = self.cir_c
            cr_all = self.cir_r
            if K == 1:
                cand_c = (
                    (cc_all[:, 0] + cr_all >= q_min_x[0])
                    & (cc_all[:, 0] - cr_all <= q_max_x[0])
                    & (cc_all[:, 1] + cr_all >= q_min_y[0])
                    & (cc_all[:, 1] - cr_all <= q_max_y[0])
                )
                ci_idx = np.nonzero(cand_c)[0]
                if ci_idx.size > 0:
                    cc = cc_all[ci_idx]
                    cr = cr_all[ci_idx]
                    r_sum = r + cr
                    r_sum_sq = r_sum * r_sum
                    inner_sq = np.maximum(r_sum - eps, 0.0) ** 2
                    ocx = ox[0] - cc[:, 0]
                    ocy = oy[0] - cc[:, 1]
                    oc_sq = ocx * ocx + ocy * ocy
                    b = ocx * dx[0] + ocy * dy[0]
                    app = (oc_sq >= inner_sq) & (b < 0.0)
                    if app.any():
                        ci_a = ci_idx[app]
                        oc_sq_a = oc_sq[app]
                        r_sum_sq_a = r_sum_sq[app]
                        b_a = b[app]
                        flush = oc_sq_a <= r_sum_sq_a
                        disc = b_a * b_a - (oc_sq_a - r_sum_sq_a)
                        ok = flush | (disc >= 0.0)
                        if ok.any():
                            ci_o = ci_a[ok]
                            t_c = np.where(flush[ok], 0.0, -b_a[ok] - np.sqrt(np.maximum(disc[ok], 0.0)))
                            hit_c = (t_c >= 0.0) & (t_c <= min(float(max_dist[0]), float(best_t[0])))
                            if hit_c.any():
                                ht = t_c[hit_c]
                                j = int(np.argmin(ht))
                                tj = float(ht[j])
                                if tj < best_t[0]:
                                    c_id = int(ci_o[hit_c][j])
                                    best_t[0] = tj
                                    ndx = float(ox[0] + dx[0] * tj - cc_all[c_id, 0])
                                    ndy = float(oy[0] + dy[0] * tj - cc_all[c_id, 1])
                                    nlen = math.hypot(ndx, ndy)
                                    best_nx[0] = ndx / nlen if nlen > 1e-6 else -float(dx[0])
                                    best_ny[0] = ndy / nlen if nlen > 1e-6 else -float(dy[0])
                                    best_inter[0] = bool(self.cir_inter[c_id])
            else:
                g_min_x, g_max_x = float(q_min_x.min()), float(q_max_x.max())
                g_min_y, g_max_y = float(q_min_y.min()), float(q_max_y.max())
                cand_c = (
                    (cc_all[:, 0] + cr_all >= g_min_x)
                    & (cc_all[:, 0] - cr_all <= g_max_x)
                    & (cc_all[:, 1] + cr_all >= g_min_y)
                    & (cc_all[:, 1] - cr_all <= g_max_y)
                )
                if cand_c.any():
                    cc = cc_all[cand_c]
                    cr = cr_all[cand_c]
                    ci = self.cir_inter[cand_c]

                    pair_c = (
                        (cc[None, :, 0] + cr[None, :] >= q_min_x[:, None])
                        & (cc[None, :, 0] - cr[None, :] <= q_max_x[:, None])
                        & (cc[None, :, 1] + cr[None, :] >= q_min_y[:, None])
                        & (cc[None, :, 1] - cr[None, :] <= q_max_y[:, None])
                    )
                    ki, ci_idx = np.nonzero(pair_c)
                    if ki.size > 0:
                        r_sum = r + cr[ci_idx]
                        r_sum_sq = r_sum * r_sum
                        inner_sq = np.maximum(r_sum - eps, 0.0) ** 2
                        ocx = ox[ki] - cc[ci_idx, 0]
                        ocy = oy[ki] - cc[ci_idx, 1]
                        oc_sq = ocx * ocx + ocy * ocy
                        b = ocx * dx[ki] + ocy * dy[ki]
                        approaching = (oc_sq >= inner_sq) & (b < 0.0)
                        if approaching.any():
                            ki_a = ki[approaching]
                            ci_a = ci_idx[approaching]
                            oc_sq_a = oc_sq[approaching]
                            r_sum_sq_a = r_sum_sq[approaching]
                            b_a = b[approaching]
                            flush = oc_sq_a <= r_sum_sq_a
                            disc = b_a * b_a - (oc_sq_a - r_sum_sq_a)
                            ok = flush | (disc >= 0.0)
                            if ok.any():
                                ki_o = ki_a[ok]
                                ci_o = ci_a[ok]
                                t_c = np.where(flush[ok], 0.0, -b_a[ok] - np.sqrt(np.maximum(disc[ok], 0.0)))
                                hit_c = (t_c >= 0.0) & (t_c <= np.minimum(max_dist[ki_o], best_t[ki_o]))
                                if hit_c.any():
                                    hk = ki_o[hit_c]
                                    hc = ci_o[hit_c]
                                    ht = t_c[hit_c]
                                    order = np.argsort(-ht)
                                    hk, hc, ht = hk[order], hc[order], ht[order]
                                    cent_x = ox[hk] + dx[hk] * ht
                                    cent_y = oy[hk] + dy[hk] * ht
                                    ndx = cent_x - cc[hc, 0]
                                    ndy = cent_y - cc[hc, 1]
                                    nlen = np.hypot(ndx, ndy)
                                    best_t[hk] = ht
                                    best_nx[hk] = np.where(nlen > 1e-6, ndx / np.maximum(nlen, 1e-6), -dx[hk])
                                    best_ny[hk] = np.where(nlen > 1e-6, ndy / np.maximum(nlen, 1e-6), -dy[hk])
                                    best_inter[hk] = ci[hc]

        hit_mask = np.isfinite(best_t)
        return hit_mask, best_t, best_nx, best_ny, best_inter


def _segment_closest_approach(
    p0: np.ndarray,
    p1: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest approach of linear segment p0->p1 (over [t0, t1]) to target.

    Inputs: p0, p1, target (K, 2); t0, t1 (K,).
    Returns: (t_ca (K,), miss_dist (K,), pos_ca (K, 2)).
    """
    seg = p1 - p0
    seg_sq = (seg * seg).sum(axis=-1)
    rel = target - p0
    alpha = np.where(seg_sq > 1e-10, np.clip((rel * seg).sum(axis=-1) / np.maximum(seg_sq, 1e-10), 0.0, 1.0), 0.0)
    pos_ca = p0 + seg * alpha[:, None]
    miss = np.linalg.norm(pos_ca - target, axis=-1)
    t_ca = t0 + (t1 - t0) * alpha
    return t_ca, miss, pos_ca


class _WallStack:
    """All arenas' walls padded into (A, S, ...) / (A, C, ...) arrays so one cast serves every arena (D40)."""

    def __init__(self, walls: list[ArenaWalls]) -> None:
        A = len(walls)
        S = max(1, max(w.seg_a.shape[0] for w in walls))
        C = max(1, max(w.cir_c.shape[0] for w in walls))
        f = np.float32
        self.seg_a = np.zeros((A, S, 2), f)
        self.seg_dir = np.zeros((A, S, 2), f)
        self.seg_len = np.zeros((A, S), f)
        self.seg_n = np.zeros((A, S, 2), f)
        self.seg_inter = np.zeros((A, S), bool)
        self.seg_aabb = np.tile(np.array([1e9, -1e9, 1e9, -1e9], f), (A, S, 1))  # pad never overlaps
        self.cir_c = np.full((A, C, 2), 1e9, f)
        self.cir_r = np.zeros((A, C), f)
        self.cir_inter = np.zeros((A, C), bool)
        for i, w in enumerate(walls):
            n = w.seg_a.shape[0]
            self.seg_a[i, :n] = w.seg_a
            self.seg_dir[i, :n] = w.seg_dir
            self.seg_len[i, :n] = w.seg_len
            self.seg_n[i, :n] = w.seg_n
            self.seg_inter[i, :n] = w.seg_inter
            self.seg_aabb[i, :n] = w.seg_aabb
            m = w.cir_c.shape[0]
            self.cir_c[i, :m] = w.cir_c
            self.cir_r[i, :m] = w.cir_r
            self.cir_inter[i, :m] = w.cir_inter


_STACKS: dict[int, tuple[list, _WallStack]] = {}


def _get_stack(walls: list[ArenaWalls]) -> _WallStack:
    hit = _STACKS.get(id(walls))
    if hit is None or hit[0] is not walls:
        hit = (walls, _WallStack(walls))
        _STACKS[id(walls)] = hit
    return hit[1]


def _stack_circle_cast(st: _WallStack, aids, ox, oy, dx, dy, max_dist, radius):
    """Same math as ArenaWalls.circle_cast (K>1 path), but each query uses its own arena's padded walls.
    Of walls that are equally near the last one counts: the sort is stable, or that would depend on the other queries (and on the processor)."""
    K = ox.shape[0]
    best_t = np.full(K, np.inf, dtype=np.float32)
    best_nx = np.zeros(K, dtype=np.float32)
    best_ny = np.zeros(K, dtype=np.float32)
    best_inter = np.zeros(K, dtype=bool)
    r = float(radius)
    eps = 1e-4
    ex = ox + dx * max_dist
    ey = oy + dy * max_dist
    q_min_x = np.minimum(ox, ex) - (r + 1e-3)
    q_max_x = np.maximum(ox, ex) + (r + 1e-3)
    q_min_y = np.minimum(oy, ey) - (r + 1e-3)
    q_max_y = np.maximum(oy, ey) + (r + 1e-3)

    ab = st.seg_aabb[aids]  # (K, S, 4)
    pair_ok = (
        (ab[:, :, 1] >= q_min_x[:, None]) & (ab[:, :, 0] <= q_max_x[:, None])
        & (ab[:, :, 3] >= q_min_y[:, None]) & (ab[:, :, 2] <= q_max_y[:, None])
    )
    ki, si = np.nonzero(pair_ok)
    if ki.size > 0:
        ai = aids[ki]
        sa = st.seg_a[ai, si]
        sn = st.seg_n[ai, si]
        base_sd = (ox[ki] - sa[:, 0]) * sn[:, 0] + (oy[ki] - sa[:, 1]) * sn[:, 1]
        base_den = dx[ki] * sn[:, 0] + dy[ki] * sn[:, 1]
        sign = np.where(base_sd >= 0.0, 1.0, -1.0).astype(np.float32)
        sd = base_sd * sign
        den = base_den * sign
        valid = (sd >= r - eps) & (den < -1e-6)
        if valid.any():
            v = np.nonzero(valid)[0]
            t = np.maximum((r - sd[v]) / den[v], 0.0)
            in_r = t <= max_dist[ki[v]]
            v, t = v[in_r], t[in_r]
            if v.size > 0:
                kv = ki[v]
                cx = ox[kv] + dx[kv] * t
                cy = oy[kv] + dy[kv] * t
                sdir = st.seg_dir[ai[v], si[v]]
                proj = (cx - sa[v, 0]) * sdir[:, 0] + (cy - sa[v, 1]) * sdir[:, 1]
                hit = (proj >= 0.0) & (proj <= st.seg_len[ai[v], si[v]])
                if hit.any():
                    hv, ht = v[hit], t[hit]
                    order = np.argsort(-ht, kind="stable")
                    hv, ht = hv[order], ht[order]
                    hk = ki[hv]
                    best_t[hk] = ht
                    best_nx[hk] = sn[hv, 0] * sign[hv]
                    best_ny[hk] = sn[hv, 1] * sign[hv]
                    best_inter[hk] = st.seg_inter[ai[hv], si[hv]]

    cc = st.cir_c[aids]  # (K, C, 2)
    cr = st.cir_r[aids]
    pair_c = (
        (cc[:, :, 0] + cr >= q_min_x[:, None]) & (cc[:, :, 0] - cr <= q_max_x[:, None])
        & (cc[:, :, 1] + cr >= q_min_y[:, None]) & (cc[:, :, 1] - cr <= q_max_y[:, None])
    )
    ki, cj = np.nonzero(pair_c)
    if ki.size > 0:
        c_xy = cc[ki, cj]
        r_sum = r + cr[ki, cj]
        r_sum_sq = r_sum * r_sum
        inner_sq = np.maximum(r_sum - eps, 0.0) ** 2
        ocx = ox[ki] - c_xy[:, 0]
        ocy = oy[ki] - c_xy[:, 1]
        oc_sq = ocx * ocx + ocy * ocy
        b = ocx * dx[ki] + ocy * dy[ki]
        app = (oc_sq >= inner_sq) & (b < 0.0)
        if app.any():
            a = np.nonzero(app)[0]
            flush = oc_sq[a] <= r_sum_sq[a]
            disc = b[a] * b[a] - (oc_sq[a] - r_sum_sq[a])
            ok = flush | (disc >= 0.0)
            a, flush, disc = a[ok], flush[ok], disc[ok]
            if a.size > 0:
                ka = ki[a]
                t_c = np.where(flush, 0.0, -b[a] - np.sqrt(np.maximum(disc, 0.0)))
                hit_c = (t_c >= 0.0) & (t_c <= np.minimum(max_dist[ka], best_t[ka]))
                if hit_c.any():
                    ha, ht = a[hit_c], t_c[hit_c]
                    order = np.argsort(-ht, kind="stable")
                    ha, ht = ha[order], ht[order]
                    hk = ki[ha]
                    ndx = ox[hk] + dx[hk] * ht - c_xy[ha, 0]
                    ndy = oy[hk] + dy[hk] * ht - c_xy[ha, 1]
                    nlen = np.hypot(ndx, ndy)
                    best_t[hk] = ht
                    best_nx[hk] = np.where(nlen > 1e-6, ndx / np.maximum(nlen, 1e-6), -dx[hk])
                    best_ny[hk] = np.where(nlen > 1e-6, ndy / np.maximum(nlen, 1e-6), -dy[hk])
                    best_inter[hk] = st.cir_inter[aids[hk], cj[ha]]
    return np.isfinite(best_t), best_t, best_nx, best_ny, best_inter


def _batch_circle_cast(
    walls: ArenaWalls | list[ArenaWalls],
    arena_ids: np.ndarray | None,
    ox: np.ndarray,
    oy: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    max_dist: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch circle_cast against either a single ArenaWalls or a list indexed by `arena_ids`."""
    if hasattr(walls, "cast"):  # D148: livemap.LiveMap, arena_ids = its rows
        return walls.cast(arena_ids, ox, oy, dx, dy, max_dist, radius)
    if isinstance(walls, ArenaWalls) or arena_ids is None:
        w = walls if isinstance(walls, ArenaWalls) else walls[0]
        return w.circle_cast(ox, oy, dx, dy, max_dist, radius)
    if ox.shape[0] == 0:
        z = np.zeros(0, dtype=np.float32)
        return np.zeros(0, dtype=bool), z, z, z, np.zeros(0, dtype=bool)
    if ox.shape[0] > _STACK_MAX_K:  # dense (K, S) gather loses to the per-arena loop for huge batches
        return _batch_circle_cast_loop(walls, arena_ids, ox, oy, dx, dy, max_dist, radius)
    return _stack_circle_cast(_get_stack(walls), np.asarray(arena_ids, dtype=np.int64), ox, oy, dx, dy, max_dist, radius)


_STACK_MAX_K = 1200


def _batch_circle_cast_loop(
    walls: ArenaWalls | list[ArenaWalls],
    arena_ids: np.ndarray | None,
    ox: np.ndarray,
    oy: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    max_dist: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch circle_cast against either a single ArenaWalls or a list indexed by `arena_ids`."""
    if isinstance(walls, ArenaWalls) or arena_ids is None:
        w = walls if isinstance(walls, ArenaWalls) else walls[0]
        return w.circle_cast(ox, oy, dx, dy, max_dist, radius)

    K = ox.shape[0]
    hit = np.zeros(K, dtype=bool)
    dist = np.full(K, np.inf, dtype=np.float32)
    nx = np.zeros(K, dtype=np.float32)
    ny = np.zeros(K, dtype=np.float32)
    inter = np.zeros(K, dtype=bool)
    if K == 0:
        return hit, dist, nx, ny, inter

    order = np.argsort(arena_ids, kind="mergesort")
    a_sorted = arena_ids[order]
    splits = np.flatnonzero(a_sorted[1:] != a_sorted[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [K]))
    for s, e in zip(starts, ends):
        idx = order[s:e]
        ai = int(a_sorted[s])
        h, d, x, y, it = walls[ai].circle_cast(ox[idx], oy[idx], dx[idx], dy[idx], max_dist[idx], radius)
        hit[idx] = h
        dist[idx] = d
        nx[idx] = x
        ny[idx] = y
        inter[idx] = it
    return hit, dist, nx, ny, inter


def rollout_discs(
    pos: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    returning: np.ndarray,
    owner_pos: np.ndarray,
    has_owner: np.ndarray,
    target_pos: np.ndarray,
    walls: ArenaWalls | list[ArenaWalls],
    horizon_ticks: int = DISC_HORIZON_TICKS,
    return_traj: bool = False,
    arena_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Roll out K flying discs in ONE arena for `horizon_ticks` (default 30 ticks = 0.50 s).

    All positions/velocities are in arena units (pd, pd/s); `acc` is per-tick dv (pd/s per tick),
    as reported by obs v2 (`obs_acc * B_VEL`).

    Returns:
      feats: (K, DISC_PHYS_W) float32:
        [t_ca_norm, miss_dist_norm, will_hit_me, wall_hit, t_wall_norm,
         post_bounce_threat, ca_rel_x, ca_rel_y]
        (where ca_rel_x/y are in arena units relative to target_pos; caller normalizes by arena wh)
      traj: optional (K, horizon_ticks + 1, 2) float32 world positions if return_traj=True.
    """
    K = pos.shape[0]
    feats = np.zeros((K, DISC_PHYS_W), dtype=np.float32)
    feats[:, 0] = 1.0  # default t_ca_norm = 1.0 (no imminent threat)
    feats[:, 1] = 2.0  # default miss_dist_norm = 2.0 (far)
    feats[:, 4] = 1.0  # default t_wall_norm = 1.0 (no wall hit)
    traj = np.zeros((K, horizon_ticks + 1, 2), dtype=np.float32) if return_traj else None
    if K == 0:
        return feats, traj

    H = int(horizon_ticks)
    horizon_s = H * DT
    p0 = pos.astype(np.float32, copy=False)
    v0 = vel.astype(np.float32, copy=False)
    a0 = acc.astype(np.float32, copy=False)
    tgt = target_pos.astype(np.float32, copy=False)
    ret_mask = np.asarray(returning, dtype=bool) & np.asarray(has_owner, dtype=bool)

    if traj is not None:
        traj[:, 0] = p0

    # --- A. Non-returning discs (Throwing / Free): exact analytical arc-length + 1-bounce wall cast
    lin_idx = np.nonzero(~ret_mask)[0]
    if lin_idx.size > 0:
        lp = p0[lin_idx]
        lv = v0[lin_idx]
        la = a0[lin_idx]
        ltgt = tgt[lin_idx]
        Kl = lin_idx.size

        spd0 = np.hypot(lv[:, 0], lv[:, 1])
        u = lv / np.maximum(spd0[:, None], 1e-6)  # (Kl, 2)

        # Distinguish Throwing (pinned at speed_limit or thrusting forward, dv_long >= -0.25 & spd > 15)
        # from Freeform coasting (decelerating under drag: dv_long ~= (DM - 1) * spd < -0.25).
        dv_long_obs = (la * u).sum(axis=-1)
        is_throwing = (dv_long_obs >= -0.25) & (spd0 > 15.0)

        # ZERO-LOOP LUT lookup for BOTH Throwing and Freeform!
        fv_lut = _FREE_V_LUT[: H + 1]
        fs_lut = _FREE_S_LUT[: H + 1]
        tv_lut = _THROW_V_LUT[: H + 1]
        ts_lut = _THROW_S_LUT[: H + 1]
        v_lut = np.where(is_throwing[:, None], tv_lut[None, :], fv_lut[None, :])
        s_lut = np.where(is_throwing[:, None], ts_lut[None, :], fs_lut[None, :])
        v_tab = spd0[:, None] * v_lut
        s_tab = spd0[:, None] * s_lut

        max_dist = s_tab[:, H]
        lin_aids = arena_ids[lin_idx] if arena_ids is not None else None
        hit_w, hit_d, hit_nx, hit_ny, hit_inter = _batch_circle_cast(
            walls, lin_aids, lp[:, 0], lp[:, 1], u[:, 0], u[:, 1], max_dist, DISC_CAST_R
        )

        # Pre-bounce endpoint: either wall hit point or end of horizon
        pre_dist = np.where(hit_w, np.maximum(hit_d - DISC_WALL_STALL_EPS, 0.0), max_dist)
        p_pre_end = lp + u * pre_dist[:, None]

        # Find exact hit tick (fractional) by searching s_tab
        hit_k = np.full(Kl, H, dtype=np.int32)
        t_wall = np.full(Kl, horizon_s, dtype=np.float32)
        v_at_hit = v_tab[:, H].copy()
        if hit_w.any():
            for i in np.nonzero(hit_w)[0]:
                d_i = float(hit_d[i])
                k_i = int(np.searchsorted(s_tab[i], d_i, side="right")) - 1
                k_i = min(max(k_i, 0), H - 1)
                ds = max(float(s_tab[i, k_i + 1] - s_tab[i, k_i]), 1e-6)
                frac = min(max((d_i - float(s_tab[i, k_i])) / ds, 0.0), 1.0)
                hit_k[i] = k_i + 1
                t_wall[i] = (k_i + frac) * DT
                v_at_hit[i] = float(v_tab[i, k_i] + frac * (v_tab[i, k_i + 1] - v_tab[i, k_i]))

        # Closest approach on pre-bounce segment (approximating speed-weighted time via arc-length)
        t_pre_end = np.where(hit_w, t_wall, horizon_s)
        t_ca_pre, miss_pre, pos_ca_pre = _segment_closest_approach(
            lp, p_pre_end, np.zeros(Kl, dtype=np.float32), t_pre_end, ltgt
        )
        # Check whether disc is still lethal at t_ca_pre
        k_ca_pre = np.clip(np.rint(t_ca_pre / DT).astype(np.int32), 0, H)
        pre_lethal = v_tab[np.arange(Kl), k_ca_pre] > DISC_DROP_SPD

        # Fill trajectory for non-bouncing discs if requested
        if traj is not None:
            for k in range(1, H + 1):
                sk = np.minimum(s_tab[:, k], pre_dist)
                traj[lin_idx, k] = lp + u * sk[:, None]

        best_t_ca = t_ca_pre.copy()
        best_miss = np.where(pre_lethal, miss_pre, 10.0)
        best_pos_ca = pos_ca_pre.copy()
        best_lethal = pre_lethal.copy()
        post_threat = np.zeros(Kl, dtype=bool)

        # --- Post-bounce rollout for discs that hit a wall within horizon
        if hit_w.any():
            bi = np.nonzero(hit_w)[0]
            Kb = bi.size
            p_b0 = lp[bi] + u[bi] * np.maximum(hit_d[bi] - DISC_WALL_STALL_EPS, 0.0)[:, None]
            # Exact sim_core interactive wall damping + reflection
            v_imp = u[bi] * v_at_hit[bi, None]
            inter_damp = hit_inter[bi] & (v_at_hit[bi] > INTERACTIVE_DAMP_SPD)
            v_imp = np.where(inter_damp[:, None], v_imp * 0.8, v_imp)
            n_b = np.stack([hit_nx[bi], hit_ny[bi]], axis=-1)
            dot_vn = (v_imp * n_b).sum(axis=-1, keepdims=True)
            v_refl = (v_imp - 2.0 * dot_vn * n_b) * DISC_RESTITUTION
            spd_b0 = np.linalg.norm(v_refl, axis=-1)
            u_b = v_refl / np.maximum(spd_b0[:, None], 1e-6)

            # Post-bounce speed curve: ZERO-LOOP LUT lookup for BOTH Throwing and Freeform!
            rem_ticks = np.maximum(H - hit_k[bi], 0)
            b_throwing = is_throwing[bi]
            # Scale Throwing post-bounce by pre-impact speed (since _POST_THROW starts at 0.8 * 1.0)
            b_scale = np.where(b_throwing, v_at_hit[bi], spd_b0)
            pv_lut = np.where(b_throwing[:, None], _POST_THROW_V_LUT[: H + 1][None, :], _POST_FREE_V_LUT[: H + 1][None, :])
            ps_lut = np.where(b_throwing[:, None], _POST_THROW_S_LUT[: H + 1][None, :], _POST_FREE_S_LUT[: H + 1][None, :])
            v_post_tab = b_scale[:, None] * pv_lut
            s_post_tab = b_scale[:, None] * ps_lut

            post_max_d = s_post_tab[np.arange(Kb), rem_ticks]
            post_aids = lin_aids[bi] if lin_aids is not None else None
            hit_w2, hit_d2, _, _, _ = _batch_circle_cast(
                walls, post_aids, p_b0[:, 0], p_b0[:, 1], u_b[:, 0], u_b[:, 1], post_max_d, DISC_CAST_R
            )
            post_dist = np.where(hit_w2, np.maximum(hit_d2 - DISC_WALL_STALL_EPS, 0.0), post_max_d)
            p_post_end = p_b0 + u_b * post_dist[:, None]

            t_post_start = t_wall[bi]
            t_post_end = np.full(Kb, horizon_s, dtype=np.float32)
            t_ca_post, miss_post, pos_ca_post = _segment_closest_approach(
                p_b0, p_post_end, t_post_start, t_post_end, ltgt[bi]
            )
            k_post_ca = np.clip(np.rint((t_ca_post - t_post_start) / DT).astype(np.int32), 0, H)
            post_lethal = v_post_tab[np.arange(Kb), k_post_ca] > DISC_DROP_SPD

            # Overwrite trajectory after wall hit if requested
            if traj is not None:
                for j_loc, i_lin in enumerate(bi):
                    k0 = int(hit_k[i_lin])
                    g_idx = int(lin_idx[i_lin])
                    for k in range(k0, H + 1):
                        dk = min(k - k0, H)
                        sd_k = min(float(s_post_tab[j_loc, dk]), float(post_dist[j_loc]))
                        traj[g_idx, k] = p_b0[j_loc] + u_b[j_loc] * sd_k

            post_is_closer = post_lethal & (miss_post < best_miss[bi])
            post_threat[bi] = post_lethal & (miss_post < 2.0)
            best_miss[bi] = np.where(post_is_closer, miss_post, best_miss[bi])
            best_t_ca[bi] = np.where(post_is_closer, t_ca_post, best_t_ca[bi])
            best_pos_ca[bi] = np.where(post_is_closer[:, None], pos_ca_post, best_pos_ca[bi])
            best_lethal[bi] = best_lethal[bi] | post_lethal

        will_hit = best_lethal & (best_miss < DISC_HIT_MARGIN)
        feats[lin_idx, 0] = np.clip(best_t_ca / horizon_s, 0.0, 1.0)
        feats[lin_idx, 1] = np.clip(best_miss / 5.0, 0.0, 2.0)
        feats[lin_idx, 2] = will_hit.astype(np.float32)
        feats[lin_idx, 3] = hit_w.astype(np.float32)
        feats[lin_idx, 4] = np.clip(t_wall / horizon_s, 0.0, 1.0)
        feats[lin_idx, 5] = post_threat.astype(np.float32)
        feats[lin_idx, 6:8] = best_pos_ca - ltgt

    # --- B. Returning discs: multi-tick steering rollout toward owner_pos + chord wall checks
    ret_idx = np.nonzero(ret_mask)[0]
    if ret_idx.size > 0:
        Kr = ret_idx.size
        rp = p0[ret_idx].copy()
        rv = v0[ret_idx].copy()
        ra = a0[ret_idx]
        op = owner_pos[ret_idx].astype(np.float32, copy=False)
        rtgt = tgt[ret_idx]
        spd_cap = np.maximum(np.linalg.norm(rv, axis=-1), DISC_BASE_SPEED_LIMIT)
        dv_ret_max = DISC_BASE_THROW_FORCE * (1.0 / DISC_MASS) * DT

        # Infer current EaseIn return_timer from obs v2 acceleration along to_owner:
        #   sim_core: f = base_throw_force * (1 - cos(pi/2 * return_timer / dur)), dur ~= 0.35 s
        ret_dur = 0.35
        to_o0 = op - rp
        to_u0 = to_o0 / np.maximum(np.linalg.norm(to_o0, axis=-1, keepdims=True), 1e-5)
        dv_ext_o = ((ra - (DISC_DM - 1.0) * rv) * to_u0).sum(axis=-1)
        ease0 = np.clip(dv_ext_o / max(dv_ret_max, 1e-6), 0.0, 1.0)
        ret_timer = (ret_dur * (2.0 / math.pi) * np.arccos(1.0 - ease0)).astype(np.float32)

        best_miss = np.linalg.norm(rp - rtgt, axis=-1)
        best_t_ca = np.zeros(Kr, dtype=np.float32)
        best_pos_ca = rp.copy()
        best_lethal = np.linalg.norm(rv, axis=-1) > DISC_DROP_SPD
        hit_wall_r = np.zeros(Kr, dtype=bool)
        t_wall_r = np.full(Kr, horizon_s, dtype=np.float32)
        post_threat_r = np.zeros(Kr, dtype=bool)
        in_free = np.zeros(Kr, dtype=bool)
        fs_r = np.zeros(Kr, dtype=np.float32)

        ret_aids = arena_ids[ret_idx] if arena_ids is not None else None
        # When running single-arena (submission/tests), crop walls to local AABB once for speed
        if isinstance(walls, ArenaWalls):
            pad_r = 4.0
            local_walls: ArenaWalls | list[ArenaWalls] = walls.crop_aabb(
                float(min(rp[:, 0].min(), op[:, 0].min()) - pad_r),
                float(max(rp[:, 0].max(), op[:, 0].max()) + pad_r),
                float(min(rp[:, 1].min(), op[:, 1].min()) - pad_r),
                float(max(rp[:, 1].max(), op[:, 1].max()) + pad_r),
            )
            has_local_walls = (local_walls.seg_a.shape[0] > 0) or (local_walls.cir_c.shape[0] > 0)
        else:
            local_walls = walls
            has_local_walls = True

        # Check walls on 15-tick chords (2 casts total) when batching training, 6-tick chords when traj requested
        chord_start = rp.copy()
        step_ticks = 1 if return_traj else 3
        CHORD = 6 if return_traj else 15
        dt_s = DT * step_ticks
        dm_s = DISC_DM ** step_ticks
        dv_ret_s = dv_ret_max * step_ticks
        free_decay_s = ((1.0 - FREE_LERP_T) ** (2 * step_ticks))
        for k in range(step_ticks, H + 1, step_ticks):
            to_o = op - rp
            to_d = np.hypot(to_o[:, 0], to_o[:, 1])
            inv_td = 1.0 / np.maximum(to_d, 1e-5)
            u_ret = np.minimum(ret_timer / ret_dur, 1.0)
            ease_ret = 1.0 - np.cos(0.5 * math.pi * u_ret)
            ret_timer = np.minimum(ret_timer + dt_s, ret_dur)
            dv_r = (dv_ret_s * ease_ret * inv_td).astype(np.float32)

            if in_free.any():
                fs_r *= free_decay_s
                v_mag = np.hypot(rv[:, 0], rv[:, 1])
                inv_vm = 1.0 / np.maximum(v_mag, 1e-5)
                dv_f = fs_r * (1.0 / DISC_MASS) * dt_s * inv_vm
                rv[:, 0] = np.where(in_free, rv[:, 0] + rv[:, 0] * dv_f, rv[:, 0] + to_o[:, 0] * dv_r)
                rv[:, 1] = np.where(in_free, rv[:, 1] + rv[:, 1] * dv_f, rv[:, 1] + to_o[:, 1] * dv_r)
            else:
                rv[:, 0] += to_o[:, 0] * dv_r
                rv[:, 1] += to_o[:, 1] * dv_r

            rv *= dm_s
            vm = np.hypot(rv[:, 0], rv[:, 1])
            over = vm > spd_cap
            if over.any():
                sc = spd_cap[over] / vm[over]
                rv[over, 0] *= sc
                rv[over, 1] *= sc

            rp += rv * dt_s

            if has_local_walls and (k % CHORD == 0 or k >= H):
                cdx = rp[:, 0] - chord_start[:, 0]
                cdy = rp[:, 1] - chord_start[:, 1]
                clen = np.hypot(cdx, cdy)
                c_inv = 1.0 / np.maximum(clen, 1e-6)
                hw, hd, hnx, hny, hinter = _batch_circle_cast(
                    local_walls, ret_aids, chord_start[:, 0], chord_start[:, 1], cdx * c_inv, cdy * c_inv, clen, DISC_CAST_R
                )
                if hw.any():
                    v_imp = rv[hw]
                    v_spd = np.hypot(v_imp[:, 0], v_imp[:, 1])
                    v_imp = np.where((hinter[hw] & (v_spd > INTERACTIVE_DAMP_SPD))[:, None], v_imp * 0.8, v_imp)
                    nb = np.stack([hnx[hw], hny[hw]], axis=-1)
                    dot_vn = (v_imp * nb).sum(axis=-1, keepdims=True)
                    v_refl = (v_imp - 2.0 * dot_vn * nb) * DISC_RESTITUTION
                    rp[hw, 0] = chord_start[hw, 0] + cdx[hw] * c_inv[hw] * np.maximum(hd[hw] - DISC_WALL_STALL_EPS, 0.0)
                    rp[hw, 1] = chord_start[hw, 1] + cdy[hw] * c_inv[hw] * np.maximum(hd[hw] - DISC_WALL_STALL_EPS, 0.0)
                    rv[hw] = v_refl
                    first_hit = hw & ~hit_wall_r
                    t_wall_r[first_hit] = k * DT
                    hit_wall_r |= hw
                    in_free |= hw
                    fs_r[hw] = np.hypot(v_refl[:, 0], v_refl[:, 1]) * DISC_RESTITUTION
                chord_start = rp.copy()

            if traj is not None:
                traj[ret_idx, k] = rp

            d_me = np.hypot(rp[:, 0] - rtgt[:, 0], rp[:, 1] - rtgt[:, 1])
            is_leth = vm > DISC_DROP_SPD
            closer = is_leth & (d_me < best_miss)
            if closer.any():
                best_miss = np.where(closer, d_me, best_miss)
                best_t_ca = np.where(closer, k * DT, best_t_ca)
                best_pos_ca = np.where(closer[:, None], rp, best_pos_ca)
                best_lethal |= closer
            post_threat_r |= hit_wall_r & is_leth & (d_me < 2.0)

        will_hit_r = best_lethal & (best_miss < DISC_HIT_MARGIN)
        feats[ret_idx, 0] = np.clip(best_t_ca / horizon_s, 0.0, 1.0)
        feats[ret_idx, 1] = np.clip(best_miss / 5.0, 0.0, 2.0)
        feats[ret_idx, 2] = will_hit_r.astype(np.float32)
        feats[ret_idx, 3] = hit_wall_r.astype(np.float32)
        feats[ret_idx, 4] = np.clip(t_wall_r / horizon_s, 0.0, 1.0)
        feats[ret_idx, 5] = post_threat_r.astype(np.float32)
        feats[ret_idx, 6:8] = best_pos_ca - rtgt

    return feats, traj


def rollout_dash(
    pos: np.ndarray,
    vel: np.ndarray,
    dash_elapsed_s: np.ndarray,
    target_pos: np.ndarray,
    walls: ArenaWalls | list[ArenaWalls],
    return_traj: bool = False,
    arena_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Predict the remaining path of K currently-dashing players in ONE arena.

    Inputs (arena units):
      pos, vel, target_pos: (K, 2)
      dash_elapsed_s: (K,) tracked time in dash (if <= 0, inferred from speed LUT)

    Returns:
      end_pos (K, 2), t_rem (K,), t_ca (K,), miss_dist (K,), wall_hit (K,) bool,
      optional traj (K, DASH_HORIZON_TICKS + 1, 2).
    """
    K = pos.shape[0]
    end_pos = pos.astype(np.float32, copy=True)
    t_rem = np.zeros(K, dtype=np.float32)
    t_ca = np.zeros(K, dtype=np.float32)
    miss_dist = np.linalg.norm(pos - target_pos, axis=-1).astype(np.float32)
    wall_hit = np.zeros(K, dtype=bool)
    traj = np.zeros((K, DASH_HORIZON_TICKS + 1, 2), dtype=np.float32) if return_traj else None
    if K == 0:
        return end_pos, t_rem, t_ca, miss_dist, wall_hit, traj

    p = pos.astype(np.float32, copy=True)
    v = vel.astype(np.float32, copy=True)
    tgt = target_pos.astype(np.float32, copy=False)
    spd = np.hypot(v[:, 0], v[:, 1])
    d_dir = v / np.maximum(spd[:, None], 1e-6)

    # Infer dash_timer from speed LUT when elapsed tracker isn't available yet
    inferred_t = np.interp(-spd, -_DASH_LUT_V, _DASH_LUT_T).astype(np.float32)
    dash_t = np.where(dash_elapsed_s > 1e-4, np.clip(dash_elapsed_s, 0.0, DASH_DUR_S), inferred_t)
    t_rem = np.maximum(DASH_DUR_S - dash_t, 0.0)

    # Fast analytical remaining distance from precomputed LUT (0 loop!)
    if not return_traj:
        s_now = np.interp(dash_t, _DASH_LUT_T, _DASH_LUT_CUM_S[1:]).astype(np.float32)
        s_rem = np.maximum(_DASH_LUT_CUM_S[-1] - s_now, 0.0)
        # 1 single circle-cast for the entire remaining dash straight path!
        hw1, hd1, hnx1, hny1, _ = _batch_circle_cast(
            walls, arena_ids, p[:, 0], p[:, 1], d_dir[:, 0], d_dir[:, 1], s_rem, PLAYER_R
        )
        wall_hit = hw1.copy()
        p_contact = p + d_dir * np.where(hw1, np.maximum(hd1 - DASH_COLLIDE_EPS, 0.0), s_rem)[:, None]
        end_pos = p_contact.copy()

        # Closest approach along straight pre-wall segment
        t_seg1 = np.where(hw1, t_rem * np.clip(hd1 / np.maximum(s_rem, 1e-6), 0.0, 1.0), t_rem)
        best_t_ca, best_miss, _ = _segment_closest_approach(p, p_contact, np.zeros(K, np.float32), t_seg1, tgt)

        # For players that hit a wall: 1 slide cast along the wall tangent (handles corners too!)
        if hw1.any():
            hi = np.nonzero(hw1)[0]
            rem_d = np.maximum(s_rem[hi] - hd1[hi], 0.0)
            n_h = np.stack([hnx1[hi], hny1[hi]], axis=-1)
            dn = (d_dir[hi] * n_h).sum(axis=-1, keepdims=True)
            slide_vec = d_dir[hi] - dn * n_h
            slide_mag = np.hypot(slide_vec[:, 0], slide_vec[:, 1])
            slide_dist = rem_d * slide_mag
            can_slide = slide_dist > 1e-4
            if can_slide.any():
                si = hi[can_slide]
                su = slide_vec[can_slide] / slide_mag[can_slide, None]
                sd = slide_dist[can_slide]
                si_aids = arena_ids[si] if arena_ids is not None else None
                hw2, hd2, _, _, _ = _batch_circle_cast(
                    walls, si_aids, p_contact[si, 0], p_contact[si, 1], su[:, 0], su[:, 1], sd, PLAYER_R
                )
                actual_sd = np.where(hw2, np.maximum(hd2 - DASH_COLLIDE_EPS, 0.0), sd)
                end_pos[si] = p_contact[si] + su * actual_sd[:, None]
                t_ca2, miss2, _ = _segment_closest_approach(
                    p_contact[si], end_pos[si], t_seg1[si], t_rem[si], tgt[si]
                )
                closer = miss2 < best_miss[si]
                best_miss[si] = np.where(closer, miss2, best_miss[si])
                best_t_ca[si] = np.where(closer, t_ca2, best_t_ca[si])
        return end_pos, t_rem, best_t_ca, best_miss, wall_hit, None

    if traj is not None:
        traj[:, 0] = p

    best_miss = np.hypot(p[:, 0] - tgt[:, 0], p[:, 1] - tgt[:, 1])
    best_t_ca = np.zeros(K, dtype=np.float32)

    pre_hit, _, _, _, _ = walls.circle_cast(
        p[:, 0], p[:, 1], d_dir[:, 0], d_dir[:, 1], np.full(K, 7.5, dtype=np.float32), PLAYER_R
    )
    local_w = None
    if pre_hit.any():
        ph = p[pre_hit]
        local_w = walls.crop_aabb(
            float(ph[:, 0].min() - 8.0),
            float(ph[:, 0].max() + 8.0),
            float(ph[:, 1].min() - 8.0),
            float(ph[:, 1].max() + 8.0),
        )

    for k in range(1, DASH_HORIZON_TICKS + 1):
        active = dash_t < DASH_DUR_S
        if active.any():
            u = np.clip(dash_t[active] / DASH_DUR_S, 0.0, 1.0)
            ease_in = 1.0 - np.cos(0.5 * math.pi * u)
            amt = DASH_FORCE * (1.0 - ease_in)
            v[active] += d_dir[active] * (amt[:, None] * DT)
            dash_t[active] += DT

        v *= PLAYER_DM
        cap = np.where(active, DASH_SPEED_CAP, ACTOR_SPEED_LIMIT)
        vm = np.hypot(v[:, 0], v[:, 1])
        sc = np.where(vm > cap, cap / np.maximum(vm, 1e-6), 1.0)
        v *= sc[:, None]

        step_len = np.hypot(v[:, 0], v[:, 1]) * DT
        check_w = pre_hit & (step_len > 1e-6)
        if check_w.any() and local_w is not None:
            mi = np.nonzero(check_w)[0]
            su = v[mi] / np.maximum(np.hypot(v[mi, 0], v[mi, 1])[:, None], 1e-6)
            hw, hd, hnx, hny, _ = local_w.circle_cast(
                p[mi, 0], p[mi, 1], su[:, 0], su[:, 1], step_len[mi], PLAYER_R
            )
            if hw.any():
                hi = mi[hw]
                wall_hit[hi] = True
                n_h = np.stack([hnx[hw], hny[hw]], axis=-1)
                vn = (v[hi] * n_h).sum(axis=-1, keepdims=True)
                v_slide = v[hi] - vn * n_h - su[hw] * DASH_COLLIDE_EPS
                s_len = np.hypot(v_slide[:, 0], v_slide[:, 1]) * DT
                s_mov = s_len > 1e-6
                if s_mov.any():
                    smi = hi[s_mov]
                    su2 = v_slide[s_mov] / np.maximum(np.hypot(v_slide[s_mov, 0], v_slide[s_mov, 1])[:, None], 1e-6)
                    hw2, _, _, _, _ = local_w.circle_cast(
                        p[smi, 0], p[smi, 1], su2[:, 0], su2[:, 1], s_len[s_mov], PLAYER_R
                    )
                    if hw2.any():
                        v_slide_s = v_slide[s_mov]
                        v_slide_s[hw2] = 0.0
                        v_slide[s_mov] = v_slide_s
                v[hi] = v_slide
                p[hi] += v_slide * DT
            free_i = mi[~hw]
            if free_i.size > 0:
                p[free_i] += v[free_i] * DT
        no_w = ~check_w
        if no_w.any():
            p[no_w] += v[no_w] * DT

        if traj is not None:
            traj[:, k] = p

        d_me = np.hypot(p[:, 0] - tgt[:, 0], p[:, 1] - tgt[:, 1])
        closer = active & (d_me < best_miss)
        if closer.any():
            best_miss = np.where(closer, d_me, best_miss)
            best_t_ca = np.where(closer, k * DT, best_t_ca)
        end_pos = np.where(active[:, None], p, end_pos)

    return end_pos, t_rem, best_t_ca, best_miss, wall_hit, traj
