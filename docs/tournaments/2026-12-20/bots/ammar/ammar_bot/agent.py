"""Self-contained Boomerang Fu release/2026-12-20 Competition Bot (stdlib + NumPy only)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

OBS_DIM_V2: int = 277
FEAT_DIM_R20: int = 301
ACTION_DIM: int = 5
RAW_OUT_DIM: int = 6

MODE_MOVE_RELEASE: int = 0
MODE_CHARGE_RECALL: int = 1
MODE_DASH: int = 2
MODE_SLASH: int = 3

PLAYER_VEL_SCALE: float = 33.0277
DISC_VEL_SCALE: float = 38.4484
DASH_CD_TICKS: float = 34.0
SLASH_CD_TICKS: float = 40.0
ORBIT_PICKUP_R: float = 1.2392
ORBIT_SHIELD_R: float = 2.8480
ORBIT_CHARGE_R: float = 5.6961
ORBIT_CHARGE_TICKS: float = 60.0
ORBIT_SHIELD_TICKS: float = 120.0

_ZERO_OBS_INDICES = np.array(
    [14]
    + [15 + i * 16 + 15 for i in range(5)]
    + [95 + j * 12 + 8 for j in range(12)]
    + [95 + j * 12 + 11 for j in range(12)],
    dtype=np.int64,
)


def _sanitize_v2_obs(obs: np.ndarray) -> np.ndarray:
    arr = np.asarray(obs, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=20.0, neginf=-20.0)
    return np.clip(arr, -20.0, 20.0)


def _np_silu(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -20.0, 20.0)
    return x / (np.float32(1.0) + np.exp(-xc))


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -20.0, 20.0)
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-xc))


def _np_layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + np.float32(eps)) * w + b


class _Obs2Extractor:
    """Exact 277 -> 301 bridge-parity feature extractor matching comp2026/model_r20.py."""

    def __init__(self) -> None:
        self.arena_w: float = 24.0
        self.arena_h: float = 16.0
        self.arena_diag: float = math.hypot(self.arena_w, self.arena_h)
        self._out = np.zeros(FEAT_DIM_R20, dtype=np.float32)
        self.reset_state()

    def on_round_start(self, map_info: dict[str, Any] | None = None) -> None:
        if map_info is not None:
            size = map_info.get("size")
            if size is not None and len(size) >= 2:
                self.arena_w = max(1.0, float(size[0]))
                self.arena_h = max(1.0, float(size[1]))
            diag = map_info.get("diag")
            if diag is not None and float(diag) > 1.0:
                self.arena_diag = float(diag)
            else:
                self.arena_diag = math.hypot(self.arena_w, self.arena_h)
        self.reset_state()

    def reset_state(self) -> None:
        self.tick: int = 0
        self.initial_alive: float = 0.0
        self.prev_dashing: bool = False
        self.prev_slashing: bool = False
        self.prev_stunned: bool = False
        self.dash_cd: float = 0.0
        self.slash_cd: float = 0.0

        self.self_orbit_ticks: float = 0.0
        self.self_orbit_charged: bool = False
        self.self_has_shield: bool = False

        self.opp_orbit_ticks = np.zeros(6, dtype=np.float32)
        self.opp_orbit_charged = np.zeros(6, dtype=bool)
        self.opp_has_shield = np.zeros(6, dtype=bool)
        self.opp_prev_stunned = np.zeros(6, dtype=bool)

    def extract(self, raw_obs: np.ndarray) -> np.ndarray:
        obs = _sanitize_v2_obs(raw_obs).reshape(OBS_DIM_V2)
        w = self.arena_w
        h = self.arena_h
        diag = self.arena_diag

        if self.tick == 0:
            self.initial_alive = float(obs[276])

        sc = float(obs[4])
        ss = float(obs[5])
        s_dash = float(obs[9]) > 0.5
        s_slash = float(obs[10]) > 0.5
        s_stun = float(obs[11]) > 0.5

        self.dash_cd = max(0.0, self.dash_cd - 1.0)
        if s_dash and not self.prev_dashing:
            self.dash_cd = DASH_CD_TICKS
        self.prev_dashing = s_dash

        self.slash_cd = max(0.0, self.slash_cd - 1.0)
        if s_slash and not self.prev_slashing:
            self.slash_cd = SLASH_CD_TICKS
        self.prev_slashing = s_slash

        if s_stun and not self.prev_stunned:
            self.self_has_shield = False
        self.prev_stunned = s_stun

        nearest_dist = 0.0
        self_face_opp = 0.0
        opp_face_self = 0.0
        near_6 = 0.0
        near_10 = 0.0
        nearest_vuln = 0.0
        opp_pos_by_id: dict[int, tuple[float, float]] = {}
        alive_opp_ids: set[int] = set()

        for i in range(5):
            b = 15 + i * 16
            if float(obs[b + 4]) <= 0.5:
                continue
            odx = float(obs[b]) * w
            ody = float(obs[b + 1]) * h
            odist = math.hypot(odx, ody)
            near_6 += max(0.0, min(1.0, 6.5 - odist))
            near_10 += max(0.0, min(1.0, 10.5 - odist))

            oid = int(round(float(obs[b + 15])))
            if 0 <= oid < 6:
                alive_opp_ids.add(oid)
                opp_pos_by_id[oid] = (odx, ody)
                o_stun = float(obs[b + 12]) > 0.5
                if o_stun and not self.opp_prev_stunned[oid]:
                    self.opp_has_shield[oid] = False
                self.opp_prev_stunned[oid] = o_stun

            if i == 0:
                nearest_dist = odist
                if odist > 1e-4:
                    oux, ouy = odx / odist, ody / odist
                    oc, os_ = float(obs[b + 5]), float(obs[b + 6])
                    self_face_opp = sc * oux + ss * ouy
                    opp_face_self = oc * (-oux) + os_ * (-ouy)
                o_armed = float(obs[b + 7]) > 0.5
                o_chg = float(obs[b + 8]) > 0.5
                o_st = float(obs[b + 12]) > 0.5
                nearest_vuln = 1.0 if ((not o_armed) or o_chg or o_st) else 0.0

        for oid in range(6):
            if oid not in alive_opp_ids:
                self.opp_orbit_ticks[oid] = 0.0
                self.opp_orbit_charged[oid] = False
                self.opp_has_shield[oid] = False
                self.opp_prev_stunned[oid] = False

        self_ret_dist: float | None = None
        opp_ret_dist: dict[int, float] = {}
        threat_active = 0.0
        best_threat_score = -1.0
        threat_dist = 0.0
        threat_ttc = 0.0
        threat_dmin = 0.0
        self_face_threat = 0.0
        threat_closing = 0.0

        for j in range(12):
            b = 95 + j * 12
            if float(obs[b + 6]) <= 0.5:
                continue
            dx = float(obs[b]) * w
            dy = float(obs[b + 1]) * h
            vx = float(obs[b + 2]) * DISC_VEL_SCALE
            vy = float(obs[b + 3]) * DISC_VEL_SCALE
            is_mine = float(obs[b + 7]) > 0.5
            owner_id = int(round(float(obs[b + 8])))
            is_ret = float(obs[b + 9]) > 0.5
            is_drop = float(obs[b + 10]) > 0.5
            dist = math.hypot(dx, dy)

            if is_mine and is_ret:
                if self_ret_dist is None or dist < self_ret_dist:
                    self_ret_dist = dist

            if (not is_mine) and is_ret and (owner_id in opp_pos_by_id):
                ox, oy = opp_pos_by_id[owner_id]
                d_oo = math.hypot(dx - ox, dy - oy)
                prev_d = opp_ret_dist.get(owner_id)
                if prev_d is None or d_oo < prev_d:
                    opp_ret_dist[owner_id] = d_oo

            if (not is_mine) and (not is_drop):
                threat_active = 1.0
                v2 = vx * vx + vy * vy
                dot = dx * vx + dy * vy
                ttc_s = 0.0
                dmin_s = 0.0
                closing = 0.0
                if dist > 1e-4:
                    closing = max(0.0, -dot / dist)
                if v2 >= 1.0 and dot < 0.0:
                    t_star = -dot / v2
                    if t_star <= 1.0:
                        d_min = math.hypot(dx + vx * t_star, dy + vy * t_star)
                        ttc_s = max(0.0, min(1.0, 1.0 - t_star))
                        dmin_s = max(0.0, min(1.0, 1.0 - d_min * 0.25))
                score = ttc_s * dmin_s + 0.15 * max(0.0, 1.0 - dist / 12.0)
                if score > best_threat_score:
                    best_threat_score = score
                    threat_dist = dist
                    threat_ttc = ttc_s
                    threat_dmin = dmin_s
                    threat_closing = closing
                    if dist > 1e-4:
                        self_face_threat = (sc * dx + ss * dy) / dist

        if self_ret_dist is not None and self_ret_dist < ORBIT_CHARGE_R:
            if not self.self_orbit_charged:
                if self_ret_dist > ORBIT_PICKUP_R:
                    self.self_orbit_ticks = min(ORBIT_SHIELD_TICKS, self.self_orbit_ticks + 1.0)
                    if self.self_orbit_ticks >= ORBIT_CHARGE_TICKS:
                        self.self_orbit_charged = True
            else:
                if ORBIT_PICKUP_R < self_ret_dist < ORBIT_SHIELD_R:
                    self.self_orbit_ticks = min(ORBIT_SHIELD_TICKS, self.self_orbit_ticks + 1.0)
                    if self.self_orbit_ticks >= ORBIT_SHIELD_TICKS:
                        self.self_has_shield = True
        else:
            self.self_orbit_ticks = 0.0
            self.self_orbit_charged = False

        max_opp_orbit = 0.0
        any_opp_shield = 0.0
        for oid in alive_opp_ids:
            d_oo = opp_ret_dist.get(oid)
            if d_oo is not None and d_oo < ORBIT_CHARGE_R:
                if not self.opp_orbit_charged[oid]:
                    if d_oo > ORBIT_PICKUP_R:
                        self.opp_orbit_ticks[oid] = min(ORBIT_SHIELD_TICKS, float(self.opp_orbit_ticks[oid]) + 1.0)
                        if self.opp_orbit_ticks[oid] >= ORBIT_CHARGE_TICKS:
                            self.opp_orbit_charged[oid] = True
                else:
                    if ORBIT_PICKUP_R < d_oo < ORBIT_SHIELD_R:
                        self.opp_orbit_ticks[oid] = min(ORBIT_SHIELD_TICKS, float(self.opp_orbit_ticks[oid]) + 1.0)
                        if self.opp_orbit_ticks[oid] >= ORBIT_SHIELD_TICKS:
                            self.opp_has_shield[oid] = True
            else:
                self.opp_orbit_ticks[oid] = 0.0
                self.opp_orbit_charged[oid] = False
            if self.opp_orbit_ticks[oid] > max_opp_orbit:
                max_opp_orbit = float(self.opp_orbit_ticks[oid])
            if self.opp_has_shield[oid]:
                any_opp_shield = 1.0

        out = self._out
        out[:OBS_DIM_V2] = obs
        out[_ZERO_OBS_INDICES] = 0.0

        out[277] = w / 32.0
        out[278] = h / 32.0
        out[279] = diag / 40.0
        out[280] = min(2.5, nearest_dist / 20.0)
        out[281] = self_face_opp
        out[282] = opp_face_self
        out[283] = near_6 / 5.0
        out[284] = near_10 / 5.0
        out[285] = nearest_vuln
        out[286] = threat_active
        out[287] = min(2.5, threat_dist / 20.0) if threat_active > 0.5 else 0.0
        out[288] = threat_ttc
        out[289] = threat_dmin
        out[290] = self_face_threat
        out[291] = min(2.0, threat_closing / DISC_VEL_SCALE)
        out[292] = self.self_orbit_ticks / ORBIT_SHIELD_TICKS
        out[293] = 1.0 if self.self_orbit_charged else 0.0
        out[294] = 1.0 if self.self_has_shield else 0.0
        out[295] = max_opp_orbit / ORBIT_SHIELD_TICKS
        out[296] = any_opp_shield
        out[297] = self.dash_cd / DASH_CD_TICKS
        out[298] = self.slash_cd / SLASH_CD_TICKS
        out[299] = min(1.0, self.tick / 75.0)
        out[300] = 1.0 if self.initial_alive > 2.5 else 0.0

        self.tick += 1
        np.clip(out, -20.0, 20.0, out=out)
        return out


_RAY_COS_R20: tuple[float, ...] = (
    1.0,
    0.92387953,
    0.70710678,
    0.38268343,
    0.0,
    -0.38268343,
    -0.70710678,
    -0.92387953,
    -1.0,
    -0.92387953,
    -0.70710678,
    -0.38268343,
    0.0,
    0.38268343,
    0.70710678,
    0.92387953,
)
_RAY_SIN_R20: tuple[float, ...] = (
    0.0,
    0.38268343,
    0.70710678,
    0.92387953,
    1.0,
    0.92387953,
    0.70710678,
    0.38268343,
    0.0,
    -0.38268343,
    -0.70710678,
    -0.92387953,
    -1.0,
    -0.92387953,
    -0.70710678,
    -0.38268343,
)


class _WaterGuardR20:
    """Exact replica of comp2026.model_r20.WaterGuardR20 (bridge-parity water-edge + fall-save guard)."""

    def __init__(self, arena_w: float = 24.0, arena_h: float = 16.0, arena_diag: float = 41.0) -> None:
        self.arena_w: float = max(1.0, float(arena_w))
        self.arena_h: float = max(1.0, float(arena_h))
        self.arena_diag: float = max(1.0, float(arena_diag))
        self.has_last_safe: bool = False
        self.last_safe_x: float = 0.0
        self.last_safe_y: float = 0.0
        self.prev_dash_out: bool = False

    def reset(
        self,
        arena_w: float | None = None,
        arena_h: float | None = None,
        arena_diag: float | None = None,
    ) -> None:
        if arena_w is not None and math.isfinite(arena_w) and arena_w > 1.0:
            self.arena_w = float(arena_w)
        if arena_h is not None and math.isfinite(arena_h) and arena_h > 1.0:
            self.arena_h = float(arena_h)
        if arena_diag is not None and math.isfinite(arena_diag) and arena_diag > 1.0:
            self.arena_diag = float(arena_diag)
        self.has_last_safe = False
        self.last_safe_x = 0.0
        self.last_safe_y = 0.0
        self.prev_dash_out = False

    @staticmethod
    def _haz_along_dir(dx: float, dy: float, h_pd: list[float]) -> float:
        ang = math.atan2(dy, dx)
        f_idx = (ang / (math.pi * 0.125)) % 16.0
        i0 = int(f_idx) % 16
        i1 = (i0 + 1) % 16
        frac = f_idx - math.floor(f_idx)
        interp = (1.0 - frac) * h_pd[i0] + frac * h_pd[i1]
        return min(interp, min(h_pd[i0], h_pd[i1]) + 0.25)

    def apply(self, raw_obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        obs = _sanitize_v2_obs(raw_obs).reshape(OBS_DIM_V2)
        diag = self.arena_diag
        w_rays = [max(0.0, min(1.0, float(obs[239 + 2 * k]))) for k in range(16)]
        h_rays = [max(0.0, min(1.0, float(obs[240 + 2 * k]))) for k in range(16)]
        h_pd = [r * diag for r in h_rays]
        min_h_pd = min(h_pd)
        max_h_ray = max(h_rays)

        cx = float(obs[0]) * self.arena_w * 0.5
        cy = float(obs[1]) * self.arena_h * 0.5
        falling = float(obs[12]) > 0.5
        dashing = float(obs[9]) > 0.5

        if (not falling) and min_h_pd > 0.45:
            self.has_last_safe = True
            self.last_safe_x = cx
            self.last_safe_y = cy

        out = np.array(action, dtype=np.float32, copy=True)
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)

        if falling:
            ex, ey = 1.0, 0.0
            found = False
            if max_h_ray > 0.02:
                best_k = 0
                best_sc = -1.0
                for k in range(16):
                    sc = min(h_rays[k], w_rays[k]) + 0.25 * h_rays[k]
                    if sc > best_sc:
                        best_sc = sc
                        best_k = k
                ex, ey = _RAY_COS_R20[best_k], _RAY_SIN_R20[best_k]
                found = True
            if (not found) and self.has_last_safe:
                dx = self.last_safe_x - cx
                dy = self.last_safe_y - cy
                dl = math.hypot(dx, dy)
                if dl > 0.05:
                    ex, ey = dx / dl, dy / dl
                    found = True
            if not found:
                vx, vy = float(obs[2]), float(obs[3])
                vl = math.hypot(vx, vy)
                if vl > 0.05:
                    ex, ey = -vx / vl, -vy / vl
                    found = True
            if not found:
                cl = math.hypot(cx, cy)
                if cl > 0.05:
                    ex, ey = -cx / cl, -cy / cl
            dash_val = 0.0 if self.prev_dash_out else 1.0
            out[0] = max(-1.0, min(1.0, ex))
            out[1] = max(-1.0, min(1.0, ey))
            out[2] = 0.0
            out[3] = dash_val
            out[4] = 0.0
            self.prev_dash_out = dash_val > 0.5
            return np.ascontiguousarray(out, dtype=np.float32)

        if min_h_pd >= 3.5 or dashing:
            self.prev_dash_out = float(out[3]) > 0.5
            return np.ascontiguousarray(out, dtype=np.float32)

        mx = float(out[0])
        my = float(out[1])
        thr = float(out[2])
        dsh = float(out[3])
        sls = float(out[4])

        wx = 0.0
        wy = 0.0
        for k in range(16):
            if h_pd[k] < 2.6:
                wt = (2.6 - h_pd[k]) / 2.6
                wt = wt * wt
                wx -= _RAY_COS_R20[k] * wt
                wy -= _RAY_SIN_R20[k] * wt
        wlen = math.hypot(wx, wy)

        m_len = math.hypot(mx, my)

        if sls > 0.5:
            lx, ly = (mx, my) if m_len > 0.1 else (float(obs[4]), float(obs[5]))
            if math.hypot(lx, ly) > 0.05:
                haz_slash_pd = self._haz_along_dir(lx, ly, h_pd)
                if haz_slash_pd < 1.35:
                    opp_alive = float(obs[19]) > 0.5
                    opp_dist = math.hypot(float(obs[15]) * self.arena_w, float(obs[16]) * self.arena_h)
                    allow_lethal = opp_alive and (opp_dist < 2.6) and (haz_slash_pd > 0.75)
                    if not allow_lethal:
                        sls = 0.0

        if wlen > 1e-5:
            nx = wx / wlen
            ny = wy / wlen
            if m_len > 0.05:
                haz_ahead_pd = self._haz_along_dir(mx, my, h_pd)
                dot_in = mx * nx + my * ny
                if haz_ahead_pd < 1.55 and dot_in < 0.0:
                    alpha = max(0.0, min(1.0, (1.55 - haz_ahead_pd) / 0.85))
                    tx = mx - dot_in * nx
                    ty = my - dot_in * ny
                    push = max(0.0, (0.95 - haz_ahead_pd) / 0.95) * 0.55 * m_len
                    sx = tx + push * nx
                    sy = ty + push * ny
                    mx = (1.0 - alpha) * mx + alpha * sx
                    my = (1.0 - alpha) * my + alpha * sy
            elif min_h_pd < 0.60:
                mx = 0.45 * nx
                my = 0.45 * ny

        norm = math.hypot(mx, my)
        if norm > 1.0:
            mx /= norm
            my /= norm

        out[0] = max(-1.0, min(1.0, mx))
        out[1] = max(-1.0, min(1.0, my))
        out[2] = 1.0 if thr > 0.5 else 0.0
        out[3] = 1.0 if dsh > 0.5 else 0.0
        out[4] = 1.0 if sls > 0.5 else 0.0
        self.prev_dash_out = out[3] > 0.5
        return np.ascontiguousarray(out, dtype=np.float32)


class _NumpyActorR20:
    """Self-contained pure-NumPy GRU actor loaded from a single weights.npz file."""

    def __init__(self, weights_path: Path) -> None:
        with np.load(weights_path, allow_pickle=False) as w:
            self.fc_in_w = np.ascontiguousarray(w["fc_in_weight"].T, dtype=np.float32)
            self.fc_in_b = np.ascontiguousarray(w["fc_in_bias"], dtype=np.float32)
            self.ln_in_w = np.ascontiguousarray(w["ln_in_weight"], dtype=np.float32)
            self.ln_in_b = np.ascontiguousarray(w["ln_in_bias"], dtype=np.float32)

            self.fc_res_w = np.ascontiguousarray(w["fc_res_weight"].T, dtype=np.float32)
            self.fc_res_b = np.ascontiguousarray(w["fc_res_bias"], dtype=np.float32)
            self.ln_res_w = np.ascontiguousarray(w["ln_res_weight"], dtype=np.float32)
            self.ln_res_b = np.ascontiguousarray(w["ln_res_bias"], dtype=np.float32)

            self.gru_w_ih = np.ascontiguousarray(w["gru_weight_ih"].T, dtype=np.float32)
            self.gru_w_hh = np.ascontiguousarray(w["gru_weight_hh"].T, dtype=np.float32)
            self.gru_b_ih = np.ascontiguousarray(w["gru_bias_ih"], dtype=np.float32)
            self.gru_b_hh = np.ascontiguousarray(w["gru_bias_hh"], dtype=np.float32)

            self.fc_head_w = np.ascontiguousarray(w["fc_head_weight"].T, dtype=np.float32)
            self.fc_head_b = np.ascontiguousarray(w["fc_head_bias"], dtype=np.float32)
            self.fc_out_w = np.ascontiguousarray(w["fc_out_weight"].T, dtype=np.float32)
            self.fc_out_b = np.ascontiguousarray(w["fc_out_bias"], dtype=np.float32)

        if self.fc_out_b.shape != (RAW_OUT_DIM,):
            raise ValueError(f"Expected r20 fc_out_bias shape {(RAW_OUT_DIM,)}, got {self.fc_out_b.shape}")
        self.feat_dim = int(self.fc_in_w.shape[0])
        self.enc_dim = int(self.fc_in_w.shape[1])
        self.hidden_dim = self.enc_dim
        self.gru_dim = int(self.gru_w_hh.shape[0])
        self.head_dim = int(self.fc_head_w.shape[1])
        if self.fc_res_w.shape != (self.enc_dim, self.enc_dim):
            raise ValueError(f"Expected fc_res_w {(self.enc_dim, self.enc_dim)}, got {self.fc_res_w.shape}")
        if self.gru_w_ih.shape != (self.enc_dim, 3 * self.gru_dim):
            raise ValueError(f"Expected gru_w_ih {(self.enc_dim, 3 * self.gru_dim)}, got {self.gru_w_ih.shape}")
        if self.gru_w_hh.shape != (self.gru_dim, 3 * self.gru_dim):
            raise ValueError(f"Expected gru_w_hh {(self.gru_dim, 3 * self.gru_dim)}, got {self.gru_w_hh.shape}")
        if self.fc_head_w.shape != (self.gru_dim, self.head_dim):
            raise ValueError(f"Expected fc_head_w {(self.gru_dim, self.head_dim)}, got {self.fc_head_w.shape}")
        if self.fc_out_w.shape != (self.head_dim, RAW_OUT_DIM):
            raise ValueError(f"Expected fc_out_w {(self.head_dim, RAW_OUT_DIM)}, got {self.fc_out_w.shape}")

    def act_deterministic(self, feat: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        enc = _np_silu(_np_layernorm(feat @ self.fc_in_w + self.fc_in_b, self.ln_in_w, self.ln_in_b))
        res = _np_silu(_np_layernorm(enc @ self.fc_res_w + self.fc_res_b, self.ln_res_w, self.ln_res_b))
        enc = enc + res

        gi = enc @ self.gru_w_ih + self.gru_b_ih
        gh = h @ self.gru_w_hh + self.gru_b_hh
        H = self.gru_dim
        r = _np_sigmoid(gi[:H] + gh[:H])
        z = _np_sigmoid(gi[H : 2 * H] + gh[H : 2 * H])
        n = np.tanh(gi[2 * H :] + r * gh[2 * H :])
        h_new = (np.float32(1.0) - z) * n + z * h

        hd = _np_silu(h_new @ self.fc_head_w + self.fc_head_b)
        raw = hd @ self.fc_out_w + self.fc_out_b

        mx = float(np.tanh(raw[0]))
        my = float(np.tanh(raw[1]))
        norm = math.hypot(mx, my)
        if norm > 1.0:
            mx /= norm
            my /= norm

        mode = int(np.argmax(raw[2:RAW_OUT_DIM]))
        out = np.empty(ACTION_DIM, dtype=np.float32)
        out[0] = max(-1.0, min(1.0, mx))
        out[1] = max(-1.0, min(1.0, my))
        out[2] = 1.0 if mode == MODE_CHARGE_RECALL else 0.0
        out[3] = 1.0 if mode == MODE_DASH else 0.0
        out[4] = 1.0 if mode == MODE_SLASH else 0.0
        return out, h_new


class _MazeNavigatorR20:
    """Exact replica of comp2026.model_r20.MazeNavigatorR20 (walkable-grid BFS + wall-unstick guard)."""

    def __init__(self, cell_size: float = 0.75, inflate_r: float = 0.48) -> None:
        self.cell_size: float = float(cell_size)
        self.inflate_r: float = float(inflate_r)
        self._nx: int = 0
        self._ny: int = 0
        self._min_x: float = -12.0
        self._min_y: float = -8.0
        self._center_x: float = 0.0
        self._center_y: float = 0.0
        self._arena_w: float = 24.0
        self._arena_h: float = 16.0
        self._arena_diag: float = 41.0
        self._p_vel_scale: float = 9.1
        self._gx = np.zeros((0, 0), dtype=np.float32)
        self._gy = np.zeros((0, 0), dtype=np.float32)
        self._static_blocked = np.zeros((0, 0), dtype=bool)
        self._blocked = np.zeros((0, 0), dtype=bool)
        self._mw_specs: dict[int, tuple[float, float, float]] = {}
        self._mw_pos: dict[int, tuple[float, float]] = {}
        self._mw_key: tuple[tuple[int, int, int], ...] = ()
        self._bfs_cache: dict[tuple[int, int, tuple[tuple[int, int, int], ...]], list[int]] = {}
        self._pos_hist: list[tuple[float, float]] = []
        self._wall_push_ticks: int = 0
        self._unstick_ticks: int = 0

    def reset_state(self) -> None:
        self._pos_hist.clear()
        self._wall_push_ticks = 0
        self._unstick_ticks = 0

    @staticmethod
    def _rasterize_shape(
        grid: np.ndarray,
        gx: np.ndarray,
        gy: np.ndarray,
        shape: dict[str, Any],
        inflate: float,
    ) -> None:
        stype = str(shape.get("type", "")).lower()
        if stype == "circle":
            cx = float(shape.get("cx", 0.0))
            cy = float(shape.get("cy", 0.0))
            r = float(shape.get("radius", 0.0)) + inflate
            dx = gx - np.float32(cx)
            dy = gy - np.float32(cy)
            grid |= (dx * dx + dy * dy) <= np.float32(r * r)
            return

        if stype == "obb":
            cx = float(shape.get("cx", 0.0))
            cy = float(shape.get("cy", 0.0))
            hw = float(shape.get("half_w", 0.0))
            hh = float(shape.get("half_h", 0.0))
            ang = float(shape.get("angle_rad", 0.0))
            ca = np.float32(math.cos(-ang))
            sa = np.float32(math.sin(-ang))
            dx = gx - np.float32(cx)
            dy = gy - np.float32(cy)
            lx = np.abs(dx * ca - dy * sa)
            ly = np.abs(dx * sa + dy * ca)
            ox = np.maximum(lx - np.float32(hw), np.float32(0.0))
            oy = np.maximum(ly - np.float32(hh), np.float32(0.0))
            grid |= (ox * ox + oy * oy) <= np.float32(inflate * inflate)
            return

        if stype == "polygon":
            verts = shape.get("vertices")
            if not verts or len(verts) < 3:
                return
            vx = np.array([float(v["x"]) for v in verts], dtype=np.float32)
            vy = np.array([float(v["y"]) for v in verts], dtype=np.float32)
            min_x = float(vx.min()) - inflate
            max_x = float(vx.max()) + inflate
            min_y = float(vy.min()) - inflate
            max_y = float(vy.max()) + inflate
            ny, nx = grid.shape
            if ny == 0 or nx == 0:
                return
            x_row = gx[0]
            y_col = gy[:, 0]
            ix0 = int(np.searchsorted(x_row, min_x, side="left"))
            ix1 = int(np.searchsorted(x_row, max_x, side="right"))
            iy0 = int(np.searchsorted(y_col, min_y, side="left"))
            iy1 = int(np.searchsorted(y_col, max_y, side="right"))
            if ix0 >= ix1 or iy0 >= iy1:
                return
            sx = gx[iy0:iy1, ix0:ix1]
            sy = gy[iy0:iy1, ix0:ix1]
            inside = np.zeros(sx.shape, dtype=bool)
            near_edge = np.zeros(sx.shape, dtype=bool)
            inf2 = np.float32(inflate * inflate)
            n_v = len(verts)
            j = n_v - 1
            for i in range(n_v):
                xi, yi = vx[i], vy[i]
                xj, yj = vx[j], vy[j]
                cond = (yi > sy) != (yj > sy)
                denom = (yj - yi) if abs(float(yj - yi)) > 1e-8 else np.float32(1e-8)
                x_int = (xj - xi) * (sy - yi) / denom + xi
                inside ^= cond & (sx < x_int)
                ex = xi - xj
                ey = yi - yj
                elen2 = float(ex * ex + ey * ey)
                if elen2 > 1e-8:
                    t = np.clip(((sx - xj) * ex + (sy - yj) * ey) / np.float32(elen2), np.float32(0.0), np.float32(1.0))
                    px = xj + t * ex
                    py = yj + t * ey
                else:
                    px, py = xj, yj
                d2 = (sx - px) * (sx - px) + (sy - py) * (sy - py)
                near_edge |= d2 <= inf2
                j = i
            grid[iy0:iy1, ix0:ix1] |= inside | near_edge

    def _rebuild_blocked(self) -> None:
        if self._nx == 0 or self._ny == 0:
            return
        blk = self._static_blocked.copy()
        for wi, (hw, hh, ang) in self._mw_specs.items():
            cx, cy = self._mw_pos[wi]
            self._rasterize_shape(
                blk,
                self._gx,
                self._gy,
                {"type": "obb", "cx": cx, "cy": cy, "half_w": hw, "half_h": hh, "angle_rad": ang},
                self.inflate_r,
            )
        self._blocked = blk

    def on_round_start(self, map_info: dict[str, Any] | None = None) -> None:
        self.reset_state()
        self._bfs_cache.clear()
        self._mw_specs.clear()
        self._mw_pos.clear()
        self._mw_key = ()
        if not isinstance(map_info, dict):
            self._nx = 0
            self._ny = 0
            return

        bounds = map_info.get("bounds")
        size = map_info.get("size")
        if isinstance(bounds, dict) and all(k in bounds for k in ("min_x", "max_x", "min_y", "max_y")):
            min_x = float(bounds["min_x"])
            max_x = float(bounds["max_x"])
            min_y = float(bounds["min_y"])
            max_y = float(bounds["max_y"])
            w = max(1.0, max_x - min_x)
            h = max(1.0, max_y - min_y)
            cx = 0.5 * (min_x + max_x)
            cy = 0.5 * (min_y + max_y)
        elif size is not None and len(size) >= 2:
            w = max(1.0, float(size[0]))
            h = max(1.0, float(size[1]))
            center = map_info.get("center")
            cx = float(center[0]) if (center is not None and len(center) >= 2) else 0.0
            cy = float(center[1]) if (center is not None and len(center) >= 2) else 0.0
            min_x, max_x = cx - 0.5 * w, cx + 0.5 * w
            min_y, max_y = cy - 0.5 * h, cy + 0.5 * h
        else:
            self._nx = 0
            self._ny = 0
            return

        diag = map_info.get("diag")
        self._arena_w = w
        self._arena_h = h
        self._center_x = cx
        self._center_y = cy
        self._arena_diag = float(diag) if (diag is not None and float(diag) > 1.0) else math.hypot(w, h)
        obs_scales = map_info.get("obs_scales")
        if isinstance(obs_scales, dict) and obs_scales.get("player_vel"):
            self._p_vel_scale = max(1.0, float(obs_scales["player_vel"]))
        else:
            self._p_vel_scale = 9.1

        cs = self.cell_size
        nx = max(4, min(96, int(math.ceil(w / cs))))
        ny = max(4, min(96, int(math.ceil(h / cs))))
        self._nx = nx
        self._ny = ny
        self._min_x = min_x
        self._min_y = min_y

        xs = (min_x + (np.arange(nx, dtype=np.float32) + np.float32(0.5)) * np.float32(cs)).astype(np.float32)
        ys = (min_y + (np.arange(ny, dtype=np.float32) + np.float32(0.5)) * np.float32(cs)).astype(np.float32)
        self._gx, self._gy = np.meshgrid(xs, ys)

        solid_walls = map_info.get("solid_walls") or ()
        moving_walls = map_info.get("moving_walls") or ()
        mw_indices: set[int] = set()
        for mw in moving_walls:
            if isinstance(mw, dict) and "wall_index" in mw:
                wi = int(mw["wall_index"])
                if 0 <= wi < len(solid_walls) and isinstance(solid_walls[wi], dict):
                    sw = solid_walls[wi]
                    if str(sw.get("type", "")).lower() == "obb":
                        mw_indices.add(wi)
                        self._mw_specs[wi] = (
                            float(sw.get("half_w", 0.5)),
                            float(sw.get("half_h", 0.5)),
                            float(sw.get("angle_rad", 0.0)),
                        )
                        self._mw_pos[wi] = (float(sw.get("cx", 0.0)), float(sw.get("cy", 0.0)))

        static_blk = np.zeros((ny, nx), dtype=bool)
        for idx, wall in enumerate(solid_walls):
            if idx in mw_indices or not isinstance(wall, dict):
                continue
            self._rasterize_shape(static_blk, self._gx, self._gy, wall, self.inflate_r)

        for haz in map_info.get("lethal_hazards") or ():
            if isinstance(haz, dict) and isinstance(haz.get("shape"), dict):
                self._rasterize_shape(static_blk, self._gx, self._gy, haz["shape"], self.inflate_r)

        self._static_blocked = static_blk
        self._mw_key = tuple(
            (wi, int(round(self._mw_pos[wi][0] * 4.0)), int(round(self._mw_pos[wi][1] * 4.0)))
            for wi in sorted(self._mw_pos)
        )
        self._rebuild_blocked()

    def observe_map(self, map_state: dict[str, Any] | None) -> None:
        if (not self._mw_specs) or (not isinstance(map_state, dict)):
            return
        mws = map_state.get("moving_walls")
        if not mws:
            return
        updated = False
        new_pos = dict(self._mw_pos)
        for item in mws:
            if not isinstance(item, dict) or "wall_index" not in item:
                continue
            wi = int(item["wall_index"])
            if wi not in self._mw_specs:
                continue
            x = float(item.get("x", new_pos[wi][0]))
            y = float(item.get("y", new_pos[wi][1]))
            if math.isfinite(x) and math.isfinite(y):
                new_pos[wi] = (x, y)
                updated = True
        if not updated:
            return
        new_key = tuple(
            (wi, int(round(new_pos[wi][0] * 4.0)), int(round(new_pos[wi][1] * 4.0)))
            for wi in sorted(new_pos)
        )
        if new_key != self._mw_key:
            self._mw_pos = new_pos
            self._mw_key = new_key
            self._rebuild_blocked()

    def _world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        ix = int(math.floor((x - self._min_x) / self.cell_size))
        iy = int(math.floor((y - self._min_y) / self.cell_size))
        return max(0, min(self._nx - 1, ix)), max(0, min(self._ny - 1, iy))

    def _cell_to_world(self, ix: int, iy: int) -> tuple[float, float]:
        return (
            self._min_x + (ix + 0.5) * self.cell_size,
            self._min_y + (iy + 0.5) * self.cell_size,
        )

    def _nearest_walkable(self, ix: int, iy: int, max_r: int = 3) -> tuple[int, int] | None:
        blk = self._blocked
        if not blk[iy, ix]:
            return ix, iy
        best: tuple[int, int] | None = None
        best_d2 = 999
        for r in range(1, max_r + 1):
            y0 = max(0, iy - r)
            y1 = min(self._ny - 1, iy + r)
            x0 = max(0, ix - r)
            x1 = min(self._nx - 1, ix + r)
            for cy in range(y0, y1 + 1):
                for cx in range(x0, x1 + 1):
                    if not blk[cy, cx]:
                        d2 = (cx - ix) * (cx - ix) + (cy - iy) * (cy - iy)
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (cx, cy)
            if best is not None:
                return best
        return None

    def _get_bfs_field(self, gx: int, gy: int) -> list[int]:
        key = (gx, gy, self._mw_key)
        cached = self._bfs_cache.get(key)
        if cached is not None:
            return cached

        nx, ny = self._nx, self._ny
        blk_list: list[bool] = self._blocked.ravel().tolist()
        dist: list[int] = [-1] * (ny * nx)
        start = gy * nx + gx
        dist[start] = 0
        q: list[int] = [start]
        head = 0
        nx_m1 = nx - 1
        ny_m1 = ny - 1

        while head < len(q):
            u = q[head]
            head += 1
            ux = u % nx
            uy = u // nx
            nd = dist[u] + 1

            r_ok = ux < nx_m1 and not blk_list[u + 1]
            l_ok = ux > 0 and not blk_list[u - 1]
            d_ok = uy < ny_m1 and not blk_list[u + nx]
            u_ok = uy > 0 and not blk_list[u - nx]

            if r_ok and dist[u + 1] < 0:
                dist[u + 1] = nd
                q.append(u + 1)
            if l_ok and dist[u - 1] < 0:
                dist[u - 1] = nd
                q.append(u - 1)
            if d_ok and dist[u + nx] < 0:
                dist[u + nx] = nd
                q.append(u + nx)
            if u_ok and dist[u - nx] < 0:
                dist[u - nx] = nd
                q.append(u - nx)

            if r_ok and d_ok:
                v = u + nx + 1
                if dist[v] < 0 and not blk_list[v]:
                    dist[v] = nd
                    q.append(v)
            if l_ok and d_ok:
                v = u + nx - 1
                if dist[v] < 0 and not blk_list[v]:
                    dist[v] = nd
                    q.append(v)
            if r_ok and u_ok:
                v = u - nx + 1
                if dist[v] < 0 and not blk_list[v]:
                    dist[v] = nd
                    q.append(v)
            if l_ok and u_ok:
                v = u - nx - 1
                if dist[v] < 0 and not blk_list[v]:
                    dist[v] = nd
                    q.append(v)

        if len(self._bfs_cache) >= 128:
            self._bfs_cache.pop(next(iter(self._bfs_cache)))
        self._bfs_cache[key] = dist
        return dist

    def _get_nav_dir(self, sx: float, sy: float, ox: float, oy: float) -> tuple[float, float] | None:
        if self._nx == 0 or self._ny == 0:
            return None
        g0 = self._nearest_walkable(*self._world_to_cell(ox, oy))
        s0 = self._nearest_walkable(*self._world_to_cell(sx, sy))
        if g0 is None or s0 is None:
            return None
        dist = self._get_bfs_field(g0[0], g0[1])
        nx, ny = self._nx, self._ny
        blk = self._blocked

        cx, cy = s0
        d_cur = dist[cy * nx + cx]
        if d_cur <= 0:
            return None

        tx, ty = cx, cy
        for step_i in range(3):
            u = ty * nx + tx
            best_d = dist[u]
            best_nx, best_ny = tx, ty
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)):
                qx, qy = tx + dx, ty + dy
                if 0 <= qx < nx and 0 <= qy < ny:
                    if dx != 0 and dy != 0 and (blk[ty, qx] or blk[qy, tx]):
                        continue
                    vd = dist[qy * nx + qx]
                    if 0 <= vd < best_d:
                        best_d = vd
                        best_nx, best_ny = qx, qy
            if best_nx == tx and best_ny == ty:
                break
            if step_i >= 1:
                mx_c = (cx + best_nx) >> 1
                my_c = (cy + best_ny) >> 1
                if blk[my_c, mx_c] or blk[cy, best_nx] and blk[best_ny, cx]:
                    break
            tx, ty = best_nx, best_ny
            if best_d == 0:
                break

        wx, wy = self._cell_to_world(tx, ty)
        vx = wx - sx
        vy = wy - sy
        vl = math.hypot(vx, vy)
        if vl < 1e-4:
            return None
        return vx / vl, vy / vl

    @staticmethod
    def _wall_along_dir(dx: float, dy: float, w_pd: list[float]) -> float:
        ang = math.atan2(dy, dx)
        f_idx = (ang / (math.pi * 0.125)) % 16.0
        i0 = int(f_idx) % 16
        i1 = (i0 + 1) % 16
        frac = f_idx - math.floor(f_idx)
        interp = (1.0 - frac) * w_pd[i0] + frac * w_pd[i1]
        return min(interp, min(w_pd[i0], w_pd[i1]) + 0.25)

    def apply(self, raw_obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        if self._nx == 0 or self._ny == 0:
            return np.ascontiguousarray(action, dtype=np.float32)

        obs = _sanitize_v2_obs(raw_obs).reshape(OBS_DIM_V2)
        out = np.array(action, dtype=np.float32, copy=True)
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)

        sx = float(obs[0]) * (0.5 * self._arena_w) + self._center_x
        sy = float(obs[1]) * (0.5 * self._arena_h) + self._center_y
        self._pos_hist.append((sx, sy))
        if len(self._pos_hist) > 15:
            self._pos_hist.pop(0)

        charging = float(obs[7]) > 0.5
        dashing = float(obs[9]) > 0.5
        slashing = float(obs[10]) > 0.5
        stunned = float(obs[11]) > 0.5
        falling = float(obs[12]) > 0.5
        opp_alive = float(obs[19]) > 0.5

        if charging or dashing or slashing or stunned or falling or (not opp_alive):
            self._wall_push_ticks = 0
            self._unstick_ticks = 0
            return np.ascontiguousarray(out, dtype=np.float32)

        odx = float(obs[15]) * self._arena_w
        ody = float(obs[16]) * self._arena_h
        opp_dist = math.hypot(odx, ody)
        ox = sx + odx
        oy = sy + ody

        diag = self._arena_diag
        w_pd = [max(0.0, min(1.0, float(obs[239 + 2 * k]))) * diag for k in range(16)]
        wall_to_opp = self._wall_along_dir(odx, ody, w_pd) if opp_dist > 0.1 else diag
        has_clear_los = wall_to_opp >= (opp_dist - 0.45)

        if opp_dist < 3.2 and has_clear_los:
            self._wall_push_ticks = 0
            self._unstick_ticks = 0
            return np.ascontiguousarray(out, dtype=np.float32)

        for j in range(12):
            b = 95 + j * 12
            if float(obs[b + 6]) > 0.5 and float(obs[b + 7]) <= 0.5 and float(obs[b + 10]) <= 0.5:
                ddx = float(obs[b]) * self._arena_w
                ddy = float(obs[b + 1]) * self._arena_h
                ddist = math.hypot(ddx, ddy)
                if ddist < 5.5:
                    dvx = float(obs[b + 2]) * DISC_VEL_SCALE
                    dvy = float(obs[b + 3]) * DISC_VEL_SCALE
                    if ddx * dvx + ddy * dvy < 0.0:
                        self._wall_push_ticks = 0
                        self._unstick_ticks = 0
                        return np.ascontiguousarray(out, dtype=np.float32)

        mx = float(out[0])
        my = float(out[1])
        m_len = math.hypot(mx, my)
        wall_ahead = self._wall_along_dir(mx, my, w_pd) if m_len > 0.05 else diag
        vx = float(obs[2]) * self._p_vel_scale
        vy = float(obs[3]) * self._p_vel_scale
        v_along = (vx * mx + vy * my) / m_len if m_len > 0.05 else 0.0

        if m_len > 0.30 and wall_ahead < 1.10 and v_along < 2.8:
            self._wall_push_ticks += 1
        else:
            self._wall_push_ticks = max(0, self._wall_push_ticks - 1)

        stalled = False
        if len(self._pos_hist) >= 15 and m_len > 0.30 and opp_dist > 3.5:
            hx, hy = self._pos_hist[0]
            if math.hypot(sx - hx, sy - hy) < 0.55:
                stalled = True

        if (self._wall_push_ticks >= 3 or stalled) and ((not has_clear_los) or wall_ahead < 1.10):
            self._unstick_ticks = 24

        if self._unstick_ticks > 0:
            if has_clear_los and wall_ahead >= 1.5 and self._wall_push_ticks == 0:
                self._unstick_ticks = 0
            else:
                self._unstick_ticks -= 1
                nav = self._get_nav_dir(sx, sy, ox, oy)
                if nav is not None:
                    nx_v, ny_v = nav
                    out[0] = max(-1.0, min(1.0, nx_v))
                    out[1] = max(-1.0, min(1.0, ny_v))
                    if (not has_clear_los) and out[4] > 0.5:
                        out[4] = 0.0
                    if out[2] > 0.5 and (not has_clear_los) and wall_ahead < 1.1:
                        out[2] = 0.0

        return np.ascontiguousarray(out, dtype=np.float32)


class _CombatReflexGuardR20:
    """Exact replica of comp2026.model_r20.CombatReflexGuardR20 (variant E_fs_aim_parry)."""

    def __init__(
        self,
        arena_w: float = 24.0,
        arena_h: float = 16.0,
        arena_diag: float = 28.844410203711913,
        *,
        min_norm_thresh: float = 0.20,
        melee_reflex: bool = False,
    ) -> None:
        self.arena_w: float = max(1.0, float(arena_w))
        self.arena_h: float = max(1.0, float(arena_h))
        self.arena_diag: float = max(1.0, float(arena_diag))
        self.min_norm_thresh: float = float(min_norm_thresh)
        self.melee_reflex: bool = bool(melee_reflex)
        self.prev_mx: float = 0.0
        self.prev_my: float = -1.0
        self.prev_slashing: bool = False
        self.slash_cd: int = 0
        self.queued_slash: bool = False
        self.queued_slash_x: float = 1.0
        self.queued_slash_y: float = 0.0
        self.queued_is_parry: bool = False

    def reset(
        self,
        arena_w: float | None = None,
        arena_h: float | None = None,
        arena_diag: float | None = None,
    ) -> None:
        if arena_w is not None and math.isfinite(arena_w) and arena_w > 1.0:
            self.arena_w = float(arena_w)
        if arena_h is not None and math.isfinite(arena_h) and arena_h > 1.0:
            self.arena_h = float(arena_h)
        if arena_diag is not None and math.isfinite(arena_diag) and arena_diag > 1.0:
            self.arena_diag = float(arena_diag)
        self.prev_mx = 0.0
        self.prev_my = -1.0
        self.prev_slashing = False
        self.slash_cd = 0
        self.queued_slash = False
        self.queued_slash_x = 1.0
        self.queued_slash_y = 0.0
        self.queued_is_parry = False

    @staticmethod
    def _ray_idx(dx: float, dy: float) -> int:
        ang = math.atan2(dy, dx)
        if ang < 0.0:
            ang += 2.0 * math.pi
        return int(round(ang * (16.0 / (2.0 * math.pi)))) & 15

    @staticmethod
    def _action_mode(act: np.ndarray) -> int:
        if float(act[4]) >= 0.5:
            return MODE_SLASH
        if float(act[3]) >= 0.5:
            return MODE_DASH
        if float(act[2]) >= 0.5:
            return MODE_CHARGE_RECALL
        return MODE_MOVE_RELEASE

    def apply(self, raw_obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        o = _sanitize_v2_obs(raw_obs).reshape(OBS_DIM_V2)
        out = np.array(action, dtype=np.float32, copy=True)
        out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)

        w = self.arena_w
        h = self.arena_h
        diag = self.arena_diag

        svx = float(o[2]) * PLAYER_VEL_SCALE
        svy = float(o[3]) * PLAYER_VEL_SCALE
        fc = float(o[4])
        fs = float(o[5])
        s_armed = float(o[6]) > 0.5
        s_dashing = float(o[9]) > 0.5
        s_slashing = float(o[10]) > 0.5
        s_stunned = float(o[11]) > 0.5
        s_falling = float(o[12]) > 0.5

        if self.slash_cd > 0:
            self.slash_cd -= 1
        if s_slashing and (not self.prev_slashing):
            self.slash_cd = int(SLASH_CD_TICKS)
        self.prev_slashing = s_slashing
        slash_ready = s_armed and (not s_slashing) and (not s_stunned) and (not s_falling) and (self.slash_cd <= 0)

        wrays = [max(0.0, min(2.0, float(o[239 + 2 * k]))) * diag for k in range(16)] if self.melee_reflex else None

        near_dist = 99.0
        near_ux, near_uy = 1.0, 0.0

        melee_threat = False
        mt_dist = 99.0
        mt_ux, mt_uy = 1.0, 0.0

        for s_i in range(5):
            off = 15 + 16 * s_i
            if float(o[off + 4]) <= 0.5:
                continue
            odx = float(o[off]) * w
            ody = float(o[off + 1]) * h
            odist = math.hypot(odx, ody)
            if odist <= 1e-4:
                oux, ouy = 1.0, 0.0
            else:
                oux, ouy = odx / odist, ody / odist

            if odist < near_dist:
                near_dist = odist
                near_ux, near_uy = oux, ouy

            if self.melee_reflex:
                ovx = float(o[off + 2]) * PLAYER_VEL_SCALE
                ovy = float(o[off + 3]) * PLAYER_VEL_SCALE
                o_arm = float(o[off + 7]) > 0.5
                o_dsh = float(o[off + 10]) > 0.5
                o_slh = float(o[off + 11]) > 0.5
                o_los = wrays[self._ray_idx(odx, ody)] >= (odist - 0.70)
                if o_arm and odist < 2.6 and (o_los or odist < 2.2):
                    rel_v_toward = -((ovx - svx) * oux + (ovy - svy) * ouy)
                    if (rel_v_toward > 4.0) or o_slh or o_dsh:
                        if odist < mt_dist:
                            melee_threat = True
                            mt_dist = odist
                            mt_ux, mt_uy = oux, ouy

        disc_threat = False
        dt_ttc = 9.9
        dt_ux, dt_uy = 1.0, 0.0

        if slash_ready:
            for j in range(12):
                off = 95 + 12 * j
                if float(o[off + 6]) <= 0.5:
                    continue
                if float(o[off + 7]) > 0.5:
                    continue
                if float(o[off + 10]) > 0.5:
                    continue
                ddx = float(o[off]) * w
                ddy = float(o[off + 1]) * h
                ddist = math.hypot(ddx, ddy)
                if ddist >= 3.2 or ddist <= 1e-4:
                    continue
                dvx = float(o[off + 2]) * DISC_VEL_SCALE
                dvy = float(o[off + 3]) * DISC_VEL_SCALE
                rvx = dvx - svx
                rvy = dvy - svy
                rv2 = rvx * rvx + rvy * rvy
                if rv2 < 1.0:
                    continue
                dot_dv = ddx * rvx + ddy * rvy
                if dot_dv >= 0.0:
                    continue
                t_star = -dot_dv / rv2
                if t_star < 0.13:
                    mx_c = ddx + rvx * t_star
                    my_c = ddy + rvy * t_star
                    if math.hypot(mx_c, my_c) < 1.25:
                        if t_star < dt_ttc:
                            disc_threat = True
                            dt_ttc = t_star
                            dt_ux, dt_uy = ddx / ddist, ddy / ddist

        fired_queued = False
        if self.queued_slash:
            q_parry = self.queued_is_parry
            self.queued_slash = False
            self.queued_is_parry = False
            if slash_ready:
                if q_parry:
                    if disc_threat:
                        out = np.array([dt_ux, dt_uy, 0.0, 0.0, 1.0], dtype=np.float32)
                        fired_queued = True
                    elif melee_threat:
                        out = np.array([mt_ux, mt_uy, 0.0, 0.0, 1.0], dtype=np.float32)
                        fired_queued = True
                elif near_dist < 6.5:
                    out = np.array([near_ux, near_uy, 0.0, 0.0, 1.0], dtype=np.float32)
                    fired_queued = True

        parry_override = False
        if (not fired_queued) and slash_ready and (disc_threat or melee_threat):
            tux, tuy = (dt_ux, dt_uy) if disc_threat else (mt_ux, mt_uy)
            dot_prev = self.prev_mx * tux + self.prev_my * tuy
            dot_face = fc * tux + fs * tuy
            if (dot_prev > 0.15) or (s_dashing and dot_face > 0.15):
                out = np.array([tux, tuy, 0.0, 0.0, 1.0], dtype=np.float32)
                parry_override = True
            elif not s_dashing:
                out = np.array([tux, tuy, 0.0, 0.0, 0.0], dtype=np.float32)
                self.queued_slash = True
                self.queued_slash_x = tux
                self.queued_slash_y = tuy
                self.queued_is_parry = True
                parry_override = True

        mode = self._action_mode(out)
        if (
            (not fired_queued)
            and (not parry_override)
            and mode == MODE_SLASH
            and s_armed
            and (not s_dashing)
            and (not s_slashing)
            and near_dist < 6.0
        ):
            dot_prev_opp = self.prev_mx * near_ux + self.prev_my * near_uy
            if dot_prev_opp < 0.35:
                out = np.array([near_ux, near_uy, 0.0, 0.0, 0.0], dtype=np.float32)
                self.queued_slash = True
                self.queued_slash_x = near_ux
                self.queued_slash_y = near_uy
                self.queued_is_parry = False
                mode = MODE_MOVE_RELEASE

        mode = self._action_mode(out)
        if mode in (MODE_MOVE_RELEASE, MODE_DASH, MODE_SLASH):
            mx = float(out[0])
            my = float(out[1])
            mag = math.hypot(mx, my)
            if mag > self.min_norm_thresh and mag < 0.9999:
                out[0] = mx / mag
                out[1] = my / mag

        return np.ascontiguousarray(out, dtype=np.float32)

    def record_final(self, action: np.ndarray) -> np.ndarray:
        out = np.array(action, dtype=np.float32, copy=True)
        mx = float(out[0])
        my = float(out[1])
        if not math.isfinite(mx):
            mx = 0.0
        if not math.isfinite(my):
            my = 0.0
        n = math.hypot(mx, my)
        if n > 1.0:
            mx /= n
            my /= n
            n = 1.0
        out[0] = max(-1.0, min(1.0, mx))
        out[1] = max(-1.0, min(1.0, my))
        for i in (2, 3, 4):
            v = float(out[i])
            if not math.isfinite(v):
                v = 0.0
            out[i] = max(0.0, min(1.0, v))
        if n > 1e-4:
            self.prev_mx = mx / n
            self.prev_my = my / n
        return np.ascontiguousarray(out, dtype=np.float32)


_SPECIALIST_MAPS: tuple[str, ...] = ("rooms", "enclosed", "maze")
_DEFAULT_COMBAT_GUARD: bool = True


class AmmarBot:
    """Official release/2026-12-20 Competition Bot (obs_version=2, pure NumPy, deterministic).

    Supports automatic O(1) map-specialist switching (rooms / enclosed / maze) when
    optional weights_<map>.npz files are bundled alongside weights.npz, fast walkable-grid
    BFS maze navigation + wall-unstick guard, bridge-parity Combat Reflex Guard
    (full-speed stick normalization, 1-tick Aim-Before-Slash, Close-Range Reflex Parry),
    and bridge-parity Water-Edge + Auto Fall-Save guard (final safety veto).
    """

    obs_version: int = 2

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        water_guard: bool = True,
        nav_guard: bool = True,
        combat_guard: bool = _DEFAULT_COMBAT_GUARD,
        melee_reflex: bool = False,
    ) -> None:
        base_dir = Path(__file__).resolve().parent
        wp = Path(weights_path) if weights_path is not None else (base_dir / "weights.npz")
        self.water_guard_enabled: bool = bool(water_guard)
        self.nav_guard_enabled: bool = bool(nav_guard)
        self.combat_guard_enabled: bool = bool(combat_guard)
        self._default_actor = _NumpyActorR20(wp)
        self._specialists: dict[str, _NumpyActorR20] = {}
        if weights_path is None:
            for arena_name in _SPECIALIST_MAPS:
                sp = base_dir / f"weights_{arena_name}.npz"
                if sp.is_file():
                    self._specialists[arena_name] = _NumpyActorR20(sp)
        self._active_actor: _NumpyActorR20 = self._default_actor
        self.enc_dim: int = self._active_actor.enc_dim
        self.hidden_dim: int = self._active_actor.hidden_dim
        self.gru_dim: int = self._active_actor.gru_dim
        self.head_dim: int = self._active_actor.head_dim
        self._h = np.zeros(self.gru_dim, dtype=np.float32)
        self._ext = _Obs2Extractor()
        self._nav_guard = _MazeNavigatorR20()
        self._combat_guard = _CombatReflexGuardR20(melee_reflex=melee_reflex)
        self._water_guard = _WaterGuardR20()

    def reset(self, seed: int | None = None) -> None:
        self._ext.reset_state()
        self._nav_guard.reset_state()
        self._combat_guard.reset(self._ext.arena_w, self._ext.arena_h, self._ext.arena_diag)
        self._water_guard.reset(self._ext.arena_w, self._ext.arena_h, self._ext.arena_diag)
        if self._h.shape[0] != self._active_actor.gru_dim:
            self.gru_dim = self._active_actor.gru_dim
            self._h = np.zeros(self.gru_dim, dtype=np.float32)
        else:
            self._h.fill(0.0)

    def on_round_start(self, map_info: dict[str, Any]) -> None:
        arena_id = str(map_info.get("arena_id", "")).strip().lower() if isinstance(map_info, dict) else ""
        self._active_actor = self._specialists.get(arena_id, self._default_actor)
        self.enc_dim = self._active_actor.enc_dim
        self.hidden_dim = self._active_actor.hidden_dim
        self.head_dim = self._active_actor.head_dim
        if self._h.shape[0] != self._active_actor.gru_dim:
            self.gru_dim = self._active_actor.gru_dim
            self._h = np.zeros(self.gru_dim, dtype=np.float32)
        else:
            self._h.fill(0.0)
        self._ext.on_round_start(map_info)
        self._nav_guard.on_round_start(map_info)
        self._combat_guard.reset(self._ext.arena_w, self._ext.arena_h, self._ext.arena_diag)
        self._water_guard.reset(self._ext.arena_w, self._ext.arena_h, self._ext.arena_diag)

    def observe_map(self, map_state: dict[str, Any]) -> None:
        if self.nav_guard_enabled:
            self._nav_guard.observe_map(map_state)

    def act(self, obs: np.ndarray) -> np.ndarray:
        feat = self._ext.extract(obs)
        action, self._h = self._active_actor.act_deterministic(feat, self._h)
        if self.nav_guard_enabled:
            action = self._nav_guard.apply(obs, action)
        if self.combat_guard_enabled:
            action = self._combat_guard.apply(obs, action)
        if self.water_guard_enabled:
            action = self._water_guard.apply(obs, action)
        if self.combat_guard_enabled:
            action = self._combat_guard.record_final(action)
        return np.ascontiguousarray(action, dtype=np.float32)
