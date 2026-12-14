"""Pure-numpy 4-frame stack + engineered features for obs v2 (runs in training and submission).

Uses ONLY legal human-visible obs v2 (269 floats) and static map_info scales (arena width/height).
No LSTM needed (D25):
  - Self: 4-frame stack of self state (4 x 13) + rays/world (36) + engineered timers/geometry (14)
  - Opponents (5 slots): current v2 (14) + spatial/aim features (8) + player_id-tracked cooldowns/timers (4)
                         + player_id-aligned 3 prior frames of (dx, dy, vx, vy) (12)
  - Discs (12 slots): current v2 (10) + spatial/lethality features (7)
                      + disc_tag-aligned 3 prior frames of (dx, dy, vx, vy) (12)

Because opponents and discs are re-sorted nearest-first every tick, aligning history by obs v2's
stable `player_id` and `disc_tag` prevents slot-swapping noise in the 4-frame stack.
"""

from __future__ import annotations

import numpy as np

from allen_bot.aimbot import (
    B_VEL,
    LETHAL_SPEED,
    N_DISC,
    N_ENEMY,
    N_RAYS,
    P_VEL,
    SLASH_RANGE,
    V2_DISC_OFF,
    V2_DISC_W,
    V2_ENEMY_OFF,
    V2_ENEMY_W,
    V2_OBS_DIM,
    V2_RAY_OFF,
    V2_WORLD_OFF,
)

FRAME_STACK = 4
DASH_CD_S = 0.55
DASH_DUR_S = 0.20
SLASH_CD_S = 0.66
SLASH_DUR_S = 0.20
MAX_ROUND_S = 75.0
MELEE_LUNGE_RANGE = 4.5

SELF_RAW_W = 13
ENV_RAW_W = 36
SELF_ENG_W = 14
SELF_ENV_DIM = FRAME_STACK * SELF_RAW_W + ENV_RAW_W + SELF_ENG_W  # 52 + 36 + 14 = 102

OPP_BASE_W = 14
OPP_ENG_W = 8
OPP_TRACK_W = 4
OPP_HIST_W = (FRAME_STACK - 1) * 4  # 12
OPP_FEAT_DIM = OPP_BASE_W + OPP_ENG_W + OPP_TRACK_W + OPP_HIST_W  # 38

DISC_BASE_W = 10
DISC_ENG_W = 7
DISC_HIST_W = (FRAME_STACK - 1) * 4  # 12
DISC_FEAT_DIM = DISC_BASE_W + DISC_ENG_W + DISC_HIST_W  # 29

OPP_SLICE_START = SELF_ENV_DIM
OPP_SLICE_END = OPP_SLICE_START + N_ENEMY * OPP_FEAT_DIM
DISC_SLICE_START = OPP_SLICE_END
DISC_SLICE_END = DISC_SLICE_START + N_DISC * DISC_FEAT_DIM
TOTAL_FEAT_DIM = DISC_SLICE_END  # 102 + 190 + 348 = 640


class FeatureExtractor:
    """Stateful vectorized numpy feature extractor (M agents, works for M=1 in submission too)."""

    def __init__(self, num_agents: int = 1, frame_stack: int = FRAME_STACK, frame_skip: int = 2) -> None:
        if frame_stack != FRAME_STACK:
            raise ValueError(f"FeatureExtractor expects frame_stack={FRAME_STACK}, got {frame_stack}")
        self.M = int(num_agents)
        self.frame_stack = FRAME_STACK
        self.dt_dec = float(frame_skip) / 60.0
        self.total_dim = TOTAL_FEAT_DIM
        self.reset_all()

    def reset_all(self) -> None:
        M = self.M
        self.initialized = np.zeros(M, dtype=bool)
        self.self_hist = np.zeros((M, FRAME_STACK, SELF_RAW_W), dtype=np.float32)
        self.self_dash_cd = np.zeros(M, dtype=np.float32)
        self.self_slash_cd = np.zeros(M, dtype=np.float32)
        self.self_dash_elap = np.zeros(M, dtype=np.float32)
        self.self_slash_elap = np.zeros(M, dtype=np.float32)
        self.self_unarmed_t = np.zeros(M, dtype=np.float32)
        self.round_t = np.zeros(M, dtype=np.float32)
        self.prev_zone_r = np.ones(M, dtype=np.float32)
        self.prev_self_dash = np.zeros(M, dtype=bool)
        self.prev_self_slash = np.zeros(M, dtype=bool)

        # Opponents indexed by stable player_id in 0..5
        self.opp_hist = np.zeros((M, 6, FRAME_STACK, 4), dtype=np.float32)
        self.opp_hist_valid = np.zeros((M, 6), dtype=bool)
        self.opp_dash_cd = np.zeros((M, 6), dtype=np.float32)
        self.opp_slash_cd = np.zeros((M, 6), dtype=np.float32)
        self.opp_dash_elap = np.zeros((M, 6), dtype=np.float32)
        self.opp_slash_elap = np.zeros((M, 6), dtype=np.float32)
        self.opp_prev_dash = np.zeros((M, 6), dtype=bool)
        self.opp_prev_slash = np.zeros((M, 6), dtype=bool)

        # Discs from previous decision (matched by disc_tag + owner_id)
        self.disc_prev_present = np.zeros((M, N_DISC), dtype=bool)
        self.disc_prev_tag = np.full((M, N_DISC), -1.0, dtype=np.float32)
        self.disc_prev_owner = np.full((M, N_DISC), -1, dtype=np.int32)
        self.disc_hist = np.zeros((M, N_DISC, FRAME_STACK, 4), dtype=np.float32)

    def reset_mask(self, mask: np.ndarray) -> None:
        m = np.asarray(mask, dtype=bool)
        if not m.any():
            return
        self.initialized[m] = False
        self.self_hist[m] = 0.0
        self.self_dash_cd[m] = 0.0
        self.self_slash_cd[m] = 0.0
        self.self_dash_elap[m] = 0.0
        self.self_slash_elap[m] = 0.0
        self.self_unarmed_t[m] = 0.0
        self.round_t[m] = 0.0
        self.prev_zone_r[m] = 1.0
        self.prev_self_dash[m] = False
        self.prev_self_slash[m] = False

        self.opp_hist[m] = 0.0
        self.opp_hist_valid[m] = False
        self.opp_dash_cd[m] = 0.0
        self.opp_slash_cd[m] = 0.0
        self.opp_dash_elap[m] = 0.0
        self.opp_slash_elap[m] = 0.0
        self.opp_prev_dash[m] = False
        self.opp_prev_slash[m] = False

        self.disc_prev_present[m] = False
        self.disc_prev_tag[m] = -1.0
        self.disc_prev_owner[m] = -1
        self.disc_hist[m] = 0.0

    def transform(
        self,
        obs: np.ndarray,
        arena_wh: np.ndarray,
        alive_mask: np.ndarray | None = None,
        reset_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Transform raw obs v2 (M, 269) + arena_wh (M, 2) -> engineered stacked features (M, TOTAL_FEAT_DIM)."""
        obs = np.asarray(obs, dtype=np.float32)
        if obs.ndim != 2 or obs.shape[1] != V2_OBS_DIM:
            raise ValueError(f"Expected obs shape (M, {V2_OBS_DIM}), got {obs.shape}")
        M = obs.shape[0]
        if M != self.M:
            raise ValueError(f"Batch size mismatch: expected {self.M}, got {M}")

        if reset_mask is not None:
            self.reset_mask(reset_mask)

        alive = np.ones(M, dtype=bool) if alive_mask is None else np.asarray(alive_mask, dtype=bool)
        wh = np.asarray(arena_wh, dtype=np.float32).reshape(M, 2)
        wh3 = wh[:, None, :]
        diag = np.linalg.norm(wh, axis=-1)
        zone_init_r = np.hypot(wh[:, 0] * 0.5, wh[:, 1] * 0.5) + 1.0
        rows = np.arange(M)

        me = obs[:, 0:13]  # (M, 13)
        rays = obs[:, V2_RAY_OFF : V2_RAY_OFF + 2 * N_RAYS]  # (M, 32)
        zone_r = obs[:, V2_WORLD_OFF]  # (M,)
        zone_c = obs[:, V2_WORLD_OFF + 1 : V2_WORLD_OFF + 3]  # (M, 2)
        players_alive_norm = obs[:, V2_WORLD_OFF + 3 : V2_WORLD_OFF + 4] * (1.0 / 6.0)

        # --- 1. Self 4-frame stack & timers
        first = alive & ~self.initialized
        cont = alive & self.initialized
        if first.any():
            self.self_hist[first] = me[first, None, :]
            self.prev_zone_r[first] = zone_r[first]
            self.prev_self_dash[first] = me[first, 9] > 0.5
            self.prev_self_slash[first] = me[first, 10] > 0.5
            self.initialized[first] = True
        if cont.any():
            self.self_hist[cont, 1:] = self.self_hist[cont, :-1]
            self.self_hist[cont, 0] = me[cont]

            dt = self.dt_dec
            self.round_t[cont] = np.minimum(self.round_t[cont] + dt / MAX_ROUND_S, 1.5)
            dashing = me[cont, 9] > 0.5
            slashing = me[cont, 10] > 0.5
            armed = me[cont, 6] > 0.5

            self.self_dash_cd[cont] = np.maximum(self.self_dash_cd[cont] - dt / DASH_CD_S, 0.0)
            self.self_slash_cd[cont] = np.maximum(self.self_slash_cd[cont] - dt / SLASH_CD_S, 0.0)
            self.self_dash_cd[cont] = np.where(dashing & ~self.prev_self_dash[cont], 1.0, self.self_dash_cd[cont])
            self.self_slash_cd[cont] = np.where(slashing & ~self.prev_self_slash[cont], 1.0, self.self_slash_cd[cont])
            self.self_dash_elap[cont] = np.where(dashing, np.minimum(self.self_dash_elap[cont] + dt / DASH_DUR_S, 1.5), 0.0)
            self.self_slash_elap[cont] = np.where(slashing, np.minimum(self.self_slash_elap[cont] + dt / SLASH_DUR_S, 1.5), 0.0)
            self.self_unarmed_t[cont] = np.where(~armed, np.minimum(self.self_unarmed_t[cont] + dt / 3.0, 1.0), 0.0)
            self.prev_self_dash[cont] = dashing
            self.prev_self_slash[cont] = slashing

        zone_dr = np.clip((self.prev_zone_r - zone_r) * 100.0, -1.0, 1.0)
        self.prev_zone_r = np.where(alive, zone_r, self.prev_zone_r)

        my_speed_norm = np.linalg.norm(me[:, 2:4], axis=-1)
        min_wall_norm = np.clip(rays[:, 0::2].min(axis=1) * diag * 0.1, 0.0, 2.0)
        min_haz_norm = np.clip(rays[:, 1::2].min(axis=1) * diag * 0.1, 0.0, 2.0)
        dist_zc_u = np.linalg.norm((me[:, 0:2] - zone_c) * (wh * 0.5), axis=-1)
        dist_zc_norm = np.clip(dist_zc_u * 0.05, 0.0, 2.0)
        zone_edge_norm = np.clip((zone_r * zone_init_r - dist_zc_u) * 0.05, -1.0, 2.0)
        zone_shrinking = (zone_r < 0.999).astype(np.float32)
        sd_imminent = np.clip((self.round_t * MAX_ROUND_S - 35.0) / 10.0, 0.0, 1.0)

        self_eng = np.stack(
            [
                my_speed_norm,
                min_wall_norm,
                min_haz_norm,
                dist_zc_norm,
                zone_edge_norm,
                zone_shrinking,
                zone_dr,
                self.self_dash_cd,
                self.self_slash_cd,
                self.self_dash_elap,
                self.self_slash_elap,
                self.self_unarmed_t,
                self.round_t,
                sd_imminent,
            ],
            axis=-1,
        ).astype(np.float32)

        self_env_out = np.concatenate(
            [
                self.self_hist.reshape(M, -1),
                rays,
                zone_r[:, None],
                zone_c,
                players_alive_norm,
                self_eng,
            ],
            axis=-1,
        )

        # --- 2. Opponents: ID-aligned 4-frame stack + cooldowns + spatial features
        opp_raw = obs[:, V2_ENEMY_OFF : V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(M, N_ENEMY, V2_ENEMY_W)
        opp_alive = (opp_raw[:, :, 4] > 0.5) & alive[:, None]
        opp_base = opp_raw[:, :, 0:14]  # (M, 5, 14)
        opp_pid = np.clip(np.rint(opp_raw[:, :, 14]).astype(np.int64), 0, 5)

        # Decay opponent cooldowns for alive learner rows
        if cont.any():
            dt = self.dt_dec
            self.opp_dash_cd[cont] = np.maximum(self.opp_dash_cd[cont] - dt / DASH_CD_S, 0.0)
            self.opp_slash_cd[cont] = np.maximum(self.opp_slash_cd[cont] - dt / SLASH_CD_S, 0.0)

        # Scatter updates into ID-keyed tables for every visible alive opponent
        # (M, 5) -> update slot (m, pid)
        am, slot = np.nonzero(opp_alive)
        if am.size > 0:
            pids = opp_pid[am, slot]
            cur_xyv = opp_base[am, slot, 0:4]
            was_valid = self.opp_hist_valid[am, pids]
            # New opponent in this round: fill all 4 history slots
            nv = ~was_valid
            if nv.any():
                self.opp_hist[am[nv], pids[nv]] = cur_xyv[nv, None, :]
                self.opp_hist_valid[am[nv], pids[nv]] = True
                self.opp_prev_dash[am[nv], pids[nv]] = opp_base[am[nv], slot[nv], 10] > 0.5
                self.opp_prev_slash[am[nv], pids[nv]] = opp_base[am[nv], slot[nv], 11] > 0.5
            # Continuing opponent: shift history and update timers
            if was_valid.any():
                am_c, pid_c, sl_c = am[was_valid], pids[was_valid], slot[was_valid]
                self.opp_hist[am_c, pid_c, 1:] = self.opp_hist[am_c, pid_c, :-1]
                self.opp_hist[am_c, pid_c, 0] = cur_xyv[was_valid]
                od = opp_base[am_c, sl_c, 10] > 0.5
                os_ = opp_base[am_c, sl_c, 11] > 0.5
                self.opp_dash_cd[am_c, pid_c] = np.where(od & ~self.opp_prev_dash[am_c, pid_c], 1.0, self.opp_dash_cd[am_c, pid_c])
                self.opp_slash_cd[am_c, pid_c] = np.where(os_ & ~self.opp_prev_slash[am_c, pid_c], 1.0, self.opp_slash_cd[am_c, pid_c])
                self.opp_dash_elap[am_c, pid_c] = np.where(od, np.minimum(self.opp_dash_elap[am_c, pid_c] + self.dt_dec / DASH_DUR_S, 1.5), 0.0)
                self.opp_slash_elap[am_c, pid_c] = np.where(os_, np.minimum(self.opp_slash_elap[am_c, pid_c] + self.dt_dec / SLASH_DUR_S, 1.5), 0.0)
                self.opp_prev_dash[am_c, pid_c] = od
                self.opp_prev_slash[am_c, pid_c] = os_

        # Gather tracked features back into current nearest-first 5 slots
        opp_hist_prior = self.opp_hist[rows[:, None], opp_pid, 1:, :].reshape(M, N_ENEMY, OPP_HIST_W)
        opp_track = np.stack(
            [
                self.opp_dash_cd[rows[:, None], opp_pid],
                self.opp_slash_cd[rows[:, None], opp_pid],
                self.opp_dash_elap[rows[:, None], opp_pid],
                self.opp_slash_elap[rows[:, None], opp_pid],
            ],
            axis=-1,
        )

        # Engineered spatial features for opponents
        opp_pos_u = opp_base[:, :, 0:2] * wh3
        opp_dist_u = np.linalg.norm(opp_pos_u, axis=-1)
        inv_opp_d = 1.0 / np.maximum(opp_dist_u, 1e-5)
        opp_dir = opp_pos_u * inv_opp_d[:, :, None]
        rel_vel_norm = opp_base[:, :, 2:4] - me[:, None, 2:4]
        opp_closing = -(rel_vel_norm * opp_dir).sum(axis=-1)
        my_face_dot_opp = (me[:, None, 4:6] * opp_dir).sum(axis=-1)
        opp_face_dot_me = -(opp_base[:, :, 5:7] * opp_dir).sum(axis=-1)
        opp_eng = np.stack(
            [
                np.clip(opp_dist_u * 0.05, 0.0, 2.0),
                opp_dir[:, :, 0],
                opp_dir[:, :, 1],
                np.clip(opp_closing, -2.0, 2.0),
                my_face_dot_opp,
                opp_face_dot_me,
                (opp_dist_u < SLASH_RANGE + 0.3).astype(np.float32),
                (opp_dist_u < MELEE_LUNGE_RANGE).astype(np.float32),
            ],
            axis=-1,
        )

        opp_out = np.concatenate([opp_base, opp_eng, opp_track, opp_hist_prior], axis=-1)
        opp_out *= opp_alive[:, :, None]

        # --- 3. Discs: disc_tag-aligned 4-frame stack + spatial/lethality features
        disc_raw = obs[:, V2_DISC_OFF : V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(M, N_DISC, V2_DISC_W)
        disc_present = (disc_raw[:, :, 6] > 0.5) & alive[:, None]
        disc_base = np.concatenate([disc_raw[:, :, 0:8], disc_raw[:, :, 9:11]], axis=-1)  # (M, 12, 10)
        disc_owner = np.rint(disc_raw[:, :, 8]).astype(np.int32)
        disc_tag = disc_raw[:, :, 11]
        cur_d_xyv = disc_raw[:, :, 0:4]  # (M, 12, 4)

        # Match each current disc slot i against previous tick's disc slot j
        # (M, 12, 12) boolean match matrix
        match = (
            disc_present[:, :, None]
            & self.disc_prev_present[:, None, :]
            & (np.abs(disc_tag[:, :, None] - self.disc_prev_tag[:, None, :]) < 1e-4)
            & (disc_owner[:, :, None] == self.disc_prev_owner[:, None, :])
        )
        has_match = match.any(axis=-1)  # (M, 12)
        match_j = np.argmax(match, axis=-1)  # (M, 12)

        new_disc_hist = np.broadcast_to(cur_d_xyv[:, :, None, :], (M, N_DISC, FRAME_STACK, 4)).copy()
        if has_match.any():
            prev_matched = self.disc_hist[rows[:, None], match_j]  # (M, 12, 4, 4)
            new_disc_hist[:, :, 1:, :] = np.where(
                has_match[:, :, None, None], prev_matched[:, :, :-1, :], new_disc_hist[:, :, 1:, :]
            )
        new_disc_hist *= disc_present[:, :, None, None]

        # Persist current disc tracking state for next decision (only update alive rows)
        if alive.any():
            self.disc_hist[alive] = new_disc_hist[alive]
            self.disc_prev_present[alive] = disc_present[alive]
            self.disc_prev_tag[alive] = np.where(disc_present[alive], disc_tag[alive], -1.0)
            self.disc_prev_owner[alive] = np.where(disc_present[alive], disc_owner[alive], -1)

        disc_pos_u = disc_raw[:, :, 0:2] * wh3
        disc_dist_u = np.linalg.norm(disc_pos_u, axis=-1)
        inv_disc_d = 1.0 / np.maximum(disc_dist_u, 1e-5)
        disc_dir = disc_pos_u * inv_disc_d[:, :, None]
        disc_spd_norm = np.linalg.norm(disc_raw[:, :, 2:4], axis=-1)
        disc_spd_u = disc_spd_norm * B_VEL
        disc_dropped = disc_raw[:, :, 10] > 0.5
        disc_mine = disc_raw[:, :, 7] > 0.5
        disc_lethal = disc_present & ~disc_dropped & (disc_spd_u > LETHAL_SPEED)
        disc_enemy_lethal = disc_lethal & ~disc_mine
        my_face_dot_disc = (me[:, None, 4:6] * disc_dir).sum(axis=-1)

        disc_eng = np.stack(
            [
                np.clip(disc_dist_u * 0.05, 0.0, 2.0),
                disc_dir[:, :, 0],
                disc_dir[:, :, 1],
                disc_spd_norm,
                disc_lethal.astype(np.float32),
                disc_enemy_lethal.astype(np.float32),
                my_face_dot_disc,
            ],
            axis=-1,
        )

        disc_hist_prior = new_disc_hist[:, :, 1:, :].reshape(M, N_DISC, DISC_HIST_W)
        disc_out = np.concatenate([disc_base, disc_eng, disc_hist_prior], axis=-1)
        disc_out *= disc_present[:, :, None]

        out = np.concatenate(
            [self_env_out, opp_out.reshape(M, -1), disc_out.reshape(M, -1)],
            axis=-1,
        ).astype(np.float32, copy=False)
        if (~alive).any():
            out[~alive] = 0.0
        return out
