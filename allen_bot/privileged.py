"""Privileged training-only state extractor for allen-bot's asymmetric critic (HANDOFF.md step 5).

NEVER imported or shipped in tournament submissions.

Gives the critic full training-time simulator information that obs v2 hides from the actor:
  - Exact 60 Hz per-tick cooldowns & active timers for ALL 6 seats (tracked from Rust tick_stats + all-seat obs)
  - Exact per-round cumulative stats (kills, parries, throws) for all 6 seats
  - Exact opponent identities (learner / aimbot / chaser / spammer / snapshot) and continuous aimbot skill
  - Every opponent's own 16-ray wall & hazard clearances (including facing-direction clearance)
  - Exact round clock (tick / 4500), time-to-sudden-death, sudden-death flag, and current shaping_scale
  - Arena geometry metadata (dimensions, wall/hazard/wet/prop counts)
  - Match composition breakdown (alive learners, opponents by type, mean/max alive opponent skill)
  - Current shaping potential Phi(s) and clipped episode return
  - Per-disc owner identity/skill and threat to OTHER alive players (predicting imminent opponent deaths)
"""

from __future__ import annotations

import numpy as np

from allen_bot.aimbot import (
    B_VEL,
    DISC_R,
    DT,
    LETHAL_SPEED,
    N_DISC,
    N_ENEMY,
    N_RAYS,
    PLAYER_R,
    RAY_DIRS,
    V2_DISC_OFF,
    V2_DISC_W,
    V2_ENEMY_OFF,
    V2_ENEMY_W,
    V2_OBS_DIM,
    V2_RAY_OFF,
)

# Rust tick_stats indices (sim_core/src/state.rs)
S_KILLS = 0
S_DEATHS = 2
S_PARRY = 8
S_THROWS = 12
S_DASHES = 13
S_SLASHES = 14

DASH_CD_S = 0.55
DASH_DUR_S = 0.20
SLASH_CD_S = 0.66
SLASH_DUR_S = 0.20
FALL_DUR_S = 0.74
MAX_ROUND_TICKS = 4500.0
SD_START_TICKS = 2700.0

# Layout dimensions
PRIV_SELF_DIM = 33
PRIV_OPP_DIM = 22
PRIV_DISC_DIM = 8

PRIV_OPP_START = PRIV_SELF_DIM
PRIV_OPP_END = PRIV_OPP_START + N_ENEMY * PRIV_OPP_DIM
PRIV_DISC_START = PRIV_OPP_END
PRIV_DISC_END = PRIV_DISC_START + N_DISC * PRIV_DISC_DIM
SD_AT = 11  # in PRIV_SELF: time to sudden death; two further: does it run
PRIV_TOTAL_DIM = PRIV_DISC_END  # 33 + 5*22 + 12*8 = 239


def build_arena_meta(arena_infos: list[dict], arena_wh: np.ndarray) -> np.ndarray:
    """Precompute static per-arena metadata (num_arenas, 8) float32 from map_info dicts."""
    n = len(arena_infos)
    meta = np.zeros((n, 8), dtype=np.float32)
    for i, mi in enumerate(arena_infos):
        w, h = float(arena_wh[i, 0]), float(arena_wh[i, 1])
        diag = float(np.hypot(w, h))
        meta[i, 0] = w / 50.0
        meta[i, 1] = h / 50.0
        meta[i, 2] = diag / 70.0
        meta[i, 3] = np.clip(w / max(h, 1.0) - 1.0, -2.0, 2.0)
        meta[i, 4] = min(len(mi.get("solid_walls", ())) / 100.0, 3.0)
        meta[i, 5] = min(len(mi.get("lethal_hazards", ())) / 50.0, 3.0)
        meta[i, 6] = min(len(mi.get("wet_floor_shapes", ())) / 20.0, 3.0)
        meta[i, 7] = min(len(mi.get("breakable_props", ())) / 50.0, 3.0)
    return meta


class PrivilegedTracker:
    """Tracks exact 60 Hz full-sim state across all N matches x 6 seats for the privileged critic."""

    def __init__(self, num_envs: int, learner_seats: int, arena_meta: np.ndarray) -> None:
        self.N = int(num_envs)
        self.L = int(learner_seats)
        self.arena_meta = np.asarray(arena_meta, dtype=np.float32)
        self.reset_all()

    def reset_all(self) -> None:
        N = self.N
        self.round_tick = np.zeros(N, dtype=np.int32)
        self.dash_cd = np.zeros((N, 6), dtype=np.float32)
        self.slash_cd = np.zeros((N, 6), dtype=np.float32)
        self.dash_rem = np.zeros((N, 6), dtype=np.float32)
        self.slash_rem = np.zeros((N, 6), dtype=np.float32)
        self.invuln_rem = np.zeros((N, 6), dtype=np.float32)
        self.stun_elap = np.zeros((N, 6), dtype=np.float32)
        self.fall_elap = np.zeros((N, 6), dtype=np.float32)
        self.prev_dash = np.zeros((N, 6), dtype=bool)
        self.prev_slash = np.zeros((N, 6), dtype=bool)
        self.kills = np.zeros((N, 6), dtype=np.float32)
        self.parries = np.zeros((N, 6), dtype=np.float32)
        self.throws = np.zeros((N, 6), dtype=np.float32)
        self.all_alive = np.ones((N, 6), dtype=bool)

    def reset_envs(self, mask: np.ndarray) -> None:
        m = np.asarray(mask, dtype=bool)
        if not m.any():
            return
        self.round_tick[m] = 0
        self.dash_cd[m] = 0.0
        self.slash_cd[m] = 0.0
        self.dash_rem[m] = 0.0
        self.slash_rem[m] = 0.0
        self.invuln_rem[m] = 0.0
        self.stun_elap[m] = 0.0
        self.fall_elap[m] = 0.0
        self.prev_dash[m] = False
        self.prev_slash[m] = False
        self.kills[m] = 0.0
        self.parries[m] = 0.0
        self.throws[m] = 0.0
        self.all_alive[m] = True

    def see(self, clocks: np.ndarray, alive: np.ndarray, sd_start: np.ndarray) -> None:
        """D243 (--true-critic), before the features are built: the game's own clocks, from VecSimCore.get_clocks (N, 6, 4), in place of what on_tick counted. A slash out of
        a dash gives the rest of the dash back, a parry, a clash and a caught disc set the slash clock: on_tick knows none of that (1 to 2% of the moments wrong).
        The stun input says what is left of it, and the one that repeated the dash (as "can't be hit") how long the player has been recalling.
        alive (N, 6): who is alive now; before the first tick of a round all six seats counted, also the empty ones. sd_start (N,): VecSimCore.get_sd_start."""
        self.dash_cd[:], self.slash_cd[:], self.stun_elap[:] = clocks[:, :, 0], clocks[:, :, 1], clocks[:, :, 2]
        self.invuln_rem[:] = clocks[:, :, 3] * np.float32(DASH_DUR_S)
        self.dash_rem[:] = np.clip(self.dash_cd - np.float32(DASH_CD_S - DASH_DUR_S), 0.0, DASH_DUR_S) * self.prev_dash  # .35 s of the clock are left when a dash is over, or stopped
        self.slash_rem[:] = np.clip(self.slash_cd - np.float32(SLASH_CD_S - SLASH_DUR_S), 0.0, SLASH_DUR_S) * (self.prev_slash & (self.slash_cd <= SLASH_CD_S))
        self.all_alive[:] = alive
        self.sd_start = np.ceil(np.asarray(sd_start, np.float64) / DT - 1e-3).astype(np.float32)  # the first tick with it (45 s: 2,700)

    def put_sudden_death(self, out: np.ndarray, alive: np.ndarray) -> np.ndarray:
        """D243: how far off sudden death is and whether it runs, by its own start in this round (sd_curriculum) and not always 45 s. In place; alive (N, L)."""
        rt, x = self.round_tick.astype(np.float32), out.reshape(self.N, self.L, -1)
        x[:, :, SD_AT] = np.clip((self.sd_start - rt) / SD_START_TICKS, 0.0, 1.0)[:, None] * alive
        x[:, :, SD_AT + 2] = (rt >= self.sd_start)[:, None] * alive
        return out

    def on_tick(
        self,
        obs_next: np.ndarray,
        alive_after: np.ndarray,
        stats: np.ndarray,
        fin: np.ndarray,
        live: np.ndarray,
    ) -> None:
        """Update exact 60 Hz timers/counters after one VecSimCore tick.

        obs_next: (N, 6, 269) or (N, 6, 179) post-tick observations (post-reset on fin envs).
        alive_after: (N, 6) bool pre-reset alive flags from VecSimCore.step.
        stats: (N, 6, 15) int32 per-tick Rust event counters.
        fin: (N,) bool matches that finished on this tick.
        live: (N,) bool matches that were active on this tick.
        """
        upd = live & ~fin
        if upd.any():
            self.round_tick[upd] += 1
            self.all_alive[upd] = alive_after[upd]

            self.dash_cd[upd] = np.maximum(self.dash_cd[upd] - DT, 0.0)
            self.slash_cd[upd] = np.maximum(self.slash_cd[upd] - DT, 0.0)
            self.dash_rem[upd] = np.maximum(self.dash_rem[upd] - DT, 0.0)
            self.slash_rem[upd] = np.maximum(self.slash_rem[upd] - DT, 0.0)
            self.invuln_rem[upd] = np.maximum(self.invuln_rem[upd] - DT, 0.0)

            st_u = stats[upd]
            self.kills[upd] += st_u[:, :, S_KILLS]
            self.parries[upd] += st_u[:, :, S_PARRY]
            self.throws[upd] += st_u[:, :, S_THROWS]

            is_v2 = obs_next.shape[-1] == V2_OBS_DIM
            if is_v2:
                dashing = obs_next[upd, :, 9] > 0.5
                slashing = obs_next[upd, :, 10] > 0.5
                stunned = obs_next[upd, :, 11] > 0.5
                falling = obs_next[upd, :, 12] > 0.5
            else:
                dashing = np.zeros_like(self.prev_dash[upd])
                slashing = np.zeros_like(self.prev_slash[upd])
                stunned = np.zeros_like(self.prev_dash[upd])
                falling = np.zeros_like(self.prev_dash[upd])

            dash_trig = (st_u[:, :, S_DASHES] > 0) | (dashing & ~self.prev_dash[upd])
            slash_trig = (st_u[:, :, S_SLASHES] > 0) | (slashing & ~self.prev_slash[upd])

            self.dash_cd[upd] = np.where(dash_trig, DASH_CD_S, self.dash_cd[upd])
            self.slash_cd[upd] = np.where(slash_trig, SLASH_CD_S, self.slash_cd[upd])
            self.dash_rem[upd] = np.where(dash_trig, DASH_DUR_S, np.where(dashing, self.dash_rem[upd], 0.0))
            self.slash_rem[upd] = np.where(slash_trig, SLASH_DUR_S, np.where(slashing, self.slash_rem[upd], 0.0))
            self.invuln_rem[upd] = np.where(dash_trig, DASH_DUR_S, self.invuln_rem[upd])
            self.stun_elap[upd] = np.where(stunned, np.minimum(self.stun_elap[upd] + DT, 2.0), 0.0)
            self.fall_elap[upd] = np.where(falling, np.minimum(self.fall_elap[upd] + DT, FALL_DUR_S), 0.0)

            self.prev_dash[upd] = dashing
            self.prev_slash[upd] = slashing

        if fin.any():
            self.reset_envs(fin)

    def build_features(
        self,
        all_obs: np.ndarray,
        alive_learners: np.ndarray,
        arena_indices: np.ndarray,
        arena_wh: np.ndarray,
        bot_types: np.ndarray,
        is_snap: np.ndarray,
        aimbot_bucket: np.ndarray,
        aimbot_skills: np.ndarray,
        shaping_scale: float,
        cur_potential: np.ndarray,
        ep_ret: np.ndarray,
        slow_kills: bool = False,  # D243: a disc that is not dropped kills at any speed
    ) -> np.ndarray:
        """Build (N * L, PRIV_TOTAL_DIM) float32 privileged critic vector aligned to obs v2 slots.

        Parameters
        ----------
        all_obs : (N, 6, 269) float32
        alive_learners : (N, L) bool
        arena_indices : (N,) int64
        arena_wh : (N, 2) float32
        bot_types : (N, 6) int32 (0=aimbot/python, 2=chaser, 3=spammer)
        is_snap : (N, 6) bool
        aimbot_bucket : (N, 6) int64
        aimbot_skills : (B,) float32 skill value per aimbot bucket
        shaping_scale : float
        cur_potential : (N, L) float32 current Phi(s) for each learner seat
        ep_ret : (N, L) float64 cumulative episode return for each learner seat
        """
        N, L = self.N, self.L
        M = N * L
        if all_obs.shape[-1] != V2_OBS_DIM:
            return np.zeros((M, PRIV_TOTAL_DIM), dtype=np.float32)

        # --- Per-seat identity one-hot (N, 6, 5): [learner, aimbot, chaser, spammer, snapshot] + skill (N, 6)
        seat_idx = np.arange(6)[None, :]  # (1, 6)
        is_learner = np.broadcast_to(seat_idx < L, (N, 6))
        is_snap_b = is_snap & ~is_learner
        is_chaser = (~is_learner) & (~is_snap_b) & (bot_types == 2)
        is_spammer = (~is_learner) & (~is_snap_b) & (bot_types == 3)
        is_aimbot = (~is_learner) & (~is_snap_b) & (bot_types == 0)

        seat_type = np.stack(
            [
                is_learner.astype(np.float32),
                is_aimbot.astype(np.float32),
                is_chaser.astype(np.float32),
                is_spammer.astype(np.float32),
                is_snap_b.astype(np.float32),
            ],
            axis=-1,
        )  # (N, 6, 5)
        seat_skill = np.where(is_aimbot, aimbot_skills[aimbot_bucket], 0.0).astype(np.float32)  # (N, 6)

        # --- Per-seat 16-ray clearance summary from all_obs (N, 6, 6)
        diag = np.linalg.norm(arena_wh, axis=-1)  # (N,)
        rays_all = all_obs[:, :, V2_RAY_OFF : V2_RAY_OFF + 2 * N_RAYS].reshape(N, 6, N_RAYS, 2)
        wall_u = rays_all[:, :, :, 0] * diag[:, None, None]  # (N, 6, 16)
        haz_u = rays_all[:, :, :, 1] * diag[:, None, None]
        min_wall = np.clip(wall_u.min(axis=-1) * 0.1, 0.0, 2.0)
        mean_wall = np.clip(wall_u.mean(axis=-1) * 0.1, 0.0, 2.0)
        min_haz = np.clip(haz_u.min(axis=-1) * 0.1, 0.0, 2.0)
        mean_haz = np.clip(haz_u.mean(axis=-1) * 0.1, 0.0, 2.0)
        # Facing-direction ray index for each seat
        facing = all_obs[:, :, 4:6]  # (N, 6, 2)
        ray_dots = np.einsum("nsd,rd->nsr", facing, RAY_DIRS)  # (N, 6, 16)
        front_idx = np.argmax(ray_dots, axis=-1)  # (N, 6)
        ni_g = np.arange(N)[:, None]
        si_g = np.arange(6)[None, :]
        front_wall = np.clip(wall_u[ni_g, si_g, front_idx] * 0.1, 0.0, 2.0)
        front_haz = np.clip(haz_u[ni_g, si_g, front_idx] * 0.1, 0.0, 2.0)

        # Assemble full per-seat privileged vector (N, 6, 22)
        seat_timers = np.stack(
            [
                self.dash_cd / DASH_CD_S,
                self.slash_cd / SLASH_CD_S,
                self.dash_rem / DASH_DUR_S,
                self.slash_rem / SLASH_DUR_S,
                self.invuln_rem / DASH_DUR_S,
                np.clip(self.stun_elap, 0.0, 2.0),
                np.clip(self.fall_elap / FALL_DUR_S, 0.0, 1.5),
            ],
            axis=-1,
        )  # (N, 6, 7)
        seat_rays = np.stack([min_wall, mean_wall, min_haz, mean_haz, front_wall, front_haz], axis=-1)  # (N, 6, 6)
        seat_stats = np.stack(
            [
                np.clip(self.kills * 0.2, 0.0, 2.0),
                np.clip(self.parries * 0.2, 0.0, 2.0),
                np.clip(self.throws * 0.1, 0.0, 2.0),
            ],
            axis=-1,
        )  # (N, 6, 3)
        seat_priv_full = np.concatenate(
            [seat_type, seat_skill[:, :, None], seat_timers, seat_rays, seat_stats], axis=-1
        ).astype(np.float32)  # (N, 6, 22)

        # --- 1. PRIV_SELF (N, L, 33)
        alive6 = self.all_alive  # (N, 6)
        learners_alive_cnt = (alive6 & is_learner).sum(axis=1) / 6.0
        opps_alive_m = alive6 & ~is_learner
        opps_alive_cnt = opps_alive_m.sum(axis=1) / 6.0
        aimbots_alive_cnt = (alive6 & is_aimbot).sum(axis=1) / 6.0
        chasers_alive_cnt = (alive6 & is_chaser).sum(axis=1) / 6.0
        spammers_alive_cnt = (alive6 & is_spammer).sum(axis=1) / 6.0
        snaps_alive_cnt = (alive6 & is_snap_b).sum(axis=1) / 6.0
        opp_skill_alive = np.where(opps_alive_m, seat_skill, 0.0)
        mean_opp_skill = opp_skill_alive.sum(axis=1) / np.maximum(opps_alive_m.sum(axis=1), 1)
        max_opp_skill = opp_skill_alive.max(axis=1)

        rt = self.round_tick.astype(np.float32)
        clock_feat = np.stack(
            [
                np.clip(rt / MAX_ROUND_TICKS, 0.0, 1.5),
                np.clip((SD_START_TICKS - rt) / SD_START_TICKS, 0.0, 1.0),
                np.clip((MAX_ROUND_TICKS - rt) / MAX_ROUND_TICKS, 0.0, 1.0),
                (rt >= SD_START_TICKS).astype(np.float32),
                np.full(N, float(shaping_scale), dtype=np.float32),
            ],
            axis=-1,
        )  # (N, 5)
        arena_feat = self.arena_meta[arena_indices]  # (N, 8)
        comp_feat = np.stack(
            [
                learners_alive_cnt,
                opps_alive_cnt,
                aimbots_alive_cnt,
                chasers_alive_cnt,
                spammers_alive_cnt,
                snaps_alive_cnt,
                mean_opp_skill,
                max_opp_skill,
            ],
            axis=-1,
        ).astype(np.float32)  # (N, 8)
        global_env_feat = np.concatenate([clock_feat, arena_feat, comp_feat], axis=-1)  # (N, 21)
        global_rep = np.broadcast_to(global_env_feat[:, None, :], (N, L, 21))

        self_timers_L = seat_timers[:, :L, :]  # (N, L, 7)
        self_stats_L = seat_stats[:, :L, :]  # (N, L, 3)
        self_rew_ctx = np.stack(
            [
                np.clip(cur_potential, -2.0, 2.0).astype(np.float32),
                np.clip(ep_ret, -3.0, 3.0).astype(np.float32) * (1.0 / 3.0),
            ],
            axis=-1,
        )  # (N, L, 2)
        priv_self = np.concatenate([self_timers_L, self_stats_L, global_rep, self_rew_ctx], axis=-1)  # (N, L, 33)

        # --- 2. PRIV_OPP (N, L, 5, 22) aligned to each learner's 5 nearest-first opponent slots
        learner_raw = all_obs[:, :L, :]  # (N, L, 269)
        opp_raw = learner_raw[:, :, V2_ENEMY_OFF : V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(
            N, L, N_ENEMY, V2_ENEMY_W
        )
        opp_alive_slot = (opp_raw[:, :, :, 4] > 0.5) & alive_learners[:, :, None]  # (N, L, 5)
        opp_pid = np.clip(np.rint(opp_raw[:, :, :, 14]).astype(np.int64), 0, 5)  # (N, L, 5)
        n_idx3 = np.arange(N)[:, None, None]
        priv_opp = seat_priv_full[n_idx3, opp_pid] * opp_alive_slot[:, :, :, None]  # (N, L, 5, 22)

        # --- 3. PRIV_DISC (N, L, 12, 8) aligned to each learner's 12 nearest-first disc slots
        disc_raw = learner_raw[:, :, V2_DISC_OFF : V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(
            N, L, N_DISC, V2_DISC_W
        )
        disc_present = (disc_raw[:, :, :, 6] > 0.5) & alive_learners[:, :, None]  # (N, L, 12)
        disc_owner_raw = np.rint(disc_raw[:, :, :, 8]).astype(np.int64)  # -1..5
        disc_has_owner = disc_present & (disc_owner_raw >= 0) & (disc_owner_raw < 6)
        disc_oid = np.clip(disc_owner_raw, 0, 5)
        disc_owner_type = seat_type[n_idx3, disc_oid] * disc_has_owner[:, :, :, None]  # (N, L, 12, 5)
        disc_owner_skill = (seat_skill[n_idx3, disc_oid] * disc_has_owner).astype(np.float32)[:, :, :, None]

        # Compute each disc's distance & danger to the closest OTHER alive player (excluding self & disc owner)
        # Only compute expensive (6-player) pairwise geometry for actually present / lethal discs.
        half_wh = arena_wh * 0.5  # (N, 2)
        p_pos_all = all_obs[:, :, 0:2] * half_wh[:, None, :]  # (N, 6, 2)
        me_pos = p_pos_all[:, :L, :]  # (N, L, 2)
        d_pos_rel = disc_raw[:, :, :, 0:2] * arena_wh[:, None, None, :]  # (N, L, 12, 2)
        d_vel = disc_raw[:, :, :, 2:4] * B_VEL  # (N, L, 12, 2)
        d_spd_sq = d_vel[:, :, :, 0] ** 2 + d_vel[:, :, :, 1] ** 2
        d_dropped = disc_raw[:, :, :, 10] > 0.5
        d_lethal = disc_present & ~d_dropped & (d_spd_sq > (0.0 if slow_kills else LETHAL_SPEED * LETHAL_SPEED))

        min_dist_other_norm = np.zeros((N, L, N_DISC), dtype=np.float32)
        max_danger_other = np.zeros((N, L, N_DISC), dtype=np.float32)
        if disc_present.any():
            en, el, ek = np.nonzero(disc_present)
            d_wpos = me_pos[en, el] + d_pos_rel[en, el, ek]  # (K, 2)
            p_other = p_pos_all[en]  # (K, 6, 2)
            rel_q = d_wpos[:, None, :] - p_other  # (K, 6, 2)
            dist_q = np.sqrt(rel_q[:, :, 0] ** 2 + rel_q[:, :, 1] ** 2)  # (K, 6)
            q_ids = np.arange(6)[None, :]
            own_k = disc_owner_raw[en, el, ek][:, None]
            valid_q = alive6[en] & (q_ids != el[:, None]) & (q_ids != own_k)  # (K, 6)
            md = np.where(valid_q, dist_q, np.inf).min(axis=-1)
            min_dist_other_norm[en, el, ek] = np.where(np.isfinite(md), np.clip(md * 0.05, 0.0, 1.0), 0.0)

            leth_k = d_lethal[en, el, ek]
            if leth_k.any():
                rel_l = rel_q[leth_k]  # (Kl, 6, 2)
                vel_l = d_vel[en[leth_k], el[leth_k], ek[leth_k]]  # (Kl, 2)
                val_l = valid_q[leth_k]  # (Kl, 6)
                vv = np.maximum(vel_l[:, 0] ** 2 + vel_l[:, 1] ** 2, 1e-6)[:, None]
                t_ca = np.clip(-(rel_l[:, :, 0] * vel_l[:, 0:1] + rel_l[:, :, 1] * vel_l[:, 1:2]) / vv, 0.0, 0.6)
                mx = rel_l[:, :, 0] + vel_l[:, 0:1] * t_ca
                my = rel_l[:, :, 1] + vel_l[:, 1:2] * t_ca
                miss_q = np.sqrt(mx * mx + my * my)
                danger_q = np.exp(-np.maximum(miss_q - PLAYER_R - DISC_R, 0.0) / 0.75) * np.exp(-t_ca / 0.25)
                max_danger_other[en[leth_k], el[leth_k], ek[leth_k]] = np.where(val_l, danger_q, 0.0).max(axis=-1)

        priv_disc = np.concatenate(
            [
                disc_owner_type,
                disc_owner_skill,
                min_dist_other_norm[:, :, :, None],
                max_danger_other[:, :, :, None],
            ],
            axis=-1,
        ) * disc_present[:, :, :, None]  # (N, L, 12, 8)

        out = np.concatenate(
            [
                priv_self.reshape(M, PRIV_SELF_DIM),
                priv_opp.reshape(M, N_ENEMY * PRIV_OPP_DIM),
                priv_disc.reshape(M, N_DISC * PRIV_DISC_DIM),
            ],
            axis=-1,
        ).astype(np.float32, copy=False)
        dead_flat = ~alive_learners.reshape(-1)
        if dead_flat.any():
            out[dead_flat] = 0.0
        return out
