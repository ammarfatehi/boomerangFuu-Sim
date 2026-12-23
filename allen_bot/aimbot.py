"""Scripted "raw aimbot" opponents for allen-bot training (private policy branch).

Vectorized over any number of seats: `act(obs, arena_wh) -> actions`.
Uses only the stock 179-float observation plus each row's arena width/height (to undo the
obs normalization), so it is cheap enough to drive hundreds of envs per step.

Behaviour priority per seat:
  1. PARRY  - an enemy lethal disc will pass within reach soon -> face it and slash (instant parry).
              If slash is on cooldown, dash sideways out of its line instead.
  2. MELEE  - an enemy is inside slash reach -> face them and slash.
  3. SHOOT  - holding a disc -> lead-aim at the best enemy (intercept solve), short charge, release
              once facing is on target.
  4. FETCH  - unarmed -> walk to own disc lying on the floor, else tap throw to recall it. (The taps never pull: a recall
              does nothing for its first 0.22 s. `recall=True` (D121, pool name aimbot:1.0:recall) holds the button instead,
              whenever the disc is out and no enemy or disc is close.)
  5. Steer away from walls / hazards using the obs rays.

`skill` in [0, 1] scales reaction (parry/melee trigger probability) and aim noise, for curriculum.
"""

from __future__ import annotations

import numpy as np

# Obs normalization scales (sim.rs write_observations)
P_VEL = 33.0277  # constants.dash.speed
B_VEL = 38.4484  # constants.boomerang.max_charge_throw_speed
DT = 1.0 / 60.0

SLASH_RANGE = 1.916
PLAYER_R = 0.5
DISC_R = 0.4058
LETHAL_SPEED = 5.6961
TAP_SPEED = 25.6323
MAX_SPEED = 38.4484
MIN_CHARGE = 0.1
MAX_CHARGE = 1.0

N_ENEMY, ENEMY_OFF, ENEMY_W = 5, 15, 7
N_DISC, DISC_OFF, DISC_W = 12, 50, 7
RAY_OFF, N_RAYS = 146, 16
V2_OBS_DIM = 269
V2_ENEMY_OFF, V2_ENEMY_W = 14, 15
V2_DISC_OFF, V2_DISC_W = 89, 12
V2_RAY_OFF, V2_WORLD_OFF = 233, 265
RAY_ANG = np.arange(N_RAYS) * (2 * np.pi / N_RAYS)
RAY_DIRS = np.stack([np.cos(RAY_ANG), np.sin(RAY_ANG)], axis=1)  # (16, 2)


def _norm(v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


class AimBot:
    def __init__(
        self,
        skill: float = 1.0,
        charge_s: float = 0.12,
        parry_horizon_s: float = 0.18,
        engage_range: float = 14.0,
        melee_range: float = 4.5,
        seed: int | None = None,
        recall: bool = False,
    ) -> None:
        self.skill = float(skill)
        self.charge_s = float(charge_s)
        self.parry_horizon_s = float(parry_horizon_s)
        self.engage_range = float(engage_range)
        self.melee_range = float(melee_range)  # slash lunges ~19 u/s, so reach >> slash.range
        self.rng = np.random.default_rng(seed)
        self.recall = bool(recall)
        self.recalling = np.zeros(0, dtype=bool)  # rows of the last act() that held the button to recall
        self._recall_toggle: np.ndarray | None = None

    def reset(self) -> None:
        self._recall_toggle = None

    def act(
        self,
        obs: np.ndarray,
        arena_wh: np.ndarray,
        dash_ready: np.ndarray | None = None,
        slash_ready: np.ndarray | None = None,
        recalled: np.ndarray | None = None,
    ) -> np.ndarray:
        """obs: (M, 179) or (M, 269) float32, arena_wh: (M, 2) arena width/height -> (M, 5).
        recalled (M,): `recalling` of the tick before, for the same rows (only with recall=True)."""
        obs = np.asarray(obs, dtype=np.float32)
        M = obs.shape[0]
        wh = np.asarray(arena_wh, dtype=np.float32).reshape(M, 1, 2)
        act = np.zeros((M, 5), dtype=np.float32)
        if M == 0:
            return act
        if self._recall_toggle is None or self._recall_toggle.shape[0] != M:
            self._recall_toggle = np.zeros(M, dtype=bool)

        is_v2 = obs.shape[-1] == V2_OBS_DIM
        facing = obs[:, 4:6]
        armed = obs[:, 6] > 0.5
        if is_v2:
            dashing_now = obs[:, 9] > 0.5
            slashing_now = obs[:, 10] > 0.5
            dash_ready_arr = ~dashing_now if dash_ready is None else np.asarray(dash_ready, dtype=bool)
            slash_ready_arr = ~slashing_now if slash_ready is None else np.asarray(slash_ready, dtype=bool)
            charge_s = obs[:, 8] * MAX_CHARGE
            charging = (obs[:, 7] > 0.5) | (charge_s > 0.0)

            e = obs[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(M, N_ENEMY, V2_ENEMY_W)
            e_pos = e[:, :, 0:2] * wh
            e_vel = e[:, :, 2:4] * P_VEL
            e_alive = e[:, :, 4] > 0.5

            d = obs[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(M, N_DISC, V2_DISC_W)
            d_pos = d[:, :, 0:2] * wh
            d_vel = d[:, :, 2:4] * B_VEL
            d_exists = d[:, :, 6] > 0.5
            d_mine = d[:, :, 7] > 0.5
            rays = obs[:, V2_RAY_OFF:V2_RAY_OFF + 2 * N_RAYS].reshape(M, N_RAYS, 2)
            zone = obs[:, V2_WORLD_OFF]
            to_center = (obs[:, V2_WORLD_OFF + 1:V2_WORLD_OFF + 3] - obs[:, 0:2]) * (wh.reshape(M, 2) * 0.5)
        else:
            dash_ready_arr = obs[:, 7] <= 0.01 if dash_ready is None else np.asarray(dash_ready, dtype=bool)
            slash_ready_arr = obs[:, 8] <= 0.01 if slash_ready is None else np.asarray(slash_ready, dtype=bool)
            charge_s = obs[:, 9] * MAX_CHARGE
            charging = charge_s > 0.0

            e = obs[:, ENEMY_OFF:ENEMY_OFF + N_ENEMY * ENEMY_W].reshape(M, N_ENEMY, ENEMY_W)
            e_pos = e[:, :, 0:2] * wh
            e_vel = e[:, :, 2:4] * P_VEL
            e_alive = e[:, :, 4] > 0.5

            d = obs[:, DISC_OFF:DISC_OFF + N_DISC * DISC_W].reshape(M, N_DISC, DISC_W)
            d_pos = d[:, :, 0:2] * wh
            d_vel = d[:, :, 2:4] * B_VEL
            d_mine = d[:, :, 4] > 0.5
            d_exists = np.any(d[:, :, 0:4] != 0.0, axis=-1)
            rays = obs[:, RAY_OFF:RAY_OFF + 2 * N_RAYS].reshape(M, N_RAYS, 2)
            zone = obs[:, 178]
            to_center = -obs[:, 0:2] * (wh.reshape(M, 2) * 0.5)

        dash_ready = dash_ready_arr
        slash_ready = slash_ready_arr
        e_dist = np.where(e_alive, np.linalg.norm(e_pos, axis=-1), np.inf)
        d_speed = np.linalg.norm(d_vel, axis=-1)

        # --- 1. threats: enemy lethal discs, closest approach
        vv = np.maximum((d_vel * d_vel).sum(-1), 1e-6)
        t_ca = np.clip(-(d_pos * d_vel).sum(-1) / vv, 0.0, None)
        miss = np.linalg.norm(d_pos + d_vel * t_ca[..., None], axis=-1)
        threat = d_exists & ~d_mine & (d_speed > LETHAL_SPEED) & (miss < SLASH_RANGE + DISC_R)
        t_threat = np.where(threat, t_ca, np.inf)
        ti = np.argmin(t_threat, axis=1)
        rows = np.arange(M)
        t_min = t_threat[rows, ti]
        has_threat = t_min < 0.35
        threat_pos = d_pos[rows, ti]
        threat_vel = d_vel[rows, ti]

        react = self.rng.random(M) < (0.25 + 0.75 * self.skill)

        stick = np.zeros((M, 2), dtype=np.float32)
        throw = np.zeros(M, dtype=bool)
        dash = np.zeros(M, dtype=bool)
        slash = np.zeros(M, dtype=bool)
        decided = np.zeros(M, dtype=bool)

        # PARRY: face the disc early, slash when it's about to arrive (slash arc is ~175 deg)
        parry = has_threat & armed & slash_ready & ~charging  # unarmed slash = disarm, can't parry
        stick[parry] = _norm(threat_pos[parry])
        fire_parry = parry & (t_min < self.parry_horizon_s) & react
        face_dot = (facing * _norm(threat_pos)).sum(-1)
        slash |= fire_parry & (face_dot > 0.0)
        decided |= parry

        # DODGE: slash not ready -> dash perpendicular, away from the disc's line
        dodge = has_threat & ~parry & (t_min < 0.15) & (miss[rows, ti] < PLAYER_R + DISC_R + 0.5)
        perp = np.stack([-threat_vel[:, 1], threat_vel[:, 0]], axis=1)
        side = np.sign((perp * -threat_pos).sum(-1, keepdims=True))
        side[side == 0] = 1.0
        stick[dodge] = _norm(perp[dodge] * side[dodge])
        dash |= dodge & dash_ready & react
        decided |= dodge

        # --- 2. MELEE
        ni = np.argmin(e_dist, axis=1)
        n_dist = e_dist[rows, ni]
        n_pos = e_pos[rows, ni]
        n_vel = e_vel[rows, ni]
        close = np.isfinite(n_dist) & (n_dist < self.melee_range)
        melee = ~decided & armed & slash_ready & close & ~charging
        stick[melee] = _norm(n_pos[melee] + n_vel[melee] * DT * 4)
        m_dot = (facing * _norm(n_pos)).sum(-1)
        slash |= melee & (m_dot > 0.5) & react
        decided |= melee

        # RETREAT: enemy in lunge range but we can't slash (cooldown / unarmed) -> back off, dash away if very close
        retreat = ~decided & close & ~charging
        stick[retreat] = -_norm(n_pos[retreat])
        dash |= retreat & (n_dist < 3.5) & dash_ready & react
        decided |= retreat

        # --- 3. SHOOT: lead-aim intercept with the speed we'll release at
        target_ok = np.isfinite(n_dist) & (n_dist < self.engage_range)
        shoot = ~decided & armed & target_ok
        spd = TAP_SPEED + (MAX_SPEED - TAP_SPEED) * np.clip((self.charge_s - MIN_CHARGE) / (MAX_CHARGE - MIN_CHARGE), 0, 1)
        # |p + v t| = s t  ->  (v.v - s^2) t^2 + 2 p.v t + p.p = 0
        a = (n_vel * n_vel).sum(-1) - spd * spd
        b = 2 * (n_pos * n_vel).sum(-1)
        c = (n_pos * n_pos).sum(-1)
        disc_ = np.maximum(b * b - 4 * a * c, 0.0)
        t_hit = (-b - np.sqrt(disc_)) / np.where(np.abs(a) > 1e-6, 2 * a, -1e-6)
        t_hit = np.where((t_hit > 0) & np.isfinite(t_hit), t_hit, np.sqrt(c) / spd)
        aim = _norm(n_pos + n_vel * t_hit[:, None])
        noise_deg = (1.0 - self.skill) * 12.0
        if noise_deg > 0:
            ang = np.deg2rad(self.rng.normal(0.0, noise_deg, M))
            ca, sa = np.cos(ang), np.sin(ang)
            aim = np.stack([aim[:, 0] * ca - aim[:, 1] * sa, aim[:, 0] * sa + aim[:, 1] * ca], axis=1)
        stick[shoot] = aim[shoot]
        aligned = (facing * aim).sum(-1) > 0.995
        # keep holding until charged enough AND aligned; releasing (throw=False) fires
        hold = shoot & ~((charge_s >= self.charge_s) & aligned)
        throw |= hold
        decided |= shoot

        # --- 4. FETCH / RECALL when unarmed
        floor_mine = d_exists & d_mine & (d_speed < 1.0)
        fd = np.where(floor_mine, np.linalg.norm(d_pos, axis=-1), np.inf)
        fi = np.argmin(fd, axis=1)
        has_floor = np.isfinite(fd[rows, fi])
        fetch = ~decided & ~armed & has_floor
        stick[fetch] = _norm(d_pos[rows, fi][fetch])
        if self.recall:
            out = (d_exists & d_mine).any(1)
            recall = ~decided & ~armed & out
            # D126: a held button can be dead until it is let go: pressed again in the instant of the throw (it goes on
            # "charging" with an empty hand, sim.rs tap_repress), or held into a dash or stun. Let go, press again next tick.
            recall &= ~((obs[:, 7] > 0.5) | (obs[:, 9] > 0.5) | (obs[:, 11] > 0.5))
            self.recalling = recall
            fetch &= ~recall
            throw |= recall
            if recalled is not None:  # caught it: the button is dead until it is let go once
                throw &= ~(armed & np.asarray(recalled, dtype=bool))
        else:
            recall = ~decided & ~armed & ~has_floor
            self._recall_toggle = np.where(recall, ~self._recall_toggle, False)
            throw |= recall & self._recall_toggle  # tap: press/release alternating ticks
        # walk toward nearest enemy otherwise (or kite to mid range when armed)
        idle = ~decided & ~fetch
        has_e = np.isfinite(n_dist)
        approach = idle & has_e
        want = np.where((armed & (n_dist < 6.0))[:, None], -_norm(n_pos), _norm(n_pos))
        stick[approach] = want[approach]
        decided |= shoot | fetch

        # --- 5. wall / hazard repulsion (not while committing to a parry/melee)
        diag = np.linalg.norm(wh.reshape(M, 2), axis=-1, keepdims=True)  # rays normalized by arena diag
        wall_u = rays[:, :, 0] * diag
        haz_u = rays[:, :, 1] * diag
        push = np.clip((2.0 - wall_u) / 2.0, 0.0, 1.0) + 2.0 * np.clip((3.5 - haz_u) / 3.5, 0.0, 1.0)
        rep = -(push[:, :, None] * RAY_DIRS[None]).sum(1)
        # sudden death: zone shrinking -> pull toward zone center
        shrink = (zone < 0.999)[:, None]
        rep = rep + shrink * 2.0 * _norm(to_center) * np.clip(np.linalg.norm(to_center, axis=-1, keepdims=True) / 4.0, 0, 1)
        free = ~(parry | melee | shoot)
        stick[free] = _norm(stick[free] + 1.5 * rep[free]) * (np.linalg.norm(stick[free] + rep[free], axis=-1, keepdims=True) > 1e-3)

        act[:, 0:2] = stick
        act[:, 2] = throw
        act[:, 3] = dash
        act[:, 4] = slash
        return act
