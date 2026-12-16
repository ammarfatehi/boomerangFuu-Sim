"""allen-bot reward: sparse game outcome + dense potential-based shaping (private policy branch, D17 & D29).

Sparse (from Rust per-tick stats, shape (..., 6, 15)):
    win +1.0, kill +0.35, death -0.50, extra -0.15 for dying unarmed,
    parry +0.10 * shaping_scale (fades with shaping), throw_cost -0.03 per throw,
    hazard/self/SD death extra -0.15.

Dense shaping, potential-based: r_shape = gamma * Phi(s') - Phi(s)  (Ng et al. 1999), so it speeds up
learning without changing which policy is optimal. Phi is computed from obs (v1 179 or v2 269):
    danger : -(closest enemy lethal disc, weighted by how soon / how close it passes)
    armed  : +0.15 * holding a disc (D29: raised from 0.05 to value keeping weapon)
    hazard : -(how close the nearest hazard ray is)
    zone   : -(distance from centre while sudden-death zone shrinks)
    aim    : +(facing . direction to nearest enemy) while armed
Every shaping weight (and parry bonus) is multiplied by `shaping_scale`, annealed over training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from allen_bot.aimbot import (
    B_VEL, DISC_OFF, DISC_R, DISC_W, ENEMY_OFF, ENEMY_W, LETHAL_SPEED, N_DISC, N_ENEMY, N_RAYS,
    PLAYER_R, RAY_OFF, V2_DISC_OFF, V2_DISC_W, V2_ENEMY_OFF, V2_ENEMY_W, V2_OBS_DIM, V2_RAY_OFF,
    V2_WORLD_OFF,
)

S_KILLS, S_SELF, S_DEATHS, S_HAZ, S_SD, S_PARRY, S_THROWS = 0, 1, 2, 3, 4, 8, 12


@dataclass
class RewardCfg:
    win: float = 1.0
    kill: float = 0.35
    death: float = -0.50           # D29 (was -0.35): discourage 1-for-1 trades in 6p FFA
    unarmed_death: float = -0.15   # D29: extra penalty for dying while unarmed
    parry: float = 0.10            # D29: multiplied by shaping_scale so it fades with shaping
    throw_cost: float = -0.03      # D29: small per-throw cost to curb blind spam throws
    bad_death: float = -0.15       # extra for hazard / sudden-death / self kills (avoidable)
    w_danger: float = 0.30
    w_armed: float = 0.15          # D29 (was 0.05)
    w_hazard: float = 0.10
    w_zone: float = 0.10
    w_aim: float = 0.05
    gamma: float = 0.998
    # D46 navigation (0 = off): potential on WALKING distance to the nearest enemy (around walls), no pull inside
    # nav_free metres; plus a small per-decision penalty for standing still while every enemy is > idle_far away.
    w_nav: float = 0.0
    nav_free: float = 5.0
    nav_cap: float = 30.0
    idle_pen: float = 0.0
    idle_far: float = 8.0
    idle_speed: float = 1.0
    opp_kill: float = 0.0          # D47: per kill scored by ANY other seat (their points are our loss)


def potential(obs: np.ndarray, wh: np.ndarray, cfg: RewardCfg) -> np.ndarray:
    """obs (M, 179) or (M, 269), wh (M, 2) -> Phi (M,)."""
    M = obs.shape[0]
    whr = wh.reshape(M, 1, 2)
    is_v2 = obs.shape[-1] == V2_OBS_DIM
    if is_v2:
        d = obs[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(M, N_DISC, V2_DISC_W)
        p = d[:, :, 0:2] * whr
        v = d[:, :, 2:4] * B_VEL
        spd = np.linalg.norm(v, axis=-1)
        enemy = (d[:, :, 6] > 0.5) & (d[:, :, 7] < 0.5) & (spd > LETHAL_SPEED)
        haz_slice = obs[:, V2_RAY_OFF + 1:V2_RAY_OFF + 2 * N_RAYS:2]
        shrinking = obs[:, V2_WORLD_OFF] < 0.999
        dist_c = np.linalg.norm((obs[:, 0:2] - obs[:, V2_WORLD_OFF + 1:V2_WORLD_OFF + 3]) * wh * 0.5, axis=-1)
        e = obs[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(M, N_ENEMY, V2_ENEMY_W)
    else:
        d = obs[:, DISC_OFF:DISC_OFF + N_DISC * DISC_W].reshape(M, N_DISC, DISC_W)
        p = d[:, :, 0:2] * whr
        v = d[:, :, 2:4] * B_VEL
        spd = np.linalg.norm(v, axis=-1)
        enemy = (d[:, :, 4] < 0.5) & (spd > LETHAL_SPEED)
        haz_slice = obs[:, RAY_OFF + 1:RAY_OFF + 2 * N_RAYS:2]
        shrinking = obs[:, 178] < 0.999
        dist_c = np.linalg.norm(obs[:, 0:2] * wh * 0.5, axis=-1)
        e = obs[:, ENEMY_OFF:ENEMY_OFF + N_ENEMY * ENEMY_W].reshape(M, N_ENEMY, ENEMY_W)

    t = np.clip(-(p * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-6), 0.0, 0.6)
    miss = np.linalg.norm(p + v * t[..., None], axis=-1)
    danger = np.exp(-np.maximum(miss - PLAYER_R - DISC_R, 0.0) / 0.75) * np.exp(-t / 0.25)
    danger = np.where(enemy, danger, 0.0).max(axis=1)

    armed = (obs[:, 6] > 0.5).astype(np.float32)

    diag = np.linalg.norm(wh, axis=-1)
    haz = haz_slice.min(axis=1) * diag
    hazard = np.clip((3.0 - haz) / 3.0, 0.0, 1.0)

    zone = np.where(shrinking, np.clip(dist_c / 10.0, 0.0, 1.0), 0.0)

    ep = e[:, :, 0:2] * whr
    ed = np.where(e[:, :, 4] > 0.5, np.linalg.norm(ep, axis=-1), np.inf)
    ni = np.argmin(ed, axis=1)
    has_e = np.isfinite(ed[np.arange(M), ni])
    dirn = ep[np.arange(M), ni] / np.maximum(ed[np.arange(M), ni, None], 1e-6)
    aim = np.where(has_e & (armed > 0), (obs[:, 4:6] * dirn).sum(-1), 0.0)

    return (-cfg.w_danger * danger + cfg.w_armed * armed - cfg.w_hazard * hazard
            - cfg.w_zone * zone + cfg.w_aim * aim).astype(np.float32)


def sparse(
    stats: np.ndarray,
    won: np.ndarray,
    cfg: RewardCfg,
    shaping_scale: float = 1.0,
    was_armed: np.ndarray | None = None,
) -> np.ndarray:
    """stats (M, 15) this tick's per-seat counters, won (M,) bool -> (M,).

    D29 terms:
      - death = -0.50 (+ extra -0.15 if dying unarmed, i.e. was_armed == False)
      - parry reward fades linearly with `shaping_scale`
      - throw_cost (-0.03) applied per boomerang throw (`S_THROWS`)
    """
    s = stats.astype(np.float32)
    bad = s[:, S_HAZ] + s[:, S_SD] + s[:, S_SELF]
    deaths = s[:, S_DEATHS]
    if was_armed is not None:
        unarmed_died = ((deaths > 0.5) & (~np.asarray(was_armed, dtype=bool))).astype(np.float32)
    else:
        unarmed_died = np.zeros_like(deaths)
    return (
        cfg.win * won
        + cfg.kill * s[:, S_KILLS]
        + cfg.death * deaths
        + cfg.unarmed_death * unarmed_died
        + (cfg.parry * float(shaping_scale)) * s[:, S_PARRY]
        + cfg.throw_cost * s[:, S_THROWS]
        + cfg.bad_death * bad
    ).astype(np.float32)


def reward(obs_prev, obs_next, wh, stats, won, alive_prev, alive_next, cfg: RewardCfg, shaping_scale: float = 1.0):
    """Total per-seat reward. Phi := 0 on dead/terminal states (zero obs would otherwise read as
    'touching a hazard'), and seats already dead before the step get nothing but the win flag."""
    phi0 = np.where(alive_prev, potential(obs_prev, wh, cfg), 0.0)
    phi1 = np.where(alive_next, potential(obs_next, wh, cfg), 0.0)
    shaped = np.where(alive_prev, shaping_scale * (cfg.gamma * phi1 - phi0), 0.0)
    was_armed = obs_prev[:, 6] > 0.5
    return sparse(stats, won, cfg, shaping_scale=shaping_scale, was_armed=was_armed) + shaped
