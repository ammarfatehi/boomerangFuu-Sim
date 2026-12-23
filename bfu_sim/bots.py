"""Built-in scripted heuristic bots implementing `act(obs: np.ndarray) -> np.ndarray`."""

from __future__ import annotations

import math

import numpy as np

# Precompute 16 ray unit vectors matching sim_core (k * 2*pi/16)
_RAY_ANGLES = np.arange(16, dtype=np.float32) * (2.0 * math.pi / 16.0)
_RAY_COS = np.cos(_RAY_ANGLES)
_RAY_SIN = np.sin(_RAY_ANGLES)


def _hazard_and_wall_avoidance(obs: np.ndarray) -> tuple[float, float]:
    """Compute a gentle repulsion vector away from very close walls and lethal hazards."""
    rays = obs[146:178]
    wall_dists = rays[0::2]
    haz_dists = rays[1::2]

    rep_x = 0.0
    rep_y = 0.0
    for k in range(16):
        hd = float(haz_dists[k])
        if hd < 0.14:
            strength = (0.14 - hd) / 0.14 * 2.2
            rep_x -= float(_RAY_COS[k]) * strength
            rep_y -= float(_RAY_SIN[k]) * strength
        wd = float(wall_dists[k])
        if wd < 0.07:
            strength = (0.07 - wd) / 0.07 * 1.1
            rep_x -= float(_RAY_COS[k]) * strength
            rep_y -= float(_RAY_SIN[k]) * strength

    # Pull inward if sudden-death zone is shrinking
    zone_norm = float(obs[178])
    if zone_norm < 0.85:
        sx, sy = float(obs[0]), float(obs[1])
        dist_center = math.hypot(sx, sy)
        if dist_center > zone_norm * 0.65:
            rep_x -= sx * 1.8
            rep_y -= sy * 1.8

    return rep_x, rep_y


def _nearest_alive_enemy(obs: np.ndarray) -> tuple[float, float, float] | None:
    """Return (dx, dy, dist) for the nearest alive opponent, or None."""
    for slot in range(5):
        off = 15 + slot * 7
        if obs[off + 4] > 0.5:
            dx = float(obs[off])
            dy = float(obs[off + 1])
            return dx, dy, math.hypot(dx, dy)
    return None


def _incoming_enemy_boomerang(obs: np.ndarray) -> tuple[float, float, float] | None:
    """Return (dx, dy, dist) of the closest dangerous incoming enemy boomerang, if any."""
    best: tuple[float, float, float] | None = None
    for slot in range(12):
        off = 50 + slot * 7
        dx = float(obs[off])
        dy = float(obs[off + 1])
        vx = float(obs[off + 2])
        vy = float(obs[off + 3])
        is_mine = obs[off + 4] > 0.5
        spd = math.hypot(vx, vy)
        if is_mine or spd < 0.12:
            continue
        dist = math.hypot(dx, dy)
        if dist > 0.22 or dist < 1e-5:
            continue
        # Check if heading roughly toward us (dot(pos_from_me, vel) < 0)
        approaching = (dx * vx + dy * vy) / (dist * spd)
        if approaching < -0.45 and (best is None or dist < best[2]):
            best = (dx, dy, dist)
    return best


def _nearest_powerup(obs: np.ndarray) -> tuple[float, float, float] | None:
    """Return (dx, dy, dist) for the nearest powerup book on map, if any."""
    if obs[136] <= 0.0:
        return None
    dx = float(obs[134])
    dy = float(obs[135])
    return dx, dy, math.hypot(dx, dy)


class StillBot:
    """Practice dummy: stands where it is."""

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.zeros(5, dtype=np.float32)


class RandomBot:
    """Smooth random-walk bot that occasionally throws, recalls, dashes, and slashes."""

    def __init__(self, seed: int | None = None) -> None:
        self._base_seed = seed
        self._rng = np.random.default_rng(seed)
        self._dir = np.array([1.0, 0.0], dtype=np.float32)
        self._move_timer = 0
        self._throw_timer = 0

    def reset(self, seed: int | None = None) -> None:
        s = self._base_seed if seed is None else seed
        self._rng = np.random.default_rng(s)
        self._move_timer = 0
        self._throw_timer = 0

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._move_timer -= 1
        if self._move_timer <= 0:
            angle = float(self._rng.uniform(-math.pi, math.pi))
            self._dir = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
            self._move_timer = int(self._rng.integers(18, 45))

        rep_x, rep_y = _hazard_and_wall_avoidance(obs)
        mx = float(self._dir[0]) + rep_x
        my = float(self._dir[1]) + rep_y
        norm = math.hypot(mx, my)
        if norm > 1.0:
            mx /= norm
            my /= norm

        has_boom = obs[6] > 0.5
        throw_hold = 0.0
        if self._throw_timer > 0:
            self._throw_timer -= 1
            throw_hold = 1.0
        elif has_boom and self._rng.random() < 0.03:
            self._throw_timer = int(self._rng.integers(2, 14))
            throw_hold = 1.0
        elif (not has_boom) and self._rng.random() < 0.08:
            self._throw_timer = int(self._rng.integers(10, 28))
            throw_hold = 1.0

        dash = 1.0 if (obs[7] <= 0.01 and self._rng.random() < 0.03) else 0.0
        slash = 1.0 if (obs[8] <= 0.01 and self._rng.random() < 0.03) else 0.0
        return np.array([mx, my, throw_hold, dash, slash], dtype=np.float32)


class ChaserBot:
    """Aggressive melee + close-range hunter that chases enemies, dodges hazards, and parries."""

    def __init__(self, seed: int | None = None) -> None:
        self._base_seed = seed
        self._rng = np.random.default_rng(seed)
        self._charge_ticks = 0
        self._recall_cd = 0
        self._strafe_sign = 1.0 if self._rng.random() < 0.5 else -1.0

    def reset(self, seed: int | None = None) -> None:
        s = self._base_seed if seed is None else seed
        self._rng = np.random.default_rng(s)
        self._charge_ticks = 0
        self._recall_cd = 0
        self._strafe_sign = 1.0 if self._rng.random() < 0.5 else -1.0

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self._recall_cd > 0:
            self._recall_cd -= 1

        has_boom = obs[6] > 0.5
        dash_ready = obs[7] <= 0.01
        slash_ready = obs[8] <= 0.01

        mx = 0.0
        my = 0.0
        throw_hold = 0.0
        dash = 0.0
        slash = 0.0

        # Defensive parry (slash) / dodge (dash) against incoming enemy boomerang
        threat = _incoming_enemy_boomerang(obs)
        if threat is not None:
            tdx, tdy, tdist = threat
            if has_boom and tdist < 0.13 and slash_ready:
                mx, my = tdx, tdy
                slash = 1.0
            elif tdist < 0.16 and dash_ready:
                # Dash perpendicular to incoming boomerang
                mx, my = -tdy * self._strafe_sign, tdx * self._strafe_sign
                dash = 1.0

        enemy = _nearest_alive_enemy(obs)
        book = _nearest_powerup(obs)
        # Opportunistically grab a nearby powerup if we have < 3 powerups
        num_pu = float(np.sum(obs[10:15]))
        if book is not None and num_pu < 3.0 and book[2] < 0.22 and (enemy is None or book[2] < enemy[2] * 0.7):
            mx += book[0] * 3.0
            my += book[1] * 3.0
        elif enemy is not None:
            edx, edy, edist = enemy
            if edist > 1e-5:
                ux, uy = edx / edist, edy / edist
            else:
                ux, uy = 1.0, 0.0

            # Approach enemy with slight jitter/strafe
            mx += ux * 1.15 - uy * 0.2 * self._strafe_sign
            my += uy * 1.15 + ux * 0.2 * self._strafe_sign

            if has_boom and edist < 0.135 and slash_ready:
                mx, my = ux, uy
                slash = 1.0
            elif edist < 0.28 and edist > 0.14 and dash_ready and self._rng.random() < 0.08:
                dash = 1.0

            # Throw at mid-range if aimed roughly toward enemy (remember: feet plant while charging!)
            facing_dot = float(obs[4]) * ux + float(obs[5]) * uy
            if has_boom and 0.14 < edist < 0.42 and facing_dot > 0.78 and dash < 0.5 and slash < 0.5:
                if self._charge_ticks < 6:
                    self._charge_ticks += 1
                    throw_hold = 1.0
                else:
                    self._charge_ticks = 0
                    throw_hold = 0.0
                    self._recall_cd = 45
            elif self._charge_ticks > 0:
                self._charge_ticks = 0
                throw_hold = 0.0
            elif (not has_boom) and self._recall_cd <= 0:
                # Hold telekinetic retrieve briefly if disc dropped/stalled far away
                throw_hold = 1.0
                if self._rng.random() < 0.05:
                    self._recall_cd = 35

        rep_x, rep_y = _hazard_and_wall_avoidance(obs)
        mx += rep_x
        my += rep_y

        norm = math.hypot(mx, my)
        if norm > 1.0:
            mx /= norm
            my /= norm

        return np.array([mx, my, throw_hold, dash, slash], dtype=np.float32)


class BoomerangSpammerBot:
    """Ranged zoner that aims, charges/throws boomerangs rapidly, recalls through foes, and parries."""

    def __init__(self, seed: int | None = None) -> None:
        self._base_seed = seed
        self._rng = np.random.default_rng(seed)
        self._charge_ticks = 0
        self._target_charge = 8
        self._recall_wait = 0
        self._strafe_sign = 1.0 if self._rng.random() < 0.5 else -1.0
        self._strafe_timer = 40

    def reset(self, seed: int | None = None) -> None:
        s = self._base_seed if seed is None else seed
        self._rng = np.random.default_rng(s)
        self._charge_ticks = 0
        self._target_charge = int(self._rng.integers(4, 14))
        self._strafe_sign = 1.0 if self._rng.random() < 0.5 else -1.0
        self._recall_wait = 0
        self._strafe_timer = 40

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._strafe_timer -= 1
        if self._strafe_timer <= 0:
            self._strafe_sign = -self._strafe_sign
            self._strafe_timer = int(self._rng.integers(30, 75))
        if self._recall_wait > 0:
            self._recall_wait -= 1

        has_boom = obs[6] > 0.5
        dash_ready = obs[7] <= 0.01
        slash_ready = obs[8] <= 0.01

        mx = 0.0
        my = 0.0
        throw_hold = 0.0
        dash = 0.0
        slash = 0.0

        threat = _incoming_enemy_boomerang(obs)
        if threat is not None and has_boom and threat[2] < 0.13 and slash_ready:
            mx, my = threat[0], threat[1]
            slash = 1.0

        enemy = _nearest_alive_enemy(obs)
        book = _nearest_powerup(obs)
        num_pu = float(np.sum(obs[10:15]))

        if enemy is not None:
            edx, edy, edist = enemy
            if edist > 1e-5:
                ux, uy = edx / edist, edy / edist
            else:
                ux, uy = 1.0, 0.0

            facing_dot = float(obs[4]) * ux + float(obs[5]) * uy

            if has_boom and edist < 0.12 and slash_ready:
                mx, my = ux, uy
                slash = 1.0
            elif has_boom:
                # Aim toward enemy when ready to throw, kite at ideal mid-range (~0.28)
                if self._charge_ticks > 0:
                    # Keep pointing toward target while charging
                    mx, my = ux * 0.65, uy * 0.65
                    self._charge_ticks += 1
                    if self._charge_ticks >= self._target_charge and facing_dot > 0.80:
                        throw_hold = 0.0
                        self._charge_ticks = 0
                        self._target_charge = int(self._rng.integers(3, 13))
                        self._recall_wait = int(self._rng.integers(22, 40))
                    else:
                        throw_hold = 1.0
                else:
                    if book is not None and num_pu < 3.0 and book[2] < 0.25 and edist > 0.20:
                        mx, my = book[0] * 3.0, book[1] * 3.0
                    elif edist < 0.18:
                        # Back away + strafe
                        mx = -ux * 0.8 - uy * 0.6 * self._strafe_sign
                        my = -uy * 0.8 + ux * 0.6 * self._strafe_sign
                        if dash_ready and edist < 0.13:
                            dash = 1.0
                    elif edist > 0.42:
                        # Close slightly while strafing
                        mx = ux * 0.9 - uy * 0.4 * self._strafe_sign
                        my = uy * 0.9 + ux * 0.4 * self._strafe_sign
                    else:
                        # Aim toward enemy and begin charging throw
                        mx = ux * 0.9 - uy * 0.25 * self._strafe_sign
                        my = uy * 0.9 + ux * 0.25 * self._strafe_sign
                        if facing_dot > 0.72:
                            self._charge_ticks = 1
                            throw_hold = 1.0
            else:
                # Unarmed: strafe at +15% speed while disc returns; hold retrieve if disc dropped/stalled
                self._charge_ticks = 0
                if book is not None and num_pu < 3.0 and book[2] < 0.28:
                    mx, my = book[0] * 3.0, book[1] * 3.0
                else:
                    mx = -uy * self._strafe_sign * 0.9 + (ux * 0.3 if edist > 0.35 else -ux * 0.4)
                    my = ux * self._strafe_sign * 0.9 + (uy * 0.3 if edist > 0.35 else -uy * 0.4)
                if self._recall_wait <= 0:
                    throw_hold = 1.0
                    if self._rng.random() < 0.06:
                        self._recall_wait = 30

        rep_x, rep_y = _hazard_and_wall_avoidance(obs)
        mx += rep_x
        my += rep_y

        norm = math.hypot(mx, my)
        if norm > 1.0:
            mx /= norm
            my /= norm

        return np.array([mx, my, throw_hold, dash, slash], dtype=np.float32)
