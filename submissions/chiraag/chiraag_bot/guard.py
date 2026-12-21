import math

import numpy as np

from .kite import stick
from .skills import EVADE, Pilot

TICKS = (1, 3, 5, 7, 9, 11, 12, 15, 18)
TIMES = tuple(tick / 60 for tick in TICKS)
INERTIA = tuple(0.075 * (1 - math.exp(-time / 0.075)) for time in TIMES)
WALK = tuple(8.4579 * (t - lag) for t, lag in zip(TIMES, INERTIA, strict=True))
DASH = tuple(5.0 + 8.4579 * max(0, t - 0.2) for t in TIMES)
CURVE = tuple(sum(min(i, 5) for i in range(1, tick + 1)) / 60 for tick in TICKS)


class GuardPilot(Pilot):
    def execute(
        self, skill: int, obs: np.ndarray, x: float, y: float, distance: float
    ) -> np.ndarray:
        if skill == EVADE and self.pending is None and not any(obs[9:13]):
            action = self.dodge(obs, x, y)
            if action is not None:
                self.last_skill = "guard_dash" if action[3] else "guard_step"
                return action
        return super().execute(skill, obs, x, y, distance)

    def dodge(self, obs: np.ndarray, enemy_x: float, enemy_y: float) -> np.ndarray | None:
        vx = float(obs[2]) * self.player_speed
        vy = float(obs[3]) * self.player_speed
        paths = [[] for _ in TICKS]
        danger = False
        for disc in obs[95:239].reshape(12, 12):
            if not disc[6]:
                break
            if disc[7] or disc[10]:
                continue
            x, y = float(disc[0]) * self.width, float(disc[1]) * self.height
            dx, dy, ax, ay = (float(v) * self.disc_speed for v in disc[2:6])
            if ax * ax + ay * ay > 6.25:
                ax = ay = 0.0
            for i, t in enumerate(TIMES):
                px, py = x + t * dx + CURVE[i] * ax, y + t * dy + CURVE[i] * ay
                paths[i].append((px, py))
                if (px - t * vx) ** 2 + (py - t * vy) ** 2 < 1.55**2:
                    danger = True
        if not danger:
            return None

        left, bottom, right, top = obs[271:275].tolist()
        left = (left - float(obs[0])) * self.width / 2
        right = (right - float(obs[0])) * self.width / 2
        bottom = (bottom - float(obs[1])) * self.height / 2
        top = (top - float(obs[1])) * self.height / 2
        best = -math.inf
        action = None
        for dash in range(1 + int(self.dash_age >= 34)):
            for ray, (x, y) in enumerate(self.rays):
                wall, hazard = obs[239 + 2 * ray : 241 + 2 * ray].tolist()
                room = min(wall, hazard) * self.diag
                clearance = 2.25
                for i in range(6 if dash else 0, len(TICKS)):
                    px = x * DASH[i] if dash else x * WALK[i] + vx * INERTIA[i]
                    py = y * DASH[i] if dash else y * WALK[i] + vy * INERTIA[i]
                    for dx, dy in paths[i]:
                        clearance = min(clearance, (dx - px) ** 2 + (dy - py) ** 2)
                margin = min(px - left, right - px, py - bottom, top - py)
                gap = math.hypot(enemy_x - px, enemy_y - py)
                score = 3 * clearance - 3 * dash
                score -= 10 * max(0, math.hypot(px, py) + 0.55 - room)
                score -= 6 * max(0, 0.8 - margin)
                score -= 0.5 * max(0, 4 - gap)
                score += 0.3 * (x * self.last_walk[0] + y * self.last_walk[1])
                if score > best:
                    best = score
                    action = stick(x, y, dash=bool(dash))
        return action
