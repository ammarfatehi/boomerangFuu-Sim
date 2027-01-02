import math

import numpy as np


def stick(
    x: float, y: float, *, dash: bool = False, hold: bool = False, slash: bool = False
) -> np.ndarray:
    length = max(math.hypot(x, y), 1.0)
    return np.array([x / length, y / length, hold, dash, slash], dtype=np.float32)


class Kite:
    obs_version = 2

    def __init__(self) -> None:
        self.width = self.height = 28.0
        self.diag = math.hypot(self.width, self.height)
        self.rays = [(math.cos(i * math.pi / 8), math.sin(i * math.pi / 8)) for i in range(16)]
        self.player_speed = 33.0277
        self.disc_speed = 38.4484
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        self.slash_age = 100
        self.was_slashing = False
        self.release = False
        self.last_walk = (0.0, 0.0)

    def on_round_start(self, map_info: dict) -> None:
        self.width, self.height = map_info["size"]
        self.diag = map_info["diag"]
        self.rays = map_info["ray_dirs"]
        self.player_speed = map_info["obs_scales"]["player_vel"]
        self.disc_speed = map_info["obs_scales"]["boomerang_vel"]

    def act(self, obs: np.ndarray) -> np.ndarray:
        if obs[19] < 0.5:
            return stick(0, 0)
        dx = float(obs[15]) * self.width
        dy = float(obs[16]) * self.height
        distance = math.hypot(dx, dy)
        slashing = bool(obs[26] > 0.5)
        self.slash_age = 0 if slashing and not self.was_slashing else self.slash_age + 1
        self.was_slashing = slashing
        vulnerable = 4 <= self.slash_age <= 17 and not obs[25]
        incoming = self.incoming_disc(obs)
        attack_ready = self.slash_age < 7 or self.slash_age >= 34
        retreat = distance < (5.7 if obs[25] else 4.6) and attack_ready
        dash = retreat or incoming is not None or bool(obs[12])
        if self.release:
            self.release = False
            return stick(dx, dy)
        can_aim = obs[6] and not (obs[9] or obs[10] or obs[11] or obs[13] or dash)
        wall_index = round(math.atan2(dy, dx) * 8 / math.pi) % 16
        visible = float(obs[239 + 2 * wall_index]) * self.diag > distance - 0.5
        quiet = self.slash_age > 55 and distance > 5.7
        if can_aim and visible and distance < 7.0 and (vulnerable or not obs[22] or quiet):
            return self.counterthrow(obs, dx, dy, distance)
        if distance < 2.6 and not obs[9]:
            aligned = dx * self.last_walk[0] + dy * self.last_walk[1] > 0.7 * distance
            self.last_walk = (dx / max(1, distance), dy / max(1, distance))
            return stick(dx, dy, slash=aligned)
        x, y = self.escape(obs, dx, dy, distance, incoming)
        self.last_walk = (x, y)
        recall = not obs[6] and (distance > 7.5 or not visible) and not dash
        return stick(x, y, dash=dash, hold=recall)

    def counterthrow(self, obs: np.ndarray, dx: float, dy: float, distance: float) -> np.ndarray:
        lead = min(0.15, distance / 26) * self.player_speed
        drift = 0.05 * self.player_speed
        x = dx + lead * float(obs[17]) - drift * float(obs[2])
        y = dy + lead * float(obs[18]) - drift * float(obs[3])
        self.release = True
        return stick(x, y, hold=True)

    def incoming_disc(self, obs: np.ndarray) -> tuple[float, float] | None:
        for index in range(95, 239, 12):
            if not obs[index + 6]:
                break
            if obs[index + 7] or obs[index + 10]:
                continue
            x = float(obs[index]) * self.width
            y = float(obs[index + 1]) * self.height
            vx = float(obs[index + 2]) * self.disc_speed - float(obs[2]) * self.player_speed
            vy = float(obs[index + 3]) * self.disc_speed - float(obs[3]) * self.player_speed
            speed = math.hypot(vx, vy)
            t = -(x * vx + y * vy) / max(speed * speed, 1.0)
            if 0 < t < 0.24 and math.hypot(x + vx * t, y + vy * t) < 1.35:
                return vx / speed, vy / speed
        return None

    def escape(
        self,
        obs: np.ndarray,
        dx: float,
        dy: float,
        distance: float,
        incoming: tuple[float, float] | None,
    ) -> tuple[float, float]:
        px, py = float(obs[0]) * self.width / 2, float(obs[1]) * self.height / 2
        left, bottom, right, top = obs[271:275].tolist()
        left, right = left * self.width / 2, right * self.width / 2
        bottom, top = bottom * self.height / 2, top * self.height / 2
        rays = obs[239:271].tolist()
        clear = [min(a, b) * self.diag for a, b in zip(rays[::2], rays[1::2], strict=True)]
        best = -math.inf
        walk = (0.0, 0.0)
        for i, (x, y) in enumerate(self.rays):
            room = min(clear[i], clear[i - 1] + 2, clear[(i + 1) % 16] + 2, 6.0)
            step = max(0.0, min(4.6, room - 0.55))
            ex, ey = px + x * step, py + y * step
            margin = min(ex - left, right - ex, ey - bottom, top - ey)
            gap = math.hypot(dx - x * step, dy - y * step)
            score = 0.3 * room - 0.7 * abs(gap - 7.0) + 3.0 * min(0, margin - 3.0)
            score -= 0.15 * math.hypot(ex, ey)
            score -= 2.0 * max(0.0, 1.8 - room)
            score += 0.7 * (x * self.last_walk[0] + y * self.last_walk[1])
            if distance < 6:
                score -= 1.2 * max(0.0, (dx * x + dy * y))
            if incoming is not None:
                score -= 3.5 * abs(x * incoming[0] + y * incoming[1])
            if score > best:
                best = score
                walk = (x, y)
        return walk
