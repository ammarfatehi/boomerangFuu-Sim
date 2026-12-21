import math

import numpy as np

from .guard import GuardPilot
from .kite import stick
from .skills import CLOSE, DODGE, RECALL, RUSH, SLASH, THROW

VERBS = ("keep", "stop", "approach", "space", "stick", "move_to", "slash", "parry",
         "lead", "angle", "aim", "raw", "guard")
Point = tuple[float, float]


class LayeredPilot(GuardPilot):
    def act(self, obs: np.ndarray) -> np.ndarray:
        network = self.policy
        scores = network.actions @ network.encode(network.observation(obs), network.memory)
        x = float(obs[15]) * self.width
        y = float(obs[16]) * self.height
        distance = math.hypot(x, y)
        legal = self.available(obs, x, y, distance)
        if self.pending is not None:
            self.last_skill = "follow_through"
            action = self.execute(self.pending, obs, x, y, distance)
        else:
            action = self.choose(obs, x, y, scores, legal)
        self.last_walk = float(action[0]), float(action[1])
        return action

    def choose(
        self, obs: np.ndarray, x: float, y: float, scores: np.ndarray, legal: list[int]
    ) -> np.ndarray:
        allowed = [0, 1, 2, 3, 4, 5]
        if SLASH in legal:
            allowed.append(6)
            if obs[6] and not self.was_dashing and self.incoming_disc(obs) is not None:
                allowed.append(7)
        if THROW in legal:
            allowed.extend([8, 9, 10])
        allowed.append(11)
        if not any(obs[9:13]) and any(
            disc[6] and not disc[7] and not disc[10] for disc in obs[95:239].reshape(12, 12)
        ):
            allowed.append(12)
        verb = VERBS[max(allowed, key=scores.__getitem__)]
        self.last_skill = verb
        u, v = (int(axis.argmax()) - 6 for axis in scores[13:39].reshape(2, 13))
        if verb == "raw":
            buttons = scores[43:].reshape(3, 2).argmax(axis=1)
            return np.array([u / 6, v / 6, *buttons], np.float32)
        if verb in ("slash", "lead", "parry", "angle", "aim"):
            return self.attack(verb, obs, x, y, u, v)
        if verb == "guard":
            action = self.dodge(obs, x, y)
            return action if action is not None else stick(*self.last_walk)
        dash = DODGE in legal and scores[40] > scores[39]
        recall = RECALL in legal and scores[42] > scores[41]
        action = self.walk(verb, obs, x, y, u, v, dash)
        action[2:4] = recall, dash
        if recall:
            self.last_skill = f"recall_{verb}"
        return action

    def walk(self, verb: str, obs: np.ndarray, x: float, y: float, u: int, v: int, dash: bool) -> np.ndarray:
        if verb == "keep":
            return np.array([*self.last_walk, 0, 0, 0], np.float32)
        if verb == "stop":
            return stick(0, 0)
        if verb == "approach":
            return self.execute(RUSH if dash else CLOSE, obs, x, y, math.hypot(x, y))
        if verb == "stick":
            return stick(u / 6, v / 6)
        if verb == "space":
            destination = self.evade(obs, x, y, desired_gap=u + 7)
        else:
            destination = (u * (self.width / 2 - 1) / 6, v * (self.height / 2 - 1) / 6)
        return self.move_to(obs, destination)

    def move_to(self, obs: np.ndarray, destination: Point) -> np.ndarray:
        return stick(
            destination[0] - float(obs[0]) * self.width / 2,
            destination[1] - float(obs[1]) * self.height / 2,
        )

    def evade(self, obs: np.ndarray, dx: float, dy: float, desired_gap: float) -> Point:
        px = float(obs[0]) * self.width / 2
        py = float(obs[1]) * self.height / 2
        left, bottom, right, top = obs[271:275].tolist()
        left, right = left * self.width / 2, right * self.width / 2
        bottom, top = bottom * self.height / 2, top * self.height / 2
        distance = math.hypot(dx, dy)
        incoming = self.incoming_disc(obs)
        rays = obs[239:271].tolist()
        clear = [min(a, b) * self.diag for a, b in zip(rays[::2], rays[1::2], strict=True)]
        best = -math.inf
        destination = (px, py)
        for i, (x, y) in enumerate(self.rays):
            room = min(clear[i], clear[i - 1] + 2, clear[(i + 1) % 16] + 2, 6.0)
            step = max(0.0, min(4.6, room - 0.55))
            ex, ey = px + x * step, py + y * step
            margin = min(ex - left, right - ex, ey - bottom, top - ey)
            gap = math.hypot(dx - x * step, dy - y * step)
            score = 0.3 * room - 0.7 * abs(gap - desired_gap) + 3 * min(0, margin - 3)
            score -= 0.15 * math.hypot(ex, ey)
            score -= 2 * max(0, 1.8 - room)
            score += 0.7 * (x * self.last_walk[0] + y * self.last_walk[1])
            if distance < desired_gap - 1:
                score -= 1.2 * max(0, dx * x + dy * y)
            if incoming is not None:
                score -= 3.5 * abs(x * incoming[0] + y * incoming[1])
            if score > best:
                best = score
                destination = px + x * max(step, 1), py + y * max(step, 1)
        return destination

    def attack(
        self, verb: str, obs: np.ndarray, x: float, y: float, u: int, v: int
    ) -> np.ndarray:
        if verb == "parry":
            vx, vy = self.incoming_disc(obs)
            return self.execute(SLASH, obs, -vx, -vy, 1)
        if verb in ("slash", "lead"):
            return self.execute(SLASH if verb == "slash" else THROW, obs, x, y, math.hypot(x, y))
        self.pending = THROW
        if verb == "aim":
            return stick(u / 6, v / 6, hold=True)
        s, c = math.sin(u * 0.075), math.cos(u * 0.075)
        return stick(x * c - y * s, x * s + y * c, hold=True)
