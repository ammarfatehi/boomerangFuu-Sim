import math
from typing import Any

import numpy as np

from .kite import stick
from .skills import CLOSE, MOVES, RECALL, THROW, Pilot


class InterfacePilot(Pilot):
    def __init__(self, policy: Any, interface: str) -> None:
        self.interface = interface
        super().__init__(policy)

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = float(obs[15]) * self.width
        y = float(obs[16]) * self.height
        distance = math.hypot(x, y)
        allowed = self.available(obs, x, y, distance)
        if self.interface == "recall" and RECALL in allowed:
            allowed.append(8)
        network = self.policy
        scores = network.actions @ network.encode(network.observation(obs), network.memory)
        skill = max(allowed, key=scores.__getitem__)
        if skill == 8:
            self.last_skill = "recall_close"
            action = self.execute(CLOSE, obs, x, y, distance)
            action[2] = 1
        else:
            self.last_skill = MOVES[skill]
            if skill == THROW and self.pending is None:
                x, y = self.target(x, y, scores)
            action = self.execute(skill, obs, x, y, distance)
        self.last_walk = float(action[0]), float(action[1])
        return action

    def target(self, x: float, y: float, scores: np.ndarray) -> tuple[float, float]:
        if self.interface in ("point", "recall"):
            return x, y
        u, v = (int(head.argmax()) - 3 for head in scores[9:].reshape(2, 7))
        if self.interface == "offset":
            return x + 0.5 * u, y + 0.5 * v
        if self.interface == "angle":
            s, c = math.sin(0.15 * u), math.cos(0.15 * u)
            return x * c - y * s, x * s + y * c
        if self.interface == "stick":
            return u / 3, v / 3
        raise ValueError(self.interface)

    def intercept(self, obs: np.ndarray, dx: float, dy: float) -> np.ndarray:
        if self.interface in ("point", "stick", "angle"):
            return stick(dx, dy, hold=True)
        return super().intercept(obs, dx, dy)
