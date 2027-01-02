import math
from typing import Any

import numpy as np

from .skills import Pilot
from .targets import direct_controls

DIFFS = (0, -6, -4, -2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2, 4, 6)
COMMANDS = ("keep", "set_min", "set_max")


class DialPilot(Pilot):
    def __init__(self, policy: Any, interface: str | None = None) -> None:
        if interface not in (None, "", "delta"):
            raise ValueError(interface)
        self.relative = interface == "delta"
        super().__init__(policy)

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self.inner = self.outer = 0.0
        self.last_command = "keep"
        self.changed = self.adjusted = False

    def act(self, obs: np.ndarray) -> np.ndarray:
        network = self.policy
        dials = np.array([self.inner / 13, self.outer / 13], dtype=np.float32)
        features = np.concatenate((network.observation(obs), dials))
        scores = network.actions @ network.encode(features, network.memory)
        command, value = int(scores[:3].argmax()), int(scores[3:17].argmax())
        self.last_command = COMMANDS[command]
        previous = self.inner, self.outer
        self.update(command, value)
        self.changed = previous != (self.inner, self.outer)
        action = direct_controls(scores[17:])
        self.adjusted = False
        if obs[19] > 0.5:
            self.adjust(action, float(obs[15]) * self.width, float(obs[16]) * self.height)
        self.last_skill = self.last_command
        return action

    def update(self, command: int, value: int) -> None:
        if command == 0:
            return
        targets = [self.inner, self.outer]
        index = command - 1
        if self.relative and value:
            if DIFFS[value] == 0:
                return
            base = targets[index] or 5.0
            targets[index] = min(13, max(0.25, base + DIFFS[value]))
        else:
            targets[index] = float(value)
        if targets[1] == 0 or targets[0] <= targets[1]:
            self.inner, self.outer = targets

    def adjust(self, action: np.ndarray, x: float, y: float) -> None:
        distance = math.hypot(x, y)
        if distance < 1e-8:
            return
        ux, uy = x / distance, y / distance
        sx, sy = float(action[0]), float(action[1])
        length = max(1.0, math.hypot(sx, sy))
        tangent = (sy * ux - sx * uy) / length
        radial = (sx * ux + sy * uy) / length
        if self.inner > 0 and distance <= self.inner:
            adjusted = min(radial, 0.0)
        elif self.outer > 0 and distance > self.outer:
            room = math.sqrt(max(0.0, 1.0 - tangent * tangent))
            adjusted = max(radial, min(distance - self.outer, room))
        else:
            return
        if abs(adjusted - radial) > 1e-7:
            action[:2] = adjusted * ux - tangent * uy, adjusted * uy + tangent * ux
            self.adjusted = True
