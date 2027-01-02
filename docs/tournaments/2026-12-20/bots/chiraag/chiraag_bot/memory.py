from typing import Any

import numpy as np

from .skills import MOVES, Pilot


class SkillMemory(Pilot):
    def __init__(self, policy: Any, interface: str | None = None) -> None:
        if interface not in (None, "", "unseen", "prior_move", "prior_pad"):
            raise ValueError(interface)
        self.remember_action = not interface or interface == "prior_pad"
        self.remember_move = not interface or interface == "prior_move"
        self.previous = np.zeros(5 + len(MOVES), dtype=np.float32)
        super().__init__(policy)

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self.previous.fill(0)

    def act(self, obs: np.ndarray) -> np.ndarray:
        action = super().act(np.concatenate((obs, self.previous)))
        if self.remember_action:
            self.previous[:5] = action
        if self.remember_move:
            self.previous[5:] = 0
            self.previous[5 + MOVES.index(self.last_skill)] = 1
        return action
