from typing import Any

import numpy as np


class ControllerHistory:
    obs_version = 2

    def __init__(self, policy: Any, interface: str | None = None) -> None:
        if interface not in (None, "", "blind", "incremental"):
            raise ValueError(interface)
        self.policy = policy
        self.interface = interface
        self.previous = np.zeros(5, dtype=np.float32)

    def reset(self, seed: int | None = None) -> None:
        self.previous.fill(0)
        self.policy.reset(seed)

    def act(self, obs: np.ndarray) -> np.ndarray:
        action = self.policy.act(np.concatenate((obs, self.previous)))
        if self.interface == "incremental":
            action[:2] = np.clip(action[:2] + self.previous[:2], -1, 1)
        if self.interface != "blind":
            self.previous[:] = action
        return action
