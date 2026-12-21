from pathlib import Path

import numpy as np
from chiraag_bot.agent import Bot
from chiraag_bot.navigation import RoutePilot


class Entry(RoutePilot):
    def __init__(self) -> None:
        self.duel = Bot()
        self.free_for_all = Bot(Path(__file__).with_name("free_for_all.npz"))
        super().__init__(self.duel)

    def reset(self, seed: int | None = None) -> None:
        self.policy = self.duel
        super().reset(seed)
        self.free_for_all.reset(seed)
        self.waiting_for_players = True

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self.waiting_for_players and obs[19] > 0.5:
            self.policy = self.free_for_all if obs[35] > 0.5 else self.duel
            self.waiting_for_players = False
        return super().act(obs)
