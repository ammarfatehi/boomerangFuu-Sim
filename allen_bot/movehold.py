"""D88: hold a walking direction for several decisions while throw, dash and slash stay free every decision.

Our nets pick a new direction 30 times a second, and trained ones still turn ~79 degrees on average between two
decisions. Oh et al. 2019 (Blade & Soul) saw movement stay random until each move was held for up to 1 s.

The number of decisions lives in the checkpoint (`actor_enc.move_hold`), so training, the gate, pool opponents and the
submission all use what the net was trained with. On held decisions the direction is not the net's choice, so it is
left out of the log-prob and the entropy (`decided` mask).
"""
from __future__ import annotations

import numpy as np


class MoveHold:
    def __init__(self, n: int, hold: int) -> None:
        self.hold = max(1, int(hold))
        self.left = np.zeros(n, np.int64)
        self.dir = np.zeros(n, np.int64)

    def apply(self, sampled_dir: np.ndarray, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """sampled_dir (n,) or one per `rows` -> (direction to use, decided mask). Call once per decision."""
        r = slice(None) if rows is None else rows
        decided = self.left[r] <= 0
        d = np.where(decided, sampled_dir, self.dir[r])
        self.dir[r] = d
        self.left[r] = np.where(decided, self.hold - 1, self.left[r] - 1)
        return d, decided

    def reset(self, mask: np.ndarray) -> None:
        """A new round: choose again at once."""
        self.left[np.asarray(mask, bool)] = 0
