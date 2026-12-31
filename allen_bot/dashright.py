"""D275: scripted bots and old button nets that dash where they mean to. The game takes a dash along the stick of the tick BEFORE the press (sim.rs, test_dash_goes_by_the_previous_steps_stick),
so a bot that turns and dashes in the same tick leaves in its old direction: 72 to 94% of Juker's dashes (D274). Here such a press waits one tick: first the new stick, then the dash along it.
Menu nets point first by themselves (menu.py). Training: --dash-right (env.py). Exam: NAME+right (quickexam.py): how strong would that bot be?"""
from __future__ import annotations

import numpy as np

SAME = 0.97  # cos: up to 14 degrees off is no new direction
ENDING = "+right"


class DashRight:
    def __init__(self, *shape) -> None:
        self.last, self.stick = np.zeros((*shape, 2), np.float32), np.zeros((*shape, 2), np.float32)  # the stick of the tick before; where the waiting dash goes
        self.throw, self.waits, self.held = np.zeros(shape, np.float32), np.zeros(shape, bool), np.zeros(shape, bool)  # the throw button of that press; one is waiting; the dash button was down

    def reset(self, at) -> None:
        for x in vars(self).values():
            x[at] = 0

    def apply(self, acts: np.ndarray, on: np.ndarray) -> None:
        """acts (.., 5): x, y, throw, dash, slash of this tick, changed in place where `on` (..)"""
        a = acts[on]
        if not len(a):
            return
        last, waits, held, stick, throw = self.last[on], self.waits[on], self.held[on], self.stick[on], self.throw[on]
        s, before, press = np.hypot(a[:, 0], a[:, 1]), np.hypot(last[:, 0], last[:, 1]), a[:, 3] > 0.5
        new = press & ~held & ~waits & (s > 0.1) & ((before < 0.1) | ((a[:, :2] * last).sum(1) < SAME * s * before))
        a[waits, :2], a[waits, 2], a[waits, 3], a[waits, 4] = stick[waits], throw[waits], 1.0, 0.0
        stick[new], throw[new], a[new, 3] = a[new, :2], a[new, 2], 0.0
        self.stick[on], self.throw[on], self.waits[on], self.held[on], self.last[on] = stick, throw, new, press & ~new | waits, a[:, :2]
        acts[on] = a
