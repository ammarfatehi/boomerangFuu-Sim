"""D208 (Allen: "I'd rather explore and discover these behaviors"; "lets do both random starts and random rewards"): rounds that begin in a random situation (--wild-starts SHARE).

In such a round both players first press random buttons for a while: they walk at each other or anywhere, dash, throw, slash, recall. Then the real players take over
from whatever that left: discs in the air or on the ground, near or far. A stun is over in a blink, so a random moment never catches one: in half of these rounds the two
run and dash at each other and the handover comes right after either of them gets stunned, whoever it is. Nothing is placed by hand, so every situation is one the game can reach, and the
inputs, the memory and the critic's trackers have seen it happen. Decisions before the handover are not learned from and earn nothing; these rounds do not count in
train/win nor in how often an opponent is drawn."""
from __future__ import annotations

import numpy as np

from allen_bot.menu import CHARGE_I, MOVES, RECALL_I, STAND_I, decode

DASHES, SLASHES, THROWS = (np.array([i for i, (k, _) in enumerate(MOVES) if k == x]) for x in ("dash", "slash", "throw"))
AFTER_GO, CLASH_S = (0.3, 4.0), (4.0, 8.0)  # seconds of random play once the round is open; the longest wait for a stun
P_DASH, P_THROW, P_SLASH = 0.04, 0.05, 0.01  # per decision, 30 a second
P_CLASH, NEAR, P_RAM, LATE = 0.5, 5.0, 0.25, 3  # share of the rounds that wait for a stun; there, this near, the chance to dash straight at him; handover up to this many decisions later


class WildStarts:
    def __init__(self, env, share: float, seed: int = 0):
        if env.L != 1 or env.active_players != 2 or not env.menu:
            raise ValueError("--wild-starts is built for duels with the menu")
        self.env, self.share, self.rng = env, float(share), np.random.default_rng(seed + 208)
        n = env.N; self.left = np.zeros(n, np.int64); self.on = np.zeros(n, bool); self.clash = np.zeros(n, bool)
        self.plan = np.zeros((n, 2), np.int64); self.until = np.zeros((n, 2), np.int64)  # what each of the two does between its attacks, and for how long
        self.draw(np.arange(n))

    def draw(self, envs) -> None:
        for e in envs:
            self.on[e] = self.rng.random() < self.share
            self.clash[e] = self.on[e] and self.rng.random() < P_CLASH; self.until[e] = 0
            self.left[e] = int((self.env.combat_delay_s + self.rng.uniform(*(CLASH_S if self.clash[e] else AFTER_GO))) * 60 / self.env.frame_skip) if self.on[e] else 0

    def moves(self, wh: np.ndarray) -> np.ndarray:
        """(N, 2) moves of the menu for this decision, the learner's seat first. Only the rows with `left` > 0 mean anything."""
        r, n = self.rng, len(self.left); armed = np.stack([self.env.obs[:, s, 6] > 0.5 for s in (0, 1)], 1)
        new = self.until <= 0; k = r.random((n, 2)) * np.where(self.clash, 0.5, 1.0)[:, None]; walk = r.integers(0, 16, (n, 2))
        plan = np.where(k < 0.4, 0, np.where(k < 0.8, walk, np.where(armed, np.where(k < 0.9, CHARGE_I, STAND_I), RECALL_I)))  # 0: straight at the other one
        self.plan = np.where(new, plan, self.plan); self.until = np.where(new, r.integers(5, 25, (n, 2)), self.until) - 1
        a, x = self.plan.copy(), r.random((n, 2)) * np.where(self.clash, 2.0, 1.0)[:, None]  # half as many random attacks on the way to each other
        for lo, p, among in ((0.0, P_DASH, DASHES), (P_DASH, P_THROW, THROWS), (P_DASH + P_THROW, P_SLASH, SLASHES)):
            a = np.where((x >= lo) & (x < lo + p), among[r.integers(0, len(among), (n, 2))], a)
        o = self.env.obs[:, 0, 14:19]; near = (np.hypot(o[:, 0] * wh[:, 0], o[:, 1] * wh[:, 1]) < NEAR) & (o[:, 4] > 0.5) & self.clash
        a = np.where(near[:, None] & (r.random((n, 2)) < P_RAM), DASHES[0], a)
        last = self.left == 1  # the enemy's button is up at the handover: a pool net and a script then know what they hold
        a[:, 1] = np.where(last & np.isin(a[:, 1], (CHARGE_I, RECALL_I)), STAND_I, a[:, 1])
        return a

    def enemy(self, move: np.ndarray, wh: np.ndarray) -> np.ndarray:
        """(ticks, N, 5) buttons of the enemy's seat."""
        from allen_bot.reward import V2_ENEMY_OFF
        e = self.env.obs[:, 1, V2_ENEMY_OFF:V2_ENEMY_OFF + 5]
        return decode(move, e[:, :2] * wh * (e[:, 4:5] > 0.5), self.env.frame_skip)[0]

    def over(self, wild: np.ndarray, ended: np.ndarray) -> None:
        self.left[wild] -= 1
        o = self.env.obs[:, 0]; hit = wild & self.clash & (self.left > LATE) & ((o[:, 11] > 0.5) | (o[:, 14 + 12] > 0.5))
        self.left[hit] = self.rng.integers(1, LATE + 1, int(hit.sum()))  # 1 at least: the last one lets the enemy's button go
        pool = self.env.pool
        if getattr(pool, "held", None) is not None and len(pool.held) == self.env.N:
            pool.held[wild] = False
        self.draw(np.flatnonzero(ended))
