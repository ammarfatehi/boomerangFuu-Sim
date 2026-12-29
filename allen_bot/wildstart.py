"""D208 (Allen: "I'd rather explore and discover these behaviors"; "lets do both random starts and random rewards"): rounds that begin in a random situation (--wild-starts SHARE).

In such a round both players first press random buttons for a while: they walk at each other or anywhere, dash, throw, slash, recall. Then the real players take over
from whatever that left: discs in the air or on the ground, near or far. A stun is over in a blink, so a random moment never catches one: in half of these rounds the two
run and dash at each other and the handover comes right after either of them gets stunned, whoever it is. Nothing is placed by hand, so every situation is one the game can reach, and the
inputs, the memory and the critic's trackers have seen it happen. Decisions before the handover are not learned from and earn nothing; these rounds do not count in
train/win nor in how often an opponent is drawn."""
from __future__ import annotations

import numpy as np

from allen_bot.aimbot import V2_RAY_OFF
from allen_bot.events import EDGE, WALL
from allen_bot.menu import CHARGE_I, MOVES, RECALL_I, STAND_I, decode

DASHES, SLASHES, THROWS = (np.array([i for i, (k, _) in enumerate(MOVES) if k == x]) for x in ("dash", "slash", "throw"))
AFTER_GO, CLASH_S = (0.3, 4.0), (4.0, 8.0)  # seconds of random play once the round is open; the longest wait for a stun
P_DASH, P_THROW, P_SLASH = 0.04, 0.05, 0.01  # per decision, 30 a second
P_CLASH, NEAR, P_RAM, LATE = 0.5, 5.0, 0.25, 3  # share of the rounds that wait for a stun; there, this near, the chance to dash straight at him; handover up to this many decisions later

# D216, random circumstances (Allen: "let's do the random circumstances"): a bot can always begin in one kind of situation. Random play goes on until the game gets there by itself, at most CLASH_S seconds.
# my_ is the bot this start belongs to, whichever seat it has.
STARTS = ("clash", "my_empty", "his_empty", "near", "far", "my_wall", "his_wall", "my_edge", "his_edge", "my_stun", "his_stun")
STUNS, LASTS, P_LEAN = ("clash", "my_stun", "his_stun"), 5, .7  # an empty hand has to stay empty this many decisions; how often the one who shall stand at the water walks there
NEAR_D, FAR_D, FIRST = 4.5, 8.0, (0.3, 1.5)  # near and far as in situations.py; this long after GO at least, so that it is no copy of the spawn


def true_now(start: str, me: np.ndarray, he: np.ndarray, wh: np.ndarray) -> np.ndarray:
    """(n,) is this situation there? me, he: observations of the two; both have to be alive."""
    d = np.hypot(me[:, 14] * wh[:, 0], me[:, 15] * wh[:, 1]); alive = me[:, 14 + 4] > 0.5; ray = lambda o, k: (o[:, V2_RAY_OFF + k:V2_RAY_OFF + 32:2] * np.hypot(*wh.T)[:, None]).min(1)
    who = me if start.startswith("my_") else he; kind = start.partition("_")[2] or start
    x = {"clash": lambda: (me[:, 11] > 0.5) | (he[:, 11] > 0.5), "near": lambda: d < NEAR_D, "far": lambda: d > FAR_D, "empty": lambda: who[:, 6] < 0.5, "stun": lambda: who[:, 11] > 0.5,
         "wall": lambda: ray(who, 0) < WALL, "edge": lambda: ray(who, 1) < EDGE}[kind]()
    return x & alive


class WildStarts:
    def __init__(self, env, share: float, seed: int = 0, when: str = ""):
        if when and when not in STARTS:
            raise ValueError(f"unknown start {when}; there are {', '.join(STARTS)}")
        self.when = when
        if env.L != 1 or env.active_players != 2 or not env.menu:
            raise ValueError("--wild-starts is built for duels with the menu")
        self.env, self.share, self.rng = env, float(share), np.random.default_rng(seed + 208)
        n = env.N; self.left = np.zeros(n, np.int64); self.on = np.zeros(n, bool); self.clash = np.zeros(n, bool)
        self.start = np.full(n, "", dtype="<U10"); self.seat = np.zeros(n, np.int64); self.wait = np.zeros(n, np.int64); self.lean = np.zeros(n, bool); self.there = np.zeros(n, np.int64)  # D216: which situation ends the random play, whose it is, not before
        self.plan = np.zeros((n, 2), np.int64); self.until = np.zeros((n, 2), np.int64)  # what each of the two does between its attacks, and for how long
        self.draw(np.arange(n))

    def draw(self, envs) -> None:
        for e in envs:
            theirs = self.env.setup[e]  # D216: an enemy that is met in its own circumstances
            if theirs or self.when:
                on = self.on[e] = bool(theirs) or self.rng.random() < self.share; s = str(theirs or self.when); a, b = (int((self.env.combat_delay_s + self.rng.uniform(*x)) * 60 / self.env.frame_skip) for x in (FIRST, CLASH_S))
                self.start[e], self.seat[e], self.until[e] = s if on else "", int(bool(theirs)), 0
                self.clash[e] = on and s in STUNS; self.there[e] = 0; self.left[e] = b * on; self.wait[e] = b - a  # a stun needs both to dash at each other
                continue
            self.start[e] = ""
            self.on[e] = self.rng.random() < self.share
            self.clash[e] = self.on[e] and self.rng.random() < P_CLASH; self.until[e] = 0
            self.left[e] = int((self.env.combat_delay_s + self.rng.uniform(*(CLASH_S if self.clash[e] else AFTER_GO))) * 60 / self.env.frame_skip) if self.on[e] else 0

    def moves(self, wh: np.ndarray) -> np.ndarray:
        """(N, 2) moves of the menu for this decision, the learner's seat first. Only the rows with `left` > 0 mean anything."""
        r, n = self.rng, len(self.left); armed = np.stack([self.env.obs[:, s, 6] > 0.5 for s in (0, 1)], 1)
        new = self.until <= 0; k = r.random((n, 2)) * np.where(self.clash | (self.start == "near"), 0.5, 1.0)[:, None]; walk = r.integers(0, 16, (n, 2))
        plan = np.where(k < 0.4, 0, np.where(k < 0.8, walk, np.where(armed, np.where(k < 0.9, CHARGE_I, STAND_I), RECALL_I)))  # 0: straight at the other one
        self.plan = np.where(new, plan, self.plan); self.until = np.where(new, r.integers(5, 25, (n, 2)), self.until) - 1
        self.lean = np.where(new[np.arange(n), self.seat], r.random(n) < P_LEAN, self.lean) if self.when or (self.start != "").any() else self.lean
        a, x = self.plan.copy(), r.random((n, 2)) * np.where(self.clash, 2.0, 1.0)[:, None]  # half as many random attacks on the way to each other
        for s, other in (("my_edge", 0), ("his_edge", 1)):  # D216: straight to the nearest water
            i = np.flatnonzero((self.start == s) & self.lean); b = np.where(other, 1 - self.seat[i], self.seat[i])
            if len(i):
                o = self.env.obs[i, b]; phi = np.arctan2(o[:, 15] * wh[i, 1], o[:, 14] * wh[i, 0]); a[i, b] = np.round(o[:, V2_RAY_OFF + 1:V2_RAY_OFF + 32:2].argmin(1) - phi / (np.pi / 8)).astype(int) % 16
        for lo, p, among in ((0.0, P_DASH, DASHES), (P_DASH, P_THROW, THROWS), (P_DASH + P_THROW, P_SLASH, SLASHES)):
            a = np.where((x >= lo) & (x < lo + p), among[r.integers(0, len(among), (n, 2))], a)
        o = self.env.obs[:, 0, 14:19]; near = (np.hypot(o[:, 0] * wh[:, 0], o[:, 1] * wh[:, 1]) < NEAR) & (o[:, 4] > 0.5) & self.clash
        ram = np.where(self.start == "my_stun", 1 - self.seat, np.where(self.start == "his_stun", self.seat, -1)); who = (ram[:, None] < 0) | (ram[:, None] == np.arange(2))  # only the one who shall not be stunned dashes
        a = np.where(near[:, None] & who & (r.random((n, 2)) < P_RAM), DASHES[0], a)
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
        o = self.env.obs[:, 0]; hit = wild & self.clash & (self.start == "") & (self.left > LATE) & ((o[:, 11] > 0.5) | (o[:, 14 + 12] > 0.5))
        self.left[hit] = self.rng.integers(1, LATE + 1, int(hit.sum()))  # 1 at least: the last one lets the enemy's button go
        for s in np.unique(self.start[wild]):  # D216
            i = np.flatnonzero(wild & (self.start == s) & (self.left > LATE)) if s else []
            if len(i):
                b = self.seat[i]; yes = true_now(str(s), self.env.obs[i, b], self.env.obs[i, 1 - b], self.env.arena_wh[self.env.get_arena_indices()[i]]); self.there[i] = np.where(yes, self.there[i] + 1, 0)
                ok = i[(self.there[i] >= (LASTS if s.endswith("empty") else 1)) & (self.left[i] <= self.wait[i])]; self.left[ok] = self.rng.integers(1, LATE + 1, len(ok)) if s in STUNS else 1
        pool = self.env.pool
        if getattr(pool, "held", None) is not None and len(pool.held) == self.env.N:
            pool.held[wild] = False
        self.draw(np.flatnonzero(ended))
