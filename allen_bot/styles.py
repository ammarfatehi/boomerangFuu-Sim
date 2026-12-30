"""D133: opponents that play a new style every round. Pool member "style:PATH.pt": the net at PATH finds its way and fights as usual, and on top of it
a style drawn at the start of each round decides how close it likes to be, how often, how far and how well it throws, when it slashes and dashes, whether
it pulls its disc back, how random it is and how late it reacts. Training only; the bot we enter has none of this.

Everything is numpy on (M,) rows, M = env seats that nets can drive. Distances are world units, times are decisions (1/30 s)."""
from __future__ import annotations

import numpy as np

N_DIRS = 16  # as in env.DIR_TABLE (env imports this module's users, so it is not imported from there); index 16 = stand still

MAX_DELAY = 6
FIELDS = ["temp", "delay", "band", "band_w", "thr", "thr_far", "charge", "aim", "lead", "no_thr", "recall", "sl", "sl_far", "no_sl", "da", "da_near", "da_far", "da_ang", "no_da"]


class Styles:
    def __init__(self, m: int, seed: int = 0) -> None:
        self.m, self.rng = m, np.random.default_rng(seed)
        self.on = np.zeros(m, bool)
        self.p = {k: np.zeros(m, np.float32) for k in FIELDS}
        self.t = np.zeros(m, np.int64)
        self.act_band, self.side = np.zeros(m, bool), np.ones(m)
        self.hold_left, self.away_t = np.zeros(m, np.int64), np.zeros(m, np.int64)
        self.late = np.zeros((MAX_DELAY + 1, m, 4), np.int64)
        self.late[..., 0] = N_DIRS
        self.vel, self.last_pos = np.zeros((m, 2)), np.full((m, 2), np.nan)

    def draw(self, r: np.ndarray) -> None:
        """A new style for rows r (their round starts now)."""
        g, n, p = self.rng, len(r), self.p
        u = lambda a, b: g.uniform(a, b, n)
        yes = lambda q: g.random(n) < q
        log = lambda a, b: np.exp(g.uniform(np.log(a), np.log(b), n))
        p["temp"][r] = np.where(yes(.4), 0., u(.4, 1.4))
        p["delay"][r] = np.where(yes(.6), 0, g.integers(1, MAX_DELAY + 1, n))
        p["band"][r], p["band_w"][r] = u(2., 14.), np.where(yes(.6), u(.2, .9), 0.)
        p["thr"][r], p["thr_far"][r] = np.where(yes(.65), log(.25, 4.), 0.) / 30, u(5., 26.)
        p["charge"][r], p["aim"][r], p["lead"][r] = g.integers(2, 17, n), np.where(yes(.5), 0., u(0., .35)), u(0., 1.2)
        p["no_thr"][r] = yes(.1) & (p["thr"][r] == 0)
        p["recall"][r] = np.where(yes(.4), g.integers(6, 45, n), 0)
        p["sl"][r], p["sl_far"][r] = np.where(yes(.5), log(.5, 8.), 0.) / 30, u(2.4, 5.5)
        p["no_sl"][r] = yes(.1) & (p["sl"][r] == 0)
        p["da"][r], p["da_near"][r] = np.where(yes(.5), log(.15, 2.5), 0.) / 30, u(0., 5.)
        p["da_far"][r], p["da_ang"][r] = p["da_near"][r] + u(3., 12.), g.choice([0., 0., np.pi / 2, np.pi], n)
        p["no_da"][r] = yes(.1) & (p["da"][r] == 0)
        self.t[r], self.hold_left[r], self.away_t[r], self.act_band[r] = 0, 0, 0, False
        self.side[r] = np.where(yes(.5), 1., -1.)
        self.late[:, r] = [N_DIRS, 0, 0, 0]
        self.last_pos[r] = np.nan

    ROWS = ("on", "t", "act_band", "side", "hold_left", "away_t", "vel", "last_pos")

    def save(self, r) -> dict:
        """A copy of rows r (a slice), for a round that is played on from a saved moment."""
        return {"p": {k: v[r].copy() for k, v in self.p.items()}, "late": self.late[:, r].copy(), **{k: getattr(self, k)[r].copy() for k in self.ROWS}}

    def load(self, r, x: dict) -> None:
        for k, v in x["p"].items():
            self.p[k][r] = v
        self.late[:, r] = x["late"]
        for k in self.ROWS:
            getattr(self, k)[r] = x[k]

    def temps(self, r: np.ndarray) -> np.ndarray:
        return self.p["temp"][r]

    def apply(self, r: np.ndarray, a: np.ndarray, me: np.ndarray, foe: np.ndarray, armed: np.ndarray, foe_up: np.ndarray) -> np.ndarray:
        """a (n, 4) = what the nets chose for rows r; me, foe (n, 2) world positions -> the styled choice (n, 4)."""
        g, p, n, a = self.rng, {k: v[r] for k, v in self.p.items()}, len(r), a.copy()
        d = foe - me
        dist = np.maximum(np.linalg.norm(d, axis=-1), 1e-6)
        v = np.where(np.isfinite(self.last_pos[r]), (foe - self.last_pos[r]) * 30., 0.)
        v = np.where(np.linalg.norm(v, axis=-1, keepdims=True) > 60., 0., v)  # a portal, not a run
        self.vel[r], self.last_pos[r] = .7 * self.vel[r] + .3 * v, foe
        ang = np.arctan2(d[:, 1], d[:, 0])
        to_dir = lambda x: np.round(x / (2 * np.pi / N_DIRS)).astype(np.int64) % N_DIRS
        t = self.t[r]
        # distance it likes: decided again every quarter of a second, so that it is a walk and not a tremble
        new = t % 8 == 0
        self.act_band[r] = np.where(new, g.random(n) < p["band_w"], self.act_band[r])
        self.side[r] = np.where(new & (g.random(n) < .15), -self.side[r], self.side[r])
        off = np.where(dist > p["band"] + 1., 0., np.where(dist < p["band"] - 1., np.pi, self.side[r] * np.pi / 2))
        m = self.act_band[r] & foe_up & (dist < 16.)
        a[m, 0] = to_dir(ang + off)[m]
        # throws: hold for `charge`, look at the enemy at the end, let go
        a[(p["no_thr"] > 0) & armed, 1] = 0
        start = armed & foe_up & (self.hold_left[r] == 0) & (dist < p["thr_far"]) & (g.random(n) < p["thr"])
        self.hold_left[r] = np.where(start, p["charge"].astype(np.int64) + 1, np.where(armed, self.hold_left[r], 0))
        h = self.hold_left[r]
        a[h > 1, 1], a[h == 1, 1] = 1, 0
        m = (h > 0) & (h <= 3)
        at = foe + self.vel[r] * (p["lead"] * dist / 38.)[:, None] - me
        a[m, 0] = to_dir(np.arctan2(at[:, 1], at[:, 0]) + g.normal(size=n) * p["aim"])[m]
        a[h > 0, 2:] = 0
        self.hold_left[r] = np.maximum(h - 1, 0)
        # pulls its disc back after a while
        self.away_t[r] = np.where(armed, 0, self.away_t[r] + 1)
        w = self.away_t[r]
        a[(p["recall"] > 0) & (w > p["recall"]) & (w < p["recall"] + 45), 1] = 1
        # slash and dash
        a[p["no_sl"] > 0, 3], a[p["no_da"] > 0, 2] = 0, 0
        m = foe_up & (h == 0) & (dist < p["sl_far"]) & (g.random(n) < p["sl"])
        a[m, 0], a[m, 3], a[m, 2] = to_dir(ang)[m], 1, 0
        m = foe_up & (h == 0) & ~m & (dist > p["da_near"]) & (dist < p["da_far"]) & (g.random(n) < p["da"])
        a[m, 0], a[m, 2] = to_dir(ang + self.side[r] * p["da_ang"])[m], 1
        # slow hands
        k = p["delay"].astype(np.int64)
        self.late[t % (MAX_DELAY + 1), r] = a
        a = np.where((t >= k)[:, None], self.late[(t - k) % (MAX_DELAY + 1), r], [N_DIRS, 0, 0, 0])
        self.t[r] += 1
        return a
