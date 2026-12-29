"""D210: simple things a practice bot can be paid for, or pay for (Allen: "how can we shape our reward randomization to cover this type of reward", "let's also think of more possible reward vectors").
Every one of them is a plain fact about where a player is or what just happened, never a trick ("a kill right after a miss" is not here: a bot has to find that by itself).
  per second   wall (a wall or crate within 1), edge (water or another hazard within 1.5), centre (inner 40% of the map), hide (a wall between the two), still (stands), time (the round goes on),
               empty (own disc is not in the hand), charge (holds the button)
  per event    whiff (an enemy's dash or slash that came within 4 and ended without stunning or killing me), graze (his flying disc passes within 1.5 and leaves again, once a throw),
               recall (my disc starts to come back), miss (my slash ended and hit nothing: no kill, no stun, no disc knocked away)
Duels only. `cap` (in env.py) bounds what any one of them can bring in a round, so that waiting for more of it never beats a kill."""
from __future__ import annotations

import numpy as np

from allen_bot.aimbot import N_DISC, P_VEL, V2_DISC_OFF, V2_DISC_W, V2_RAY_OFF

RATES, ONCE = ("wall", "edge", "centre", "hide", "still", "time", "empty", "charge"), ("whiff", "graze", "recall", "miss")
WALL, EDGE, CENTRE, STILL, REACH, GRAZE = 1.0, 1.5, 0.4, 1.0, 4.0, 1.5


class Events:
    def __init__(self, n: int, wh: np.ndarray, centers: np.ndarray, walls: list):
        """wh, centers (A, 2), walls: ArenaWalls per arena"""
        self.wh, self.centers = np.asarray(wh, np.float32), np.asarray(centers, np.float32)
        m = max(len(w.seg_a) for w in walls); self.a = np.full((len(walls), m, 2), 1e6, np.float32); self.e = np.zeros((len(walls), m, 2), np.float32)
        for i, w in enumerate(walls):
            k = len(w.seg_a); self.a[i, :k], self.e[i, :k] = w.seg_a, w.seg_dir * w.seg_len[:, None]
        self.atk = np.zeros((n, 2), bool); self.near = np.full((n, 2), 1e9); self.hurt = np.zeros((n, 2), bool)  # his dash and his slash: going on, how close it came, was I stunned meanwhile
        self.disc = np.full(n, 1e9); self.done = np.zeros(n, bool); self.back = np.zeros(n, bool)
        self.flag = np.zeros(n, bool); self.had = np.zeros(n, bool); self.cut = np.zeros(n, bool); self.hit = np.zeros(n, bool)  # my slash: going on, and did it hit anything yet

    def reset(self, m: np.ndarray) -> None:
        self.flag[m] = self.had[m] = self.atk[m] = self.hurt[m] = self.done[m] = self.back[m] = self.cut[m] = self.hit[m] = False; self.near[m] = self.disc[m] = 1e9

    def blocked(self, p: np.ndarray, q: np.ndarray, arena: np.ndarray) -> np.ndarray:
        """Is a wall in the way from p to q? (poles do not count)"""
        a, e = self.a[arena], self.e[arena]; r = (q - p)[:, None]; w = a - p[:, None]; den = r[..., 0] * e[..., 1] - r[..., 1] * e[..., 0]
        den = np.where(np.abs(den) < 1e-9, np.inf, den); t = (w[..., 0] * e[..., 1] - w[..., 1] * e[..., 0]) / den; s = (w[..., 0] * r[..., 1] - w[..., 1] * r[..., 0]) / den
        return ((t > 0) & (t < 1) & (s >= 0) & (s <= 1) & np.isfinite(den)).any(1)

    def look(self, obs: np.ndarray, arena: np.ndarray, want, hit=False, starts=None) -> dict[str, np.ndarray]:
        """obs (N, 2 seats, 269) after a tick, my seat first -> per event (N,) 0 or 1; the RATES hold for this tick. `hit` (N,): I killed or parried in this tick. What it says about a round that just ended means nothing.
        starts (N, 4): in this tick began his dash, his slash or punch, my slash, my punch, by the game's own count (D214); without it they are read off the flags, which hide an attack that follows another at once."""
        me, he = obs[:, 0], obs[:, 1]; wh = self.wh[arena]; diag = np.hypot(*wh.T); out = {}
        p, q = (self.centers[arena] + o[:, :2] * wh * 0.5 for o in (me, he)); d = np.hypot(*(p - q).T); rays = me[:, V2_RAY_OFF:V2_RAY_OFF + 32] * diag[:, None]
        out["wall"] = rays[:, 0::2].min(1) < WALL; out["edge"] = rays[:, 1::2].min(1) < EDGE; out["centre"] = np.hypot(me[:, 0], me[:, 1]) < CENTRE
        if "hide" in want: out["hide"] = self.blocked(p, q, arena)
        out["still"] = np.hypot(me[:, 2], me[:, 3]) * P_VEL < STILL; out["time"] = np.ones(len(obs), bool); out["empty"] = me[:, 6] < 0.5; out["charge"] = me[:, 7] > 0.5
        now = he[:, 9:11] > 0.5; cut = me[:, 10] > 0.5
        if starts is None: starts = np.stack([now[:, 0] & ~self.atk[:, 0], now[:, 1] & ~self.atk[:, 1], cut & ~self.flag & (self.had | (me[:, 6] > 0.5)), np.zeros(len(d), bool)], 1)
        self.flag, self.had = cut, me[:, 6] > 0.5; new = starts[:, :2]; ouch = (me[:, 11] > 0.5)[:, None]
        near, hurt = np.minimum(self.near, d[:, None]), self.hurt | ouch; over = self.atk & (~now | new); out["whiff"] = (over & (near < REACH) & ~hurt).any(1)
        self.atk = (self.atk & ~over) | new; self.near = np.where(new, d[:, None], np.where(self.atk, near, 1e9)); self.hurt = np.where(new, ouch, self.atk & hurt)
        D = me[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(-1, N_DISC, V2_DISC_W); there = D[..., 6] > 0.5; mine = D[..., 7] > 0.5
        fly = there & ~mine & (D[..., 10] < 0.5); dd = np.where(fly, np.hypot(D[..., 0] * wh[:, :1], D[..., 1] * wh[:, 1:]), 1e9).min(1)
        self.done &= fly.any(1); out["graze"] = (self.disc < GRAZE) & (dd > self.disc) & (dd < 1e8) & ~self.done; self.done |= out["graze"]; self.disc = dd
        back = (there & mine & (D[..., 9] > 0.5)).any(1); out["recall"] = back & ~self.back; self.back = back
        good = hit | (he[:, 11] > 0.5); over = self.cut & (~cut | starts[:, 2] | starts[:, 3]); out["miss"] = over & ~(self.hit | good)
        self.hit = np.where(starts[:, 2], good, self.cut & ~over & (self.hit | good)); self.cut = (self.cut & ~over) | starts[:, 2]
        return out
