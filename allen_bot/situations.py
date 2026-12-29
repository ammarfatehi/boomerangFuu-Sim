"""D211: pay for anything that can happen, in any situation (Allen: "we need to be able to look for all these different types of rewards and look at every aspect, spatial, temporal, enemy, based off of
enemy behavior"). A term is  WHAT  or  WHAT@WHEN,  e.g. whiff@back_wall = his attack missed me while I had a wall behind me, kill@after_his = I killed him right after his attack.
Nobody picks terms by hand: randpay.py draws them from the whole grid (or, for some bots, from the terms that set a demonstrated way to play apart, demo.py).
WHAT, once      kill, slash, miss, dash, throw, recall, catch, parry (mine); his_slash, his_dash, his_throw (his); whiff (his attack came within 4 and missed), graze (his disc passed within 1.5), hurt (I got
                stunned), stun (he did)
WHAT, a second  time, still, charge, empty (my hand), closing (I walk at him), leaving
WHEN, space     wall (within 1), back_wall (a wall within 2.5 on the side away from him), edge (water within 1.5), centre, hide (a wall between us), near (4.5), far (8), his_wall, his_edge
WHEN, time      early (first 5 s), late (after 15 s), after_his (his attack is going on or ended less than 0.6 s ago), after_mine, lull (nobody attacked for 2 s)
WHEN, he        his_empty, his_charge, his_still, his_coming (runs at me), his_stun            WHEN, I     my_empty, my_still"""
from __future__ import annotations

import numpy as np

from allen_bot.aimbot import DT, P_VEL, V2_RAY_OFF
from allen_bot.events import CENTRE, EDGE, STILL, WALL, Events

ONCE = ("kill", "slash", "miss", "dash", "throw", "recall", "catch", "parry", "his_slash", "his_dash", "his_throw", "whiff", "graze", "hurt", "stun")
RATE = ("time", "still", "charge", "empty", "closing", "leaving")
SPACE = ("wall", "back_wall", "edge", "centre", "hide", "near", "far", "his_wall", "his_edge")
TIME = ("early", "late", "after_his", "after_mine", "lull")
HE, ME = ("his_empty", "his_charge", "his_still", "his_coming", "his_stun"), ("my_empty", "my_still")
WHAT, WHEN = (*ONCE, *RATE), (*SPACE, *TIME, *HE, *ME)
OWN = ("slash", "miss", "dash", "throw", "recall", "charge")  # what a bot does itself: a price on it has no cap
SAME = {("still", "my_still"), ("closing", "my_still"), ("leaving", "my_still"), ("empty", "my_empty"), ("throw", "my_empty"), ("charge", "my_empty"), ("recall", "my_empty"), ("catch", "my_empty"),
        ("his_throw", "his_empty"), ("his_slash", "after_his"), ("his_dash", "after_his"), ("whiff", "after_his"), ("slash", "after_mine"), ("dash", "after_mine"), ("miss", "after_mine"),
        ("his_slash", "lull"), ("his_dash", "lull"), ("whiff", "lull"), ("slash", "lull"), ("dash", "lull"), ("miss", "lull"), ("whiff", "far"), ("whiff", "near"), ("stun", "his_stun"),
        ("his_slash", "his_stun"), ("his_dash", "his_stun"), ("his_dash", "his_still"), ("his_throw", "his_stun")}  # always true or never
GRID = (*WHAT, *(f"{a}@{b}" for a in WHAT for b in WHEN if (a, b) not in SAME))
AFTER, LULL, EARLY, LATE, BACK, RUN = .6, 2.0, 5.0, 15.0, 2.5, 3.0


class Situations(Events):
    def __init__(self, n, wh, centers, walls, start_s: float = 1.2):
        super().__init__(n, wh, centers, walls); self.t0 = start_s; self.t = np.zeros(n); self.his = np.full(n, 99.0); self.my = np.full(n, 99.0); self.was = np.zeros((n, 2, 4), bool); self.when = None

    def reset(self, m) -> None:
        super().reset(m); self.t[m] = 0.0; self.his[m] = self.my[m] = 99.0; self.was[m] = False

    def terms(self, obs, arena, want, kill, parry):
        """After a tick -> (N,) how much of every term of `want` happened in it (seconds or times). A kill can end the round, and then obs is the next one's: its situation is that of the tick before."""
        full = want is None; want = GRID if full else want  # None: everything at once as two arrays, for tendency.py
        n = len(obs); me, he = obs[:, 0], obs[:, 1]; wh = self.wh[arena]; need = {w.partition("@")[2] for w in want} | {w.partition("@")[0] for w in want}
        e = self.look(obs, arena, need, kill | parry); p, q = (o[:, :2] * wh * .5 for o in (me, he)); r = q - p; d = np.maximum(np.hypot(*r.T), 1e-6); u = r / d[:, None]
        on = obs[:, :2, [9, 10, 6, 11]] > .5; up = on & ~self.was; down = ~on & self.was; self.was = on  # dashing, slashing, armed, stunned: mine, his
        self.t += DT; self.his = np.where(on[:, 1, :2].any(1), 0.0, self.his + DT); self.my = np.where(on[:, 0, :2].any(1), 0.0, self.my + DT)
        vm, vh = ((o[:, 2:4] * P_VEL * s * u).sum(1) for o, s in ((me, 1), (he, -1))); diag = np.hypot(*wh.T); rays = lambda o, k: o[:, V2_RAY_OFF + k:V2_RAY_OFF + 32:2] * diag[:, None]
        away = np.round(np.arctan2(-u[:, 1], -u[:, 0]) / (np.pi / 8)).astype(int) % 16; i = np.arange(n)
        what = {"kill": kill, "slash": up[:, 0, 1], "miss": e["miss"], "dash": up[:, 0, 0], "throw": down[:, 0, 2], "recall": e["recall"], "catch": up[:, 0, 2], "parry": parry, "his_slash": up[:, 1, 1],
                "his_dash": up[:, 1, 0], "his_throw": down[:, 1, 2], "whiff": e["whiff"], "graze": e["graze"], "hurt": up[:, 0, 3], "stun": up[:, 1, 3],
                "time": np.ones(n, bool), "still": e["still"], "charge": e["charge"], "empty": e["empty"], "closing": vm > RUN, "leaving": vm < -RUN}
        when = {"wall": e["wall"], "back_wall": rays(me, 0)[i, away] < BACK, "edge": e["edge"], "centre": e["centre"], "near": d < 4.5, "far": d > 8, "his_wall": rays(he, 0).min(1) < WALL,
                "his_edge": rays(he, 1).min(1) < EDGE, "early": self.t < self.t0 + EARLY, "late": self.t > self.t0 + LATE, "after_his": self.his < AFTER, "after_mine": self.my < AFTER,
                "lull": np.minimum(self.his, self.my) > LULL, "his_empty": ~on[:, 1, 2], "his_charge": he[:, 7] > .5, "his_still": np.hypot(he[:, 2], he[:, 3]) * P_VEL < STILL, "his_coming": vh > RUN,
                "his_stun": on[:, 1, 3], "my_empty": e["empty"], "my_still": e["still"]}
        if "hide" in need: when["hide"] = e["hide"]
        last = self.when or when; self.when = when; out = {}
        if full:  # (N, WHAT) and (N, WHAT, WHEN)
            W, S, Z = (np.stack([x[k] for k in ks], 1).astype(np.float32) for x, ks in ((what, WHAT), (when, WHEN), (last, WHEN)))
            W[:, len(ONCE):] *= DT; T = W[:, :, None] * S[:, None]; T[:, 0] = W[:, :1] * Z; return W, T
        for w in want:
            a, _, b = w.partition("@"); x = what[a] & (last if a == "kill" else when)[b] if b else what[a]; out[w] = x.astype(np.float32) * (DT if a in RATE else 1.0)
        return out
