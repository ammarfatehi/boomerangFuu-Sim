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

from allen_bot.aimbot import DT, N_DISC, P_VEL, V2_DISC_OFF, V2_DISC_W, V2_RAY_OFF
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
# D214, for sweeps from seed 56 on (Allen: "if they're out of bounds", "we hit a switch in the past 2 seconds", "are we representing events correctly?"). GRID above stays as it is: seeds 26 to 55 were drawn from it.
#   new things   punch, his_punch (an attack with an empty hand), disarmed, his_disarmed (the disc was knocked out of the hand), lever, his_lever, crate (one broke), sunk (he died in water or out of bounds)
#   D215         bounce (my flying disc bounced off something), clash (we ran into each other and both were stunned, or our blades met), throw_clash, his_throw_clash (a clash at most QUICK ticks after the throw), bank (a kill with a disc that had bounced)
#   new moments  out, his_out (outside the area that is still in bounds), shrink (sudden death), and after_X for every event X: X happened in the last 2 s
#   two at once  WHAT@WHEN@WHEN, so "I kill him at a wall within 2 s of his miss" is one term: kill@wall@after_whiff
ONCE2 = (*ONCE, "punch", "his_punch", "disarmed", "his_disarmed", "lever", "his_lever", "crate", "sunk", "bounce", "clash", "throw_clash", "his_throw_clash", "bank")
LAST = ("kill", "sunk", "bank")  # they end the round, so their situation is that of the tick before
WHAT2 = (*ONCE2, *RATE); WHEN2 = (*WHEN, "out", "his_out", "shrink", *(f"after_{x}" for x in ONCE2 if x not in LAST)); RECENT, QUICK = 2.0, 20
GRID2 = (*WHAT2, *(f"{a}@{b}" for a in WHAT2 for b in WHEN2 if (a, b) not in SAME))


LOG = ("dash", "slash", "throw", "punch", "disarmed", "catch", "bounce", "clash", "bank", "lever")


def game_log(stats, extra):
    """get_tick_stats and get_tick_extra (N, 6, ...) of a tick -> `log`"""
    return np.concatenate([stats[:, :2][:, :, [13, 14, 12]], extra[:, :2][:, :, [0, 1, 3, 4, 5, 6, 2]]], 2) > 0


def valid(term: str) -> bool:
    a, *b = term.split("@"); return a in WHAT2 and len(b) <= 2 and len(set(b)) == len(b) and all(x in WHEN2 for x in b)


AFTER, LULL, EARLY, LATE, BACK, RUN = .6, 2.0, 5.0, 15.0, 2.5, 3.0


class Situations(Events):
    def __init__(self, n, wh, centers, walls, start_s: float = 1.2, levers=None):
        """levers: per arena the (x, y) of its levers"""
        super().__init__(n, wh, centers, walls); m = max([1, *map(len, levers or [])]); self.lv = np.full((len(walls), m, 2), 1e6)
        for i, x in enumerate(levers or []): self.lv[i, :len(x)] = np.reshape(x, (-1, 2))
        self.since = {k: np.full(n, 99.0) for k in ONCE2}; self.sw = self.pb = None; self.t0 = start_s; self.t = np.zeros(n); self.his = np.full(n, 99.0); self.my = np.full(n, 99.0); self.was = np.zeros((n, 2, 4), bool); self.when = None

    def reset(self, m) -> None:
        super().reset(m); self.t[m] = 0.0; self.his[m] = self.my[m] = 99.0; self.was[m] = False
        for x in self.since.values(): x[m] = 99.0
        self.new = np.zeros(len(m), bool) | m

    def terms(self, obs, arena, want, kill, parry, side=None, dyn=None, sunk=None, log=None):
        """After a tick -> (N,) how much of every term of `want` happened in it (seconds or times). A kill can end the round, and then obs is the next one's: its situation is that of the tick before.
        side (N, 2+, 11): oob_side_277; dyn: get_map_dynamic; sunk (N,): he died in water or out of bounds. log (N, 2, 10, or 9 without whose lever it was): the game's own count of this tick (`LOG`).
        Without them (saved rounds) out, lever, crate and sunk never happen."""
        full = want is None; want = GRID2 if full else want  # None: everything at once as two arrays, for tendency.py
        n = len(obs); me, he = obs[:, 0], obs[:, 1]; wh = self.wh[arena]; need = {x for w in want for x in w.split("@")}
        if log is not None: log = np.asarray(log) > 0; starts = np.stack([log[:, 1, 0], log[:, 1, 1] | log[:, 1, 3], log[:, 0, 1], log[:, 0, 3]], 1)
        e = self.look(obs, arena, need, kill | parry, None if log is None else starts); p, q = (o[:, :2] * wh * .5 for o in (me, he)); r = q - p; d = np.maximum(np.hypot(*r.T), 1e-6); u = r / d[:, None]
        on = obs[:, :2, [9, 10, 6, 11]] > .5; up = on & ~self.was; down = ~on & self.was; self.was = on  # dashing, slashing, armed, stunned: mine, his
        D = obs[:, :2, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(n, 2, N_DISC, V2_DISC_W); own = (D[..., 6] > .5) & (D[..., 7] > .5); no = np.zeros(n, bool)
        flew = (own & (D[..., 10] < .5) & (np.hypot(D[..., 2], D[..., 3]) > 0)).any(2); lost = down[:, :, 2]; thrown = lost & flew & ~on[:, :, 3]; held = on[:, :, 2] | lost  # a knocked-off disc comes with a stun
        self.t += DT; self.his = np.where(on[:, 1, :2].any(1), 0.0, self.his + DT); self.my = np.where(on[:, 0, :2].any(1), 0.0, self.my + DT)
        vm, vh = ((o[:, 2:4] * P_VEL * s * u).sum(1) for o, s in ((me, 1), (he, -1))); diag = np.hypot(*wh.T); rays = lambda o, k: o[:, V2_RAY_OFF + k:V2_RAY_OFF + 32:2] * diag[:, None]
        away = np.round(np.arctan2(-u[:, 1], -u[:, 0]) / (np.pi / 8)).astype(int) % 16; i = np.arange(n)
        what = {"kill": kill, "slash": up[:, 0, 1] & held[:, 0], "miss": e["miss"], "dash": up[:, 0, 0], "throw": thrown[:, 0], "recall": e["recall"], "catch": up[:, 0, 2], "parry": parry, "his_slash": up[:, 1, 1] & held[:, 1],
                "his_dash": up[:, 1, 0], "his_throw": thrown[:, 1], "whiff": e["whiff"], "graze": e["graze"], "hurt": up[:, 0, 3], "stun": up[:, 1, 3],
                "time": np.ones(n, bool), "still": e["still"], "charge": e["charge"], "empty": e["empty"], "closing": vm > RUN, "leaving": vm < -RUN,
                "punch": up[:, 0, 1] & ~held[:, 0], "his_punch": up[:, 1, 1] & ~held[:, 1], "disarmed": lost[:, 0] & ~thrown[:, 0], "his_disarmed": lost[:, 1] & ~thrown[:, 1], "sunk": no if sunk is None else sunk, "bounce": no, "clash": no, "bank": no, **self._map(obs, arena, dyn, own, D, wh)}
        if log is not None:
            for j, k in enumerate(LOG[:log.shape[2]]): what[k], what["his_" + k] = log[:, 0, j], log[:, 1, j]  # (there is no term his_catch: nobody asks for it)
        what["clash"] = what["clash"] | (what["hurt"] & what["stun"]); quick = lambda k: what["clash"] & (what[k] | (self.since[k] < (QUICK - .5) * DT)); what["throw_clash"], what["his_throw_clash"] = quick("throw"), quick("his_throw")
        when = {"wall": e["wall"], "back_wall": rays(me, 0)[i, away] < BACK, "edge": e["edge"], "centre": e["centre"], "near": d < 4.5, "far": d > 8, "his_wall": rays(he, 0).min(1) < WALL,
                "his_edge": rays(he, 1).min(1) < EDGE, "early": self.t < self.t0 + EARLY, "late": self.t > self.t0 + LATE, "after_his": self.his < AFTER, "after_mine": self.my < AFTER,
                "lull": np.minimum(self.his, self.my) > LULL, "his_empty": ~on[:, 1, 2], "his_charge": he[:, 7] > .5, "his_still": np.hypot(he[:, 2], he[:, 3]) * P_VEL < STILL, "his_coming": vh > RUN,
                "his_stun": on[:, 1, 3], "my_empty": e["empty"], "my_still": e["still"],
                "out": no if side is None else side[:, 0, 5] > .5, "his_out": no if side is None else side[:, 1, 5] > .5, "shrink": no if side is None else side[:, 0, 4] > .5}
        for k, x in self.since.items():
            when["after_" + k] = x < RECENT; self.since[k] = np.where(what[k], 0.0, x + DT)
        if "hide" in need: when["hide"] = e["hide"]
        last = self.when or when; self.when = when; out = {}
        if full:  # (N, WHAT) and (N, WHAT, WHEN)
            W, S, Z = (np.stack([x[k] for k in ks], 1).astype(np.float32) for x, ks in ((what, WHAT2), (when, WHEN2), (last, WHEN2)))
            W[:, len(ONCE2):] *= DT; T = W[:, :, None] * S[:, None]
            for k in LAST: T[:, WHAT2.index(k)] = W[:, WHAT2.index(k), None] * Z
            return W, T
        for w in want:
            a, *b = w.split("@"); x = what[a]
            for c in b: x = x & (last if a in LAST else when)[c]
            out[w] = x.astype(np.float32) * (DT if a in RATE else 1.0)
        return out

    def _map(self, obs, arena, dyn, own, D, wh) -> dict[str, np.ndarray]:
        """A lever that starts to cool down was hit; by whoever is nearer to it, himself or with his disc (both can reach it with the disc)."""
        no = np.zeros(len(obs), bool)
        if dyn is None: return {"lever": no, "his_lever": no, "crate": no}
        sw, pb = np.asarray(dyn[1]), np.asarray(dyn[2]) > .5; fresh = getattr(self, "new", None); fresh = np.ones(len(obs), bool) if fresh is None or self.sw is None else fresh
        hit = np.zeros_like(sw, bool) if self.sw is None else (sw > self.sw + 1e-3) & ~fresh[:, None]; crate = no if self.pb is None else (pb & ~self.pb).any(1) & ~fresh; self.sw, self.pb, self.new = sw.copy(), pb.copy(), no.copy()
        if not hit.any(): return {"lever": no, "his_lever": no, "crate": crate}
        m = min(sw.shape[1], self.lv.shape[1]); L = np.where(hit[:, :m, None], self.lv[arena][:, :m], 1e6); reach = []
        for s in (0, 1):
            p = self.centers[arena] + obs[:, s, :2] * wh * .5; q = np.where(own[:, s, :, None], p[:, None] + D[:, s, :, :2] * wh[:, None], 1e9); P = np.concatenate([p[:, None], q], 1); reach.append(np.hypot(*np.moveaxis(P[:, :, None] - L[:, None], -1, 0)).min((1, 2)))
        mine = reach[0] <= reach[1]; h = hit.any(1); return {"lever": h & mine, "his_lever": h & ~mine, "crate": crate}
