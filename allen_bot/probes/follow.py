"""Rows 236 and 237 (D318, D320): who does nothing but follow the navigator, does he get there on this map? In the real simulator: he walks, jumps and slashes as he is told, to places all over the map; with
everything that moves moving. Nobody fights him.
   bfu run allen_bot/probes/follow.py MAP[,MAP ..] [TRIPS=40] [SEED=1]"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter

import numpy as np

if __name__ == "__main__": os.environ.setdefault("OMP_NUM_THREADS", "1")
from allen_bot import ahead as A, features as F, goals as G
from allen_bot.fastpath import attach
from allen_bot.livemap import LiveMap
from allen_bot.mapgrid import MapGrid

Z, SPEED = np.zeros(1, np.int64), 7.5
THERE = 1.0  # so near to the place he has arrived


class Map:
    """One map of the game, with the navigator and its inputs as a match bot has them"""

    def __init__(self, arena: str, pots: bool = True):
        from bfu_sim.env import BoomerangFuEnv
        self.took = self.looks = self.nth = 0; self.arena, self.pots, self.env = arena, pots, BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False); self.env.reset(seed=1); self.mi = self.env.get_map_info(); I = [self.mi]
        self.goals, self.live, self.grid = G.Goals(I, 1, body=True), attach(LiveMap(I, 1)), MapGrid(I); self.routes = self.goals.t[0]; self.ahead = A.Ahead(self.mi) if A.moves(self.mi) else None; self.wh, self.mid = np.array([self.mi["size"]], np.float32), np.array([self.mi["center"]], np.float32)

    def start(self, seed: int):
        """A new round, until they may move"""
        self.env.reset(seed=seed); self.s = self.env._sim; self.still = np.zeros((6, 5), np.float32)
        if not self.pots: self.s.debug_set_broken_props([p["id"] for p in self.mi.get("breakable_props") or []])
        if self.ahead: self.ahead.forget()
        for t in range(90):
            self.s.step(self.still)
            if self.ahead and t % 2: self.ahead.see(self.env.get_map_state(self.mi))  # a bot has watched the map since the round began
        self.new = True; self.foe = self.at(1)[0]

    def put(self, k: int, p): self.s.debug_set_player_kinematics(k, float(p[0]), float(p[1]), 0., 0., 0., 1)

    def at(self, k: int = 0): p = self.s.get_player_state(k); return np.array([p["x"], p["y"]], np.float32), p

    def dyn(self):
        mw, sw, pb = self.grid.dyn_from_map_state(0, self.env.get_map_state(self.mi)); return mw[None], sw[None], pb[None]

    def look(self, q):
        """The navigator's answer for the place q -> the next point, how far it is, jump, slash. q: a place, or (what carries it, where on it)"""
        if self.ahead:
            p, s = self.at(); self.ahead.see(self.env.get_map_state(self.mi)); t, x, y, jump, slash = self.ahead.ways(p, [self.spot(q)], float(s["dash_cd"]))[0]; self.lost += not np.isfinite(t)
            return np.array([x, y], np.float32), t * SPEED, jump, slash
        me, g, d = self.at()[0][None], self.goals, self.dyn(); self.live.sync(Z, d[0], d[2]); f = np.zeros((1, F.DISC_SLICE_END), np.float32); O, D = F.OPP_SLICE_START, F.DISC_SLICE_START
        f[:, [O + 4, D + 6, D + 7]] = 1; f[:, :2], f[:, O:O + 2], f[:, D:D + 2] = (me - self.mid) / self.wh * 2, (q - me) / self.wh, (q - me) / self.wh
        g.refresh(Z, f, self.wh, self.mid, np.zeros((1, 5), np.float32), d, np.array([self.new]), self.live); self.new = False; k = G.ENEMY
        return g.next[0, k].copy(), float(g.dist[0, k]), bool(g.jump[0, k]), bool(g.crate[0, k] or g.lever[0, k] >= 0)

    def spot(self, q): return self.ahead.place(*q) if isinstance(q, tuple) else q

    def step(self, v, dash=False, slash=False):
        self.s.debug_set_player_kinematics(1, float(self.foe[0]), float(self.foe[1]), 0., 0., 0., 1)  # he does not die: the round would be over
        a = self.still.copy(); a[0, :2] = v / max(float(np.hypot(*v)), .1); a[0, 4] = slash; self.s.step(a); a[0, 3], a[0, 4] = dash, 0  # a dash goes where he looks: he turns first, as our bots do (dashright.py)
        if self.s.get_player_state(0)["alive"]: self.s.step(a)  # else what he died of would be forgotten

    def go(self, seed: int, x, q):
        """A round with one trip. Where the other one is run over, the round is over: then he stands somewhere else"""
        for self.nth in range(5):
            self.start(seed); r = self.trip(x, q)
            if r[0] != "round over": break
        self.nth = 0; return r

    def trip(self, x, q, longest: float = 3.0):
        """From x to q, at most `longest` times as long as the navigator says and 5 s -> (how it ended, seconds, seconds by the way he was told at first, where he was all the time)"""
        if self.ahead and len(P := self.ahead.points[0]):  # the other one stands far off: held above a hole he would be a wall no game has
            a, b = self.spot(x), self.spot(q); t = np.clip((P - a) @ (b - a) / max(float((b - a) @ (b - a)), 1e-6), 0, 1)[:, None]; self.foe = P[np.linalg.norm(P - a - t * (b - a), axis=1).argsort()[-1 - self.nth * len(P) // 9]]
        self.lost = 0; self.put(0, self.spot(x)); self.s.step(self.still); track, first, n = [], None, 0
        while True:
            p, s = self.at(); track.append(p)
            if not s["alive"] or s["is_falling"]: return self.cause(s), n / 30, first, track
            if np.hypot(*(p - self.spot(q))) < THERE: return "there", n / 30, first, track
            if self.s.done: return "round over", n / 30, first, track
            a = time.perf_counter(); to, far, jump, slash = self.look(q); self.took += time.perf_counter() - a; self.looks += 1; first = first or (max(far, .1) / SPEED if np.isfinite(far) else 10.0)
            if n / 30 > first * longest + 5: return "stuck" if np.isfinite(far) else "no way left", n / 30, first, track
            ready = s["dash_cd"] <= 0 and s["can_dash"]; self.step(to - p, jump and ready, slash and s["slash_cd"] <= 0 and n % 4 == 0); n += 1

    def cause(self, s):
        if s["is_falling"]: return "fell"
        return next((e["cause"] for e in self.s.get_snapshot()["events"] if e["type"] == "kill" and e["victim_id"] == 0), "died")


def places(m: Map, rng, n: int):
    """n pairs of places he can walk between, not in the mouth of a portal and not outside"""
    if m.ahead:  # on the ground that stays, and on what moves
        b = m.mi["bounds"]; P = [(f, p) for f, c in enumerate(m.ahead.points) for p in c if f or (b["min_x"] + 1 < p[0] < b["max_x"] - 1 and b["min_y"] + 1 < p[1] < b["max_y"] - 1)]; w = np.array([1 if f == 0 else .5 for f, _ in P]); m.start(1); out = []
        for _ in range(100 * n):
            i, j = rng.choice(len(P), 2, p=w / w.sum()); x, q = P[i], P[j]
            if np.hypot(*(m.ahead.place(*x) - m.ahead.place(*q))) > 5 and np.isfinite(m.ahead.ways(m.ahead.place(*x), [m.ahead.place(*q)])[0][0]): out.append((x, q))
            if len(out) == n: break
        return out
    t, b = m.routes, m.mi["bounds"]; shut = [f for f, _ in t.doors]; c = t.cells
    free = [z for z in range(t.n) if z not in shut and t.ok[0, z] and b["min_x"] + 1 < c[z][0] < b["max_x"] - 1 and b["min_y"] + 1 < c[z][1] < b["max_y"] - 1]; out = []
    for _ in range(100 * n):
        x, q = rng.choice(free, 2)
        if np.isfinite(t.D[0, x, q]) and t.D[0, x, q] > 5: out.append((c[x].copy(), c[q].copy()))
        if len(out) == n: break
    return out


def run(arena: str, trips: int = 40, seed: int = 1) -> dict:
    m, rng = Map(arena), np.random.default_rng(seed); got, slow = Counter(), []
    for k, (x, q) in enumerate(places(m, rng, trips)):
        how, took, told, _ = m.go(seed * 1000 + k, x, q); got[how] += 1
        if how == "there": slow.append(took / told)
    return dict(arena=arena, ms=round(m.took / max(m.looks, 1) * 1000, 1), n=sum(got.values()), got=dict(got), slow=round(float(np.median(slow)), 2) if slow else None)


def _run(x): return run(*x)


if __name__ == "__main__":
    import multiprocessing as mp
    A = sys.argv[1].split(","); n = int(sys.argv[2]) if len(sys.argv) > 2 else 40; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    with mp.Pool(min(8, len(A))) as pool:
        for r in pool.imap_unordered(_run, [(a, n, seed) for a in A]):
            print(f"{r['arena']:18s} {r['n']:3d} trips, there {r['got'].get('there', 0) / max(r['n'], 1):4.0%}, {r['slow']} times as long as told, {r['ms']} ms a look | " + ", ".join(f"{k} {v}" for k, v in sorted(r["got"].items()) if k != "there"), flush=True)
