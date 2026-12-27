"""D177 (Allen): a scorer chooses WHERE to walk, the router leads there, and he is paid for getting closer.
His words: the AUTO ROUTER is the net that chooses the place, the NAVIGATOR leads there and pays (here: scorer, and router + pay).

  scorer   the net's second output: one of GOALS, chosen every HOLD decisions (half a second), or at once when the place is gone
  router   a table per arena: from every cell to every cell, the next point to walk to in a straight line
  pay      how much closer to that point he came in a decision, in walks (-1 .. 1). It goes to the moves only (train_ppo): the scorer is
           judged by kills and deaths alone, so it gains nothing by naming easy places
He still dashes, slashes and throws when he wants, and nothing forces him to walk there.
Training and the match bot run this same code. Limit: gates count as where they start (the old route input, which follows them, stays)."""
from __future__ import annotations

import numpy as np

from allen_bot.features import DISC_FEAT_DIM as W, DISC_SLICE_START as D, OPP_SLICE_START as O
from allen_bot.nav import CELL, NavTable, all_pairs
from allen_bot.recall import GOAL_W

GOALS = ("enemy", "my disc", "center", "cover", "clear shot", "away")
N_GOALS, HOLD = len(GOALS), 15
ENEMY, DISC, CENTER, COVER, SHOT, AWAY = range(N_GOALS)
assert GOAL_W == 4 * N_GOALS + N_GOALS + 2 + 3  # each place: there is one, which way (seen from the line to the enemy, like the moves), how far; the chosen one; choose now, time left; its way and distance again
CHOOSE = 5 * N_GOALS  # where "choose now" is
WALK = 0.25  # units he walks in a decision: more, as in a dash, pays no more
ENEMY_FREE, REACH, LOOK = 5.0, 10.0, 3.0  # no pay for closing in on the enemy inside 5; places within 10 of him; the next point is at most 3 away
_tables: dict = {}


class Table:
    """One arena."""

    def __init__(self, mi: dict, nav: NavTable | None = None, a: int = 0):
        nav, a = (nav, a) if nav is not None else (NavTable.build([mi]), 0)
        g = nav.grids[a]; at = np.argwhere(g); n = len(at)
        self.org, self.shape = nav.origins[a].astype(np.float32), g.shape
        self.cells = (self.org + (at + 0.5) * CELL).astype(np.float32)
        flat = np.ravel_multi_index(at.T, g.shape); back = np.zeros(g.size, np.int64); back[flat] = np.arange(n)
        self.of = back[nav.snap[a]]  # grid cell -> nearest walkable one
        self.D = nav.dists[a][np.ix_(flat, flat)].astype(np.float32)
        gap = np.linalg.norm(self.cells[:, None] - self.cells[None], axis=-1)
        self.S = self._sight(g)
        self.way = self._ways(g, at, gap, self.D)
        crates = [p.get("shape", p) for p in mi.get("breakable_props") or [] if p.get("blocks_movement", True)]
        if crates:  # round them where there is another way, whether they still stand or not
            from allen_bot.zonenav import _mask
            h = g.copy()
            for c in crates:
                h &= ~_mask(mi, c)
            d = all_pairs(h)[np.ix_(flat, flat)].astype(np.float32); w = self._ways(h, at, gap, d); ok = np.isfinite(d)
            self.D, self.way = np.where(ok, d, self.D), np.where(ok, w, self.way)
        main = np.isfinite(self.D).sum(1) > 0.5 * n
        self.mid = int(np.where(main, np.hypot(*self.cells.T), 99.0).argmin())

    def _ways(self, g, at, gap, D):
        """(n, n): the point in sight from which the whole route is shortest; of equal ones the further"""
        n = len(at); way = np.zeros((n, n), np.int32); S = self.S if g.sum() == n else self._sight(g)
        for i in range(n):  # a neighbour always counts: the route may squeeze through a corner
            c = np.nonzero(((gap[i] <= LOOK) & S[i]) | (gap[i] < 1.5 * CELL))[0]
            way[i] = c[(0.98 * gap[i, c][:, None] + D[c]).argmin(0)]
        return way

    def _sight(self, g):
        n = len(self.cells); S, far = np.ones((n, n), bool), np.linalg.norm(self.cells[:, None] - self.cells[None], axis=-1).max()
        for t in np.linspace(0, 1, int(far / 0.4)):
            ij = np.floor((self.cells[:, None] * (1 - t) + self.cells[None] * t - self.org) / CELL).astype(np.int64)
            S &= g[ij[..., 0].clip(0, g.shape[0] - 1), ij[..., 1].clip(0, g.shape[1] - 1)]
        return S

    def cell(self, p):
        ij = np.floor((p - self.org) / CELL).astype(np.int64)
        return self.of[ij[:, 0].clip(0, self.shape[0] - 1) * self.shape[1] + ij[:, 1].clip(0, self.shape[1] - 1)]


def table(mi: dict, nav=None, a: int = 0) -> Table:
    k = mi.get("arena_id")
    if k is None:
        return Table(mi, nav, a)
    if k not in _tables:
        _tables[k] = Table(mi, nav, a)
    return _tables[k]


class Goals:
    def __init__(self, arena_infos: list[dict], M: int, nav: NavTable | None = None):
        self.t = [table(mi, nav, a) for a, mi in enumerate(arena_infos)]
        self.M = M
        self.goal, self.left = np.full(M, -1), np.zeros(M, np.int64)
        self.me, self.next = np.zeros((M, 2), np.float32), np.zeros((M, N_GOALS, 2), np.float32)  # where he is, the next point on the way to each place
        self.ok, self.dist = np.zeros((M, N_GOALS), bool), np.zeros((M, N_GOALS), np.float32)
        self.ask = np.ones(M, bool)

    def refresh(self, ai, feat, wh, center, sudden, reset=None) -> np.ndarray:
        """ai (M,) arena, feat (M, ..) his other inputs, sudden (M,): the arena is shrinking -> the GOAL_W inputs"""
        M = self.M
        if reset is not None:
            self.goal[reset], self.left[reset] = -1, 0
        me = center + feat[:, :2] * wh * 0.5
        foe, there = me + feat[:, O:O + 2] * wh, feat[:, O + 4] > 0.5
        q = feat[:, D:D + 12 * W].reshape(M, 12, W); r = q[..., :2] * wh[:, None]
        far = np.where((q[..., 6] > 0.5) & (q[..., 7] > 0.9), np.hypot(r[..., 0], r[..., 1]), 99.0); k = far.argmin(1)
        disc = me + r[np.arange(M), k]; mine = (far.min(1) < 90) & (feat[:, 6] < 0.5)
        ok, dist, nxt = np.zeros((M, N_GOALS), bool), np.zeros((M, N_GOALS), np.float32), np.zeros((M, N_GOALS, 2), np.float32)
        for a in np.unique(ai):
            t = self.t[a]; m = np.nonzero(ai == a)[0]; i = t.cell(me[m]); f = t.cell(foe[m]); j = np.arange(len(m))
            own, his, see = t.D[i], t.D[f], t.S[f]
            fc = np.linalg.norm(t.cells[None] - foe[m][:, None], axis=-1); near = own < REACH; calm = there[m] & ~sudden[m]
            to = np.full((len(m), N_GOALS), t.mid); o = np.zeros((len(m), N_GOALS), bool)
            to[:, ENEMY], o[:, ENEMY] = f, there[m]
            to[:, DISC], o[:, DISC] = t.cell(disc[m]), mine[m]
            for g, s in ((COVER, np.where(near & ~see, own, np.inf)), (SHOT, np.where(near & see & (fc > 6) & (fc < 9), own, np.inf)),
                         (AWAY, np.where((own < 7) & np.isfinite(his), -his, np.inf))):
                to[:, g] = s.argmin(1); o[:, g] = calm & np.isfinite(s[j, to[:, g]])
            d = own[j[:, None], to]; o &= np.isfinite(d); o[:, CENTER] = True  # so there is always one
            p = t.cells[t.way[i[:, None], to]].copy()
            for g, q_ in ((ENEMY, foe[m]), (DISC, disc[m])):  # the last bit goes to the thing itself, not to the middle of its cell
                u = d[:, g] < LOOK; p[u, g] = q_[u]
            ok[m], dist[m], nxt[m] = o, np.where(np.isfinite(d), d, 40.0), p
        self.me, self.next, self.ok, self.dist = me.astype(np.float32), nxt, ok, dist
        row = np.arange(M); self.ask = (self.left <= 0) | (self.goal < 0) | ~ok[row, np.maximum(self.goal, 0)]
        # as inputs: directions seen from the line to the enemy, as the moves are
        e = feat[:, O:O + 2] * wh; n = np.linalg.norm(e, axis=-1); u = np.where(((n > 1e-5) & there)[:, None], e / np.maximum(n, 1e-5)[:, None], np.array([1.0, 0.0], np.float32))
        v = nxt - me[:, None]; l = np.linalg.norm(v, axis=-1); v = v / np.maximum(l, 0.5)[..., None]
        out = np.zeros((M, GOAL_W), np.float32); each = out[:, :4 * N_GOALS].reshape(M, N_GOALS, 4)
        each[..., 0] = ok
        each[..., 1], each[..., 2] = (v * u[:, None]).sum(-1) * ok, (u[:, None, 0] * v[..., 1] - u[:, None, 1] * v[..., 0]) * ok
        each[..., 3] = np.minimum(dist, 20.0) / 20.0 * ok
        keep = np.nonzero(~self.ask)[0]
        out[keep, 4 * N_GOALS + self.goal[keep]] = 1.0
        out[:, CHOOSE], out[:, CHOOSE + 1] = self.ask, np.where(self.ask, 0.0, self.left / HOLD)
        out[keep, CHOOSE + 2:] = each[keep, self.goal[keep], 1:]
        return out

    def choose(self, choice: np.ndarray) -> None:
        """The net's second output, only heard when it was asked."""
        self.goal = np.where(self.ask, choice, self.goal)
        self.left = np.where(self.ask, HOLD, self.left) - 1

    def pay(self, now: np.ndarray) -> np.ndarray:
        """now (M, 2): where he is after the decision -> how much closer to the next point of the route he is, in walks, -1 .. 1"""
        i = np.arange(self.M); p = self.next[i, self.goal]
        d = np.linalg.norm(self.me - p, axis=-1) - np.linalg.norm(now - p, axis=-1)
        off = (self.goal == ENEMY) & (self.dist[i, ENEMY] < ENEMY_FREE)
        return np.where(off, 0.0, np.clip(d / WALK, -1.0, 1.0)).astype(np.float32)


def block(logits, obs, xp):
    """Only places there are; while he is on his way only the one he chose, so that decision counts for nothing. xp: torch or numpy."""
    g = obs[:, -GOAL_W:]
    ok = xp.where(g[:, CHOOSE:CHOOSE + 1] > 0.5, g[:, 0:4 * N_GOALS:4], g[:, 4 * N_GOALS:5 * N_GOALS]) > 0.5
    return xp.where(ok, logits, xp.full_like(logits, -1e8))


def walk_advantage(pay, end, keep: float = 0.5):
    """pay, end (T, B) torch: a move is judged by the pay of this decision and, half as much each, the next ones of the same round; mean 0."""
    import torch
    out, x = torch.zeros_like(pay), torch.zeros_like(pay[0])
    for t in reversed(range(len(pay))):
        x = pay[t] + keep * x * (~end[t]).float()
        out[t] = x
    return out - out.mean()
