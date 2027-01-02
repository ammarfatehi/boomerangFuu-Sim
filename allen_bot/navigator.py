"""The navigator: the auto router (autorouter.py) names a place, he works out the way there (goals.py, routes.py), and the bot is told only that: NAV_W = 7 numbers, a standard input of every bot (--nav-input, standard.py).

    there is a way | which way to walk now (2, seen from the line to the enemy, as the moves are) | how much further it is, in 20 | the next step is a dash over water |
    something has to be slashed out of the way or a lever hit | does a dash that way fit: < 0 too short, 0 fits, > 0 too far

Not which place it is: a router with other places changes nothing for a bot (Allen: "the bot should just get like the output of the navigator").
Every step he is led is one his body can take (D272). Training, pool, quick exam and match bot all call put(). The pay for walking there (--walk-pay) is pay().
Place: behind the dash landings (edges.py) in the last but one enemy slot, empty in a duel. Not for matches of 5 and more."""
from __future__ import annotations

import numpy as np

from allen_bot import goals as G
from allen_bot.autorouter import the_router
from allen_bot.edges import EDGE_AT, EDGE_W

NAV_AT, NAV_W = EDGE_AT + EDGE_W, 7
SPOTS_W = G.GOAL_W + 2 * G.N_GOALS + 1  # the places, which of them are behind a dash over water, which behind something to slash or a lever; was it asked at all


def nav_of(obs):
    return obs[:, NAV_AT:NAV_AT + NAV_W]


def lead(spots, to):
    """In torch, for the card: what Navigator._lead writes into the inputs. spots (R, SPOTS_W), to (R,) -> (R, NAV_W)"""
    import torch
    at = lambda k: spots.gather(1, k + to[:, None])
    way = spots[:, :4 * G.N_GOALS].reshape(-1, G.N_GOALS, 4).gather(1, to[:, None, None].expand(-1, 1, 4))[:, 0]
    return torch.cat([way, at(G.GOAL_W), at(G.GOAL_W + G.N_GOALS), at(G.FIT)], 1)


class Navigator:
    """For M seats at once, each on a map of its own; it remembers where each of them is going."""

    def __init__(self, infos: list[dict], M: int, router=None):
        self.goals, self.router = G.Goals(infos, M, body=True), router or the_router()
        self.open = None  # the rows whose place the graphics card still has to pick, and their places

    def put(self, feat, on, ai, wh, mid, side, dyn, reset, walls, later: bool = False, look=None, fight: int = 0) -> np.ndarray:
        """feat (M, READS or more): all other inputs, complete; written in place in the rows `on` (M,). The rest as goals.Goals.refresh
        later (Speed 37): the graphics card picks the place, together with the bot's move (cardplay.py): ask() writes the question down, told() does the rest of this
        look (beyond.py, D318): who is seen through a portal; the ways are worked out from where everybody is, then the router and the net hear of him where he seems to be"""
        g, on = self.goals, np.asarray(on, bool)
        places = g.refresh(np.where(on, ai, -1), feat, wh, mid, side, dyn, reset, walls); r = np.nonzero(on)[0]
        if look is not None:
            look.put(feat, fight); look.turn(places)
        self.open = (r, places[r]) if later else None
        if later or not len(r):
            return feat
        q = places[r]
        return self._lead(feat, r, q, self.router.pick(feat[r], q))

    def ask(self, spots: np.ndarray) -> None:
        """spots (M, SPOTS_W): all that lead() needs, for the rows that are open"""
        spots[:, -1] = 0.0
        if self.open is not None and len(self.open[0]):
            (r, q), g, n = self.open, self.goals, G.GOAL_W
            spots[r, :n], spots[r, n:n + G.N_GOALS], spots[r, n + G.N_GOALS:-1], spots[r, -1] = q, g.jump[r], g.crate[r] | (g.lever[r] >= 0), 1.0

    def told(self, pick: np.ndarray, feat: np.ndarray) -> np.ndarray:
        """pick (M,): the card's answer"""
        (r, q), self.open = self.open or ((), None), None
        return self._lead(feat, r, q, pick[r].astype(np.int64)) if len(r) else feat

    def _lead(self, feat, r, q, to) -> np.ndarray:
        g = self.goals; now = g.goal.copy(); now[r] = to
        g.choose(now); g.seen = g.goal.copy()  # he is shown the way there at once
        i = np.arange(len(r))
        feat[r, NAV_AT:NAV_AT + 4] = q[:, :4 * G.N_GOALS].reshape(-1, G.N_GOALS, 4)[i, to]
        feat[r, NAV_AT + 4], feat[r, NAV_AT + 5] = g.jump[r, to], g.crate[r, to] | (g.lever[r, to] >= 0)
        feat[r, NAV_AT + 6] = q[i, G.FIT + to]
        return feat

    def pay(self, now, sw=None, pb=None) -> np.ndarray:
        """How much shorter the way there became in this decision, in walks: -1 .. 1"""
        return self.goals.pay(now, sw, pb)
