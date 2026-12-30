"""D146: some of the training duels are played as the game's second player.

The game moves its players one after another, in player order, so who bumps into whom first depends on the player number
(68 of 72 replayed fights went differently with the two players swapped, all from the first dash-slash contact on). The
learner sits in seat 0 of the env, so every net before D146 only knew fights as player 1: ML_s1 beat Mick .977 as player 1
and .898 as player 2, Chiraag .675 and .510. The sudden-death / spawn side swap (`seat_swap`) does not cover this.

`SeatFlip` wraps the simulator: in the chosen envs the env's seat 0 is the simulator's player 1 and the other way round.
Everything on the env's side keeps seeing the learner as seat 0, player ids in the observations included.
"""
from __future__ import annotations

import numpy as np

N_OPP, OPP, OPP_W, OPP_HERE, OPP_ID = 5, 15, 16, 4, 15
N_DISC, DISC, DISC_W, DISC_HERE, DISC_OWNER = 12, 95, 12, 6, 8
SELF_ID = 14


def _swap01(v: np.ndarray, here: np.ndarray) -> np.ndarray:
    return np.where(here & (v == 0), 1.0, np.where(here & (v == 1), 0.0, v)).astype(np.float32)


def swap_ids(o: np.ndarray) -> np.ndarray:
    """Raw obs v2 rows (..., 277) with players 0 and 1 renamed into each other. Its own inverse."""
    if o.shape[-1] != 277:
        raise ValueError(f"seat flip needs raw obs v2 (277), got {o.shape[-1]}")
    o = np.array(o, dtype=np.float32)
    o[..., SELF_ID] = _swap01(o[..., SELF_ID], (np.delete(o, SELF_ID, -1) != 0).any(-1))  # a dead player's row is all zeros
    e = o[..., OPP:OPP + N_OPP * OPP_W].reshape(*o.shape[:-1], N_OPP, OPP_W)
    d = o[..., DISC:DISC + N_DISC * DISC_W].reshape(*o.shape[:-1], N_DISC, DISC_W)
    e_id = _swap01(e[..., OPP_ID], e[..., OPP_HERE] > 0.5)
    d_ow = _swap01(d[..., DISC_OWNER], d[..., DISC_HERE] > 0.5)
    o[..., OPP + OPP_ID:OPP + N_OPP * OPP_W:OPP_W] = e_id
    o[..., DISC + DISC_OWNER:DISC + N_DISC * DISC_W:DISC_W] = d_ow
    return o


class SeatFlip:
    def __init__(self, vec, flip: np.ndarray):
        self._vec, self._f = vec, np.nonzero(np.asarray(flip, bool))[0]

    def __getattr__(self, k):
        return getattr(self._vec, k)

    def _seats(self, a: np.ndarray) -> np.ndarray:
        a = np.array(a)
        a[self._f, :2] = a[self._f][:, [1, 0]]
        return a

    def _obs(self, o: np.ndarray) -> np.ndarray:
        o = self._seats(o)
        o[self._f] = swap_ids(o[self._f])
        return o

    def get_observations(self):
        return self._obs(self._vec.get_observations())

    def reset_all(self, *a, **k):
        return self._obs(self._vec.reset_all(*a, **k))

    def get_alive(self):
        return self._seats(self._vec.get_alive())

    def step(self, acts, bot_types):
        obs, r, alive, done, trunc, winner, stats, final = self._vec.step(self._seats(acts), self._seats(bot_types))
        w = np.array(winner)
        w[self._f] = np.where(w[self._f] == 0, 1, np.where(w[self._f] == 1, 0, w[self._f]))
        return self._obs(obs), self._seats(r), self._seats(alive), done, trunc, w, self._seats(stats), self._obs(final)

    def get_tick_extra(self):
        return self._seats(self._vec.get_tick_extra())

    def get_shields(self):
        return self._seats(self._vec.get_shields())

    def get_clocks(self):
        return self._seats(self._vec.get_clocks())

    def load_state(self, e, states, src):
        """D199: a saved round only goes back into a match that is played from the same seat (midstart.py draws by seat)."""
        return self._vec.load_state(e, states, src)
