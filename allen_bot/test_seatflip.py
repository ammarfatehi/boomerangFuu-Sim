"""D146: an env whose learner is the game's second player."""
import os

import numpy as np
import pytest

os.environ.setdefault("ALLEN_ARENAS", "rooms,maze,enclosed")
os.environ.setdefault("ALLEN_BIAS_DIR", "1")
from allen_bot.env import AllenVecEnv
from allen_bot.seatflip import SeatFlip, swap_ids


class Log:
    """The simulator, with everything that goes in and out."""
    def __init__(self, vec): self.v, self.io = vec, []
    def __getattr__(self, k): return getattr(self.v, k)
    def step(self, a, b):
        out = [np.array(x) for x in self.v.step(np.ascontiguousarray(a), np.ascontiguousarray(b))]
        self.io.append((np.array(a), out)); return out


def _env(flip, n=32):
    return AllenVecEnv(num_envs=n, learner_seats=1, active_players=2, seed=5, obs_version=2, frame_skip=2, seat_flip=flip)


def test_ids_swap_back_and_forth():
    o = np.array(_env(0.0).vec.get_observations())
    s = swap_ids(o)
    assert (s[:, 0, 14] == 1).all() and (s[:, 1, 14] == 0).all()
    assert (s[:, 0, 30] == 0).all() and (s[:, 1, 30] == 1).all()  # the enemy in a duel
    assert np.array_equal(swap_ids(s), o)


def test_flipped_envs_play_the_second_player():
    env = _env(0.5)
    f = env.seat_flip
    assert f.sum() == 16
    log = Log(env.vec._vec); env.vec._vec = log
    rng, wins = np.random.default_rng(0), 0
    for _ in range(900):
        a = np.stack([rng.integers(0, k, 32) for k in (17, 2, 2, 2)], -1)
        env.step(a)
        env.pop_infos()
    for acts, out in log.io[:200]:
        assert np.abs(acts[f, 1, :2]).sum() > 0 or not out[2][f, 1].any()
    # the learner's own view is the simulator's player 1 in a flipped env and player 0 in the others
    raw = np.array(log.v.get_observations())
    got = env.vec.get_observations()
    assert np.array_equal(got[~f], raw[~f])
    assert np.array_equal(got[f, 0], swap_ids(raw[f, 1])) and np.array_equal(got[f, 1], swap_ids(raw[f, 0]))
    assert (got[:, 0, 14] == 0).all()  # dead learners too
    for acts, out in log.io:  # winner and stats belong to the same player
        for e in np.nonzero(out[3] & (out[5] >= 0))[0]:
            wins += 1
            assert out[5][e] in (0, 1)
    assert wins > 10


def test_winner_follows_the_seat():
    class Fake:
        def step(self, a, b):
            n = len(a)
            return (np.zeros((n, 6, 277), np.float32), np.zeros((n, 6)), np.ones((n, 6), bool), np.ones(n, bool), np.zeros(n, bool),
                    np.array([0, 0, 1, -1]), np.arange(n * 6).reshape(n, 6, 1), np.zeros((n, 6, 277), np.float32))
    v = SeatFlip(Fake(), np.array([False, True, True, True]))
    a = np.zeros((4, 6, 5), np.float32)
    out = v.step(a, np.zeros((4, 6), int))
    assert out[5].tolist() == [0, 1, 0, -1]
    assert out[6][1, :3, 0].tolist() == [7, 6, 8] and out[6][0, :2, 0].tolist() == [0, 1]


def test_not_with_reverse_starts():
    with pytest.raises(ValueError):
        AllenVecEnv(num_envs=4, learner_seats=1, active_players=2, seed=5, obs_version=2, frame_skip=2, seat_flip=0.5, reverse=0.5)
