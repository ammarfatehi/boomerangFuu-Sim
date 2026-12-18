"""D66: live PFSP pool - weights follow the learner's running win rate vs each net."""
import numpy as np
import torch.nn as nn

from allen_bot.snapshot import SnapshotPool


def test_live_pfsp():
    pool = SnapshotPool(nn.Linear(2, 2), "cpu", max_size=8, seed=0)
    for _ in range(3):
        pool.add_net(nn.Linear(2, 2))
    pool.enable_live([0.5, 0.5, 0.5])
    for _ in range(400):
        pool.record(0, 1.0)  # we always beat net 0
        pool.record(1, 0.0)  # we always lose to net 1
    assert pool.p_win[0] > 0.95 and pool.p_win[1] < 0.05 and abs(pool.p_win[2] - 0.5) < 1e-9
    w = pool.live_weights()
    assert w[0] == 0.05 and w[1] > 0.9 and abs(w[2] - 0.25) < 1e-9
    picks = np.bincount([pool.sample_index() for _ in range(5000)], minlength=3) / 5000
    assert picks[1] > 0.7 and picks[0] < 0.06, picks


if __name__ == "__main__":
    test_live_pfsp()
    print("test_pool_live OK")
