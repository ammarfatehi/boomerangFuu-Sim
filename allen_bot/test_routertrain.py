"""routertrain.py (D328): the router that learns is the router that plays, and it learns what pays."""
import os

import numpy as np
import pytest
import torch

from allen_bot import goals as G, routertrain as RT
from allen_bot.autorouter import FILE, READS, SHARP, AutoRouter
from allen_bot.goals import block


def moments(n: int, seed: int = 0) -> tuple:
    g = np.random.default_rng(seed); x = np.zeros((n, READS), np.float32); x[:, :2] = g.uniform(-.8, .8, (n, 2)); x[:, 6] = g.random(n) < .5
    o = 106; x[:, o:o + 2] = g.uniform(-.4, .4, (n, 2)); x[:, o + 4] = 1; q = np.zeros((n, G.GOAL_W), np.float32); each = q[:, :52].reshape(n, 13, 4); each[..., 0] = g.random((n, 13)) < .7; each[:, G.CENTER, 0] = 1
    a = g.uniform(-np.pi, np.pi, (n, 13)); each[..., 1], each[..., 2], each[..., 3] = np.cos(a) * each[..., 0], np.sin(a) * each[..., 0], g.random((n, 13)) * each[..., 0]; q[:, G.CHOOSE] = 1
    return x, q


def test_written_down_it_says_the_same(tmp_path):
    """the torch router, its file, and the router of the matches rate alike, before and after it was changed"""
    r = RT.torch_router(str(FILE), "cpu"); x, q = moments(200); xq = torch.from_numpy(np.concatenate([x, q], 1))
    for change in (False, True):
        if change:
            with torch.no_grad():
                for p in r.parameters():
                    if p.requires_grad: p.add_(torch.randn_like(p) * .02 * p.std().nan_to_num(0))
        RT.write(r, str(FILE), str(tmp_path / "r.npz")); a = AutoRouter(tmp_path / "r.npz").rate(x, q); b = (r.head(r.enc(xq)) / SHARP).detach().numpy()
        assert np.abs(a - b).max() < 1e-4, np.abs(a - b).max()
        assert (np.abs(a - AutoRouter(FILE).rate(x, q)).max() > 1e-3) == change


def test_the_draw_follows_the_odds(tmp_path):
    """never a place that is not there; drawn as often as the odds say, and those are what is written down"""
    d = RT.Draw(str(FILE), 3); x, q = moments(40); n = np.zeros((40, 13))
    for _ in range(600):
        to = d.pick(x, q); n[np.arange(40), to] += 1
    _, last, lp = d.last; v = block(d.r.rate(x, q) * SHARP, q, np); p = torch.softmax(torch.from_numpy(v).double(), -1).numpy()
    assert not n[q[:, 0:52:4] < .5].any() and np.abs(n / 600 - p).max() < .09 and np.allclose(np.exp(lp), p[np.arange(40), last], atol=1e-5)


def test_a_lesson_is_what_was_played():
    """one worker, one lesson: everybody alive was asked, the pay comes with the end of a round, and the net says to the recorded inputs what the worker's said"""
    import threading
    from multiprocessing import Pipe
    from allen_bot.test_navigator import KW  # noqa: F401  (the settings of the matches)
    nets = [f for f in (os.path.expanduser(f"~/.bfu/league/{x}.pt") for x in ("L300_200", "SK_117", "PC_s55")) if os.path.exists(f)]
    if len(nets) < 3: pytest.skip("needs the league's nets")
    os.environ["ALLEN_ARENAS"] = "rooms,maze,enclosed"; here, there = Pipe(); threading.Thread(target=RT.worker, args=(there, 0, nets[0], nets[1:], [1, 1], 12, 5, str(FILE)), daemon=True).start()
    r = RT.torch_router(str(FILE), "cpu"); won = 0
    for _ in range(3):
        here.send(str(FILE)); X, A, P, R, E, M, F, W, last = here.recv(); won += len(W)
        x = torch.from_numpy(X[:RT.T][M]).float()
        with torch.no_grad(): lp = torch.log_softmax(RT.logits(r, x), -1).gather(1, torch.from_numpy(A[M].astype(np.int64))[:, None])[:, 0].numpy()
        assert np.abs(lp - P[M]).mean() < .02, np.abs(lp - P[M]).mean()
        assert set(np.unique(F)) <= {0, 1} and (R[~M] == 0).sum() >= (~M).sum() - 1  # paid after his death: moved to his last decision, unless that was in the lesson before
        assert (np.isin(np.round(R[M & E], 3), (-.5, 0, .5))).all() and (R[M & ~E] >= -1e-6).all()  # who dies is at his end
    here.send(None); assert won > 5
