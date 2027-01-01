"""Row 152: the comparison finds an advantage that is there and none that is not; the net learns from who won, sees no future and keeps rounds apart."""
import itertools
import types

import numpy as np
import torch

from allen_bot import winchance as C


def made_up(know_w: float, know_j: float, seed=0, n=400, fool=0.0):
    """Rounds whose true log odds wander; each side sees them through its own noise. fool: the judge is too hopeful against new opponents."""
    g, cells = np.random.default_rng(seed), {}
    for net in ("A", "B"):
        for o in (*C.KNOWN, *C.NEW):
            R = []
            for i in range(n):
                T = int(g.integers(5, 40))
                z = np.cumsum(g.normal(0, .5, T)) + g.normal(0, 1)
                won = float(g.random() < 1 / (1 + np.exp(-z[-1])))
                see = lambda s: z + s * g.normal(0, 1, T)
                R.append(dict(won=won, v=np.tanh(see(know_j) / 3) + (fool if o in C.NEW else 0), z=[see(know_w), see(know_w)], left=np.arange(T)[::-1] / 7.5, env=i % 48))
            cells[net, o] = R
    return cells


def test_the_comparison_finds_what_is_there_and_nothing_else():
    o = C.compare(made_up(.2, 3.0), draws=200)
    assert o["both known"]["gain"]["W"][1] > .03 and o["both new"]["gain"]["W"][1] > .03  # W sees more
    o = C.compare(made_up(3.0, .2), draws=200)
    assert o["both known"]["gain"]["W"][2] < -.03  # the judge sees more
    o = C.compare(made_up(1.0, 1.0, seed=3), draws=200)
    assert abs(o["both known"]["gain"]["W"][0]) < .03 and o["both known"]["gain"]["judge + W"][0] > .01  # the same, but not the same mistakes
    o = C.compare(made_up(1.0, 1.0, seed=4, fool=.6), draws=200)
    assert o["both new"]["gain"]["W"][1] > .03 and abs(o["both known"]["gain"]["W"][0]) < .03  # too hopeful only against strangers


def test_rounds_are_cut_right_and_saved_play_teaches(tmp_path, monkeypatch):
    g = np.random.default_rng(0)
    play = tmp_path / "play"
    play.mkdir()
    for r in ("AA_s5", "RL_2", "RW_60"):  # the last one is an opponent of the test: left out
        for k in range(3):
            T, B = 1200, 8
            x, f = g.normal(size=(T, B, C.D)).astype(np.float16), np.zeros((T, B, 16), np.float32)
            f[..., 10] = f[..., 12] = 1
            for b in range(B):
                t = int(g.integers(0, 60))
                while t < T:
                    n, lose = int(g.integers(60, 120)), g.random() < .5
                    f[t, b, 11] = 1
                    if t + n <= T:
                        f[t + n - 1, b, 8] = lose
                    x[t:t + n, b, 5] = (-1 if lose else 1) * (np.arange(len(x[t:t + n])) > 20)  # shows after 20 decisions
                    t += n
            np.savez(play / f"{r}_{k:04d}.npz", x=x, f=f)
    C.gather(str(tmp_path / "d"), str(play), 3)
    d = np.load(tmp_path / "d" / "rounds.npz")
    X = np.fromfile(tmp_path / "d" / "x.bin", np.float16).reshape(-1, C.D)
    runs = list(d["runs"])
    assert "RW_60" not in {runs[i] for i in d["rounds"][:, 3]} and len(X) == d["rounds"][:, 1].sum() == len(d["live"])
    for s, n, won, _ in d["rounds"][:50]:
        assert X[s + n - 1, 5] == (1 if won else -1) and X[s, 5] == 0  # its own last look, and its own first
    now = itertools.count(step=.05)  # seconds that pass as he asks for the time, 2 or 3 times in 16 steps: as much training on a busy machine as on a free one (it failed every second time)
    monkeypatch.setattr(C, "time", types.SimpleNamespace(time=lambda: next(now)))
    C.fit(str(tmp_path / "d"), str(tmp_path / "w.pt"), 1, "gru", threads=1, batch=16)
    w = torch.load(tmp_path / "w.pt", weights_only=True)
    m = C.W("gru")
    m.load_state_dict(w["net"])
    m.eval()
    torch.manual_seed(0)
    x = torch.randn(30, 4, C.D)
    x[..., 5] = 0
    x[10:, 0, 5], x[10:, 1, 5] = 1, -1
    with torch.no_grad():
        a = m(x)
        y = x.clone()
        y[20:] += 5
        assert torch.equal(a[:20], m(y)[:20])  # nothing of what comes later
    assert a[12:, 0].min() > .5 > -.5 > a[12:, 1].max()
