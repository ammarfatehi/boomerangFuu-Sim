"""D208: random play before the handover is not learned from, and nothing else changes."""
import numpy as np
import pytest

from allen_bot.menu import MOVES
from allen_bot.test_midstart import _env

KW = dict(recall_feats=True, true_inputs=True, rel_inputs=True, menu=True, seat_flip=0.5)


@pytest.fixture(autouse=True)
def _maps(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")


def _kw():
    import inspect
    from allen_bot.env import AllenVecEnv
    return {k: v for k, v in KW.items() if k in inspect.signature(AllenVecEnv.__init__).parameters}


@pytest.mark.parametrize("opp", ["mickbot", "aimbot:1.0", "net"])
def test_only_what_comes_after_the_handover_counts(opp):
    n = 12; env = _env(opp, n, wild_starts=0.5, **_kw()); stand = np.zeros((n, 4), np.int64); stand[:, 0] = 16
    ran = after = 0; moved = {"wild": [], "own": []}
    for _ in range(500):
        wild = env.wild.left > 0; pos = env.obs[:, :2, :2].copy()
        _, r, term, _, mask = env.step(stand)
        assert not mask[wild].any() and not r[wild].any()
        ok = ~env.ended; d = np.abs(env.obs[:, :2, :2] - pos).sum(-1)
        moved["wild"] += list(d[wild & ok].reshape(-1, 2)); moved["own"] += list(d[~wild & ok & mask].reshape(-1, 2))
        ran += wild.sum(); after += (mask & env.wild.on).sum()
    kinds = {x["mid"] for x in env.pop_infos()}
    assert ran > 300 and after > 300 and "" in kinds and "wild" in kinds
    w, o = np.array(moved["wild"]), np.array(moved["own"])
    assert (w > 1e-4).mean(0).min() > 0.4  # both walk about before the handover, although our net says stand
    assert (o[:, 0] > 1e-4).mean() < 0.3   # and stands as told after it (a push or a moving floor aside)


def test_off_is_the_same_game():
    """A share so small that no round is drawn plays bit for bit like the option left out."""
    a, b = (_env("mickbot", 8, **kw, **_kw()) for kw in ({}, {"wild_starts": 1e-12})); rng = np.random.default_rng(0)
    for _ in range(200):
        m = np.zeros((8, 4), np.int64); m[:, 0] = rng.integers(0, len(MOVES), 8); x, y = a.step(m.copy()), b.step(m.copy())
        assert all(np.array_equal(p, q, equal_nan=True) if p.dtype.kind == "f" else np.array_equal(p, q) for p, q in zip(x, y))


def test_random_pay_has_no_trick_in_it():
    from allen_bot.env import BIASES
    from allen_bot.randpay import EVENTS, draw
    assert set(EVENTS) <= set(BIASES) and not {"combo", "back_kill"} & set(EVENTS)
    mixes = [draw(s) for s in range(1, 9)]
    assert mixes == [draw(s) for s in range(1, 9)] and len({str(m) for m in mixes}) == 8
    assert all(b["kill"] > 0 >= b["death"] for b, _ in mixes)
    for k in EVENTS:  # two like it, two don't, four don't care
        v = [m[1].get(k, 0) for m in mixes]
        assert sum(x > 0 for x in v) == 2 == sum(x < 0 for x in v), k


def test_stun_pays_once_per_stun():
    from allen_bot import env as E
    n = 24; env = _env("aimbot:1.0", n, bias={"stun": 1.0}, **_kw()); rng = np.random.default_rng(1); seen = 0; got = []; real = E.AllenVecEnv._bias_pay
    env._bias_pay = lambda *a: (got.append(real(env, *a)), got[-1])[1]
    prev = np.zeros(n, bool)
    for _ in range(400):
        m = np.zeros((n, 4), np.int64); m[:, 0] = np.where(rng.random(n) < 0.3, 17, 0); env.step(m)  # run and dash straight at him
        now = env.obs[:, 0, 14 + 12] > 0.5; seen += (now & ~prev & ~env.ended).sum(); prev = now & ~env.ended
    pay = sum(g.sum() for g in got)
    assert seen >= 5 and 0.7 * seen <= pay <= 1.5 * seen, (seen, pay)  # `seen` looks once a decision, the pay at every tick
