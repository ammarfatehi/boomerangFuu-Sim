"""D137. The look-ahead must leave the matches untouched, answer in the net's own controls, and see an obvious danger."""
import os

import numpy as np
import pytest

NET = next((f for f in ("runs/xs/TK_s0/final.pt", "runs/mr/GN_s0.pt") if os.path.exists(f)), None)
pytestmark = pytest.mark.skipif(NET is None, reason="needs a trained net in runs/")


def _run(look: bool, n=150):
    from allen_bot.lookahead import Search, _ask, _env
    env, p = _env(NET, [("mickbot", 1.0)], 3, 6)
    S, log, found = Search(env), [], 0
    for t in range(n):
        o, a, lp = _ask(p, env)
        log.append((o.copy(), a.copy()))
        if look and t % 5 == 4:
            found += sum(x["move"] is not None for x in S.best(a, lp).values())
        env.step(a)
    return log, found, len(env.pop_infos())


def test_looking_changes_nothing():
    (a, _, na), (b, found, nb) = _run(False), _run(True)
    assert na == nb and na > 0, "needs finished rounds: the next round's map must not change either"
    assert found > 0, "it never found a better move, so this test would show nothing"
    for t, ((o1, a1), (o2, a2)) in enumerate(zip(a, b)):
        assert np.array_equal(o1, o2) and np.array_equal(a1, a2), f"decision {t} differs"


def test_fast_tryouts_are_the_same(monkeypatch):
    """Every number of every answer: all try-outs inside Rust against stepping the env itself."""
    from allen_bot import lookahead as L
    if not L.FAST:
        pytest.skip("module without SavedStates.try_out")
    out = {}
    for fast in (True, False):
        monkeypatch.setattr(L, "FAST", fast)
        env, p = L._env(NET, [("mickbot", 1.0), (NET, 1.0)], 5, 6)
        S, out[fast] = L.Search(env), []
        for t in range(90):
            _, a, lp = L._ask(p, env)
            if t % 5 == 4:
                out[fast].append({e: {k: np.asarray(v).tolist() for k, v in x.items()} for e, x in S.best(a, lp).items()})
            env.step(a)
    assert out[True] == out[False]
    assert any(x["own_dead"] > 0 for r in out[True] for x in r.values()), "no danger seen: the test would show little"


def test_answers_are_the_nets_own_controls():
    from allen_bot.lookahead import KINDS, NOWHERE, _COMPASS, ints, towards
    from allen_bot.env import DIR_TABLE, decode_actions
    from allen_bot.policy import ACTION_NVEC
    for k0 in range(16):
        for i, (k, off) in enumerate(KINDS):
            for w in (0, 2, 4, 6, 12):
                x = ints(i, k0, w)
                assert all(0 <= v < n for v, n in zip(x, ACTION_NVEC))
        assert towards(DIR_TABLE[_COMPASS[k0]]) == k0
    d = decode_actions(ints(KINDS.index(("dash", 0)), towards([0, 1]), 0)[None])[0]
    assert np.allclose(d, [0, 1, 0, 1, 0], atol=1e-6)
    assert np.allclose(decode_actions(np.array([[NOWHERE, 0, 0, 0]]))[0], 0)


def test_labels_teach(tmp_path):
    import torch
    from allen_bot.lookahead import Labels, _ask, _env
    env, p = _env(NET, [("mickbot", 1.0)], 3, 8)
    O, A = [], []
    for t in range(40):
        o, a, _ = _ask(p, env)
        O.append(o.astype(np.float16)); A.append(np.tile([3, 0, 1, 0], (len(o), 1)))
        env.step(a)
    f = str(tmp_path / "l.npz")
    np.savez(f, obs=np.concatenate(O), act=np.concatenate(A))
    L = Labels([f], 1.0, "cpu", batch=64)
    before = L.held_out(p)
    opt = torch.optim.Adam(p.actor_parameters(), lr=1e-3)
    for _ in range(30):
        opt.zero_grad(); L.kl(p).backward(); opt.step()
    assert L.held_out(p)["ce"] < before["ce"] * 0.5
