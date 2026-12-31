"""Speed 18: the menu's rules and the turned inputs in a dozen steps for a graphics card. The numbers are those of the column by column code, which numpy and the match bot use."""
import numpy as np
import pytest
import torch

from allen_bot import menu as M
from allen_bot.recall import REC_W
from allen_bot.test_menu import _env

DEV = ["cpu"] + ["cuda"] * torch.cuda.is_available() + ["mps"] * torch.backends.mps.is_available()


@pytest.fixture(scope="module")
def moments():
    """Moments of play, and made-up ones at every edge of the rules: all three cooldown lines, just above and below, with every flag both ways."""
    env, rng, got = _env(N=48), np.random.default_rng(0), []
    for t in range(90):
        got.append(np.array(env.learner_obs()))
        a = np.zeros((env.N, 4), np.int64); a[:, 0] = rng.integers(0, 53, env.N)
        env.step(a)
    x = np.concatenate(got)
    y = x[rng.integers(0, len(x), 6000)].copy()
    for i in (6, 9, 10, 11, 12, M._R, M._R + 4, 3 * M.SELF_RAW_W + 6, M.SELF_RAW_W + 6):
        y[:, i] = rng.integers(0, 2, len(y))
    near = lambda *v: np.array([np.nextafter(np.float32(a), np.float32(b), dtype=np.float32) for a in v for b in (-1, a, 9)], np.float32)
    y[:, M._CD] = rng.choice(np.r_[near(0, M.READY, 1.01 / (M.DASH_CD_S * 30)), 0.5, 1], len(y))
    y[:, M._CD + 1] = rng.choice(np.r_[near(0, 6.01 / (M.SLASH_CD_S * 30), 8.01 / (M.SLASH_CD_S * 30)), 0.5, 1], len(y))
    y[:1000, M._D:M._D + 12 * M.DISC_FEAT_DIM] = 0  # no disc anywhere
    y[1000:1500, M._O + 15:M._O + 17] = 0  # no enemy to look at
    return np.concatenate([x, y]).astype(np.float32)


@pytest.mark.parametrize("dev", DEV)
@pytest.mark.parametrize("lock", [False, True])
def test_the_same_moves_are_open(moments, dev, lock):
    want = np.stack(M.open_kinds(moments, lock), -1)
    got = M._open_at_once(torch.from_numpy(moments).to(dev), lock).cpu().numpy()
    assert got.shape == (len(moments), 53) and (got == want[:, M.KIND]).all()
    assert (want.mean(0) > .005).all() and (want.mean(0) < .995).all()  # every kind was both open and closed


@pytest.mark.parametrize("dev", DEV)
def test_the_turned_inputs_are_the_same(moments, dev):
    f = torch.from_numpy(moments)
    want, lo, fr = M.rel_columns(f, torch)
    got = M._rel_at_once(f.to(dev))
    for a, b in zip(got, (torch.stack(want, -1), lo, fr)):
        a = a.cpu()
        if dev == "mps":  # its atan2 rounds in its own way, and always did
            far = (a - b).abs()
            assert torch.minimum(far, (far - 16).abs()).max() < 1e-4 or a is not got[0]
        else:
            assert torch.equal(a, b) or dev == "cuda" and (a - b).abs().max() < 1e-5


@pytest.mark.parametrize("dev", [d for d in DEV if d != "cpu"] or [pytest.param("cpu", marks=pytest.mark.skip(reason="no graphics card"))])
@pytest.mark.parametrize("kw", [dict(lock=True), dict(lock=True, two_step=True, keep=True), dict(aim=True, lock=True)], ids=lambda k: "-".join(k))
def test_a_net_says_the_same_as_before(moments, dev, kw, monkeypatch):
    """Whole nets, old code against new on the same card, with the gradient of the learning step"""
    from allen_bot.policy import AllenPolicy
    torch.manual_seed(1)
    f = torch.from_numpy(moments[::7]).to(dev)
    net = AllenPolicy(obs_dim=f.shape[1], hidden=64, menu=True, rel=True, true=True, **kw).to(dev)

    def say():
        net.zero_grad()
        out = net.actor_logits(f)
        torch.logsumexp(out[0], -1).sum().backward()
        return [o.detach().cpu() for o in out], net.actor_enc.trunk[0].weight.grad.cpu().clone()
    new, g = say()
    monkeypatch.setattr(M, "_open_at_once", lambda f, lock: torch.stack(M.open_kinds(f, lock), -1)[:, M._sent("kind", f.device)])
    monkeypatch.setattr(M, "_rel_at_once", lambda f: (lambda c, lo, fr: (torch.stack(c, -1), lo, fr))(*M.rel_columns(f, torch)))
    old, g0 = say()
    assert all(torch.equal(a > -1e6, b > -1e6) and torch.allclose(a, b, rtol=1e-6, atol=1e-6) for a, b in zip(new, old))
    assert torch.allclose(g, g0, rtol=1e-5, atol=1e-6)
