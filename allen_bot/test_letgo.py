"""cardplay.let_go: a worker without the weights of its opponents plays the same rounds, as long as somebody else says what those nets say."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from allen_bot.cardplay import buffers, let_go, light, plays, trim
from allen_bot.env import AllenVecEnv
from allen_bot.fastnet import attach
from allen_bot.snapshot import SnapshotPool, pool_member
from allen_bot.test_cardplay import KW, net


def test_the_same_rounds_without_the_weights(monkeypatch):
    """Whole copies of the nets stand in for the card here. The real card, real workers: test_cardplay.py."""
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze"); n, seen = 12, []
    for gone in (False, True):
        env = AllenVecEnv(num_envs=n, seed=3, seat_flip=.5, **KW)
        pool = SnapshotPool(None, "cpu", seed=1)
        foes = [net(env.obs_dim, 2, 0), pool_member("aimbot:1.0"), net(env.obs_dim, 5, 0)]
        foes[2].draws = True
        for f in foes:
            pool.add_net(f)
        card = {k: copy.deepcopy(foes[k]) for k in (0, 2)}
        for k in card:
            attach(foes[k])
            if gone:
                let_go(pool.nets[k])
        let_go(foes[1]); trim()  # a scripted one has nothing to let go
        env.pool, env.snapshot_prob, pool.fixed_weights = pool, 1.0, [2, 1, 2]
        for e in range(n):
            env._draw_opponents(e)
        box = {k: np.zeros(s, d) for k, (s, d) in buffers(foes[0], card, n, n).items()}
        env.reset(None); dice, got, asked = np.random.default_rng(7), [], 0
        for t in range(70):
            pool.ask_card(env, box, set(card))
            for k, m in card.items():
                r = np.flatnonzero(box["net"] == k); asked += len(r)
                if len(r):
                    with torch.no_grad():
                        box["opp"][r] = torch.cat(m.actor_logits(torch.from_numpy(box["x"][r])), -1).numpy()
            obs, rew, term, _, _ = env.step(np.stack([dice.integers(0, w, n) for w in [h.out_features for h in foes[0].actor_heads]], -1))
            got.append((obs.copy(), rew.copy(), term.copy()))
        seen.append(got)
        assert asked > 200
    assert all(np.array_equal(a, b) for x, y in zip(*seen) for a, b in zip(x, y))


def test_a_net_that_let_go_says_so(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze"); env = AllenVecEnv(num_envs=1, seed=3, **KW); m = attach(net(env.obs_dim, 2, 0)); x = torch.zeros(2, env.obs_dim)
    m.actor_logits(x); let_go(m)
    assert sum(p.numel() for p in m.parameters()) == 0 and m.menu and m.fast is None
    with pytest.raises(RuntimeError):
        m.actor_logits(x)


def test_when_the_card_plays(monkeypatch):
    monkeypatch.delenv("ALLEN_CARD_PLAY", raising=False)
    a = dict(rollout_workers=True, workers=6, overlap=False, rewind=0, own_router=False, router_from=None); me = SimpleNamespace(oracle_actor=False)
    assert plays(SimpleNamespace(**a), me, "cuda") and not plays(SimpleNamespace(**a), me, "cpu") and not plays(SimpleNamespace(**a), SimpleNamespace(oracle_actor=True), "cuda")
    for k, v in dict(rollout_workers=False, workers=1, overlap=True, rewind=5).items():
        assert not plays(SimpleNamespace(**{**a, k: v}), me, "cuda"), k
    assert plays(SimpleNamespace(**{**a, "own_router": True, "router_from": "x.pt"}), me, "cuda")  # Speed 13
    monkeypatch.setenv("ALLEN_CARD_PLAY", "0"); assert not plays(SimpleNamespace(**a), me, "cuda")


def test_side_by_side_is_the_same_as_one_after_the_other(monkeypatch):
    """Speed 28: fastnet.together in a small league of nets of several kinds, with and without a memory, that draw or not; whole and light"""
    from allen_bot import fastnet, test_cardkinds as TC
    if not fastnet.available(): pytest.skip("no simulator with the net in it")
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze"); n, seen = 14, []; most = []
    real = fastnet.together; monkeypatch.setattr(fastnet, "together", lambda nets, *a: (most.append(len(nets)), real(nets, *a))[1])
    for how in ("0", "1", "light"):
        monkeypatch.setenv("ALLEN_TOGETHER", how[:1].replace("l", "1")); env = AllenVecEnv(num_envs=n, seed=3, seat_flip=.5, **KW); pool = SnapshotPool(None, "cpu", seed=1)
        foes = [TC.net(i, obs_dim=env.obs_dim, **k) for i, k in enumerate([{}, {}, dict(lstm=64), dict(lstm=0), dict(lock=True), dict(rel=False), dict(two_step=True)])] + [pool_member("aimbot:1.0")]
        foes[1].draws = foes[3].draws = True
        for f in foes:
            pool.add_net(attach(f) if f is not foes[-1] else f)
            if how == "light": light(f)
        assert how != "light" or foes[0].actor_heads[0].weight.numel() == 0
        env.pool, env.snapshot_prob, pool.fixed_weights = pool, 1.0, [1.] * len(foes)
        for e in range(n): env._draw_opponents(e)
        env.reset(None); dice, got = np.random.default_rng(7), []
        for t in range(90):
            obs, rew, term, _, _ = env.step(np.stack([dice.integers(0, h.out_features, n) for h in foes[0].actor_heads], -1)); got.append((obs.copy(), rew.copy(), term.copy()))
        seen.append(got); assert (max(most, default=0) >= 2) == (how != "0")
    for other in seen[1:]: assert all(np.allclose(a, b, atol=1e-6) for x, y in zip(seen[0], other) for a, b in zip(x, y))
    assert any(x[2].any() for x in seen[0])  # a round ended: the memories began anew
