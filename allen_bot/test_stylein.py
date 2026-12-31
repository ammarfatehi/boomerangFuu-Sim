"""D255: told how the enemy plays, with heads it switches between: same play before it has learned, all paths agree, the right enemy's counts, nothing when nothing is known."""
import os

import numpy as np
import pytest
import torch

from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_obs_dim
from allen_bot.stylein import STYLE_AT, STYLE_W, Bank, mix_heads, style_of
from allen_bot.widen import add_style

KW = dict(menu=True, rel=True, true=True, lock=True, lstm=16, hidden=32)
ENV = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, recall_feats=True, menu=True, true_inputs=True)


def _file(tmp_path, names, draws=3):
    rng = np.random.default_rng(0)
    v = rng.normal(0, 1, (len(names), draws, STYLE_W)).astype(np.float32)
    v[:, :, 0], v[:, :, -1] = np.arange(len(names))[:, None] * 0.1, 1
    p = tmp_path / "s.npz"
    np.savez(p, v=v, pool=np.array(names), name=np.array(names))
    return str(p)


def _env(monkeypatch, style="", n=12, **kw):
    from allen_bot.env import AllenVecEnv
    from allen_bot.snapshot import SnapshotPool, pool_member
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed")
    env = AllenVecEnv(num_envs=n, seed=3, opp_style=style, **ENV, **kw)
    pool = SnapshotPool(None, "cpu", seed=1)
    for m in ("mickbot", "juker", "aimbot:1.0"):
        pool.add_net(pool_member(m))
    pool.fixed_weights = [1.0] * 3
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(n):
        env._draw_opponents(e)
    env.reset(None)
    return env


def _nets(env):
    torch.manual_seed(0)
    old = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, **KW)
    for h in old.actor_heads:
        h.weight.data *= 50  # a net with opinions
    new = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, **KW, style=4)
    new.load_state_dict(add_style(old.state_dict(), 4), strict=True)
    return old.eval(), new.eval()


def _teach(p):
    """as after some training: the gates open, the trunk listens"""
    g = torch.Generator().manual_seed(1)
    w = p.actor_enc.trunk[0].weight.data
    w[:, -STYLE_W:] = torch.randn(w.shape[0], STYLE_W, generator=g) * .1
    p.actor_enc.style_gate.weight.data = torch.randn(4, STYLE_W, generator=g) * .5
    p.actor_heads[0].weight.data[53:] *= 50
    return p


def test_the_env_tells_the_counts_of_this_rounds_enemy(monkeypatch, tmp_path):
    f = _file(tmp_path, ["mickbot", "juker", "aimbot:1.0"])
    a, b = _env(monkeypatch, f, style_unknown=.3), _env(monkeypatch)
    bank, rng, rounds, none, seen = Bank(f), np.random.default_rng(0), 0, 0, set()
    x, y = a.learner_obs(), b.learner_obs()
    for _ in range(500):
        s, live = style_of(x).copy(), a.alive.reshape(-1)
        who = np.where(a.is_snap[:, 1], a.snap_idx[:, 1], a.script_idx[:, 1])
        for e in range(len(x)):
            if not live[e] or not s[e].any():
                assert not s[e].any()
                none += bool(live[e])
            else:
                j = [k for k in range(3) if (bank.v[who[e], k] == s[e]).all()]
                assert len(j) == 1, "the counts of another bot"
                seen.add((int(who[e]), j[0]))
        assert (style_of(y) == 0).all(), "the place is really empty in a duel"
        style_of(x)[:] = 0
        np.testing.assert_array_equal(x, y)  # nothing else changes, the games are the same
        act = np.zeros((a.num_agents, 4), np.int64)
        act[:, 0] = rng.integers(0, 53, a.num_agents)
        x, y = a.step(act)[0], b.step(act)[0]
        rounds += int(a.ended.sum())
    assert rounds > 10 and none and len({w for w, _ in seen}) == 3 and len(seen) > 5


def test_it_plays_as_before_until_it_has_learned(monkeypatch, tmp_path):
    env = _env(monkeypatch, _file(tmp_path, ["mickbot", "juker", "aimbot:1.0"]))
    old, new = _nets(env)
    assert arch_from_state_dict(new.state_dict())["style"] == 4 and ckpt_obs_dim(new.state_dict()) == env.obs_dim
    o, pv, st = torch.from_numpy(env.learner_obs()), torch.from_numpy(env.privileged_obs()), torch.randn(2, env.num_agents, 16)
    assert style_of(o).any()
    same = lambda x, y: torch.testing.assert_close(x, y, rtol=1e-5, atol=2e-6)  # to the last digits: the wider first layer adds up in another order (the Mac, seen 2026-12-31)
    with torch.no_grad():
        for p, q in zip(old.step(o, st)[0], new.step(o, st)[0]):
            same(p, q)
        same(old.get_value(o, pv), new.get_value(o, pv))
        _teach(new)
        told, blank = new.step(o, st)[0][0], o.clone()
        style_of(blank)[:] = 0
        assert not torch.allclose(told, old.step(o, st)[0][0])
        same(new.step(blank, st)[0][0], old.step(blank, st)[0][0])  # nothing known: the net it came from


def test_the_gates_and_the_trunk_learn(monkeypatch, tmp_path):
    env = _env(monkeypatch, _file(tmp_path, ["mickbot", "juker", "aimbot:1.0"]))
    new = _nets(env)[1].train()
    o = torch.from_numpy(env.learner_obs())
    out = new.step(o, torch.zeros(2, len(o), 16))[0][0]
    torch.log_softmax(out, -1)[:, 3].sum().backward()
    assert new.actor_enc.style_gate.weight.grad.abs().sum() > 0 and new.actor_enc.trunk[0].weight.grad[:, -STYLE_W:].abs().sum() > 0
    ids = {id(p) for p in new.actor_parameters()}
    assert id(new.actor_enc.style_gate.weight) in ids and id(new.actor_heads[0].weight) in ids and id(new.critic_enc.label_in.weight) in {id(p) for p in new.critic_parameters()}


def test_the_mix_in_torch_and_numpy():
    g = np.random.default_rng(0)
    raw, s, gate = g.normal(size=(7, 25)).astype(np.float32), g.normal(size=(7, STYLE_W)).astype(np.float32), g.normal(size=(4, STYLE_W)).astype(np.float32)
    want = np.stack([raw[i, :5] + sum(np.tanh(gate[k] @ s[i]) * raw[i, 5 + 5 * k:10 + 5 * k] for k in range(4)) for i in range(7)])
    np.testing.assert_allclose(mix_heads(raw, s, gate, np), want, atol=1e-5)
    np.testing.assert_allclose(mix_heads(*(torch.from_numpy(x) for x in (raw, s, gate)), torch).numpy(), want, atol=1e-5)


def test_the_match_bot_says_the_same(monkeypatch, tmp_path):
    from allen_bot.submission_v2 import AllenBotV2, export
    env = _env(monkeypatch, _file(tmp_path, ["mickbot", "juker", "aimbot:1.0"]))
    new = _teach(_nets(env)[1])
    torch.save(new.state_dict(), tmp_path / "n.pt")
    export(str(tmp_path / "n.pt"), str(tmp_path / "n.npz"))
    bot = AllenBotV2(str(tmp_path / "n.npz"))
    o = torch.from_numpy(env.learner_obs())
    with torch.no_grad():
        want = new.step(o, torch.zeros(2, len(o), 16))[0][0].numpy()
    for i in range(len(o)):
        bot._hc = (np.zeros(16, np.float32), np.zeros(16, np.float32))
        got = bot.logits_from_features(o[i].numpy())[0]
        ok = want[i] > -1e6
        np.testing.assert_allclose(got[ok], want[i][ok], atol=2e-3)


def test_the_rust_net_says_the_same(monkeypatch, tmp_path):
    from allen_bot import fastnet
    if not fastnet.available():
        pytest.skip("no Rust net in this simulator build")
    env = _env(monkeypatch, _file(tmp_path, ["mickbot", "juker", "aimbot:1.0"]))
    new = _teach(_nets(env)[1])
    o, st = torch.from_numpy(env.learner_obs()), torch.randn(2, env.num_agents, 16)
    with torch.no_grad():
        want = new.step(o, st)
        fastnet.attach(new)
        assert new.fast is not None
        got = new.step(o, st)
    ok = want[0][0] > -1e6
    torch.testing.assert_close(got[0][0][ok], want[0][0][ok], atol=2e-3, rtol=1e-3)
    torch.testing.assert_close(got[1], want[1], atol=2e-3, rtol=1e-3)


def test_a_wrong_file_is_refused(tmp_path):
    f = _file(tmp_path, ["a", "b", "c"])
    assert Bank(f).rows(["c", "a"]).name == ["c", "a"]
    with pytest.raises(ValueError, match="no playstyle for d"):
        Bank(f).rows(["a", "d"])
    np.savez(tmp_path / "x.npz", v=np.zeros((1, 2, STYLE_W)), pool=["a"], name=["a"])
    with pytest.raises(ValueError, match="known"):
        Bank(str(tmp_path / "x.npz"))
    assert STYLE_AT > 0


def test_the_exam_tells_the_right_enemy_from_both_seats(tmp_path):
    """A net that only stands when it is told "this is Mick": other rounds than before against Mick, from both seats, the very same ones against Juker, and when nothing is told"""
    if not hasattr(os, "fork"):
        pytest.skip("the quick exam needs Linux or a Mac")
    from allen_bot import fastfeat, fastnet
    from allen_bot import quickexam as Q
    from allen_bot.features import TOTAL_FEAT_DIM_PATH
    from allen_bot.recall import REC_W
    from allen_bot.submission_v2 import export
    if not fastnet.available() or not fastfeat.available():
        pytest.skip("simulator without the Rust inputs or net")
    torch.manual_seed(0)
    old = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, critic_priv_dim=239, **KW)
    old.actor_heads[0].weight.data *= 30
    new = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, critic_priv_dim=239, **KW, style=4)
    new.load_state_dict(add_style(old.state_dict(), 4), strict=True)
    new.actor_enc.style_gate.weight.data[0, 0] = 10.0
    new.actor_heads[0].bias.data[53 + 16] = 200.0  # the first of the four new heads: stand still
    who = {"mick": ("bot", "mick"), "juker": ("bot", "juker")}
    for n, p in (("old", old), ("new", new)):
        torch.save(p.state_dict(), tmp_path / f"{n}.pt")
        export(str(tmp_path / f"{n}.pt"), str(tmp_path / f"{n}.npz"))
        who[n] = ("net", str(tmp_path / f"{n}.npz"), False)
    v = np.zeros((2, 1, STYLE_W), np.float32)
    v[:, :, -1], v[0, 0, 0] = 1, 1
    np.savez(tmp_path / "s.npz", v=v, pool=["mickbot", "juker"], name=["Mick", "Juker"])
    bank = Bank(str(tmp_path / "s.npz"))
    play = lambda net, foe, st: [r[1:] for r in Q.exam(who, [(net, foe, k, 5000 + 7 * k) for k in range(4)], 1, styles=st)]
    for foe in ("mick", "juker"):
        base = play("old", foe, None)
        assert play("new", foe, None) == base, "nothing told"
        told, other = play("new", foe, (bank, False)), play("new", foe, (bank, True))
        same, differs = (told, other) if foe == "juker" else (other, told)
        assert same == base
        assert all(differs[i::2] != base[i::2] for i in (0, 1)), "told, from both seats"
    with pytest.raises(ValueError, match="nothing on old"):
        play("new", "old", (bank, False))
    two = [("new", "mick", k, 5000 + 7 * k) for k in range(2)]
    assert Q.exam(who, two, 1, exact=True, styles=(bank, False)) == Q.exam(who, two, 1, styles=(bank, False)), "the match bot's own net is told as well"
    torch.save(AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, **{**KW, "lstm": 0}, attn=1, style=4).state_dict(), tmp_path / "alone.pt")
    export(str(tmp_path / "alone.pt"), str(tmp_path / "alone.npz"))
    who["alone"] = ("net", str(tmp_path / "alone.npz"), False)
    with pytest.raises(ValueError, match="one row at a time"):
        Q.exam(who, [("alone", "mick", 0, 1)], 1, styles=(bank, False))
