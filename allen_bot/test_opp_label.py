"""D97: --opp-label tells the net which pool member it plays, changes nothing else, and can't be deployed."""
import numpy as np
import pytest
import torch

from allen_bot.features import LABEL_DIM, LABEL_START, OPP_FEAT_DIM, OPP_SLICE_END
from allen_bot.policy import AllenPolicy
from allen_bot.snapshot import SnapshotPool, pool_member

KW = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True)


def _env(monkeypatch, label, n=12):
    from allen_bot.env import AllenVecEnv

    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed")
    env = AllenVecEnv(num_envs=n, seed=3, opp_label=label, **KW)
    torch.manual_seed(0)
    pool = SnapshotPool(None, "cpu", seed=1)
    for m in (pool_member("mickbot"), AllenPolicy(obs_dim=env.obs_dim).eval(), pool_member("juker")):
        pool.add_net(m)
    pool.fixed_weights = [1.0, 1.0, 1.0]
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(n):
        env._draw_opponents(e)
    env.reset(None)
    return env


def _enemy(env):
    return np.where(env.is_snap[:, 1], env.snap_idx[:, 1], env.script_idx[:, 1])


def test_label_names_the_current_enemy_and_leaves_the_rest_alone(monkeypatch):
    a, b = _env(monkeypatch, True), _env(monkeypatch, False)
    rng, rounds, seen = np.random.default_rng(0), 0, set()
    x, y = a.learner_obs(), b.learner_obs()
    for _ in range(900):
        lab = x[:, LABEL_START:LABEL_START + LABEL_DIM]
        live = a.alive.reshape(-1)
        assert (lab.sum(1) == live).all()
        assert (lab.argmax(1)[live] == _enemy(a)[live]).all(), "the label is this round's enemy, also right after a new draw"
        seen |= set(_enemy(a).tolist())
        assert (y[:, OPP_SLICE_END - OPP_FEAT_DIM:OPP_SLICE_END] == 0).all(), "the slot really is empty in a duel"
        x[:, LABEL_START:LABEL_START + LABEL_DIM] = 0
        np.testing.assert_array_equal(x, y)
        act = np.stack([rng.integers(0, k, a.num_agents) for k in (17, 2, 2, 2)], -1)
        x, y = a.step(act)[0], b.step(act)[0]
        rounds += int(a.ended.sum())
    assert rounds > 10 and seen == {0, 1, 2}


def test_old_net_plays_the_same_until_it_trains(tmp_path, monkeypatch):
    env = _env(monkeypatch, True)
    old = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim).eval()
    new = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, label=True).eval()
    new.load_state_dict(old.state_dict(), strict=True)
    o, pv = torch.from_numpy(env.learner_obs()), torch.from_numpy(env.privileged_obs())
    with torch.no_grad():
        for p, q in zip(old.actor_logits(o), new.actor_logits(o)):
            assert torch.equal(p, q)
        assert torch.equal(old.get_value(o, pv), new.get_value(o, pv))
    sum(x.square().sum() for x in new.actor_logits(o)).backward()
    new.get_value(o, pv).sum().backward()
    assert new.actor_enc.label_in.weight.grad.abs().sum() > 0 and new.critic_enc.label_in.weight.grad.abs().sum() > 0
    ids = {id(p) for p in new.actor_parameters()}
    assert id(new.actor_enc.label_in.weight) in ids and id(new.critic_enc.label_in.weight) not in ids

    with torch.no_grad():
        new.actor_enc.label_in.weight.normal_()
    f = tmp_path / "x.pt"
    torch.save(new.state_dict(), f)
    back = AllenPolicy.from_checkpoint(str(f), obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim).eval()
    worker = AllenPolicy.from_checkpoint(new.actor_state_dict(), obs_dim=env.obs_dim, actor_only=True).eval()  # what a rollout worker builds
    with torch.no_grad():
        assert not torch.equal(old.actor_logits(o)[0], new.actor_logits(o)[0])
        for p, q, w in zip(new.actor_logits(o), back.actor_logits(o), worker.actor_logits(o)):
            assert torch.equal(p, q) and torch.equal(p, w)

    from allen_bot.submission_v2 import export
    with pytest.raises(ValueError, match="opp-label"):
        export(str(f), str(tmp_path / "x.npz"))
    with pytest.raises(NotImplementedError, match="opp-label"):
        SnapshotPool(None, "cpu").add_net(back)


def test_duels_only():
    from allen_bot.env import AllenVecEnv

    with pytest.raises(ValueError, match="duels"):
        AllenVecEnv(num_envs=2, opp_label=True, **{**KW, "active_players": 3})
