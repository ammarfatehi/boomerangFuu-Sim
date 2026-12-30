"""D237: the net is told whether the game moves it before the enemy or after him, the same in training, as a pool opponent, in the quick exam and in a match."""
import numpy as np
import pytest
import torch

from allen_bot import features as F
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_seat
from allen_bot.test_widen import nets, play
from allen_bot.widen import add_seat


def sees(me, others):
    o = np.zeros((1, F.V2_OBS_DIM), np.float32); o[0, 13] = me
    for k, i in enumerate(others): o[0, F.V2_ENEMY_OFF + k * F.V2_ENEMY_W + 4], o[0, F.V2_ENEMY_OFF + k * F.V2_ENEMY_W + 14] = 1, i
    return o


def test_what_it_says():
    said = lambda *a, **k: float(F.put_seat(np.full((1, 200), 7., np.float32), sees(*a), **k)[0, F.SEAT_AT])
    assert said(0, [1]) == 1 and said(1, [0]) == -1 and said(0, [1], flip=np.array([True])) == -1 and said(0, [1], alive=np.array([False])) == 0
    assert said(2, [0, 5]) == 0 and said(0, []) == 0 and abs(said(1, [0, 2, 3]) - 1 / 3) < 1e-6
    x = F.put_seat(np.full((1, 200), 7., np.float32), sees(0, [1])); assert (np.delete(x, F.SEAT_AT) == 7).all()


def test_a_taught_net_plays_as_before_until_it_learns():
    a, _, obs, priv = nets(); sd = a.state_dict()
    w = add_seat(sd); assert ckpt_has_seat(w) and arch_from_state_dict(w)["seat"] and not ckpt_has_seat(sd)
    b = AllenPolicy.from_checkpoint(w, obs_dim=obs, critic_priv_dim=priv).eval(); b.load_state_dict(w, strict=True)
    X, P = torch.randn(8, 6, obs), torch.randn(6, priv); X[..., F.SEAT_AT] = 0  # what the older net always saw there
    Y = X.clone(); Y[..., F.SEAT_AT] = 1
    with torch.no_grad():
        assert torch.equal(play(a, X, 16), play(b, X, 16)) and torch.equal(play(b, X, 16), play(b, Y, 16)) and torch.equal(a.get_value(X[0], P), b.get_value(Y[0], P))
    L = play(b, Y, 16); (L[L > -1e6].pow(2).mean() + b.get_value(Y[0], P).pow(2).mean()).backward()
    assert all(e.self_enc[0].weight.grad[:, F.SEAT_AT].abs().max() > 0 for e in (b.actor_enc, b.critic_enc))
    with pytest.raises(ValueError): add_seat(w)


def test_training_tells_both_who_is_first():
    from bfu_sim._sim_core import VecSimCore
    if not hasattr(VecSimCore, "set_spawn_alts"): pytest.skip("an older simulator")
    from allen_bot.env import AllenVecEnv
    from allen_bot.snapshot import SnapshotPool
    kw = dict(num_envs=8, learner_seats=1, active_players=2, seed=3, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, recall_feats=True, menu=True, true_inputs=True)
    env = AllenVecEnv(seat_flip=.5, seat_input=True, **kw); old = AllenVecEnv(seat_flip=.5, **kw)
    arch = dict(obs_dim=env.obs_dim, menu=True, rel=True, true=True, lstm=16)
    pool = SnapshotPool(None, "cpu", seed=1); torch.manual_seed(1)
    pool.add_net(AllenPolicy(seat=True, **arch)); pool.add_net(AllenPolicy(**arch))
    for e in (env, old): e.pool, e.snapshot_prob = pool, 1.
    for e in range(8): env._draw_opponents(e)
    env._refresh_features(np.ones(env.num_agents, bool)); first = np.where(env.seat_flip, -1., 1.); assert sorted(first) == [-1] * 4 + [1] * 4
    heard, was = [], pool._true_inputs
    def listen(env_, feat, own, base, raw, ai, tru, *a): was(env_, feat, own, base, raw, ai, tru, *a); heard.append((feat[:, F.SEAT_AT].copy(), env_.snap_idx[:, 1].copy(), tru.copy()))
    pool._true_inputs = listen
    seen = 0
    for t in range(60):
        o = env.learner_obs(); live = env.alive[:, 0] & (env.obs[:, 0, F.V2_ENEMY_OFF + 4] > .5); assert live.any() or t > 5; np.testing.assert_array_equal(o[live, F.SEAT_AT], first[live])
        env.step(np.stack([np.random.default_rng(t).integers(0, 53, 8)] + [np.zeros(8, np.int64)] * 3, -1)); env.pop_infos()
        v, who, alive = heard[-1]; ok = alive & (who == 0); np.testing.assert_array_equal(v[ok], -first[ok]); assert np.isin(v[alive & (who == 1)], (0, 1)).all(); seen += ok.sum()
    assert seen > 0 and not old.seat_input
    with pytest.raises(ValueError): AllenVecEnv(**{**kw, "true_inputs": False}, seat_input=True)
