"""D240: some training rounds start with a shield, and the net is told who has one, the same in training, as a pool opponent, in the quick exam and in a match."""
import numpy as np
import pytest
import torch

from allen_bot import features as F
from allen_bot.policy import AllenPolicy, arch_from_state_dict, ckpt_has_shield
from allen_bot.test_seat import sees
from allen_bot.test_widen import nets, play
from allen_bot.widen import add_shield

HIS = F.OPP_SLICE_START + F.OPP_SHIELD
KW = dict(learner_seats=1, active_players=2, seed=3, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True, recall_feats=True, menu=True, true_inputs=True, seat_flip=.5)


def new_sim():
    from bfu_sim._sim_core import VecSimCore
    if not hasattr(VecSimCore, "set_shield_prob"): pytest.skip("an older simulator")


def test_what_it_says():
    on = np.zeros((1, 6), bool); on[0, 2] = True
    f = F.put_shield(np.full((1, F.TOTAL_FEAT_DIM), 7., np.float32), sees(0, [5, 2]), on); at = [HIS + k * F.OPP_FEAT_DIM for k in range(F.N_ENEMY)]
    assert f[0, at].tolist() == [0, 1, 0, 0, 0] and f[0, F.MY_SHIELD_AT] == 0 and (np.delete(f, at + [F.MY_SHIELD_AT]) == 7).all()
    f = F.put_shield(f, sees(2, [0]), on); assert f[0, F.MY_SHIELD_AT] == 1 and f[0, at].sum() == 0
    assert F.put_shield(f, sees(2, [0]), on, np.array([False]))[0, F.MY_SHIELD_AT] == 0
    assert F.shields_of(dict(powerups=dict(players=[dict(id=0, active=[]), dict(id=1, active=["ExtraDisc", "Shield"])]))).tolist() == [[False, True] + [False] * 4]
    assert not F.shields_of(None).any() and not F.shields_of({}).any()


def test_a_taught_net_plays_as_before_until_it_learns():
    a, _, obs, priv = nets(); sd = a.state_dict()
    w = add_shield(sd); assert ckpt_has_shield(w) and arch_from_state_dict(w)["shield"] and not ckpt_has_shield(sd)
    b = AllenPolicy.from_checkpoint(w, obs_dim=obs, critic_priv_dim=priv).eval(); b.load_state_dict(w, strict=True)
    X, P = torch.randn(8, 6, obs), torch.randn(6, priv); at = [F.MY_SHIELD_AT] + [HIS + k * F.OPP_FEAT_DIM for k in range(F.N_ENEMY)]; X[..., at] = 0
    X[..., [F.OPP_SLICE_START + 4 + k * F.OPP_FEAT_DIM for k in range(F.N_ENEMY)]] = 1; Y = X.clone(); Y[..., at] = 1
    with torch.no_grad(): assert torch.equal(play(a, X, 16), play(b, X, 16)) and torch.equal(play(b, X, 16), play(b, Y, 16)) and torch.equal(a.get_value(X[0], P), b.get_value(Y[0], P))
    L = play(b, Y, 16); (L[L > -1e6].pow(2).mean() + b.get_value(Y[0], P).pow(2).mean()).backward()
    assert all(e.self_enc[0].weight.grad[:, F.MY_SHIELD_AT].abs().max() > 0 and e.opp_enc.net[0].weight.grad[:, F.OPP_SHIELD].abs().max() > 0 for e in (b.actor_enc, b.critic_enc))
    with pytest.raises(ValueError): add_shield(w)


def test_rounds_start_with_one_as_often_as_asked():
    new_sim(); from allen_bot.env import AllenVecEnv
    n = 2000; env = AllenVecEnv(num_envs=n, shield_prob=.1, **KW); s = env.vec.get_shields(); assert s.sum(1).max() == 1 and s[:, 2:].sum() == 0  # one player at most
    assert abs(s.any(1).mean() - .1) < .025 and abs(s[:, 0].sum() / s.sum() - .5) < .15
    raw = env.vec._vec.get_shields(); assert np.array_equal(raw[env.seat_flip][:, [1, 0]], s[env.seat_flip][:, :2]) and np.array_equal(raw[~env.seat_flip], s[~env.seat_flip])
    a, b = AllenVecEnv(num_envs=64, **KW), AllenVecEnv(num_envs=64, shield_prob=1e-9, **KW); assert not a.vec.get_shields().any() and np.array_equal(a.obs[:, 0, :20] != 0, b.obs[:, 0, :20] != 0)


def test_training_tells_both_and_a_shield_takes_one_hit():
    new_sim(); from allen_bot.env import AllenVecEnv
    from allen_bot.snapshot import SnapshotPool
    envs = [AllenVecEnv(num_envs=24, shield_prob=.5, shield_input=t, **KW) for t in (True, False)]; env = envs[0]
    arch = dict(obs_dim=env.obs_dim, menu=True, rel=True, true=True, lstm=16); torch.manual_seed(1); told = AllenPolicy(shield=True, **arch); plain = AllenPolicy(**arch)
    for e in envs:
        torch.manual_seed(5); e.pool, e.snapshot_prob = SnapshotPool(None, "cpu", seed=1), 1.; e.pool.add_net(told); e.pool.add_net(plain)
        for i in range(24): e._draw_opponents(i)
        e._refresh_features(np.ones(e.num_agents, bool))
    heard, was = [], env.pool._true_inputs
    def listen(env_, feat, own, base, raw, ai, tru, *a): was(env_, feat, own, base, raw, ai, tru, *a); heard.append((feat[:, [F.MY_SHIELD_AT, HIS]].copy(), env_.snap_idx[:, 1].copy(), tru.copy(), env_.vec.get_shields()))
    env.pool._true_inputs = listen
    mine = his = broke = pool = 0; r = np.random.default_rng(0); keep = np.delete(np.arange(env.obs_dim), [F.MY_SHIELD_AT] + [HIS + k * F.OPP_FEAT_DIM for k in range(F.N_ENEMY)])
    for t in range(500):
        o, s = env.learner_obs(), env.vec.get_shields(); live = env.alive[:, 0]; there = live & (env.obs[:, 0, F.V2_ENEMY_OFF + 4] > .5)
        np.testing.assert_array_equal(o[live, F.MY_SHIELD_AT], s[live, 0]); np.testing.assert_array_equal(o[there, HIS], s[there, 1]); mine += s[live, 0].sum(); his += s[there, 1].sum()
        np.testing.assert_array_equal(o[:, keep], envs[1].learner_obs()[:, keep])  # nothing else is touched
        x = np.stack([r.integers(0, 53, 24)] + [np.zeros(24, np.int64)] * 3, -1); up = env.alive[:, :2].all(1)
        for e in envs: torch.manual_seed(t); e.step(x); e.pop_infos()
        broke += (up & s[:, :2].any(1) & ~env.vec.get_shields()[:, :2].any(1) & env.alive[:, :2].all(1) & (env.vec.get_episode_ticks() > 4)).sum()
        v, who, tru, sh = heard[-1]; ok = tru & (who == 0); pool += v[ok].sum(); assert np.isin(v[tru], (0, 1)).all()
        np.testing.assert_array_equal(v[ok, 0], sh[ok, 1])
    assert mine > 100 and his > 100 and broke > 3 and pool > 100
    for bad in (dict(true_inputs=False), dict(ready_inputs=True)):
        with pytest.raises(ValueError): AllenVecEnv(num_envs=4, shield_input=True, **{**KW, **bad})


def test_the_quick_exam_and_a_match_see_the_same(tmp_path):
    new_sim(); from allen_bot import field_eval, quickexam as Q, submission_v2 as S
    from allen_bot.test_quickexam import RECIPE, FULL
    from bfu_sim.scoring import DeathMatchScore
    from tournament.backends import SimBackend
    who = {}
    for name, seed, kw in (("a", 1, dict(shield=True)), ("b", 2, dict(shield=True, seat=True, clock=True)), ("deaf", 1, {})):
        torch.manual_seed(seed); p = AllenPolicy(obs_dim=FULL, **{**RECIPE, **kw}).eval()
        with torch.no_grad():
            torch.nn.init.normal_(p.actor_enc.core.out.weight, std=.1); p.actor_enc.self_enc[0].weight[:, F.MY_SHIELD_AT].normal_(std=2.); p.actor_enc.opp_enc.net[0].weight[:, F.OPP_SHIELD].normal_(std=2.)
            for h in p.actor_heads: h.weight.normal_(std=.3)
        torch.save(p.state_dict(), tmp_path / f"{name}.pt"); S.export(str(tmp_path / f"{name}.pt"), str(tmp_path / f"{name}.npz")); who[name] = ("net", str(tmp_path / f"{name}.npz"), False)
    be = SimBackend(record_replays=False); bots = {(s, x): field_eval._make(who[x][1], 0, False) for s in (0, 1) for x in who}; got = {}
    for shield in ("me", "him", None):
        jobs = [("a", b, k, 4000 + 7 * k) for b, ks in (("b", (0, 3)), ("deaf", (4, 7))) for k in ks]; it = iter(jobs)
        new = {j: (w, t) for j, w, _, t in Q.Table(who, 5, False, shield).play(lambda: next(it, None))}; got[shield] = new
        for a, b, k, seed in jobs:
            pair = [bots[0, a], bots[1, b]]; pair[0].seed, pair[1].seed = seed, seed + 101
            score = DeathMatchScore(2, 1000); seat = None if shield is None else (k % 2 if shield == "me" else 1 - k % 2)
            if seat is not None: score.points[1 - seat] = 4; assert score.shielded_seats() == [seat]
            r = be.play_round(pair if k % 2 == 0 else pair[::-1], Q.MAPS[(k // 2) % 6], seed, scorer=score); assert new[a, b, k, seed] == (r.winner_seat, r.ticks), (shield, a, b, k)
    assert got["me"] != got[None] != got["him"] != got["me"]
