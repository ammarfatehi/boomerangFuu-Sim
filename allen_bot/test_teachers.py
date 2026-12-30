"""D102: each row is pulled towards the teacher of the enemy it faces, the pull fades out, and without it nothing changes."""
import copy

import numpy as np
import pytest
import torch

from allen_bot.policy import ACTION_NVEC, AllenPolicy
from allen_bot.teachers import Teachers, parse, teach_kl

KW = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True)


@pytest.fixture(autouse=True)
def _maps(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed")


def _net(obs_dim, seed, priv=0):
    torch.manual_seed(seed)
    p = AllenPolicy(obs_dim=obs_dim, critic_priv_dim=priv)
    with torch.no_grad():
        for h in p.actor_heads:
            h.weight.mul_(300.0)  # a clear opinion, so teachers differ
    return p.eval()


def test_every_member_needs_exactly_one_teacher():
    assert parse(["a.pt@0,2", "x@y.pt@1"], 3) == [("a.pt", [0, 2]), ("x@y.pt", [1])]
    for bad in (["a.pt@0"], ["a.pt@0,1", "b.pt@1"], ["a.pt"], ["a.pt@0,1,2"]):
        with pytest.raises(SystemExit):
            parse(bad, 2)


def test_the_pull_falls_to_its_floor_and_stays():
    kw = dict(specs=[], n_pool=0, obs_dim=1, device="cpu", coef=1.0, until=0.5)
    gone, stays = Teachers(**kw), Teachers(**kw, floor=0.2)
    assert [round(gone.coef_at(x), 3) for x in (0, 0.25, 0.45, 0.5, 1)] == [1, 0.5, 0.1, 0, 0]
    assert [round(stays.coef_at(x), 3) for x in (0, 0.25, 0.45, 0.5, 1)] == [1, 0.5, 0.2, 0.2, 0.2]


def test_rollouts_name_the_enemy_of_every_row():
    """The label input (D97) is the same fact from another route: it must agree with roll["opp"] on every live row."""
    from allen_bot.features import LABEL_DIM, LABEL_START
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.snapshot import SnapshotPool

    env = ParallelAllenEnv(workers=2, num_envs=12, seed=5, opp_label=True, **KW)
    try:
        pol = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, label=True).eval()
        env.set_pool(SnapshotPool(None, "cpu"), {"ckpts": ["juker", "mickbot"], "weights": [1.0, 1.0], "prob": 1.0, "max_size": 4,
                                                 "state": None, "live": False})
        env.setup_rollouts(300)
        seen, ends = set(), 0
        for _ in range(4):
            roll, _t = env.rollout(pol.actor_state_dict())
            lab, opp, live = roll["obs"][:300, :, LABEL_START:LABEL_START + LABEL_DIM], roll["opp"], roll["mask"]
            assert (lab.argmax(-1)[live] == opp[live]).all() and (lab.sum(-1)[live] == 1).all()
            seen |= set(np.unique(opp[live]).tolist())
            ends += int((np.diff(opp, axis=0) != 0).sum())
        assert seen == {0, 1} and ends > 3, "both enemies, and changes inside a rollout"
    finally:
        env.close()


def _setup(tmp_path, T=6, B=40):
    from allen_bot.env import AllenVecEnv

    env = AllenVecEnv(num_envs=B, seed=3, **KW)
    a, b = _net(env.obs_dim, 1), _net(env.obs_dim, 2)
    torch.save(a.state_dict(), tmp_path / "a.pt"), torch.save(b.state_dict(), tmp_path / "b.pt")
    rng, obs, priv = np.random.default_rng(0), [], []
    for _ in range(T):
        obs.append(env.learner_obs().copy()), priv.append(env.privileged_obs().copy())
        env.step(np.stack([rng.integers(0, k, B) for k in ACTION_NVEC], -1))
    te = Teachers([f"{tmp_path}/a.pt@0,2", f"{tmp_path}/b.pt@1"], 3, env.obs_dim, "cpu", coef=2.0, until=0.5)
    opp = torch.from_numpy(rng.integers(0, 3, (T, B)).astype(np.int16))
    mask = torch.from_numpy(rng.random((T, B)) < 0.8)
    return env, a, b, te, torch.from_numpy(np.stack(obs)), torch.from_numpy(np.stack(priv)), opp, mask


def test_each_row_gets_its_own_teacher(tmp_path):
    env, a, b, te, obs, _, opp, mask = _setup(tmp_path)
    t = te.targets(obs, opp, mask, chunk=17)
    flat = obs.reshape(-1, obs.shape[-1])
    with torch.no_grad():
        la, lb = (torch.cat([torch.log_softmax(x, -1) for x in n.actor_logits(flat)], -1).reshape(*mask.shape, -1) for n in (a, b))
    want = torch.where((opp == 1)[..., None], lb, la) * mask[..., None]
    torch.testing.assert_close(t, want, atol=1e-5, rtol=1e-5)
    assert (la - lb).abs().max() > 0.5, "the teachers must differ for this to mean anything"
    with torch.no_grad():
        assert float(teach_kl(a.actor_logits(flat), la.reshape(-1, la.shape[-1]))) == pytest.approx(0.0, abs=1e-5)
    assert [te.coef_at(f) for f in (0.0, 0.25, 0.5, 0.9)] == [2.0, 1.0, 0.0, 0.0]
    opp[0, 0], mask[0, 0] = -1, True
    with pytest.raises(RuntimeError):
        te.targets(obs, opp, mask)


def test_the_pull_works_and_is_free_when_off(tmp_path):
    from allen_bot.train_ppo import ppo_update

    env, a, b, te, obs, priv, opp, mask = _setup(tmp_path)
    T, B = mask.shape
    student = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim)
    acts = torch.from_numpy(np.stack([np.random.default_rng(1).integers(0, k, (T, B)) for k in ACTION_NVEC], -1))
    tgt, flat = te.targets(obs, opp, mask), obs.reshape(-1, obs.shape[-1])

    def run(net, n=1, adv=0.0, **kw):
        ao, co = torch.optim.Adam(net.actor_parameters(), lr=1e-3), torch.optim.Adam(net.critic_parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(0)
        for _ in range(n):
            torch.manual_seed(7)
            with torch.no_grad():
                _, lp, _, v = net.get_action_and_value(flat, action=acts.reshape(-1, 4), priv=priv.reshape(T * B, -1))
            s = ppo_update(net, ao, co, obs, acts, lp.reshape(T, B), adv * torch.randn((T, B), generator=g), v.reshape(T, B), mask, b_priv=priv,
                           minibatch_size=64, update_epochs=2, critic_extra_epochs=0, target_kl=10.0, **kw)
        return net, s

    def gap(net):
        with torch.no_grad():
            return float(teach_kl([x[mask.reshape(-1)] for x in net.actor_logits(flat)], tgt[mask]))

    g0 = gap(student)
    taught, s = run(copy.deepcopy(student), n=40, b_teach=tgt, teach_coef=1.0)
    assert gap(taught) < 0.35 * g0, (g0, gap(taught))
    assert s["teach_kl"] == pytest.approx(gap(taught), rel=0.5)
    off, _ = run(copy.deepcopy(student), adv=1.0)
    zero, _ = run(copy.deepcopy(student), adv=1.0, b_teach=tgt, teach_coef=0.0)
    for p, q in zip(off.parameters(), zero.parameters()):
        torch.testing.assert_close(p, q, atol=1e-7, rtol=1e-6)


# D249, --pull-to: a net with a memory stays near an older one

MW = 16


def _menu_net(seed, loud=300.0):
    from allen_bot.policy import REC_W, TOTAL_FEAT_DIM_PATH
    torch.manual_seed(seed)
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH + REC_W, critic_grid="small", lstm=MW, menu=True)
    with torch.no_grad():
        for h in p.actor_heads:
            h.weight.mul_(loud)
        p.actor_enc.core.out.weight.normal_(0, 0.3)  # a memory that is heard
    return p.eval()


def _rolls(p, n, T=16, B=24, seed=0):
    g = np.random.default_rng(seed)
    for _ in range(n):
        yield (torch.from_numpy(g.random((T, B, p.obs_dim)).astype(np.float32)), g.random((T, B)) < 0.08, torch.from_numpy(g.integers(-1, 4, (T, B)).astype(np.int16)),
               torch.from_numpy(g.random((T, B)) < 0.9))


def test_the_older_net_remembers_like_a_player(tmp_path):
    """Over three rollouts: the same words as the net playing the rounds one decision at a time, its memory gone where a round starts."""
    from allen_bot.lstm import Runner
    from allen_bot.teachers import OFF, OldSelf
    a = _menu_net(1)
    torch.save(a.state_dict(), tmp_path / "a.pt")
    old, run, forgets = OldSelf(tmp_path / "a.pt", 2, a.obs_dim, "cpu"), Runner(a, 24), 0.0
    for obs, fresh, opp, mask in _rolls(a, 3):
        got = old.targets(obs, fresh, opp, mask)
        on = mask & (opp >= 0) & (opp < 2)
        assert 0.2 < on.float().mean() < 0.6 and (got[~on] == OFF).all()
        for t in range(len(obs)):
            run.reset(fresh[t])
            with torch.no_grad():
                want = torch.cat([torch.log_softmax(x, -1) for x in run.logits(obs[t])], -1)
                none = torch.cat([torch.log_softmax(x, -1) for x in Runner(a, 24).logits(obs[t])], -1)
            torch.testing.assert_close(got[t][on[t]], want[on[t]], atol=1e-4, rtol=1e-4)
            forgets = max(forgets, float((want - none).clamp(-50, 50).abs().max()))
    assert forgets > 0.1, "the memory must matter for this to mean anything"


def test_rows_without_a_pull_count_nothing():
    from allen_bot.teachers import OFF
    torch.manual_seed(0)
    lg = torch.randn(10, 5, requires_grad=True)
    target = torch.log_softmax(torch.randn(10, 5), -1)
    target[4:] = OFF
    k = teach_kl([lg], target)
    k.backward()
    want = torch.distributions.kl_divergence(torch.distributions.Categorical(logits=target[:4]), torch.distributions.Categorical(logits=lg[:4])).sum() / 10
    assert float(k) == pytest.approx(float(want), rel=1e-5) and (lg.grad[4:] == 0).all() and (lg.grad[:4] != 0).any()


def test_itself_is_no_pull_and_a_changed_net_comes_back(tmp_path):
    from allen_bot.lstm import Replay
    from allen_bot.menu import MENU_NVEC
    from allen_bot.policy import joint_logp_entropy
    from allen_bot.teachers import OldSelf
    from allen_bot.train_ppo import make_actor_opt, ppo_update
    a = _menu_net(1, loud=30.0)
    torch.save(a.state_dict(), tmp_path / "a.pt")

    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def far(noise, coef, n=6):
        """n updates with nothing to win -> the distance to the older net in each"""
        torch.manual_seed(5), np.random.seed(5)
        p = copy.deepcopy(a).to(dev).train()
        with torch.no_grad():
            for h in p.actor_heads:
                h.weight.add_(torch.randn_like(h.weight) * noise * h.weight.std())
        old, rnn, out = OldSelf(tmp_path / "a.pt", 4, a.obs_dim, dev, 1.0), Replay(p, 16, 32), []
        ao, co = make_actor_opt(p, 1e-3, 0.0), torch.optim.Adam(p.critic_parameters(), 1e-3)
        for obs, fresh, opp, mask in _rolls(p, n, seed=3):
            obs, opp, mask = obs.to(dev), opp.to(dev), mask.to(dev)
            fresh[0] = True  # made-up rounds: every rollout starts them all
            rnn.add(obs, fresh, torch.zeros(2, 24, MW, device=dev))
            said = rnn.behaviour()
            act = torch.zeros(16, 24, len(MENU_NVEC), dtype=torch.int64, device=dev)
            act[..., 0] = said[0].argmax(-1).reshape(16, 24)
            logp = joint_logp_entropy([torch.distributions.Categorical(logits=x) for x in said], act.reshape(-1, act.shape[-1]))[0].reshape(16, 24).detach()
            st = ppo_update(p, ao, co, obs, act, logp, torch.randn(16, 24, device=dev), torch.zeros(16, 24, device=dev), mask, update_epochs=1, critic_extra_epochs=0, minibatch_size=128, ent_coef=0.0,
                            target_kl=1.0, b_teach=old.targets(obs, fresh, opp, mask), teach_coef=coef, rnn=rnn)
            out.append(float(st["teach_kl"]))
        return out
    assert far(0.0, 1.0, 1)[0] < 0.02, "a net is not pulled away from itself"
    free, pulled = far(0.5, 0.0), far(0.5, 20.0)
    assert free[-1] > 5 * free[0] and pulled[-1] < 0.5 * free[0] and pulled[-1] < 0.1 * free[-1], (free, pulled)


@pytest.mark.parametrize("switch", ["map", "clock", "seat", "true"])
def test_an_older_net_with_other_inputs_is_refused(switch):
    """D243: --teach and --pull-to show the older net the inputs of the net in training."""
    from types import SimpleNamespace
    from allen_bot.teachers import same_inputs
    run = dict(true=True, seat=True)
    same_inputs(SimpleNamespace(arch=dict(true=True, seat=True, map=False)), run, "--pull-to")
    for net, now in ((run, {**run, switch: not run.get(switch)}), ({**run, switch: not run.get(switch)}, run)):
        with pytest.raises(SystemExit, match=switch):
            same_inputs(SimpleNamespace(arch=net), now, "--pull-to")
