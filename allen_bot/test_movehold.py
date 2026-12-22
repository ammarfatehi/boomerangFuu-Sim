"""D88: held movement, hidden history and the oracle actor do what they say, in training and in the submission."""
import numpy as np
import pytest
import torch

from allen_bot.features import OPP_SLICE_START, TOTAL_FEAT_DIM_PATH
from allen_bot.movehold import MoveHold
from allen_bot.policy import AllenPolicy, history_inputs
from allen_bot.privileged import PRIV_TOTAL_DIM
from allen_bot.submission_v2 import AllenBotV2, export

KW = dict(learner_seats=1, active_players=2, obs_version=2, frame_skip=2, oob_feats=True, grid_feats=True, path_feats=True)


@pytest.fixture(autouse=True)
def _maps(monkeypatch):
    monkeypatch.setenv("ALLEN_ARENAS", "rooms,maze,enclosed")


def test_hold_repeats_and_restarts():
    m = MoveHold(2, 3)
    got = [m.apply(np.array([k, k])) for k in range(7)]
    assert [g[0][0] for g in got] == [0, 0, 0, 3, 3, 3, 6] and [bool(g[1][0]) for g in got] == [1, 0, 0, 1, 0, 0, 1]
    m.reset(np.array([True, False]))
    d, dec = m.apply(np.array([9, 9]))
    assert d.tolist() == [9, 6] and dec.tolist() == [True, False]


@pytest.mark.parametrize("oracle", [False, True])
def test_rollout_holds_directions_and_update_is_on_policy(oracle):
    from allen_bot.parallel_env import ParallelAllenEnv
    from allen_bot.train_ppo import ppo_update

    T, env = 200, ParallelAllenEnv(workers=2, num_envs=12, seed=5, **KW)
    try:
        torch.manual_seed(0)
        pol = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, oracle_actor=oracle).eval()
        pol.set_options(move_hold=4)
        with torch.no_grad():
            for h in pol.actor_heads:
                h.weight.mul_(60.0)
        env.setup_rollouts(T)
        roll, _ = env.rollout(pol.actor_state_dict())
        a, dec = roll["act"][:, :, 0], roll["decided"]
        assert (a[1:][~dec[1:]] == a[:-1][~dec[1:]]).all(), "a held decision repeats the previous direction"
        assert 0.24 < dec.mean() < 0.30, dec.mean()
        f = {k: torch.from_numpy(np.array(roll[k][:T])) for k in ("obs", "priv", "act", "decided", "mask")}
        B = env.num_agents
        flat = lambda x: x.reshape((T * B,) + tuple(x.shape[2:]))
        with torch.no_grad():
            _, lp, en, v = pol.get_action_and_value(flat(f["obs"]), action=flat(f["act"]), priv=flat(f["priv"]), decided=flat(f["decided"]))
        opts = (torch.optim.SGD(pol.actor_parameters(), lr=0.0), torch.optim.SGD(pol.critic_parameters(), lr=0.0))
        run = lambda d: ppo_update(pol, *opts, f["obs"], f["act"], lp.reshape(T, B), torch.randn(T, B), v.reshape(T, B), f["mask"],
                                   b_priv=f["priv"], update_epochs=1, critic_extra_epochs=0, b_decided=d)["approx_kl"]
        assert abs(run(f["decided"])) < 1e-6 and abs(run(None)) > 1e-3
    finally:
        env.close()


def test_submission_holds_and_hides_like_training(tmp_path):
    torch.manual_seed(1)
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH).eval()
    p.set_options(move_hold=5, hide_history=True)
    torch.save(p.state_dict(), tmp_path / "a.pt")
    export(str(tmp_path / "a.pt"), str(tmp_path / "a.npz"))
    q = AllenPolicy.from_checkpoint(str(tmp_path / "a.pt"), obs_dim=TOTAL_FEAT_DIM_PATH, actor_only=True)
    assert q.hold == 5 and q.actor_enc.masked
    bot = AllenBotV2(weights_path=tmp_path / "a.npz", greedy=False, seed=3)
    f = np.random.default_rng(0).random(TOTAL_FEAT_DIM_PATH).astype(np.float32)
    t = [x.detach().numpy()[0] for x in p.actor_logits(torch.from_numpy(f[None]))]
    for x, y in zip(t, bot.logits_from_features(f)):
        np.testing.assert_allclose(x, y, atol=2e-4)
    g = f.copy()
    g[history_inputs()] += 7.0
    np.testing.assert_allclose(bot.logits_from_features(g)[0], t[0], atol=2e-4)
    bot.logits = lambda obs: [np.zeros(n, np.float32) for n in (17, 2, 2, 2)]
    d = [tuple(bot._decide(None)[:2]) for _ in range(40)]
    assert all(len(set(d[i:i + 5])) == 1 for i in range(0, 40, 5)) and len(set(d)) > 3
    bot.reset()
    assert bot._hold_left == 0


def test_history_inputs_are_the_older_frames():
    from allen_bot.env import AllenVecEnv

    ix = history_inputs()
    assert len(ix) == len(set(ix.tolist())) == 39 + 5 * 12 + 12 * 12
    env = AllenVecEnv(num_envs=8, seed=1, **KW)
    rng, prev = np.random.default_rng(0), env.learner_obs().copy()
    for _ in range(20):
        env.step(np.stack([rng.integers(0, 17, 8), *(np.zeros(8, int),) * 3], -1))
        o = env.learner_obs()
        np.testing.assert_array_equal(o[:, 13:26], prev[:, 0:13])
        h = OPP_SLICE_START + 26
        np.testing.assert_array_equal(o[:, h:h + 4], prev[:, OPP_SLICE_START:OPP_SLICE_START + 4])
        assert h in ix and 13 in ix and 0 not in ix and OPP_SLICE_START not in ix
        prev = o.copy()


def test_old_checkpoints_still_load_unchanged():
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH, critic_priv_dim=PRIV_TOTAL_DIM)
    old = {k: v for k, v in p.state_dict().items() if k not in ("actor_enc.move_hold", "actor_enc.obs_mask")}
    q = AllenPolicy.from_checkpoint(old, obs_dim=TOTAL_FEAT_DIM_PATH, critic_priv_dim=PRIV_TOTAL_DIM)
    o, pv = torch.rand(4, TOTAL_FEAT_DIM_PATH), torch.rand(4, PRIV_TOTAL_DIM)
    assert q.hold == 1 and not q.actor_enc.masked
    assert all(torch.equal(a, b) for a, b in zip(p.actor_logits(o), q.actor_logits(o))) and torch.equal(p.get_value(o, pv), q.get_value(o, pv))


def test_oracle_cannot_be_deployed(tmp_path):
    p = AllenPolicy(obs_dim=TOTAL_FEAT_DIM_PATH, oracle_actor=True)
    torch.save(p.state_dict(), tmp_path / "o.pt")
    with pytest.raises(ValueError, match="oracle"):
        export(str(tmp_path / "o.pt"), str(tmp_path / "o.npz"))


def test_button_entropy_weight_leaves_direction_and_logp_alone():
    from torch.distributions import Categorical
    from allen_bot.policy import joint_logp_entropy

    torch.manual_seed(0)
    d = [Categorical(logits=torch.randn(5, n)) for n in (17, 2, 2, 2)]
    a = torch.stack([x.sample() for x in d], -1)
    (l1, e1), (l0, e0) = joint_logp_entropy(d, a), joint_logp_entropy(d, a, button_ent=0.0)
    assert torch.equal(l1, l0) and torch.allclose(e0, d[0].entropy()) and torch.allclose(e1, sum(x.entropy() for x in d))
