"""Unit tests for Step 1: obs v2 AllenVecEnv, masked GAE/PPO loss, adaptive-KL LR, extra critic epochs."""

from __future__ import annotations

import numpy as np
import torch

from allen_bot.env import ACTION_NVEC, OBS_DIM_V2, AllenVecEnv
from allen_bot.features import TOTAL_FEAT_DIM
from allen_bot.policy import AllenPolicy
from allen_bot.train_ppo import adapt_lr_for_kl, compute_masked_gae, ppo_update


def test_env_obs_v2_and_dead_masks():
    env = AllenVecEnv(num_envs=8, learner_seats=3, frame_skip=2, seed=42, obs_version=2)
    obs = env.reset()
    assert obs.shape == (24, TOTAL_FEAT_DIM)
    assert np.isfinite(obs).all()

    saw_dead = False
    for _ in range(300):
        acts = np.stack([env.rng.integers(0, n, size=env.num_agents) for n in ACTION_NVEC], axis=-1)
        obs, rew, term, trunc, mask = env.step(acts)
        assert obs.shape == (24, TOTAL_FEAT_DIM)
        assert rew.shape == (24,)
        assert term.shape == (24,)
        assert mask.shape == (24,)
        assert np.isfinite(obs).all()
        assert np.isfinite(rew).all()
        if (~mask).any():
            saw_dead = True
            assert np.all(rew[~mask] == 0.0), "Dead rows must receive zero reward"
            assert np.all(~term[~mask]), "Dead rows must not re-fire terminal"
        alive_now = env.current_alive()
        if (~alive_now).any():
            assert np.all(obs[~alive_now] == 0.0), "Dead seats must have zeroed learner_obs"
    assert saw_dead, "Expected at least one learner death in 300 decisions"


def test_masked_gae_no_leak_across_death():
    # Seat 0: alive t=0, dies t=1 (term=True), dead t=2,3 (mask=False), new round t=4,5 (alive, big reward)
    T, B = 6, 1
    rews = torch.tensor([[0.0], [-0.5], [0.0], [0.0], [0.0], [10.0]])
    vals = torch.tensor([[0.2], [0.3], [99.0], [88.0], [0.1], [0.5]])
    terms = torch.tensor([[False], [True], [False], [False], [False], [True]])
    masks = torch.tensor([[True], [True], [False], [False], [True], [True]])
    next_val = torch.tensor([0.0])

    adv, ret = compute_masked_gae(rews, vals, terms, masks, next_val, gamma=0.99, gae_lambda=0.95)
    # Dead rows must be identically zero
    assert adv[2, 0] == 0.0 and adv[3, 0] == 0.0
    assert ret[2, 0] == 0.0 and ret[3, 0] == 0.0
    # Death step t=1 must NOT see t=4,5 reward (+10) or t=2 value (99)
    assert abs(adv[1, 0].item() - (-0.5 - 0.3)) < 1e-5
    assert abs(ret[1, 0].item() - (-0.5)) < 1e-5
    # Pre-death step t=0 sees only t=1 value and t=1 advantage
    delta0 = 0.0 + 0.99 * 0.3 - 0.2
    expected_adv0 = delta0 + 0.99 * 0.95 * (-0.8)
    assert abs(adv[0, 0].item() - expected_adv0) < 1e-5


def test_dead_rows_zero_gradient_in_ppo_update():
    torch.manual_seed(0)
    policy = AllenPolicy(hidden=64, obs_dim=TOTAL_FEAT_DIM)
    actor_opt = torch.optim.Adam(policy.actor_parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(policy.critic_parameters(), lr=1e-3)

    T, B = 8, 4
    obs = torch.randn(T, B, TOTAL_FEAT_DIM)
    acts = torch.zeros(T, B, 4, dtype=torch.int64)
    with torch.no_grad():
        _, logp, _, _ = policy.get_action_and_value(obs.reshape(-1, TOTAL_FEAT_DIM), acts.reshape(-1, 4))
    logp = logp.reshape(T, B)
    adv = torch.randn(T, B)
    ret = torch.randn(T, B)
    # Only row [:, 0] is alive; rows [:, 1:] are dead with extreme garbage values!
    masks = torch.zeros(T, B, dtype=torch.bool)
    masks[:, 0] = True

    obs_dirty = obs.clone()
    obs_dirty[:, 1:] = 1e6
    adv_dirty = adv.clone()
    adv_dirty[:, 1:] = 1e6
    ret_dirty = ret.clone()
    ret_dirty[:, 1:] = -1e6

    # Two identical copies: one with clean dead rows, one with huge garbage dead rows
    p1 = AllenPolicy(hidden=64, obs_dim=TOTAL_FEAT_DIM)
    p2 = AllenPolicy(hidden=64, obs_dim=TOTAL_FEAT_DIM)
    p1.load_state_dict(policy.state_dict())
    p2.load_state_dict(policy.state_dict())

    a1, c1 = torch.optim.Adam(p1.actor_parameters(), lr=1e-3), torch.optim.Adam(p1.critic_parameters(), lr=1e-3)
    a2, c2 = torch.optim.Adam(p2.actor_parameters(), lr=1e-3), torch.optim.Adam(p2.critic_parameters(), lr=1e-3)

    torch.manual_seed(123)
    ppo_update(p1, a1, c1, obs, acts, logp, adv, ret, masks, update_epochs=2, critic_extra_epochs=1, minibatch_size=8)
    torch.manual_seed(123)
    ppo_update(p2, a2, c2, obs_dirty, acts, logp, adv_dirty, ret_dirty, masks, update_epochs=2, critic_extra_epochs=1, minibatch_size=8)

    for (k, v1), (_, v2) in zip(p1.state_dict().items(), p2.state_dict().items()):
        assert torch.allclose(v1, v2, atol=0.0), f"Dead rows leaked into parameter {k}"


def test_adaptive_kl_lr_and_extra_critic_epochs():
    # Adaptive KL controller
    assert adapt_lr_for_kl(3e-4, approx_kl=0.025, target_kl=0.01) < 3e-4
    assert adapt_lr_for_kl(3e-4, approx_kl=0.003, target_kl=0.01) > 3e-4
    assert adapt_lr_for_kl(3e-4, approx_kl=0.010, target_kl=0.01) == 3e-4
    assert adapt_lr_for_kl(1e-5, approx_kl=0.1, target_kl=0.01, lr_min=1e-5) == 1e-5
    assert adapt_lr_for_kl(3e-3, approx_kl=0.0, target_kl=0.01, lr_max=3e-3) == 3e-3

    # Critic-only extra epochs leave actor weights bit-identical
    torch.manual_seed(7)
    p = AllenPolicy(hidden=64, obs_dim=TOTAL_FEAT_DIM)
    actor_before = {k: v.clone() for k, v in p.state_dict().items() if k.startswith("actor_")}
    critic_before = {k: v.clone() for k, v in p.state_dict().items() if k.startswith("critic_")}
    a_opt = torch.optim.Adam(p.actor_parameters(), lr=1e-3)
    c_opt = torch.optim.Adam(p.critic_parameters(), lr=1e-3)

    obs = torch.randn(16, TOTAL_FEAT_DIM)
    acts = torch.zeros(16, 4, dtype=torch.int64)
    logp = torch.zeros(16)
    adv = torch.randn(16)
    ret = torch.randn(16)
    masks = torch.ones(16, dtype=torch.bool)

    stats = ppo_update(p, a_opt, c_opt, obs, acts, logp, adv, ret, masks,
                       update_epochs=2, critic_extra_epochs=3, minibatch_size=8, critic_only=True)
    assert stats["critic_epochs"] == 5.0
    for k, v0 in actor_before.items():
        assert torch.equal(p.state_dict()[k], v0), f"Critic-only update modified actor param {k}"
    assert any(not torch.equal(p.state_dict()[k], v0) for k, v0 in critic_before.items())


if __name__ == "__main__":
    test_env_obs_v2_and_dead_masks()
    test_masked_gae_no_leak_across_death()
    test_dead_rows_zero_gradient_in_ppo_update()
    test_adaptive_kl_lr_and_extra_critic_epochs()
    print("ALL STEP 1 TESTS PASSED")


def test_a_kill_after_his_own_death_is_added_to_his_last_live_row():
    """D68, D243: both die: -1 on the last live row, and the kill his disc makes a moment later comes on a dead one."""
    from allen_bot.train_ppo import late_pay
    rew = np.array([[.1, 0, 5], [-1, 0, 0], [1, .3, 0], [0, 2, 0], [0, 3, 0]], np.float32); mask = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1], [0, 0, 1], [1, 1, 1]], bool)
    out = late_pay(rew, mask)
    np.testing.assert_allclose(out, [[.1, 0, 0], [0, 0, 0], [0, 2.3, 0], [0, 0, 0], [0, 3, 0]]); assert rew[1, 0] == -1
