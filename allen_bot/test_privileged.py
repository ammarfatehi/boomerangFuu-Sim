"""Tests for Step 5: privileged critic state, actor isolation, dead-row masking, and long-lived critic warm-start."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from allen_bot.env import ACTION_NVEC, AllenVecEnv
from allen_bot.features import TOTAL_FEAT_DIM
from allen_bot.policy import AllenPolicy
from allen_bot.privileged import PRIV_SELF_DIM, PRIV_TOTAL_DIM
from allen_bot.train_ppo import ppo_update


def test_privileged_obs_shape_finiteness_and_dead_zeroing():
    env = AllenVecEnv(num_envs=8, learner_seats=3, frame_skip=2, seed=11, obs_version=2)
    _ = env.reset()
    priv = env.privileged_obs()
    assert priv.shape == (24, PRIV_TOTAL_DIM)
    assert priv.dtype == np.float32
    assert np.isfinite(priv).all()
    # Shaping scale should be present at index 14 (10 self timers/stats + 4 clock + 1 shaping)
    assert np.allclose(priv[:, 14], env.shaping_scale)

    saw_dead = False
    for _ in range(250):
        acts = np.stack([env.rng.integers(0, n, size=env.num_agents) for n in ACTION_NVEC], axis=-1)
        env.step(acts)
        priv = env.privileged_obs()
        assert priv.shape == (24, PRIV_TOTAL_DIM)
        assert np.isfinite(priv).all()
        alive_now = env.current_alive()
        if (~alive_now).any():
            saw_dead = True
            assert np.all(priv[~alive_now] == 0.0), "Dead learner seats must have zeroed priv obs"
    assert saw_dead, "Expected at least one learner death"


def test_actor_strictly_isolated_from_privileged_state():
    torch.manual_seed(0)
    policy = AllenPolicy(hidden=64, obs_dim=TOTAL_FEAT_DIM, critic_priv_dim=PRIV_TOTAL_DIM)
    obs = torch.randn(16, TOTAL_FEAT_DIM)
    priv_a = torch.randn(16, PRIV_TOTAL_DIM)
    priv_b = torch.full((16, PRIV_TOTAL_DIM), 1e4)

    logits_a, val_a = policy(obs, priv=priv_a)
    logits_b, val_b = policy(obs, priv=priv_b)
    for la, lb in zip(logits_a, logits_b):
        assert torch.equal(la, lb), "Actor logits must never depend on privileged state"
    assert not torch.allclose(val_a, val_b), "Critic values must respond to privileged state"


def test_privileged_critic_dead_row_masking_and_hidden_info_fitting():
    torch.manual_seed(42)
    p1 = AllenPolicy(hidden=64, obs_dim=TOTAL_FEAT_DIM, critic_priv_dim=PRIV_TOTAL_DIM)
    p2 = AllenPolicy(hidden=64, obs_dim=TOTAL_FEAT_DIM, critic_priv_dim=PRIV_TOTAL_DIM)
    p2.load_state_dict(p1.state_dict())

    T, B = 6, 4
    obs = torch.randn(T, B, TOTAL_FEAT_DIM)
    priv = torch.randn(T, B, PRIV_TOTAL_DIM)
    acts = torch.zeros(T, B, 4, dtype=torch.int64)
    with torch.no_grad():
        _, logp, _, _ = p1.get_action_and_value(
            obs.reshape(-1, TOTAL_FEAT_DIM), acts.reshape(-1, 4), priv=priv.reshape(-1, PRIV_TOTAL_DIM)
        )
    logp = logp.reshape(T, B)
    adv = torch.randn(T, B)
    ret = torch.randn(T, B)
    masks = torch.zeros(T, B, dtype=torch.bool)
    masks[:, 0] = True

    priv_dirty = priv.clone()
    priv_dirty[:, 1:] = -1e6

    a1, c1 = torch.optim.Adam(p1.actor_parameters(), lr=1e-3), torch.optim.Adam(p1.critic_parameters(), lr=1e-3)
    a2, c2 = torch.optim.Adam(p2.actor_parameters(), lr=1e-3), torch.optim.Adam(p2.critic_parameters(), lr=1e-3)

    torch.manual_seed(99)
    ppo_update(p1, a1, c1, obs, acts, logp, adv, ret, masks, b_priv=priv, update_epochs=2, critic_extra_epochs=1, minibatch_size=6)
    torch.manual_seed(99)
    ppo_update(p2, a2, c2, obs, acts, logp, adv, ret, masks, b_priv=priv_dirty, update_epochs=2, critic_extra_epochs=1, minibatch_size=6)

    for (k, v1), (_, v2) in zip(p1.state_dict().items(), p2.state_dict().items()):
        assert torch.allclose(v1, v2, atol=0.0), f"Dead-row priv leaked into {k}"

    # Verify privileged critic learns a target depending strictly on hidden priv features
    torch.manual_seed(7)
    N_samp = 256
    obs_const = torch.zeros(N_samp, TOTAL_FEAT_DIM)
    priv_x = torch.randn(N_samp, PRIV_TOTAL_DIM)
    target = (0.8 * priv_x[:, 10] - 0.6 * priv_x[:, 14] + 0.5 * priv_x[:, PRIV_SELF_DIM]).detach()
    pol = AllenPolicy(hidden=64, obs_dim=TOTAL_FEAT_DIM, critic_priv_dim=PRIV_TOTAL_DIM)
    opt = torch.optim.Adam(pol.critic_parameters(), lr=3e-3)
    for _ in range(80):
        pred = pol.get_value(obs_const, priv=priv_x)
        loss = 0.5 * ((pred - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = pol.get_value(obs_const, priv=priv_x)
        ev = float(1.0 - (target - pred).var() / (target.var() + 1e-8))
    assert ev > 0.92, f"Expected privileged critic EV > 0.92 on hidden target, got {ev:.3f}"


def test_long_lived_critic_warm_start_persistence():
    torch.manual_seed(3)
    p_src = AllenPolicy(hidden=64, obs_dim=TOTAL_FEAT_DIM, critic_priv_dim=PRIV_TOTAL_DIM)
    c_opt_src = torch.optim.Adam(p_src.critic_parameters(), lr=5e-4)
    # Run one critic step so Adam state is populated
    obs = torch.randn(8, TOTAL_FEAT_DIM)
    priv = torch.randn(8, PRIV_TOTAL_DIM)
    loss = (p_src.get_value(obs, priv=priv) ** 2).mean()
    c_opt_src.zero_grad()
    loss.backward()
    c_opt_src.step()

    # Also build a separate BC-style actor checkpoint (critic_priv_dim=0)
    p_bc = AllenPolicy(hidden=64, obs_dim=TOTAL_FEAT_DIM, critic_priv_dim=0)

    with tempfile.TemporaryDirectory() as td:
        c_path = Path(td) / "shared_critic.pt"
        a_path = Path(td) / "bc_actor.pt"
        torch.save(p_src.critic_bundle(critic_opt=c_opt_src, steps_trained=1_234_567), c_path)
        torch.save(p_bc.state_dict(), a_path)

        p_dst = AllenPolicy(hidden=64, obs_dim=TOTAL_FEAT_DIM, critic_priv_dim=PRIV_TOTAL_DIM)
        c_opt_dst = torch.optim.Adam(p_dst.critic_parameters(), lr=5e-4)
        prior = p_dst.load_critic_bundle(torch.load(c_path, weights_only=False), critic_opt=c_opt_dst)
        assert prior == 1_234_567
        # Loading BC actor weights must NOT touch the warm-started privileged critic
        p_dst.load_actor_state_dict(torch.load(a_path, weights_only=True))

        for k, v in p_src.critic_enc.state_dict().items():
            assert torch.equal(v, p_dst.critic_enc.state_dict()[k])
        for k, v in p_src.critic_head.state_dict().items():
            assert torch.equal(v, p_dst.critic_head.state_dict()[k])
        for k, v in p_bc.actor_enc.state_dict().items():
            assert torch.equal(v, p_dst.actor_enc.state_dict()[k])
        assert len(c_opt_dst.state_dict()["state"]) == len(c_opt_src.state_dict()["state"])


def test_privileged_obs_speed():
    env = AllenVecEnv(num_envs=64, learner_seats=3, frame_skip=2, seed=5, obs_version=2)
    env.reset()
    # Warmup
    for _ in range(5):
        env.privileged_obs()
    # Speed 34: time it computes, not the clock on the wall: with the laptop full of other work these failed for nobody's fault
    t0 = time.process_time()
    for _ in range(50):
        env.privileged_obs()
    ms = (time.process_time() - t0) / 50 * 1e3
    print(f"privileged_obs (64 envs x 3 seats = 192 agents): {ms:.3f} ms/call")
    assert ms < 5.0, f"privileged_obs too slow: {ms:.3f} ms"


if __name__ == "__main__":
    test_privileged_obs_shape_finiteness_and_dead_zeroing()
    test_actor_strictly_isolated_from_privileged_state()
    test_privileged_critic_dead_row_masking_and_hidden_info_fitting()
    test_long_lived_critic_warm_start_persistence()
    test_privileged_obs_speed()
    print("ALL STEP 5 PRIVILEGED CRITIC TESTS PASSED")


def test_every_map_has_its_own_size():
    from allen_bot.privileged import build_arena_meta
    wh = np.array([[30., 20.], [50., 50.]], np.float32); m = build_arena_meta([{}, {"solid_walls": [0] * 50}], wh); np.testing.assert_allclose(m[:, :5], [[.6, .4, np.hypot(30, 20) / 70, .5, 0], [1, 1, np.hypot(50, 50) / 70, 0, .5]], atol=1e-6)
