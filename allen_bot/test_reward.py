"""Tests for Step 6: D29 reward changes (death -0.5, unarmed death -0.15, parry fades, throw -0.03, armed Phi 0.15)."""

from __future__ import annotations

import numpy as np

from allen_bot.aimbot import V2_OBS_DIM, V2_RAY_OFF, V2_WORLD_OFF
from allen_bot.env import ACTION_NVEC, AllenVecEnv
from allen_bot.reward import RewardCfg, S_DEATHS, S_HAZ, S_KILLS, S_PARRY, S_THROWS, potential, reward, sparse


def test_d29_sparse_terms():
    cfg = RewardCfg()
    assert abs(cfg.death - (-0.50)) < 1e-6
    assert abs(cfg.unarmed_death - (-0.15)) < 1e-6
    assert abs(cfg.throw_cost - (-0.03)) < 1e-6
    assert abs(cfg.w_armed - 0.15) < 1e-6

    # Row 0: armed death (-0.50)
    # Row 1: unarmed death (-0.50 - 0.15 = -0.65)
    # Row 2: unarmed hazard death (-0.50 - 0.15 - 0.15 = -0.80)
    # Row 3: parry (scales with shaping_scale)
    # Row 4: throw (-0.03)
    # Row 5: kill + win (+0.35 + 1.0 = +1.35)
    st = np.zeros((6, 15), dtype=np.int32)
    st[0, S_DEATHS] = 1
    st[1, S_DEATHS] = 1
    st[2, S_DEATHS] = 1
    st[2, S_HAZ] = 1
    st[3, S_PARRY] = 1
    st[4, S_THROWS] = 1
    st[5, S_KILLS] = 1
    won = np.array([False, False, False, False, False, True])
    was_armed = np.array([True, False, False, True, True, True])

    r1 = sparse(st, won, cfg, shaping_scale=1.0, was_armed=was_armed)
    assert np.allclose(r1, [-0.50, -0.65, -0.80, 0.10, -0.03, 1.35], atol=1e-6), f"Got {r1}"

    r05 = sparse(st, won, cfg, shaping_scale=0.5, was_armed=was_armed)
    assert np.allclose(r05, [-0.50, -0.65, -0.80, 0.05, -0.03, 1.35], atol=1e-6), f"Got {r05}"

    r0 = sparse(st, won, cfg, shaping_scale=0.0, was_armed=was_armed)
    assert np.allclose(r0, [-0.50, -0.65, -0.80, 0.00, -0.03, 1.35], atol=1e-6), f"Got {r0}"


def test_d29_armed_potential_and_wrapper():
    cfg = RewardCfg()
    obs0 = np.zeros((2, V2_OBS_DIM), dtype=np.float32)
    obs0[:, V2_RAY_OFF : V2_RAY_OFF + 32] = 1.0  # far from walls/hazards
    obs0[:, V2_WORLD_OFF] = 1.0                  # zone not shrinking
    obs0[0, 6] = 0.0  # unarmed
    obs0[1, 6] = 1.0  # armed
    wh = np.array([[30.0, 30.0], [30.0, 30.0]], dtype=np.float32)

    phi = potential(obs0, wh, cfg)
    assert abs(float(phi[1] - phi[0]) - 0.15) < 1e-6, f"Expected armed potential +0.15, got {phi}"

    # Verify reward() wrapper passes was_armed=obs_prev[:,6]>0.5 and shaping_scale to sparse
    st = np.zeros((2, 15), dtype=np.int32)
    st[0, S_DEATHS] = 1  # unarmed death
    st[1, S_PARRY] = 1   # armed parry
    won = np.array([False, False])
    alive_prev = np.array([True, True])
    alive_next = np.array([False, True])
    r = reward(obs0, obs0, wh, st, won, alive_prev, alive_next, cfg, shaping_scale=0.25)
    # Row 0: -0.65 + 0.25*(0 - 0) = -0.65
    # Row 1: 0.25*0.10 + 0.25*(0.998*0.15 - 0.15)
    expected_1 = 0.25 * 0.10 + 0.25 * (cfg.gamma * 0.15 - 0.15)
    assert abs(float(r[0]) - (-0.65)) < 1e-5, f"Got {r[0]}"
    assert abs(float(r[1]) - expected_1) < 1e-5, f"Got {r[1]} vs {expected_1}"


def test_d29_in_live_env():
    env = AllenVecEnv(num_envs=8, learner_seats=3, frame_skip=2, seed=7, obs_version=2)
    env.reset()
    # Force throw-release cycles so throws and unarmed deaths actually happen
    saw_throw = False
    saw_unarmed_death = False
    for step_i in range(2500):
        acts = np.zeros((env.num_agents, 4), dtype=np.int64)
        acts[:, 0] = env.rng.integers(0, ACTION_NVEC[0], size=env.num_agents)
        acts[:, 1] = 1 if (step_i % 6 < 3) else 0  # hold then release to throw
        obs, rew, term, trunc, mask = env.step(acts)
        assert np.isfinite(rew).all()
        for info in env.pop_infos():
            if info.get("throws", 0.0) > 0:
                saw_throw = True
            if info.get("unarmed_deaths", 0.0) > 0:
                saw_unarmed_death = True
    assert saw_throw, "Expected live env throws telemetry > 0"
    assert saw_unarmed_death, "Expected live env unarmed_deaths telemetry > 0"


if __name__ == "__main__":
    test_d29_sparse_terms()
    test_d29_armed_potential_and_wrapper()
    test_d29_in_live_env()
    print("ALL STEP 6 D29 REWARD TESTS PASSED")
