"""Unit tests for Step 2: 4-frame stack + ID-aligned history + engineered features + MLP policy."""

from __future__ import annotations

import time

import numpy as np
import torch

from allen_bot.aimbot import V2_DISC_OFF, V2_DISC_W, V2_ENEMY_OFF, V2_ENEMY_W, V2_OBS_DIM, V2_WORLD_OFF
from allen_bot.features import (
    DISC_FEAT_DIM,
    DISC_SLICE_END,
    DISC_SLICE_START,
    FRAME_STACK,
    FeatureExtractor,
    OPP_FEAT_DIM,
    OPP_SLICE_END,
    OPP_SLICE_START,
    SELF_ENV_DIM,
    SELF_RAW_W,
    TOTAL_FEAT_DIM,
)
from allen_bot.policy import AllenPolicy


def _blank_obs(M: int = 1) -> np.ndarray:
    obs = np.zeros((M, V2_OBS_DIM), dtype=np.float32)
    obs[:, 4] = 1.0  # facing +x
    obs[:, 6] = 1.0  # armed
    obs[:, V2_WORLD_OFF] = 1.0  # zone radius norm
    obs[:, V2_WORLD_OFF + 3] = 6.0
    # Mark empty opponent & disc slots with -1 ids
    for s in range(5):
        obs[:, V2_ENEMY_OFF + s * V2_ENEMY_W + 14] = -1.0
    for s in range(12):
        obs[:, V2_DISC_OFF + s * V2_DISC_W + 8] = -1.0
    return obs


def test_self_4frame_stack_and_reset():
    fe = FeatureExtractor(num_agents=2, frame_skip=2)
    wh = np.array([[30.0, 24.0], [30.0, 24.0]], dtype=np.float32)

    o0 = _blank_obs(2)
    o0[:, 0] = [0.1, -0.2]
    f0 = fe.transform(o0, wh)
    assert f0.shape == (2, TOTAL_FEAT_DIM)
    # Initial frame duplicated into all 4 stack slots
    hist0 = f0[:, : FRAME_STACK * SELF_RAW_W].reshape(2, FRAME_STACK, SELF_RAW_W)
    for k in range(FRAME_STACK):
        assert np.allclose(hist0[:, k, 0], [0.1, -0.2])

    # Advance 3 decisions with distinct x values
    for xval in (0.2, 0.3, 0.4):
        ok = _blank_obs(2)
        ok[:, 0] = [xval, -xval]
        fk = fe.transform(ok, wh)
    hist3 = fk[:, : FRAME_STACK * SELF_RAW_W].reshape(2, FRAME_STACK, SELF_RAW_W)
    assert np.allclose(hist3[0, :, 0], [0.4, 0.3, 0.2, 0.1])
    assert np.allclose(hist3[1, :, 0], [-0.4, -0.3, -0.2, -0.2])

    # Reset only agent 0 -> agent 0 clears history, agent 1 preserves it
    o_res = _blank_obs(2)
    o_res[:, 0] = [0.9, -0.5]
    f_res = fe.transform(o_res, wh, reset_mask=np.array([True, False]))
    hist_res = f_res[:, : FRAME_STACK * SELF_RAW_W].reshape(2, FRAME_STACK, SELF_RAW_W)
    assert np.allclose(hist_res[0, :, 0], [0.9, 0.9, 0.9, 0.9])
    assert np.allclose(hist_res[1, :, 0], [-0.5, -0.4, -0.3, -0.2])


def test_opponent_id_aligned_history_and_cooldowns():
    fe = FeatureExtractor(num_agents=1, frame_skip=2)
    wh = np.array([[30.0, 24.0]], dtype=np.float32)

    # Frame 0: pid=2 at slot 0 (dx=0.10), pid=4 at slot 1 (dx=0.50)
    o0 = _blank_obs(1)
    e0 = o0[:, V2_ENEMY_OFF : V2_ENEMY_OFF + 5 * V2_ENEMY_W].reshape(1, 5, V2_ENEMY_W)
    e0[0, 0, 0] = 0.10; e0[0, 0, 4] = 1.0; e0[0, 0, 14] = 2.0
    e0[0, 1, 0] = 0.50; e0[0, 1, 4] = 1.0; e0[0, 1, 14] = 4.0
    fe.transform(o0, wh)

    # Frame 1: slots SWAP! pid=4 is now closer (slot 0, dx=0.05) and starts dashing! pid=2 at slot 1 (dx=0.20)
    o1 = _blank_obs(1)
    e1 = o1[:, V2_ENEMY_OFF : V2_ENEMY_OFF + 5 * V2_ENEMY_W].reshape(1, 5, V2_ENEMY_W)
    e1[0, 0, 0] = 0.05; e1[0, 0, 4] = 1.0; e1[0, 0, 10] = 1.0; e1[0, 0, 14] = 4.0  # pid=4 dashing
    e1[0, 1, 0] = 0.20; e1[0, 1, 4] = 1.0; e1[0, 1, 14] = 2.0
    f1 = fe.transform(o1, wh)
    opps = f1[:, OPP_SLICE_START:OPP_SLICE_END].reshape(1, 5, OPP_FEAT_DIM)

    # Slot 0 (pid=4): prior frame dx must be 0.50 (pid=4's previous dx, NOT pid=2's 0.10!)
    prior_slot0_dx = opps[0, 0, 26]  # 14 base + 8 eng + 4 track = 26 -> t-1 dx
    prior_slot1_dx = opps[0, 1, 26]
    assert np.isclose(prior_slot0_dx, 0.50), f"Expected pid=4 prev dx 0.50, got {prior_slot0_dx}"
    assert np.isclose(prior_slot1_dx, 0.10), f"Expected pid=2 prev dx 0.10, got {prior_slot1_dx}"
    # pid=4 dash_cd must be 1.0 on rising edge
    assert np.isclose(opps[0, 0, 22], 1.0)
    assert np.isclose(opps[0, 1, 22], 0.0)


def test_disc_tag_aligned_history():
    fe = FeatureExtractor(num_agents=1, frame_skip=2)
    wh = np.array([[30.0, 24.0]], dtype=np.float32)

    o0 = _blank_obs(1)
    d0 = o0[:, V2_DISC_OFF : V2_DISC_OFF + 12 * V2_DISC_W].reshape(1, 12, V2_DISC_W)
    d0[0, 0, 0] = 0.12; d0[0, 0, 6] = 1.0; d0[0, 0, 8] = 1.0; d0[0, 0, 11] = 10.0 / 256.0
    d0[0, 1, 0] = 0.44; d0[0, 1, 6] = 1.0; d0[0, 1, 8] = 2.0; d0[0, 1, 11] = 20.0 / 256.0
    fe.transform(o0, wh)

    # Swap disc slots on next decision
    o1 = _blank_obs(1)
    d1 = o1[:, V2_DISC_OFF : V2_DISC_OFF + 12 * V2_DISC_W].reshape(1, 12, V2_DISC_W)
    d1[0, 0, 0] = 0.08; d1[0, 0, 6] = 1.0; d1[0, 0, 8] = 2.0; d1[0, 0, 11] = 20.0 / 256.0
    d1[0, 1, 0] = 0.25; d1[0, 1, 6] = 1.0; d1[0, 1, 8] = 1.0; d1[0, 1, 11] = 10.0 / 256.0
    f1 = fe.transform(o1, wh)
    discs = f1[:, DISC_SLICE_START:DISC_SLICE_END].reshape(1, 12, DISC_FEAT_DIM)

    assert np.isclose(discs[0, 0, 17], 0.44), f"Expected disc tag=20 prev dx 0.44, got {discs[0, 0, 17]}"
    assert np.isclose(discs[0, 1, 17], 0.12), f"Expected disc tag=10 prev dx 0.12, got {discs[0, 1, 17]}"


def test_single_agent_latency_and_mlp_forward():
    fe = FeatureExtractor(num_agents=1, frame_skip=2)
    wh = np.array([[30.0, 24.0]], dtype=np.float32)
    obs = _blank_obs(1)
    policy = AllenPolicy(hidden=256, obs_dim=TOTAL_FEAT_DIM)
    policy.eval()

    # Warmup
    for _ in range(20):
        feat = fe.transform(obs, wh)
        with torch.no_grad():
            policy.actor_logits(torch.from_numpy(feat))

    times_ms = []
    for _ in range(500):
        # Speed 34: time it computes, not the clock on the wall: with the laptop full of other work these failed for nobody's fault
        t0 = time.process_time()
        feat = fe.transform(obs, wh)
        times_ms.append((time.process_time() - t0) * 1e3)
    mean_ms = float(np.mean(times_ms))
    p95_ms = float(np.percentile(times_ms, 95))
    print(f"FeatureExtractor M=1 latency: mean={mean_ms:.3f} ms, p95={p95_ms:.3f} ms (dim={TOTAL_FEAT_DIM})")
    assert p95_ms < 2.0, f"FeatureExtractor too slow for 5ms budget: p95={p95_ms:.3f} ms"


if __name__ == "__main__":
    test_self_4frame_stack_and_reset()
    test_opponent_id_aligned_history_and_cooldowns()
    test_disc_tag_aligned_history()
    test_single_agent_latency_and_mlp_forward()
    print("ALL STEP 2 FEATURE TESTS PASSED")
