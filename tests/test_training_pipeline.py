"""Unit and integration tests for the upgraded PPO + VecSimCore training pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from training.agents import (
    ACTION_DIM,
    ACTION_HIGH,
    ACTION_LOW,
    OBS_DIM,
    NumpyMLPSubmission,
    TorchAgent,
)
from training.train_ppo import (
    DYNAMIC_GIMMICK_ARENAS,
    STAT_DEATHS,
    STAT_FALLS_SAVED,
    STAT_HAZARD_DEATHS,
    STAT_KILLS,
    STAT_PARRIES,
    STAT_PICKUPS,
    STAT_SD_DEATHS,
    STAT_SELF_KILLS,
    STAT_SHIELD_BREAKS,
    TICK_STATS_DIM,
    CurriculumScheduler,
    PFSPLeague,
    PPOConfig,
    RewardConfig,
    SnapshotPolicy,
    _build_ppo_modules,
    _compute_ent_coef,
    _compute_lr,
    compute_gae_vectorized,
    compute_rewards_from_stats,
    train,
)


def test_tanh_normal_log_prob_jacobian_and_boundary_gradients() -> None:
    torch = pytest.importorskip("torch")
    from torch.distributions import Normal

    tanh_normal_cls, _, _ = _build_ppo_modules(torch)

    loc = torch.tensor([[0.25, -0.8], [1.5, -2.0]], dtype=torch.float32, requires_grad=True)
    log_std = torch.tensor([-0.4, -0.2], dtype=torch.float32, requires_grad=True)
    std = torch.exp(log_std).expand_as(loc)

    dist = tanh_normal_cls(loc, std)
    base = Normal(loc, std)

    # Interior exact Jacobian verification
    u = torch.tensor([[0.3, -1.1], [2.2, -0.5]], dtype=torch.float32)
    y = torch.tanh(u)
    expected_lp = base.log_prob(u) - torch.log(1.0 - y.pow(2) + 1e-12)
    got_lp_with_u = dist.log_prob(y, pre_tanh=u)
    got_lp_from_y = dist.log_prob(y)

    assert torch.allclose(got_lp_with_u, expected_lp, atol=1e-5, rtol=1e-5)
    assert torch.allclose(got_lp_from_y, expected_lp, atol=1e-4, rtol=1e-4)

    # Boundary values (±1.0) must produce finite log_prob and finite gradients
    boundary_y = torch.tensor([[1.0, -1.0], [1.0 - 1e-7, -1.0 + 1e-7]], dtype=torch.float32)
    boundary_lp = dist.log_prob(boundary_y)
    assert torch.isfinite(boundary_lp).all()

    # Entropy of squashed Gaussian must be strictly smaller than unbounded Normal entropy
    ent = dist.entropy()
    assert torch.isfinite(ent).all()
    assert float(ent.mean().item()) < float(base.entropy().mean().item())

    loss = -(boundary_lp.mean() + 0.01 * ent.mean())
    loss.backward()
    assert loc.grad is not None and torch.isfinite(loc.grad).all()
    assert log_std.grad is not None and torch.isfinite(log_std.grad).all()


def test_merged_dash_slash_masks_slash_action() -> None:
    torch = pytest.importorskip("torch")

    _, actor_critic_cls, _ = _build_ppo_modules(torch)
    torch.manual_seed(7)
    obs = torch.randn(16, OBS_DIM, dtype=torch.float32)

    # Default: merged_dash_slash=False -> slash is active in log_prob and entropy
    model_3btn = actor_critic_cls(obs_dim=OBS_DIM, hidden_size=32, merged_dash_slash=False)
    act, pre_tanh, _, _ = model_3btn.act_rollout(obs)
    act_flip = act.clone()
    act_flip[:, 4] = 1.0 - act_flip[:, 4]
    lp1, _, bent1, _, _ = model_3btn.evaluate_actions(obs, act, pre_tanh=pre_tanh)
    lp2, _, _, _, _ = model_3btn.evaluate_actions(obs, act_flip, pre_tanh=pre_tanh)
    # With nonzero slash logits (or non-0.5 probability), flipping slash changes log_prob
    with torch.no_grad():
        model_3btn.actor[-1].bias[4].fill_(1.5)
    lp1_b, _, bent_3btn, _, _ = model_3btn.evaluate_actions(obs, act, pre_tanh=pre_tanh)
    lp2_b, _, _, _, _ = model_3btn.evaluate_actions(obs, act_flip, pre_tanh=pre_tanh)
    assert not torch.allclose(lp1_b, lp2_b)

    # Legacy merged_dash_slash=True -> slash forced to 0 and masked out of log_prob & entropy
    model_2btn = actor_critic_cls(obs_dim=OBS_DIM, hidden_size=32, merged_dash_slash=True)
    model_2btn.load_state_dict(model_3btn.state_dict())
    act_m, pre_tanh_m, _, _ = model_2btn.act_rollout(obs)
    assert torch.all(act_m[:, 4] == 0.0)

    act_m_flip = act_m.clone()
    act_m_flip[:, 4] = 1.0
    lp_m1, _, bent_2btn, _, _ = model_2btn.evaluate_actions(obs, act_m, pre_tanh=pre_tanh_m)
    lp_m2, _, _, _, _ = model_2btn.evaluate_actions(obs, act_m_flip, pre_tanh=pre_tanh_m)
    assert torch.allclose(lp_m1, lp_m2, atol=1e-6)
    assert float(bent_2btn.mean().item()) < float(bent_3btn.mean().item())


def test_gae_truncated_vs_terminated_bootstrapping() -> None:
    gamma = 0.99
    lam = 0.95
    # 5 ticks, 1 env, 1 seat. Episode ends at t=2; new episode starts at t=3 with large V=50.0
    rewards = np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    values = np.array([2.0, 3.0, 4.0, 50.0, 50.0], dtype=np.float32)
    dones = np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    next_val = np.array(50.0, dtype=np.float32)

    # Case A: True termination at t=2 (no bootstrap)
    adv_term, ret_term = compute_gae_vectorized(rewards, values, dones, next_val, gamma, lam)
    assert math.isclose(float(ret_term[2]), 1.0, rel_tol=1e-6)
    assert math.isclose(float(adv_term[2]), 1.0 - 4.0, rel_tol=1e-6)
    # Must NOT leak step 3's V=50 across episode boundary
    assert float(ret_term[1]) < 10.0

    # Case B: Truncation (timeout) at t=2 with V(final_obs) = 7.5 folded into rewards[2]
    v_final = 7.5
    rewards_trunc = rewards.copy()
    rewards_trunc[2] += gamma * v_final
    adv_trunc, ret_trunc = compute_gae_vectorized(
        rewards_trunc, values, dones, next_val, gamma, lam
    )
    expected_ret2 = 1.0 + gamma * v_final
    assert math.isclose(float(ret_trunc[2]), expected_ret2, rel_tol=1e-5)
    assert math.isclose(float(adv_trunc[2]), expected_ret2 - 4.0, rel_tol=1e-5)
    # Earlier ticks in the truncated episode reflect the bootstrapped value, NOT step 3's V=50
    assert float(ret_trunc[1]) > float(ret_term[1])
    assert float(ret_trunc[1]) < 15.0


def test_rewards_no_double_counting_and_zero_camping() -> None:
    rcfg = RewardConfig()
    assert rcfg.survival_bonus == 0.0
    assert 2.5 <= (rcfg.win / rcfg.kill) <= 3.5

    # 1. Quiet ticks (100 ticks, all 6 alive, zero events) -> exact 0.0 reward (zero camping!)
    stats = np.zeros((1, 6, TICK_STATS_DIM), dtype=np.int32)
    alive = np.ones((1, 6), dtype=bool)
    winners = np.array([-1], dtype=np.int32)
    total_quiet = np.zeros((1, 6), dtype=np.float32)
    for _ in range(100):
        r, _ = compute_rewards_from_stats(stats, alive, alive, winners, rcfg)
        total_quiet += r
    assert np.all(total_quiet == 0.0)

    # 2. Mutually exclusive death causes: NO double-counting of death + hazard/sd/self_kill
    stats = np.zeros((1, 6, TICK_STATS_DIM), dtype=np.int32)
    alive_pre = np.ones((1, 6), dtype=bool)
    alive_post = np.array([[True, True, False, False, False, False]], dtype=bool)
    # Seat 2: combat death; Seat 3: hazard death; Seat 4: SD death; Seat 5: self kill
    stats[0, 2, STAT_DEATHS] = 1
    stats[0, 3, STAT_DEATHS] = 1
    stats[0, 3, STAT_HAZARD_DEATHS] = 1
    stats[0, 4, STAT_DEATHS] = 1
    stats[0, 4, STAT_SD_DEATHS] = 1
    stats[0, 5, STAT_DEATHS] = 1
    stats[0, 5, STAT_SELF_KILLS] = 1
    # Seat 0 gets 1 kill + parry + shield_break + pickup + fall_save
    stats[0, 0, STAT_KILLS] = 1
    stats[0, 0, STAT_PARRIES] = 1
    stats[0, 0, STAT_SHIELD_BREAKS] = 1
    stats[0, 0, STAT_PICKUPS] = 1
    stats[0, 0, STAT_FALLS_SAVED] = 1

    rew, comps = compute_rewards_from_stats(stats, alive_pre, alive_post, winners, rcfg)
    assert math.isclose(float(rew[0, 2]), rcfg.death, rel_tol=1e-6)
    assert math.isclose(float(rew[0, 3]), rcfg.hazard_death, rel_tol=1e-6)
    assert math.isclose(float(rew[0, 4]), rcfg.sd_death, rel_tol=1e-6)
    assert math.isclose(float(rew[0, 5]), rcfg.self_kill, rel_tol=1e-6)
    # 4 foes died while seats 0 & 1 stayed alive (alive_post_count=2 >= 2) -> placement = 4 * rcfg.placement
    expected_s1 = 4.0 * rcfg.placement
    assert math.isclose(float(rew[0, 1]), expected_s1, rel_tol=1e-6)
    expected_s0 = (
        rcfg.kill
        + rcfg.parry
        + rcfg.shield_break
        + rcfg.pickup
        + rcfg.fall_save
        + 4.0 * rcfg.placement
    )
    assert math.isclose(float(rew[0, 0]), expected_s0, rel_tol=1e-6)
    assert float(comps["win"][0, 0]) == 0.0

    # 3. 1v1 win tick: winner gets kill + win, zero placement double-pay
    stats_1v1 = np.zeros((1, 6, TICK_STATS_DIM), dtype=np.int32)
    stats_1v1[0, 0, STAT_KILLS] = 1
    stats_1v1[0, 1, STAT_DEATHS] = 1
    alive_pre_1v1 = np.array([[True, True, False, False, False, False]], dtype=bool)
    alive_post_1v1 = np.array([[True, False, False, False, False, False]], dtype=bool)
    rew_1v1, comps_1v1 = compute_rewards_from_stats(
        stats_1v1, alive_pre_1v1, alive_post_1v1, np.array([0], dtype=np.int32), rcfg
    )
    assert math.isclose(float(rew_1v1[0, 0]), rcfg.kill + rcfg.win, rel_tol=1e-6)
    assert float(comps_1v1["placement"][0, 0]) == 0.0
    assert math.isclose(float(rew_1v1[0, 1]), rcfg.death, rel_tol=1e-6)


def test_pfsp_league_and_curriculum() -> None:
    league = PFSPLeague(max_pool_size=3, pfsp_p=2.0)
    dummy_pol = SnapshotPolicy(
        [np.zeros((OBS_DIM, ACTION_DIM), dtype=np.float32)],
        [np.zeros(ACTION_DIM, dtype=np.float32)],
    )
    e_ms = league.add_snapshot(dummy_pol, step=100, is_milestone=True)
    e_easy = league.add_snapshot(dummy_pol, step=200)
    e_hard = league.add_snapshot(dummy_pol, step=300)

    e_easy.win_rate_ema = 0.95
    e_hard.win_rate_ema = 0.05
    e_ms.win_rate_ema = 0.5

    rng = np.random.default_rng(123)
    samples = [league.sample_id(rng) for _ in range(500)]
    assert samples.count(e_hard.entry_id) > samples.count(e_easy.entry_id) * 5

    # Adding a 4th snapshot should evict oldest non-milestone (`e_easy`), keeping `e_ms`
    league.add_snapshot(dummy_pol, step=400)
    assert len(league) == 3
    assert league.get(e_ms.entry_id) is not None
    assert league.get(e_easy.entry_id) is None

    # Curriculum excludes gimmick arenas in Stage 1-2 and restores all in Stage 3
    arena_ids = ["rooms", "courtyard", "moving", "teleportals", "raft_switches", "forest"]
    sched = CurriculumScheduler(
        arena_ids,
        enabled=True,
        default_active_players=6,
        default_powerups=True,
        self_play_prob=0.7,
    )
    s1 = sched.stage_for_progress(0.05)
    s2 = sched.stage_for_progress(0.40)
    s3 = sched.stage_for_progress(0.80)
    assert s1.active_players == 2 and not s1.powerups_enabled
    assert s2.active_players == 4 and s2.powerups_enabled
    assert s3.active_players == 6 and s3.powerups_enabled
    for idx in s1.arena_indices:
        assert arena_ids[idx] not in DYNAMIC_GIMMICK_ARENAS
    for idx in s2.arena_indices:
        assert arena_ids[idx] not in DYNAMIC_GIMMICK_ARENAS
    assert len(s3.arena_indices) == len(arena_ids)


def test_lr_and_entropy_schedules_follow_step_progress() -> None:
    for sched in ("cosine", "linear"):
        cfg = PPOConfig(
            learning_rate=3e-4,
            lr_schedule=sched,
            min_lr_ratio=0.05,
            ent_coef_start=0.015,
            ent_coef_end=0.002,
        )
        min_lr = cfg.learning_rate * cfg.min_lr_ratio
        prev_lr = float("inf")
        prev_ent = float("inf")
        for p in (0.0, 0.25, 0.5, 0.75, 0.9):
            lr = _compute_lr(cfg, p)
            ent = _compute_ent_coef(cfg, p)
            assert lr > min_lr, f"{sched} LR hit floor early at progress={p}: {lr}"
            assert ent > cfg.ent_coef_end, f"ent_coef hit floor early at progress={p}: {ent}"
            assert lr < prev_lr
            assert ent < prev_ent
            prev_lr = lr
            prev_ent = ent
        assert math.isclose(_compute_lr(cfg, 1.0), min_lr, rel_tol=1e-6)
        assert math.isclose(_compute_ent_coef(cfg, 1.0), cfg.ent_coef_end, rel_tol=1e-6)


def test_end_to_end_vec_smoke_run_and_checkpoint_reload(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    bfu_sim = pytest.importorskip("bfu_sim")
    assert hasattr(bfu_sim, "VecSimCore"), "VecSimCore must be exported from bfu_sim"

    out_dir = tmp_path / "ppo_smoke"
    cfg = PPOConfig(
        smoke_test=True,
        num_envs=8,
        num_steps=64,
        total_timesteps=2048,
        arenas="rooms,courtyard,forest",
        out_dir=str(out_dir),
        seed=17,
        normalize_obs=False,
        merged_dash_slash=False,
        eval_interval=1,
        eval_episodes=4,
    )
    summary = train(cfg)

    assert summary["total_steps"] >= 2048
    assert summary["mean_sps"] > 0.0

    # Check artifacts exist
    best_pt = out_dir / "policy_best.pt"
    best_npz = out_dir / "policy_best.npz"
    latest_pt = out_dir / "policy_latest.pt"
    latest_npz = out_dir / "policy_latest.npz"
    metrics_path = out_dir / "metrics.jsonl"
    for p in (best_pt, best_npz, latest_pt, latest_npz, metrics_path, out_dir / "train_summary.json"):
        assert p.is_file(), f"Missing artifact: {p}"

    # Verify metrics.jsonl schema and finiteness
    lines = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 1
    required_keys = {
        "pg_loss",
        "v_loss",
        "ent_loss",
        "move_ent",
        "btn_ent",
        "approx_kl",
        "clipfrac",
        "explained_variance",
        "grad_norm",
        "lr",
        "ent_coef",
        "move_std_x",
        "move_std_y",
        "adv_std",
        "val_mean",
        "ret_mean",
        "rew_kill",
        "rew_win",
        "rew_death",
        "rew_self_kill",
        "rew_hazard",
        "rew_sd",
        "rew_parry",
        "rew_shield_break",
        "rew_pickup",
        "rew_fall_save",
        "rew_placement",
        "ep_len_mean",
        "kills_per_ep",
        "win_rate",
        "move_mag",
        "throw_rate",
        "dash_rate",
        "slash_rate",
        "sps",
        "env_sps",
        "collect_s",
        "sim_s",
        "infer_s",
        "update_s",
        "eval_s",
        "eval_win_rate",
        "eval_kills",
        "eval_tournament_pts",
        "eval_best",
    }
    last_rec = lines[-1]
    missing = required_keys - set(last_rec.keys())
    assert not missing, f"Missing telemetry keys in metrics.jsonl: {missing}"
    for k, v in last_rec.items():
        if isinstance(v, float):
            assert math.isfinite(v), f"Non-finite telemetry value for {k}: {v}"

    # Verify LR stays strictly above floor for all updates whose pre-update progress < 0.9
    min_lr = cfg.learning_rate * cfg.min_lr_ratio
    prev_step = 0
    for rec in lines:
        pre_progress = prev_step / float(cfg.total_timesteps)
        if pre_progress < 0.9:
            assert rec["lr"] > min_lr, (
                f"LR hit floor prematurely at update {rec['update']} "
                f"(pre_progress={pre_progress:.2f}): {rec['lr']}"
            )
        prev_step = int(rec["step"])

    # Verify TorchAgent and NumpyMLPSubmission reload and match identically
    torch_agent = TorchAgent(best_pt)
    numpy_agent = NumpyMLPSubmission(weights_path=best_npz)
    rng = np.random.default_rng(99)
    for obs in (
        np.zeros(OBS_DIM, dtype=np.float32),
        rng.normal(0.0, 1.0, size=OBS_DIM).astype(np.float32),
        np.full(OBS_DIM, 1e5, dtype=np.float32),
    ):
        a_pt = torch_agent.act(obs)
        a_np = numpy_agent.act(obs)
        assert a_pt.shape == (ACTION_DIM,) and a_pt.dtype == np.float32
        assert a_np.shape == (ACTION_DIM,) and a_np.dtype == np.float32
        assert np.all(np.isfinite(a_pt)) and np.all(np.isfinite(a_np))
        assert np.all(a_pt >= ACTION_LOW - 1e-5) and np.all(a_pt <= ACTION_HIGH + 1e-5)
        assert np.allclose(a_pt, a_np, atol=1e-5)
