#!/usr/bin/env python3
"""High-throughput CleanRL-style PPO + PFSP Self-Play trainer for Boomerang Fu.

Upgrades over v1 baseline:
- Exact `TanhNormal` (squashed Gaussian with Jacobian log-prob & MC entropy)
- Single-source reward computation from Rust per-tick event stats (no double-counting,
  zero survival camping bonus, ~3:1 Win:Kill alignment, elimination placement bonus)
- Proper `terminated` vs `truncated` GAE bootstrapping using pre-reset `final_obs`
- Multi-env, multi-seat vectorized rollouts via Rust `VecSimCore` (with built-in Rust bots
  and batched NumPy PFSP self-play snapshot opponents) + single-env fallback
- CPU rollout / auto-device update split, clipped value loss, `target_kl` early stopping,
  return normalization, cosine LR & entropy annealing, `normalize_obs=False` default
- `merged_dash_slash=False` default (live 3-button Steam parity), with dead-action masking
  when `--merged-dash-slash` is explicitly enabled
- Staged curriculum (2p no-powerups clean arenas -> 4p -> 6p FFA), PFSP league (pool=50),
  periodic fixed-seed deterministic held-out evaluation for `policy_best`
- Append-only structured `metrics.jsonl` (+ optional TensorBoard) telemetry

Exports (100% compatible with `training/agents.py` & `scripts/validate_agent.py`):
- CPU-safe PyTorch checkpoints (`policy_latest.pt`, `policy_best.pt`) -> `TorchAgent`
- Pure-NumPy weights (`policy_latest.npz`, `policy_best.npz`) -> `NumpyMLPSubmission`
- Optional ONNX models (`policy_latest.onnx`, `policy_best.onnx`) -> `OnnxAgent`
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from training.agents import ACTION_DIM, ACTION_HIGH, ACTION_LOW, OBS_DIM, OBS_DIM_V3

NUM_PLAYERS = 6
TICK_STATS_DIM = 15

# Matches `bfu_sim._sim_core.TICK_STAT_NAMES` (indices 0..14)
STAT_KILLS = 0
STAT_SELF_KILLS = 1
STAT_DEATHS = 2
STAT_HAZARD_DEATHS = 3
STAT_SD_DEATHS = 4
STAT_BOOM_DEATHS = 5
STAT_SLASH_DEATHS = 6
STAT_EXPLOSION_DEATHS = 7
STAT_PARRIES = 8
STAT_SHIELD_BREAKS = 9
STAT_PICKUPS = 10
STAT_FALLS_SAVED = 11
STAT_THROWS = 12
STAT_DASHES = 13
STAT_SLASHES = 14

# Matches `bfu_sim._sim_core` bot constants
BOT_NONE = 0
BOT_RANDOM = 1
BOT_CHASER = 2
BOT_SPAMMER = 3

# Seat roles inside vectorized rollout
ROLE_INACTIVE = 0
ROLE_LEARNER = 1
ROLE_SNAPSHOT = 2
ROLE_BOT = 3

# Static extracts of Unity dynamic-gimmick levels excluded from curriculum Stage 1-2
DYNAMIC_GIMMICK_ARENAS: frozenset[str] = frozenset(
    {
        "city_frogger",
        "city_streetcar",
        "city_tramlines",
        "cloud_sweep",
        "falling",
        "falling_2",
        "four_cogs",
        "manhole_circle",
        "moving",
        "raft_crusher",
        "raft_switches",
        "raft_switches_2",
        "roller_sweep",
        "rooftop_manholes",
        "slide_traps",
        "spin",
        "teleportals",
        "turn_teleportals",
        "turnstile",
        "washer",
        "wheel",
        "whisk",
    }
)

STAGE1_PREFERRED_ARENAS: tuple[str, ...] = (
    "rooms",
    "courtyard",
    "forest",
    "temple",
    "city_park",
    "bamboo_grove",
    "enclosed",
    "donut",
    "henge",
    "shrine",
    "square",
    "crate_yard",
)

EVAL_PREFERRED_ARENAS: tuple[str, ...] = (
    "rooms",
    "courtyard",
    "forest",
    "temple",
    "city_park",
    "bamboo_grove",
)


@dataclass
class RewardConfig:
    """Single-source reward weights computed directly from Rust per-tick event stats."""

    win: float = 5.0
    kill: float = 1.75
    death: float = -2.5
    self_kill: float = -3.5
    hazard_death: float = -3.0
    sd_death: float = -3.0
    shield_break: float = 0.6
    parry: float = 0.5
    pickup: float = 0.35
    fall_save: float = 0.3
    placement: float = 0.15  # paid per foe eliminated while alive (zero on quiet ticks)
    survival_bonus: float = 0.0


@dataclass
class PPOConfig:
    """Hyperparameters and run settings for vectorized PPO + PFSP self-play."""

    total_timesteps: int = 2_000_000
    num_envs: int = 32
    num_steps: int = 128
    learning_rate: float = 3e-4
    lr_schedule: str = "cosine"  # "cosine", "linear", "none"
    min_lr_ratio: float = 0.05
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_vloss: bool = True
    target_kl: float = 0.03
    ent_coef_start: float = 0.015
    ent_coef_end: float = 0.002
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    num_minibatches: int = 8
    hidden_size: int = 128
    normalize_obs: bool = False
    normalize_returns: bool = True
    merged_dash_slash: bool = False
    # Self-play & PFSP league
    snapshot_interval: int = 5
    max_pool_size: int = 50
    pfsp_p: float = 2.0
    self_play_prob: float = 0.7
    learner_seats_per_env: int = 4
    opponent_noise_std: float = 0.05
    opponent_btn_temp: float = 0.25
    # Curriculum
    week1: bool = False
    curriculum: bool = True
    active_players: int = 6
    powerups_enabled: bool = True
    # Held-out deterministic evaluation
    eval_interval: int = 10
    eval_episodes: int = 12
    # Devices & runtime
    rollout_device: str = "cpu"
    update_device: str = "auto"
    cpu_threads: int = 4
    use_vec_env: bool = True
    # IO & misc
    seed: int = 42
    arenas: str = "all"
    out_dir: str = "runs/ppo_v2"
    export_onnx: bool = False
    tensorboard: bool = False
    smoke_test: bool = False
    reward: RewardConfig = field(default_factory=RewardConfig)


# Backwards-compatible alias
TrainConfig = PPOConfig


class RunningMeanStd:
    """Welford running mean/variance tracker."""

    def __init__(self, shape: tuple[int, ...] = (), eps: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(eps)

    def update(self, batch: np.ndarray) -> None:
        arr = np.asarray(batch, dtype=np.float64)
        if arr.size == 0:
            return
        if self.mean.ndim == 0:
            arr = arr.reshape(-1)
            batch_mean = float(np.mean(arr))
            batch_var = float(np.var(arr))
            batch_count = float(arr.shape[0])
        else:
            if arr.ndim == 1:
                arr = arr[None, :]
            batch_mean = np.mean(arr, axis=0)
            batch_var = np.var(arr, axis=0)
            batch_count = float(arr.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + np.square(delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = m_2 / tot_count
        self.count = tot_count

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=100.0, neginf=-100.0)
        arr = np.clip(arr, -100.0, 100.0)
        inv_std = 1.0 / np.sqrt(np.maximum(self.var, 1e-8))
        normed = (arr - self.mean.astype(np.float32)) * inv_std.astype(np.float32)
        return np.clip(normed, -10.0, 10.0).astype(np.float32, copy=False)


class ReturnNormalizer:
    """Running discounted-return std normalizer (scales rewards without shifting zero)."""

    def __init__(
        self,
        shape: tuple[int, ...],
        gamma: float = 0.995,
        min_std: float = 0.25,
        clip_reward: float = 10.0,
    ) -> None:
        self.gamma = float(gamma)
        self.min_std = float(min_std)
        self.clip_reward = float(clip_reward)
        self.returns = np.zeros(shape, dtype=np.float64)
        self.rms = RunningMeanStd(shape=(), eps=1.0)

    def scale_and_update(
        self,
        rewards: np.ndarray,
        done_mask: np.ndarray,
        active_mask: np.ndarray,
    ) -> np.ndarray:
        """Update discounted return tracker on `active_mask` entries and return scaled rewards."""
        self.returns = np.where(
            active_mask, self.returns * self.gamma + rewards.astype(np.float64), self.returns
        )
        active_vals = self.returns[active_mask]
        if active_vals.size > 0:
            self.rms.update(active_vals)
        scale = max(self.min_std, float(np.sqrt(max(float(self.rms.var), 1e-8))))
        scaled = np.clip(rewards / scale, -self.clip_reward, self.clip_reward).astype(np.float32)
        self.returns = np.where(done_mask, 0.0, self.returns)
        return scaled

    @property
    def current_scale(self) -> float:
        return max(self.min_std, float(np.sqrt(max(float(self.rms.var), 1e-8))))


def discover_arenas(arenas_arg: str, data_dir: Path | None = None) -> list[str]:
    """Resolve arena IDs from CLI arg (`all` or comma-separated list)."""
    arenas_dir = (data_dir / "arenas") if data_dir is not None else (REPO_ROOT / "data" / "arenas")
    available = sorted(p.stem for p in arenas_dir.glob("*.json")) if arenas_dir.is_dir() else []

    if arenas_arg.strip().lower() == "all":
        return available if available else ["rooms"]

    requested = [a.strip() for a in arenas_arg.split(",") if a.strip()]
    if not requested:
        return available if available else ["rooms"]
    if available:
        missing = [a for a in requested if a not in available]
        if missing:
            raise ValueError(
                f"Unknown arena(s): {missing}. Available in data/arenas/: {available}"
            )
    return requested


def load_sim_assets(
    arenas: list[str], data_dir: Path | None = None
) -> tuple[str, list[str], list[str]]:
    """Read `game_constants.json` and requested arena JSONs once into memory."""
    base_dir = data_dir if data_dir is not None else (REPO_ROOT / "data")
    const_path = base_dir / "game_constants.json"
    if not const_path.is_file():
        raise FileNotFoundError(f"Game constants not found: {const_path}")
    constants_json = const_path.read_text(encoding="utf-8")

    arena_jsons: list[str] = []
    arena_ids: list[str] = []
    arenas_dir = base_dir / "arenas"
    for aid in arenas:
        p = arenas_dir / f"{aid}.json"
        if not p.is_file():
            raise FileNotFoundError(f"Arena file not found: {p}")
        arena_jsons.append(p.read_text(encoding="utf-8"))
        arena_ids.append(aid)
    return constants_json, arena_jsons, arena_ids


def resolve_device(torch: Any, requested: str, *, batch_size_hint: int = 0) -> Any:
    """Resolve device (`cpu`, `cuda`, `mps`, or `auto` with batch-size crossover)."""
    req = requested.lower()
    if req == "auto":
        if batch_size_hint > 0 and batch_size_hint < 8192:
            return torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def sanitize_obs(obs: np.ndarray, obs_rms: RunningMeanStd | None = None) -> np.ndarray:
    """Sanitize raw observations (and optionally apply `RunningMeanStd`)."""
    if obs_rms is not None:
        return obs_rms.normalize(obs)
    arr = np.asarray(obs, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=100.0, neginf=-100.0)
    return np.clip(arr, -100.0, 100.0).astype(np.float32, copy=False)


def compute_rewards_from_stats(
    tick_stats: np.ndarray,
    alive_before: np.ndarray,
    alive_after: np.ndarray,
    winner_ids: np.ndarray,
    reward_cfg: RewardConfig,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute single-source per-seat rewards strictly from Rust per-tick event stats.

    Parameters
    ----------
    tick_stats : (..., 6, 15) int32
    alive_before : (..., 6) bool
    alive_after : (..., 6) bool
    winner_ids : (...,) int32 (`-1` if no winner on this tick)
    reward_cfg : RewardConfig

    Returns
    -------
    total_rewards : (..., 6) float32
    components : dict[str, (..., 6) float32]
    """
    stats = np.asarray(tick_stats, dtype=np.int32)
    alive_pre = np.asarray(alive_before, dtype=bool)
    alive_post = np.asarray(alive_after, dtype=bool)
    winners = np.asarray(winner_ids, dtype=np.int32)

    shape = alive_pre.shape
    seat_ids = np.arange(shape[-1], dtype=np.int32)
    won_mask = alive_pre & (winners[..., None] == seat_ids)

    kills = stats[..., STAT_KILLS].astype(np.float32)
    self_k = stats[..., STAT_SELF_KILLS] > 0
    sd_d = (stats[..., STAT_SD_DEATHS] > 0) & (~self_k)
    haz_d = (stats[..., STAT_HAZARD_DEATHS] > 0) & (~self_k) & (~sd_d)
    died_any = (stats[..., STAT_DEATHS] > 0) | (alive_pre & (~alive_post))
    combat_d = died_any & (~self_k) & (~sd_d) & (~haz_d)

    parries = stats[..., STAT_PARRIES].astype(np.float32)
    shield_breaks = stats[..., STAT_SHIELD_BREAKS].astype(np.float32)
    pickups = stats[..., STAT_PICKUPS].astype(np.float32)
    falls_saved = stats[..., STAT_FALLS_SAVED].astype(np.float32)

    # Elimination-placement bonus: paid to surviving seats ONLY when an opponent is eliminated
    # and >= 2 players remain alive (so 1v1 win doesn't double-pay, and quiet ticks pay 0.0).
    newly_dead_count = np.sum(alive_pre & (~alive_post), axis=-1, keepdims=True).astype(np.float32)
    alive_post_count = np.sum(alive_post, axis=-1, keepdims=True)
    placement_mask = alive_post & (alive_post_count >= 2) & (newly_dead_count > 0.0)
    rew_placement = np.where(placement_mask, newly_dead_count * float(reward_cfg.placement), 0.0).astype(
        np.float32
    )

    rew_kill = (kills * float(reward_cfg.kill)).astype(np.float32)
    rew_win = (won_mask.astype(np.float32) * float(reward_cfg.win)).astype(np.float32)
    rew_self_kill = (self_k.astype(np.float32) * float(reward_cfg.self_kill)).astype(np.float32)
    rew_sd = (sd_d.astype(np.float32) * float(reward_cfg.sd_death)).astype(np.float32)
    rew_hazard = (haz_d.astype(np.float32) * float(reward_cfg.hazard_death)).astype(np.float32)
    rew_death = (combat_d.astype(np.float32) * float(reward_cfg.death)).astype(np.float32)
    rew_parry = (parries * float(reward_cfg.parry)).astype(np.float32)
    rew_shield_break = (shield_breaks * float(reward_cfg.shield_break)).astype(np.float32)
    rew_pickup = (pickups * float(reward_cfg.pickup)).astype(np.float32)
    rew_fall_save = (falls_saved * float(reward_cfg.fall_save)).astype(np.float32)
    rew_survival = (alive_post.astype(np.float32) * float(reward_cfg.survival_bonus)).astype(
        np.float32
    )

    # Zero out anything for seats that were not alive before this tick
    active_f = alive_pre.astype(np.float32)
    components = {
        "kill": rew_kill * active_f,
        "win": rew_win * active_f,
        "death": rew_death * active_f,
        "self_kill": rew_self_kill * active_f,
        "hazard": rew_hazard * active_f,
        "sd": rew_sd * active_f,
        "parry": rew_parry * active_f,
        "shield_break": rew_shield_break * active_f,
        "pickup": rew_pickup * active_f,
        "fall_save": rew_fall_save * active_f,
        "placement": rew_placement * active_f,
        "survival": rew_survival * active_f,
    }
    total = np.zeros(shape, dtype=np.float32)
    for arr in components.values():
        total += arr
    return total, components


def compute_gae_vectorized(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation over `(T, ...)` rollout buffers.

    Note on truncation: callers fold `gamma * V(final_obs)` into `rewards[t]` and set
    `dones[t] = 1.0` for truncated transitions, so GAE cleanly bootstraps `V(final_obs)`
    without leaking advantages across episode boundaries.
    """
    num_steps = rewards.shape[0]
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = np.zeros(rewards.shape[1:], dtype=np.float32)
    for t in reversed(range(num_steps)):
        next_nonterminal = 1.0 - dones[t]
        next_val = next_values if t == num_steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def _build_ppo_modules(torch: Any) -> tuple[type, type, type]:
    """Define `TanhNormal`, `ActorCritic`, and `ExportableActor` once PyTorch is imported."""
    import torch.nn.functional as F
    from torch import nn
    from torch.distributions import Bernoulli, Normal

    _LOG2 = math.log(2.0)
    _TANH_EPS = 1e-6

    class TanhNormal:
        """Squashed Gaussian distribution `y = tanh(u), u ~ Normal(loc, scale)`.

        Uses the numerically stable Jacobian log-determinant identity:
            log(1 - tanh^2(u)) = 2 * (log(2) - u - softplus(-2 * u))
        which is exact, finite for all real `u`, and preserves smooth gradients.
        """

        def __init__(self, loc: Any, scale: Any) -> None:
            self.loc = loc
            self.scale = scale
            self.base = Normal(loc, scale)

        def sample(self) -> tuple[Any, Any]:
            u = self.base.sample()
            return torch.tanh(u), u

        def rsample(self) -> tuple[Any, Any]:
            u = self.base.rsample()
            return torch.tanh(u), u

        def mode(self) -> Any:
            return torch.tanh(self.loc)

        @staticmethod
        def _log_abs_det_jacobian(u: Any) -> Any:
            return 2.0 * (_LOG2 - u - F.softplus(-2.0 * u))

        def log_prob(self, value: Any, pre_tanh: Any | None = None) -> Any:
            if pre_tanh is None:
                clamped = torch.clamp(value, -1.0 + _TANH_EPS, 1.0 - _TANH_EPS)
                u = torch.atanh(clamped)
            else:
                u = pre_tanh
            return self.base.log_prob(u) - self._log_abs_det_jacobian(u)

        def entropy(self) -> Any:
            # Unbiased reparameterized MC estimate of H(tanh(U)) = H(U) + E[log(1 - tanh^2(U))]
            u_s = self.base.rsample()
            return self.base.entropy() + self._log_abs_det_jacobian(u_s)

    def _ortho_init(layer: Any, std: float = float(np.sqrt(2.0)), bias_const: float = 0.0) -> Any:
        nn.init.orthogonal_(layer.weight, std)
        nn.init.constant_(layer.bias, bias_const)
        return layer

    class ActorCritic(nn.Module):
        """Hybrid `TanhNormal` (move_x, move_y) + `Bernoulli` (throw, dash, slash) PPO policy."""

        def __init__(
            self,
            obs_dim: int = OBS_DIM,
            hidden_size: int = 128,
            *,
            merged_dash_slash: bool = False,
        ) -> None:
            super().__init__()
            self.hidden_sizes = [hidden_size, hidden_size]
            self.merged_dash_slash = bool(merged_dash_slash)
            # Sequential layout matches `training.agents._build_torch_mlp` for `weights_only=True`.
            self.actor = nn.Sequential(
                _ortho_init(nn.Linear(obs_dim, hidden_size)),
                nn.Tanh(),
                _ortho_init(nn.Linear(hidden_size, hidden_size)),
                nn.Tanh(),
                _ortho_init(nn.Linear(hidden_size, ACTION_DIM), std=0.01),
            )
            self.move_logstd = nn.Parameter(torch.full((2,), -0.5))
            self.critic = nn.Sequential(
                _ortho_init(nn.Linear(obs_dim, hidden_size)),
                nn.Tanh(),
                _ortho_init(nn.Linear(hidden_size, hidden_size)),
                nn.Tanh(),
                _ortho_init(nn.Linear(hidden_size, 1), std=1.0),
            )

        def get_value(self, obs: Any) -> Any:
            return self.critic(obs).squeeze(-1)

        def _distributions(self, obs: Any) -> tuple[TanhNormal, Any, Any]:
            raw = self.actor(obs)
            u_mean = torch.clamp(raw[..., :2], -6.0, 6.0)
            move_std = torch.exp(torch.clamp(self.move_logstd, -3.0, 0.5)).expand_as(u_mean)
            move_dist = TanhNormal(u_mean, move_std)
            btn_logits = torch.clamp(raw[..., 2:5], -10.0, 10.0)
            btn_dist = Bernoulli(logits=btn_logits)
            return move_dist, btn_dist, btn_logits

        def act_rollout(self, obs: Any) -> tuple[Any, Any, Any, Any]:
            """Fast rollout forward pass (skips entropy calculation)."""
            move_dist, btn_dist, _ = self._distributions(obs)
            move_act, pre_tanh = move_dist.sample()
            btn_act = btn_dist.sample()
            if self.merged_dash_slash:
                btn_act = btn_act.clone()
                btn_act[..., 2] = 0.0
                btn_logp = btn_dist.log_prob(btn_act)[..., :2].sum(dim=-1)
            else:
                btn_logp = btn_dist.log_prob(btn_act).sum(dim=-1)
            move_logp = move_dist.log_prob(move_act, pre_tanh=pre_tanh).sum(dim=-1)
            action = torch.cat([move_act, btn_act], dim=-1)
            value = self.get_value(obs)
            return action, pre_tanh, move_logp + btn_logp, value

        def evaluate_actions(
            self, obs: Any, action: Any, pre_tanh: Any | None = None
        ) -> tuple[Any, Any, Any, Any, Any]:
            """Evaluate log-prob, split entropies, and value for PPO minibatch update."""
            move_dist, btn_dist, _ = self._distributions(obs)
            move_act = action[..., :2]
            btn_act = action[..., 2:5]
            move_logp = move_dist.log_prob(move_act, pre_tanh=pre_tanh).sum(dim=-1)
            btn_lp_all = btn_dist.log_prob(btn_act)
            btn_ent_all = btn_dist.entropy()
            if self.merged_dash_slash:
                btn_logp = btn_lp_all[..., :2].sum(dim=-1)
                btn_ent = btn_ent_all[..., :2].sum(dim=-1)
            else:
                btn_logp = btn_lp_all.sum(dim=-1)
                btn_ent = btn_ent_all.sum(dim=-1)
            move_ent = move_dist.entropy().sum(dim=-1)
            total_logp = move_logp + btn_logp
            total_ent = move_ent + btn_ent
            value = self.get_value(obs)
            return total_logp, move_ent, btn_ent, total_ent, value

        def get_action_and_value(
            self,
            obs: Any,
            action: Any | None = None,
            *,
            pre_tanh: Any | None = None,
            deterministic: bool = False,
            need_entropy: bool = True,
        ) -> tuple[Any, Any, Any, Any]:
            move_dist, btn_dist, btn_logits = self._distributions(obs)
            if action is None:
                if deterministic:
                    move_act = move_dist.mode()
                    pre_tanh = move_dist.loc
                    btn_act = (btn_logits > 0.0).to(obs.dtype)
                else:
                    move_act, pre_tanh = move_dist.sample()
                    btn_act = btn_dist.sample()
                if self.merged_dash_slash:
                    btn_act = btn_act.clone()
                    btn_act[..., 2] = 0.0
                action = torch.cat([move_act, btn_act], dim=-1)
            else:
                move_act = action[..., :2]
                btn_act = action[..., 2:5]

            move_logp = move_dist.log_prob(move_act, pre_tanh=pre_tanh).sum(dim=-1)
            btn_lp_all = btn_dist.log_prob(btn_act)
            if self.merged_dash_slash:
                btn_logp = btn_lp_all[..., :2].sum(dim=-1)
            else:
                btn_logp = btn_lp_all.sum(dim=-1)
            log_prob = move_logp + btn_logp

            if need_entropy:
                btn_ent_all = btn_dist.entropy()
                btn_ent = (
                    btn_ent_all[..., :2].sum(dim=-1)
                    if self.merged_dash_slash
                    else btn_ent_all.sum(dim=-1)
                )
                entropy = move_dist.entropy().sum(dim=-1) + btn_ent
            else:
                entropy = torch.zeros_like(log_prob)
            value = self.get_value(obs)
            return action, log_prob, entropy, value

    class ExportableActor(nn.Module):
        """Deterministic CPU/ONNX wrapper outputting valid `float32(1, 5)` actions."""

        def __init__(
            self,
            actor: Any,
            obs_mean: np.ndarray | None = None,
            obs_var: np.ndarray | None = None,
        ) -> None:
            super().__init__()
            self.actor = copy.deepcopy(actor).to("cpu").eval()
            self.has_obs_rms = obs_mean is not None and obs_var is not None
            if self.has_obs_rms:
                mean_t = torch.tensor(obs_mean, dtype=torch.float32)
                inv_std_t = torch.tensor(
                    1.0 / np.sqrt(np.maximum(obs_var, 1e-8)), dtype=torch.float32
                )
                self.register_buffer("obs_mean", mean_t)
                self.register_buffer("obs_inv_std", inv_std_t)

        def forward(self, obs: Any) -> Any:
            x = torch.clamp(obs, -100.0, 100.0)
            if self.has_obs_rms:
                x = torch.clamp((x - self.obs_mean) * self.obs_inv_std, -10.0, 10.0)
            raw = self.actor(x)
            move = torch.tanh(raw[..., :2])
            btns = (raw[..., 2:5] > 0.0).to(raw.dtype)
            return torch.cat([move, btns], dim=-1)

    return TanhNormal, ActorCritic, ExportableActor


class SnapshotPolicy:
    """Fast pure-NumPy batched snapshot policy for self-play league opponents & eval."""

    def __init__(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        obs_mean: np.ndarray | None = None,
        obs_inv_std: np.ndarray | None = None,
        *,
        merged_dash_slash: bool = False,
    ) -> None:
        self._weights = weights
        self._biases = biases
        self._obs_mean = obs_mean
        self._obs_inv_std = obs_inv_std
        self._merged_dash_slash = bool(merged_dash_slash)

    @classmethod
    def from_actor(
        cls,
        actor: Any,
        obs_rms: RunningMeanStd | None = None,
        *,
        merged_dash_slash: bool = False,
    ) -> SnapshotPolicy:
        weights: list[np.ndarray] = []
        biases: list[np.ndarray] = []
        for module in actor:
            if hasattr(module, "weight") and hasattr(module, "bias"):
                weights.append(module.weight.detach().cpu().numpy().T.astype(np.float32, copy=True))
                biases.append(module.bias.detach().cpu().numpy().astype(np.float32, copy=True))
        obs_mean = obs_rms.mean.astype(np.float32, copy=True) if obs_rms is not None else None
        obs_inv_std = (
            (1.0 / np.sqrt(np.maximum(obs_rms.var, 1e-8))).astype(np.float32, copy=True)
            if obs_rms is not None
            else None
        )
        return cls(
            weights, biases, obs_mean, obs_inv_std, merged_dash_slash=merged_dash_slash
        )

    def reset(self) -> None:
        pass

    def act_batch(
        self,
        obs_batch: np.ndarray,
        *,
        rng: np.random.Generator | None = None,
        noise_std: float = 0.0,
        btn_temp: float = 0.0,
    ) -> np.ndarray:
        """Compute `(B, 5) float32` actions; deterministic when `noise_std=0, btn_temp=0`."""
        x = np.asarray(obs_batch, dtype=np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=100.0, neginf=-100.0)
        x = np.clip(x, -100.0, 100.0)
        if self._obs_mean is not None and self._obs_inv_std is not None:
            x = np.clip((x - self._obs_mean) * self._obs_inv_std, -10.0, 10.0)
        for idx, (w, b) in enumerate(zip(self._weights, self._biases, strict=True)):
            x = x @ w + b
            if idx < len(self._weights) - 1:
                x = np.tanh(x)
        move_raw = x[..., :2]
        btn_logits = x[..., 2:5]
        if rng is not None and noise_std > 0.0:
            move_raw = move_raw + rng.normal(0.0, noise_std, size=move_raw.shape).astype(np.float32)
        move = np.tanh(move_raw)
        if rng is not None and btn_temp > 0.0:
            scaled = np.clip(btn_logits / max(btn_temp, 1e-4), -20.0, 20.0)
            probs = 1.0 / (1.0 + np.exp(-scaled))
            btns = (rng.random(size=btn_logits.shape) < probs).astype(np.float32)
        else:
            btns = (btn_logits > 0.0).astype(np.float32)
        if self._merged_dash_slash:
            btns[..., 2] = 0.0
        out = np.concatenate([move, btns], axis=-1).astype(np.float32, copy=False)
        return np.clip(out, ACTION_LOW, ACTION_HIGH)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.act_batch(np.asarray(obs, dtype=np.float32).reshape(1, self._weights[0].shape[0]))[0]


@dataclass
class LeagueEntry:
    entry_id: int
    step: int
    policy: SnapshotPolicy
    win_rate_ema: float = 0.5
    games: int = 0
    is_milestone: bool = False


class PFSPLeague:
    """Prioritized Fictitious Self-Play league with permanent milestone anchors."""

    def __init__(self, max_pool_size: int = 50, pfsp_p: float = 2.0) -> None:
        self.max_pool_size = max(1, int(max_pool_size))
        self.pfsp_p = float(pfsp_p)
        self.entries: list[LeagueEntry] = []
        self._by_id: dict[int, LeagueEntry] = {}
        self._next_id = 1

    def __len__(self) -> int:
        return len(self.entries)

    def add_snapshot(
        self, policy: SnapshotPolicy, step: int, *, is_milestone: bool = False
    ) -> LeagueEntry:
        entry = LeagueEntry(
            entry_id=self._next_id,
            step=int(step),
            policy=policy,
            win_rate_ema=0.5,
            games=0,
            is_milestone=bool(is_milestone),
        )
        self._next_id += 1
        self.entries.append(entry)
        self._by_id[entry.entry_id] = entry

        if len(self.entries) > self.max_pool_size:
            evict_idx = None
            for i, e in enumerate(self.entries):
                if not e.is_milestone:
                    evict_idx = i
                    break
            if evict_idx is None:
                evict_idx = 0
            removed = self.entries.pop(evict_idx)
            self._by_id.pop(removed.entry_id, None)
        return entry

    def get(self, entry_id: int) -> LeagueEntry | None:
        return self._by_id.get(entry_id)

    def milestones(self, limit: int = 2) -> list[LeagueEntry]:
        ms = [e for e in self.entries if e.is_milestone]
        return ms[-limit:] if ms else []

    def sample_id(self, rng: np.random.Generator) -> int:
        if not self.entries:
            return -1
        # Hardest / balanced opponents get highest weight: (1 - win_rate)^p
        wrs = np.array(
            [float(np.clip(e.win_rate_ema, 0.05, 0.95)) for e in self.entries], dtype=np.float64
        )
        weights = np.power(1.0 - wrs, self.pfsp_p)
        total = float(weights.sum())
        probs = weights / total if total > 0.0 else np.full(len(self.entries), 1.0 / len(self.entries))
        idx = int(rng.choice(len(self.entries), p=probs))
        return self.entries[idx].entry_id

    def record_outcome(self, entry_id: int, learner_won: bool, alpha: float = 0.05) -> None:
        entry = self._by_id.get(entry_id)
        if entry is None:
            return
        entry.games += 1
        target = 1.0 if learner_won else 0.0
        entry.win_rate_ema = (1.0 - alpha) * entry.win_rate_ema + alpha * target


@dataclass(frozen=True)
class CurriculumStage:
    stage_id: int
    name: str
    active_players: int
    powerups_enabled: bool
    arena_indices: tuple[int, ...]
    self_play_prob: float


class CurriculumScheduler:
    """Progressive 3-stage curriculum (or fixed stage when `enabled=False`)."""

    def __init__(
        self,
        arena_ids: list[str],
        *,
        enabled: bool,
        default_active_players: int,
        default_powerups: bool,
        self_play_prob: float,
    ) -> None:
        self.enabled = bool(enabled)
        all_indices = tuple(range(len(arena_ids)))
        clean_indices = tuple(
            i for i, aid in enumerate(arena_ids) if aid not in DYNAMIC_GIMMICK_ARENAS
        )
        if not clean_indices:
            clean_indices = all_indices

        stage1_pref = tuple(
            i for i, aid in enumerate(arena_ids) if aid in STAGE1_PREFERRED_ARENAS
        )
        stage1_indices = stage1_pref if stage1_pref else clean_indices[: min(12, len(clean_indices))]

        self._fixed_stage = CurriculumStage(
            stage_id=0,
            name="fixed",
            active_players=max(2, min(NUM_PLAYERS, int(default_active_players))),
            powerups_enabled=bool(default_powerups),
            arena_indices=all_indices,
            self_play_prob=float(self_play_prob),
        )
        self._stages = (
            CurriculumStage(
                stage_id=1,
                name="stage1_2p_clean",
                active_players=2,
                powerups_enabled=False,
                arena_indices=stage1_indices,
                self_play_prob=min(float(self_play_prob), 0.45),
            ),
            CurriculumStage(
                stage_id=2,
                name="stage2_4p_powerups",
                active_players=4,
                powerups_enabled=True,
                arena_indices=clean_indices,
                self_play_prob=float(self_play_prob),
            ),
            CurriculumStage(
                stage_id=3,
                name="stage3_6p_ffa",
                active_players=6,
                powerups_enabled=True,
                arena_indices=all_indices,
                self_play_prob=float(self_play_prob),
            ),
        )

    def stage_for_progress(self, progress: float) -> CurriculumStage:
        if not self.enabled:
            return self._fixed_stage
        if progress < 0.25:
            return self._stages[0]
        if progress < 0.55:
            return self._stages[1]
        return self._stages[2]


def save_checkpoints(
    *,
    torch: Any,
    model: Any,
    exportable_cls: type,
    obs_rms: RunningMeanStd | None,
    cfg: PPOConfig,
    reward_cfg: RewardConfig,
    out_dir: Path,
    stem: str,
    step: int,
    export_onnx: bool,
) -> dict[str, str]:
    """Save CPU-safe `.pt` (`weights_only=True`), pure-NumPy `.npz`, and optional `.onnx`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    actor_cpu_sd = {k: v.detach().cpu().clone() for k, v in model.actor.state_dict().items()}
    pt_path = out_dir / f"{stem}.pt"
    payload: dict[str, Any] = {
        "format": "bfu_ppo_v1",
        "obs_dim": OBS_DIM_V3 if cfg.week1 else OBS_DIM,
        "obs_version": 3 if cfg.week1 else 1,
        "action_dim": ACTION_DIM,
        "hidden_sizes": list(model.hidden_sizes),
        "activation": "tanh",
        "actor_state_dict": actor_cpu_sd,
        "step": int(step),
        "train_config": asdict(cfg),
        "reward_config": asdict(reward_cfg),
    }
    if obs_rms is not None:
        # Store as torch.Tensor so `torch.load(..., weights_only=True)` succeeds cleanly
        payload["obs_mean"] = torch.from_numpy(obs_rms.mean.astype(np.float32).copy())
        payload["obs_var"] = torch.from_numpy(obs_rms.var.astype(np.float32).copy())
    torch.save(payload, pt_path)
    saved["pt"] = str(pt_path)

    npz_path = out_dir / f"{stem}.npz"
    npz_arrays: dict[str, np.ndarray] = {}
    linear_idx = 0
    for module in model.actor:
        if hasattr(module, "weight") and hasattr(module, "bias"):
            npz_arrays[f"w{linear_idx}"] = module.weight.detach().cpu().numpy().T.astype(np.float32)
            npz_arrays[f"b{linear_idx}"] = module.bias.detach().cpu().numpy().astype(np.float32)
            linear_idx += 1
    if obs_rms is not None:
        npz_arrays["obs_mean"] = obs_rms.mean.astype(np.float32)
        npz_arrays["obs_var"] = obs_rms.var.astype(np.float32)
    npz_arrays["obs_version"] = np.array(payload["obs_version"])
    np.savez(npz_path, **npz_arrays)
    saved["npz"] = str(npz_path)

    if export_onnx:
        onnx_path = out_dir / f"{stem}.onnx"
        wrapper = exportable_cls(
            model.actor,
            obs_mean=obs_rms.mean if obs_rms is not None else None,
            obs_var=obs_rms.var if obs_rms is not None else None,
        )
        dummy = torch.zeros(1, payload["obs_dim"], dtype=torch.float32)
        torch.onnx.export(
            wrapper,
            dummy,
            str(onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["obs"],
            output_names=["action"],
        )
        saved["onnx"] = str(onnx_path)

    return saved


class HeldOutEvaluator:
    """Periodic deterministic fixed-seed evaluator for selecting `policy_best`."""

    def __init__(
        self,
        constants_json: str,
        arena_jsons: list[str],
        arena_ids: list[str],
        *,
        eval_episodes: int = 12,
        active_players: int = 6,
        powerups_enabled: bool = True,
        merged_dash_slash: bool = False,
        base_seed: int = 900_000,
        week1: bool = False,
    ) -> None:
        self.week1 = week1
        self.eval_episodes = 12 if week1 else max(1, int(eval_episodes))
        self.active_players = max(2, min(NUM_PLAYERS, int(active_players)))
        self.powerups_enabled = bool(powerups_enabled)
        self.merged_dash_slash = bool(merged_dash_slash)
        self.base_seed = int(base_seed)

        pref_idx = [i for i, aid in enumerate(arena_ids) if aid in EVAL_PREFERRED_ARENAS]
        if week1:
            pref_idx = [arena_ids.index(a) for a in ("rooms", "enclosed", "maze")]
        if not pref_idx:
            pref_idx = list(range(min(6, len(arena_ids))))
        self._eval_arena_jsons = [arena_jsons[i] for i in pref_idx]
        self._eval_arena_ids = [arena_ids[i] for i in pref_idx]
        self._constants_json = constants_json
        self._vec: Any | None = None

        try:
            from bfu_sim import VecSimCore

            self._vec = VecSimCore(
                constants_json,
                self._eval_arena_jsons,
                self.eval_episodes,
                seed=self.base_seed,
                active_players=self.active_players,
                powerups_enabled=self.powerups_enabled,
                merged_dash_slash=self.merged_dash_slash,
                auto_reset=False,
                obs_version=3 if week1 else 1,
            )
        except Exception:
            if week1:
                raise
            self._vec = None

    def evaluate(
        self,
        candidate: SnapshotPolicy,
        milestones: list[LeagueEntry] | None = None,
    ) -> dict[str, float]:
        """Run fixed-seed deterministic matches; return tournament metrics."""
        if self._vec is not None:
            return self._evaluate_vec(candidate, milestones or [])
        return self._evaluate_single(candidate, milestones or [])

    def _evaluate_vec(
        self, candidate: SnapshotPolicy, milestones: list[LeagueEntry]
    ) -> dict[str, float]:
        vec = self._vec
        n = self.eval_episodes
        n_arenas = len(self._eval_arena_ids)
        seeds = [self.base_seed + i * 1009 for i in range(n)]
        arena_indices = [i % n_arenas for i in range(n)]
        if self.week1:
            seeds = [self.base_seed + i // 2 for i in range(n)]
            arena_indices = [i // 4 for i in range(n)]
        vec.reset_all(
            seeds=seeds,
            arena_indices=arena_indices,
            active_players=self.active_players,
            powerups_enabled=self.powerups_enabled,
            merged_dash_slash=self.merged_dash_slash,
        )

        # Week 1 uses fixed opponents across checkpoints. PFSP is for training.
        # Assign candidate seat deterministically (rotated across seats 0..active_players-1)
        cand_seats = np.array([i % self.active_players for i in range(n)], dtype=np.int32)
        bot_types = np.zeros((n, NUM_PLAYERS), dtype=np.int32)
        snap_assign: dict[tuple[int, int], SnapshotPolicy] = {}
        fixed_bots = (BOT_CHASER, BOT_SPAMMER, BOT_RANDOM)

        for i in range(n):
            c_seat = int(cand_seats[i])
            opp_slot = 0
            for s in range(self.active_players):
                if s == c_seat:
                    bot_types[i, s] = BOT_NONE
                elif not self.week1 and milestones and opp_slot < len(milestones):
                    bot_types[i, s] = BOT_NONE
                    snap_assign[(i, s)] = milestones[opp_slot].policy
                    opp_slot += 1
                else:
                    bot_types[i, s] = fixed_bots[((i // 2 if self.week1 else i) + opp_slot) % len(fixed_bots)]
                    opp_slot += 1

        vec.set_bot_types(bot_types)
        obs = vec.get_observations()
        finished = np.zeros(n, dtype=bool)
        ep_ticks = np.zeros(n, dtype=np.int32)
        cand_kills = np.zeros(n, dtype=np.int32)
        cand_wins = np.zeros(n, dtype=np.int32)
        draws = 0
        actions = np.zeros((n, NUM_PLAYERS, ACTION_DIM), dtype=np.float32)

        for _ in range(4600):
            if bool(np.all(finished)):
                break
            actions.fill(0.0)
            run_idx = np.flatnonzero(~finished)
            cand_obs = obs[run_idx, cand_seats[run_idx]]
            actions[run_idx, cand_seats[run_idx]] = candidate.act_batch(cand_obs)

            if snap_assign:
                for (ei, si), pol in snap_assign.items():
                    if not finished[ei]:
                        actions[ei, si] = pol.act(obs[ei, si])

            obs, _rew, _alive, terminated, truncated, winner_ids, tick_stats, _fobs = vec.step(
                actions
            )
            ep_ticks[run_idx] += 1
            cand_kills[run_idx] += tick_stats[run_idx, cand_seats[run_idx], STAT_KILLS]

            just_done = (~finished) & (terminated | truncated)
            if bool(np.any(just_done)):
                won = just_done & (winner_ids == cand_seats)
                cand_wins[won] = 1
                draws += int(np.count_nonzero(just_done & (winner_ids < 0)))
                finished |= just_done

        wins_f = float(np.sum(cand_wins))
        kills_f = float(np.sum(cand_kills))
        win_rate = wins_f / float(n)
        kills_per_ep = kills_f / float(n)
        if self.week1 and not np.all(finished):
            raise RuntimeError("Unfinished Week 1 evaluation")
        # Select checkpoints by game score, never by kills.
        tournament_pts = wins_f + 0.5 * draws if self.week1 else 3.0 * win_rate + kills_per_ep
        return {
            "eval_win_rate": win_rate,
            "eval_kills": kills_per_ep,
            "eval_tournament_pts": tournament_pts,
            "eval_ep_len": float(np.mean(ep_ticks)),
        }

    def _evaluate_single(
        self, candidate: SnapshotPolicy, milestones: list[LeagueEntry]
    ) -> dict[str, float]:
        from bfu_sim import bots as bfu_bots
        from bfu_sim.env import BoomerangFuEnv

        env = BoomerangFuEnv(
            arena_id=self._eval_arena_ids[0],
            record_replay=False,
            active_players=self.active_players,
            powerups_enabled=self.powerups_enabled,
            merged_dash_slash=self.merged_dash_slash,
        )
        bot_factories = (bfu_bots.ChaserBot, bfu_bots.BoomerangSpammerBot, bfu_bots.RandomBot)
        total_wins = 0
        total_kills = 0
        total_ticks = 0
        try:
            for ep in range(self.eval_episodes):
                aid = self._eval_arena_ids[ep % len(self._eval_arena_ids)]
                seed = self.base_seed + ep * 1009
                observations, _ = env.reset(
                    seed=seed,
                    options={
                        "arena_id": aid,
                        "active_players": self.active_players,
                        "powerups_enabled": self.powerups_enabled,
                        "merged_dash_slash": self.merged_dash_slash,
                    },
                )
                c_seat = ep % self.active_players
                c_name = f"player_{c_seat}"
                opponents: dict[str, Any] = {}
                opp_slot = 0
                for s in range(self.active_players):
                    if s == c_seat:
                        continue
                    if milestones and opp_slot < len(milestones):
                        opponents[f"player_{s}"] = milestones[opp_slot].policy
                    else:
                        cls = bot_factories[(ep + opp_slot) % len(bot_factories)]
                        opponents[f"player_{s}"] = cls(seed=seed + 31 * (s + 1))
                    opp_slot += 1

                ticks = 0
                while env.agents and ticks < 4600:
                    actions = {}
                    for a in env.agents:
                        if a == c_name:
                            actions[a] = candidate.act(observations[a])
                        else:
                            actions[a] = opponents[a].act(observations[a])
                    observations, _r, terms, truncs, infos = env.step(actions)
                    ticks += 1
                    c_info = infos.get(c_name, {})
                    ts = c_info.get("tick_stats")
                    if ts is not None:
                        total_kills += int(ts[STAT_KILLS])
                    if c_info.get("winner_id") == c_seat:
                        total_wins += 1
                    if all(
                        terms.get(f"player_{i}", False) or truncs.get(f"player_{i}", False)
                        for i in range(self.active_players)
                    ):
                        break
                total_ticks += ticks
        finally:
            env.close()

        n = float(self.eval_episodes)
        win_rate = total_wins / n
        kills_per_ep = total_kills / n
        return {
            "eval_win_rate": win_rate,
            "eval_kills": kills_per_ep,
            "eval_tournament_pts": 3.0 * win_rate + 1.0 * kills_per_ep,
            "eval_ep_len": total_ticks / n,
        }


def _assign_env_seats(
    *,
    env_idx: int,
    active_players: int,
    learner_seats_per_env: int,
    self_play_prob: float,
    league: PFSPLeague,
    rng: np.random.Generator,
    seat_roles: np.ndarray,
    seat_snap_ids: np.ndarray,
    bot_types: np.ndarray,
) -> None:
    """Assign learner, PFSP snapshot, and Rust bot roles for one environment episode."""
    seat_roles[env_idx, :] = ROLE_INACTIVE
    seat_snap_ids[env_idx, :] = -1
    bot_types[env_idx, :] = BOT_NONE

    # Choose how many learner seats play in this env (1..active_players)
    if active_players <= 2:
        # In 2p, alternate 1 learner vs opponent and 2 learners (mirror self-play)
        n_learners = 2 if (rng.random() < 0.5 and learner_seats_per_env >= 2) else 1
    else:
        n_learners = max(1, min(active_players, learner_seats_per_env))

    perm = rng.permutation(active_players)
    learner_seats = perm[:n_learners]
    opp_seats = perm[n_learners:]

    for s in learner_seats:
        seat_roles[env_idx, int(s)] = ROLE_LEARNER
        bot_types[env_idx, int(s)] = BOT_NONE

    for s in opp_seats:
        si = int(s)
        if len(league) > 0 and rng.random() < self_play_prob:
            seat_roles[env_idx, si] = ROLE_SNAPSHOT
            seat_snap_ids[env_idx, si] = league.sample_id(rng)
            bot_types[env_idx, si] = BOT_NONE
        else:
            seat_roles[env_idx, si] = ROLE_BOT
            # Weighted toward stronger bots (Chaser & Spammer) while keeping Random anchor
            r = float(rng.random())
            if r < 0.45:
                bot_types[env_idx, si] = BOT_CHASER
            elif r < 0.85:
                bot_types[env_idx, si] = BOT_SPAMMER
            else:
                bot_types[env_idx, si] = BOT_RANDOM


def _compute_lr(cfg: PPOConfig, progress: float) -> float:
    sched = cfg.lr_schedule.lower()
    if sched == "none":
        return cfg.learning_rate
    p = min(1.0, max(0.0, float(progress)))
    min_lr = cfg.learning_rate * cfg.min_lr_ratio
    if sched == "linear":
        return min_lr + (cfg.learning_rate - min_lr) * (1.0 - p)
    # Default: cosine decay
    return min_lr + 0.5 * (cfg.learning_rate - min_lr) * (1.0 + math.cos(math.pi * p))


def _compute_ent_coef(cfg: PPOConfig, progress: float) -> float:
    p = min(1.0, max(0.0, float(progress)))
    return cfg.ent_coef_start + (cfg.ent_coef_end - cfg.ent_coef_start) * p


def _train_single_env_fallback(
    cfg: PPOConfig,
    reward_cfg: RewardConfig,
    torch: Any,
    actor_critic_cls: type,
    exportable_cls: type,
    arenas: list[str],
    out_dir: Path,
) -> dict[str, Any]:
    """Single-env `BoomerangFuEnv` fallback when `VecSimCore` is disabled or unavailable."""
    from torch import nn, optim
    from bfu_sim import bots as bfu_bots
    from bfu_sim.env import BoomerangFuEnv

    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    rollout_device = resolve_device(torch, cfg.rollout_device)
    update_device = resolve_device(torch, cfg.update_device, batch_size_hint=cfg.num_steps)

    model = actor_critic_cls(
        obs_dim=OBS_DIM,
        hidden_size=cfg.hidden_size,
        merged_dash_slash=cfg.merged_dash_slash,
    ).to(update_device)
    rollout_model = (
        model
        if rollout_device == update_device
        else copy.deepcopy(model).to(rollout_device).eval()
    )
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    obs_rms = RunningMeanStd((OBS_DIM,)) if cfg.normalize_obs else None
    ret_norm = (
        ReturnNormalizer((1,), gamma=cfg.gamma) if cfg.normalize_returns else None
    )

    constants_json, arena_jsons, arena_ids = load_sim_assets(arenas)
    evaluator = HeldOutEvaluator(
        constants_json,
        arena_jsons,
        arena_ids,
        eval_episodes=cfg.eval_episodes,
        active_players=cfg.active_players if not cfg.curriculum else 6,
        powerups_enabled=cfg.powerups_enabled if not cfg.curriculum else True,
        merged_dash_slash=cfg.merged_dash_slash,
    )
    league = PFSPLeague(max_pool_size=cfg.max_pool_size, pfsp_p=cfg.pfsp_p)
    curriculum = CurriculumScheduler(
        arena_ids,
        enabled=cfg.curriculum,
        default_active_players=cfg.active_players,
        default_powerups=cfg.powerups_enabled,
        self_play_prob=cfg.self_play_prob,
    )

    env = BoomerangFuEnv(
        arena_id=arena_ids[0],
        record_replay=False,
        active_players=cfg.active_players,
        powerups_enabled=cfg.powerups_enabled,
        merged_dash_slash=cfg.merged_dash_slash,
    )
    bot_factories = (bfu_bots.ChaserBot, bfu_bots.BoomerangSpammerBot, bfu_bots.RandomBot)

    obs_buf = np.zeros((cfg.num_steps, OBS_DIM), dtype=np.float32)
    act_buf = np.zeros((cfg.num_steps, ACTION_DIM), dtype=np.float32)
    pre_tanh_buf = np.zeros((cfg.num_steps, 2), dtype=np.float32)
    logp_buf = np.zeros(cfg.num_steps, dtype=np.float32)
    rew_buf = np.zeros(cfg.num_steps, dtype=np.float32)
    done_buf = np.zeros(cfg.num_steps, dtype=np.float32)
    val_buf = np.zeros(cfg.num_steps, dtype=np.float32)

    def _reset_episode(ep_idx: int, stage: CurriculumStage) -> tuple[int, dict[str, Any], dict[str, np.ndarray]]:
        aid = arena_ids[int(rng.choice(stage.arena_indices))]
        seed = cfg.seed + ep_idx * 97
        observations, _ = env.reset(
            seed=seed,
            options={
                "arena_id": aid,
                "active_players": stage.active_players,
                "powerups_enabled": stage.powerups_enabled,
                "merged_dash_slash": cfg.merged_dash_slash,
            },
        )
        learner_idx = int(rng.integers(0, stage.active_players))
        opps: dict[str, Any] = {}
        for i in range(stage.active_players):
            if i == learner_idx:
                continue
            if len(league) > 0 and rng.random() < stage.self_play_prob:
                entry = league.get(league.sample_id(rng))
                opps[f"player_{i}"] = entry.policy if entry is not None else bot_factories[0](seed=seed + i)
            else:
                cls = bot_factories[int(rng.integers(0, len(bot_factories)))]
                opps[f"player_{i}"] = cls(seed=seed + 31 * (i + 1))
        return learner_idx, opps, observations

    num_updates = max(1, cfg.total_timesteps // max(1, cfg.num_steps))
    stage = curriculum.stage_for_progress(0.0)
    episode_idx = 0
    learner_idx, opponents, observations = _reset_episode(episode_idx, stage)
    learner_name = f"player_{learner_idx}"
    ep_return = 0.0
    ep_kills = 0
    ep_ticks = 0
    global_step = 0
    best_eval_pts = -float("inf")
    metrics_path = out_dir / "metrics.jsonl"
    start_time = time.perf_counter()

    for update in range(1, num_updates + 1):
        progress = min(1.0, float(global_step) / float(max(1, cfg.total_timesteps)))
        stage = curriculum.stage_for_progress(progress)
        lr = _compute_lr(cfg, progress)
        ent_coef = _compute_ent_coef(cfg, progress)
        optimizer.param_groups[0]["lr"] = lr

        if rollout_model is not model:
            rollout_model.load_state_dict(model.state_dict())
        rollout_model.eval()

        ep_returns_upd: list[float] = []
        ep_lens_upd: list[int] = []
        ep_kills_upd: list[int] = []
        ep_wins_upd: list[int] = []
        comp_totals = {k: 0.0 for k in ("kill", "win", "death", "self_kill", "hazard", "sd", "parry", "shield_break", "pickup", "fall_save", "placement")}
        t_collect0 = time.perf_counter()

        for step_idx in range(cfg.num_steps):
            raw_obs = np.asarray(observations[learner_name], dtype=np.float32).reshape(OBS_DIM)
            if obs_rms is not None:
                obs_rms.update(raw_obs)
            norm_obs = sanitize_obs(raw_obs, obs_rms)
            obs_buf[step_idx] = norm_obs

            with torch.inference_mode():
                obs_t = torch.from_numpy(norm_obs).unsqueeze(0).to(rollout_device)
                act_t, pt_t, logp_t, val_t = rollout_model.act_rollout(obs_t)

            learner_act = np.clip(act_t.squeeze(0).cpu().numpy(), ACTION_LOW, ACTION_HIGH).astype(np.float32)
            act_buf[step_idx] = learner_act
            pre_tanh_buf[step_idx] = pt_t.squeeze(0).cpu().numpy().astype(np.float32)
            logp_buf[step_idx] = float(logp_t.item())
            val_buf[step_idx] = float(val_t.item())

            actions = {}
            for a in env.agents:
                if a == learner_name:
                    actions[a] = learner_act
                else:
                    actions[a] = opponents[a].act(np.asarray(observations[a], dtype=np.float32))

            alive_before = np.zeros((1, NUM_PLAYERS), dtype=bool)
            for a in env.agents:
                alive_before[0, int(a.split("_")[1])] = True

            next_obs, _rewards, terms, truncs, infos = env.step(actions)
            ep_ticks += 1
            global_step += 1

            alive_after = np.zeros((1, NUM_PLAYERS), dtype=bool)
            tick_stats_arr = np.zeros((1, NUM_PLAYERS, TICK_STATS_DIM), dtype=np.int32)
            winner_id = -1
            for a, info in infos.items():
                idx = int(a.split("_")[1])
                alive_after[0, idx] = bool(info.get("alive", False))
                ts = info.get("tick_stats")
                if ts is not None:
                    tick_stats_arr[0, idx] = np.asarray(ts, dtype=np.int32)
                if info.get("winner_id") is not None:
                    winner_id = int(info["winner_id"])

            raw_r_all, comps = compute_rewards_from_stats(
                tick_stats_arr, alive_before, alive_after, np.array([winner_id], dtype=np.int32), reward_cfg
            )
            raw_r = float(raw_r_all[0, learner_idx])
            ep_return += raw_r
            ep_kills += int(tick_stats_arr[0, learner_idx, STAT_KILLS])
            for k in comp_totals:
                comp_totals[k] += float(comps[k][0, learner_idx])

            seat_term = bool(terms.get(learner_name, False)) or (not bool(alive_after[0, learner_idx]))
            seat_trunc = bool(truncs.get(learner_name, False)) and (not seat_term)
            seat_done = seat_term or seat_trunc

            if ret_norm is not None:
                scaled_r = float(
                    ret_norm.scale_and_update(
                        np.array([raw_r], dtype=np.float32),
                        np.array([seat_done], dtype=bool),
                        np.array([True], dtype=bool),
                    )[0]
                )
            else:
                scaled_r = raw_r

            if seat_trunc:
                f_raw = np.asarray(next_obs[learner_name], dtype=np.float32).reshape(OBS_DIM)
                f_norm = sanitize_obs(f_raw, obs_rms)
                with torch.inference_mode():
                    v_final = float(
                        rollout_model.get_value(torch.from_numpy(f_norm).unsqueeze(0).to(rollout_device)).item()
                    )
                scaled_r += cfg.gamma * v_final

            rew_buf[step_idx] = scaled_r
            done_buf[step_idx] = 1.0 if seat_done else 0.0
            observations = next_obs

            if seat_done:
                ep_returns_upd.append(ep_return)
                ep_lens_upd.append(ep_ticks)
                ep_kills_upd.append(ep_kills)
                ep_wins_upd.append(1 if winner_id == learner_idx else 0)
                episode_idx += 1
                learner_idx, opponents, observations = _reset_episode(episode_idx, stage)
                learner_name = f"player_{learner_idx}"
                ep_return = 0.0
                ep_kills = 0
                ep_ticks = 0

        collect_s = time.perf_counter() - t_collect0

        with torch.inference_mode():
            n_raw = np.asarray(observations[learner_name], dtype=np.float32).reshape(OBS_DIM)
            n_norm = sanitize_obs(n_raw, obs_rms)
            next_val = np.array(
                float(rollout_model.get_value(torch.from_numpy(n_norm).unsqueeze(0).to(rollout_device)).item()),
                dtype=np.float32,
            )

        advantages, returns = compute_gae_vectorized(
            rew_buf, val_buf, done_buf, next_val, cfg.gamma, cfg.gae_lambda
        )

        t_upd0 = time.perf_counter()
        ppo_stats = _run_ppo_update(
            torch=torch,
            model=model,
            optimizer=optimizer,
            update_device=update_device,
            cfg=cfg,
            ent_coef=ent_coef,
            b_obs_np=obs_buf,
            b_act_np=act_buf,
            b_pre_tanh_np=pre_tanh_buf,
            b_logp_np=logp_buf,
            b_val_np=val_buf,
            b_adv_np=advantages,
            b_ret_np=returns,
        )
        update_s = time.perf_counter() - t_upd0

        if update % max(1, cfg.snapshot_interval) == 0:
            snap = SnapshotPolicy.from_actor(
                model.actor, obs_rms, merged_dash_slash=cfg.merged_dash_slash
            )
            is_ms = update % max(1, cfg.snapshot_interval * 5) == 0
            league.add_snapshot(snap, global_step, is_milestone=is_ms)

        eval_metrics: dict[str, float] = {}
        eval_s = 0.0
        if update % max(1, cfg.eval_interval) == 0 or update == num_updates:
            t_ev0 = time.perf_counter()
            cand = SnapshotPolicy.from_actor(
                model.actor, obs_rms, merged_dash_slash=cfg.merged_dash_slash
            )
            eval_metrics = evaluator.evaluate(cand, league.milestones(limit=2))
            eval_s = time.perf_counter() - t_ev0
            pts = eval_metrics["eval_tournament_pts"]
            if pts >= best_eval_pts:
                best_eval_pts = pts
                save_checkpoints(
                    torch=torch,
                    model=model,
                    exportable_cls=exportable_cls,
                    obs_rms=obs_rms,
                    cfg=cfg,
                    reward_cfg=reward_cfg,
                    out_dir=out_dir,
                    stem="policy_best",
                    step=global_step,
                    export_onnx=cfg.export_onnx,
                )
            eval_metrics["eval_best"] = best_eval_pts

        elapsed = max(1e-6, time.perf_counter() - start_time)
        record: dict[str, Any] = {
            "update": update,
            "step": global_step,
            "stage": stage.stage_id,
            "lr": lr,
            "ent_coef": ent_coef,
            "sps": global_step / elapsed,
            "env_sps": global_step / elapsed,
            "collect_s": collect_s,
            "sim_s": 0.0,
            "infer_s": 0.0,
            "update_s": update_s,
            "eval_s": eval_s,
            "ep_len_mean": float(np.mean(ep_lens_upd)) if ep_lens_upd else 0.0,
            "ep_return_mean": float(np.mean(ep_returns_upd)) if ep_returns_upd else 0.0,
            "kills_per_ep": float(np.mean(ep_kills_upd)) if ep_kills_upd else 0.0,
            "win_rate": float(np.mean(ep_wins_upd)) if ep_wins_upd else 0.0,
            "pool_size": len(league),
            **{f"rew_{k}": v for k, v in comp_totals.items()},
            "rew_total": sum(comp_totals.values()),
            **ppo_stats,
            **eval_metrics,
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    env.close()
    final_artifacts = save_checkpoints(
        torch=torch,
        model=model,
        exportable_cls=exportable_cls,
        obs_rms=obs_rms,
        cfg=cfg,
        reward_cfg=reward_cfg,
        out_dir=out_dir,
        stem="policy_latest",
        step=global_step,
        export_onnx=cfg.export_onnx,
    )
    summary = {
        "total_steps": global_step,
        "episodes_completed": episode_idx,
        "elapsed_seconds": round(time.perf_counter() - start_time, 2),
        "best_eval_tournament_pts": round(best_eval_pts, 4),
        "artifacts": final_artifacts,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _run_ppo_update(
    *,
    torch: Any,
    model: Any,
    optimizer: Any,
    update_device: Any,
    cfg: PPOConfig,
    ent_coef: float,
    b_obs_np: np.ndarray,
    b_act_np: np.ndarray,
    b_pre_tanh_np: np.ndarray,
    b_logp_np: np.ndarray,
    b_val_np: np.ndarray,
    b_adv_np: np.ndarray,
    b_ret_np: np.ndarray,
) -> dict[str, float]:
    """Run clipped PPO minibatch updates with deferred GPU syncs & KL early stopping."""
    from torch import nn

    model.train()
    batch_size = int(b_obs_np.shape[0])
    if batch_size == 0:
        return {
            "pg_loss": 0.0,
            "v_loss": 0.0,
            "ent_loss": 0.0,
            "move_ent": 0.0,
            "btn_ent": 0.0,
            "approx_kl": 0.0,
            "clipfrac": 0.0,
            "explained_variance": 0.0,
            "grad_norm": 0.0,
            "move_std_x": 0.0,
            "move_std_y": 0.0,
            "adv_std": 0.0,
            "val_mean": 0.0,
            "ret_mean": 0.0,
            "kl_early_stopped": 0.0,
        }

    # Explained variance before update
    var_y = float(np.var(b_ret_np))
    explained_var = 0.0 if var_y < 1e-8 else float(1.0 - np.var(b_ret_np - b_val_np) / var_y)
    adv_std = float(np.std(b_adv_np))
    val_mean = float(np.mean(b_val_np))
    ret_mean = float(np.mean(b_ret_np))

    b_obs = torch.from_numpy(b_obs_np).to(update_device)
    b_act = torch.from_numpy(b_act_np).to(update_device)
    b_pre_tanh = torch.from_numpy(b_pre_tanh_np).to(update_device)
    b_logp = torch.from_numpy(b_logp_np).to(update_device)
    b_val = torch.from_numpy(b_val_np).to(update_device)
    b_adv = torch.from_numpy(b_adv_np).to(update_device)
    b_ret = torch.from_numpy(b_ret_np).to(update_device)

    raw_mb = max(1, batch_size // max(1, cfg.num_minibatches))
    if update_device.type == "mps" and batch_size >= 2048:
        # Snap to a fixed power-of-2 minibatch size on MPS to avoid Metal shader recompilation
        # when valid active-seat batch_size varies slightly between rollouts.
        minibatch_size = 1 << max(9, min(11, int(math.floor(math.log2(max(512, raw_mb))))))
    else:
        minibatch_size = raw_mb

    pg_sum = torch.zeros((), device=update_device)
    vf_sum = torch.zeros((), device=update_device)
    ent_sum = torch.zeros((), device=update_device)
    ment_sum = torch.zeros((), device=update_device)
    bent_sum = torch.zeros((), device=update_device)
    kl_sum = torch.zeros((), device=update_device)
    cf_sum = torch.zeros((), device=update_device)
    gn_sum = torch.zeros((), device=update_device)
    mb_count = 0
    kl_early_stopped = False

    for _epoch in range(cfg.update_epochs):
        inds = torch.randperm(batch_size, device=update_device)
        epoch_kl_sum = torch.zeros((), device=update_device)
        epoch_mbs = 0

        for start in range(0, batch_size, minibatch_size):
            end = start + minibatch_size
            if update_device.type == "mps" and end > batch_size and epoch_mbs > 0:
                # Skip uneven tail on MPS to keep tensor shapes static for cached Metal graphs
                break
            mb_inds = inds[start:end]
            new_logp, move_ent, btn_ent, entropy, new_val = model.evaluate_actions(
                b_obs[mb_inds], b_act[mb_inds], pre_tanh=b_pre_tanh[mb_inds]
            )
            log_ratio = new_logp - b_logp[mb_inds]
            ratio = torch.exp(log_ratio)

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean()
                clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()

            mb_adv = b_adv[mb_inds]
            if mb_adv.numel() > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            mb_ret = b_ret[mb_inds]
            if cfg.clip_vloss:
                v_loss_unclipped = (new_val - mb_ret).pow(2)
                v_clipped = b_val[mb_inds] + torch.clamp(
                    new_val - b_val[mb_inds], -cfg.clip_coef, cfg.clip_coef
                )
                v_loss_clipped = (v_clipped - mb_ret).pow(2)
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
            else:
                v_loss = 0.5 * (new_val - mb_ret).pow(2).mean()

            ent_loss = entropy.mean()
            loss = pg_loss - ent_coef * ent_loss + cfg.vf_coef * v_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                pg_sum += pg_loss.detach()
                vf_sum += v_loss.detach()
                ent_sum += ent_loss.detach()
                ment_sum += move_ent.detach().mean()
                bent_sum += btn_ent.detach().mean()
                kl_sum += approx_kl
                cf_sum += clipfrac
                gn_sum += grad_norm.detach() if torch.is_tensor(grad_norm) else float(grad_norm)
                epoch_kl_sum += approx_kl
            mb_count += 1
            epoch_mbs += 1

        if cfg.target_kl > 0.0 and epoch_mbs > 0:
            if float((epoch_kl_sum / epoch_mbs).item()) > cfg.target_kl:
                kl_early_stopped = True
                break

    inv_mb = 1.0 / float(max(1, mb_count))
    move_std = torch.exp(torch.clamp(model.move_logstd.detach(), -3.0, 0.5)).cpu().numpy()
    return {
        "pg_loss": float(pg_sum.item()) * inv_mb,
        "v_loss": float(vf_sum.item()) * inv_mb,
        "ent_loss": float(ent_sum.item()) * inv_mb,
        "move_ent": float(ment_sum.item()) * inv_mb,
        "btn_ent": float(bent_sum.item()) * inv_mb,
        "approx_kl": float(kl_sum.item()) * inv_mb,
        "clipfrac": float(cf_sum.item()) * inv_mb,
        "explained_variance": explained_var,
        "grad_norm": float(gn_sum.item()) * inv_mb,
        "move_std_x": float(move_std[0]),
        "move_std_y": float(move_std[1]),
        "adv_std": adv_std,
        "val_mean": val_mean,
        "ret_mean": ret_mean,
        "kl_early_stopped": 1.0 if kl_early_stopped else 0.0,
    }


def train(cfg: PPOConfig, reward_cfg: RewardConfig | None = None) -> dict[str, Any]:
    """Run vectorized multi-seat PPO + PFSP self-play training loop."""
    try:
        import torch
        from torch import optim
        from torch.distributions import Distribution
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to run `training/train_ppo.py`. "
            "Install training dependencies with `uv sync --extra train` or `pip install torch onnxruntime`."
        ) from exc

    Distribution.set_default_validate_args(False)
    n_threads = max(1, min(int(cfg.cpu_threads), os.cpu_count() or 4))
    torch.set_num_threads(n_threads)

    active_reward_cfg = reward_cfg if reward_cfg is not None else cfg.reward
    cfg.reward = active_reward_cfg

    if cfg.smoke_test:
        cfg.num_envs = min(cfg.num_envs, 16) if cfg.use_vec_env else 1
        cfg.num_steps = min(cfg.num_steps, 64)
        cfg.total_timesteps = min(cfg.total_timesteps, 4096 if cfg.use_vec_env else 512)
        cfg.update_epochs = 2
        cfg.num_minibatches = 4
        cfg.snapshot_interval = 1
        cfg.eval_interval = 1 if cfg.use_vec_env else 4
        cfg.eval_episodes = min(cfg.eval_episodes, 4)

    if cfg.week1:
        if not cfg.use_vec_env or cfg.merged_dash_slash:
            raise ValueError("Week 1 requires VecSimCore and independent dash/slash buttons")
        width = cfg.hidden_size
        if width < 1 or (OBS_DIM_V3 + 1)*width + (width + 1)*(width + ACTION_DIM) > 1_000_000:
            raise ValueError("Week 1 actor must have at most 1M parameters")
        cfg.curriculum = False
        cfg.active_players = 2
        cfg.powerups_enabled = False
        cfg.arenas = "rooms,enclosed,maze"
        cfg.eval_episodes = 12
        if cfg.out_dir == "runs/ppo_v2":
            cfg.out_dir = "runs/week1"
    obs_dim = OBS_DIM_V3 if cfg.week1 else OBS_DIM
    arenas = discover_arenas(cfg.arenas)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, actor_critic_cls, exportable_cls = _build_ppo_modules(torch)

    vec_sim_cls: Any | None = None
    if cfg.use_vec_env:
        try:
            from bfu_sim import VecSimCore

            vec_sim_cls = VecSimCore
        except ImportError:
            vec_sim_cls = None

    if vec_sim_cls is None and cfg.week1:
        raise RuntimeError("Build the Week 1 Rust extension before training")
    if vec_sim_cls is None:
        return _train_single_env_fallback(
            cfg, active_reward_cfg, torch, actor_critic_cls, exportable_cls, arenas, out_dir
        )

    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    constants_json, arena_jsons, arena_ids = load_sim_assets(arenas)

    num_envs = max(1, int(cfg.num_envs))
    num_steps = max(1, int(cfg.num_steps))
    target_players = cfg.active_players if not cfg.curriculum else 6
    expected_batch = num_envs * num_steps * min(cfg.learner_seats_per_env, target_players)

    rollout_device = resolve_device(torch, cfg.rollout_device)
    update_device = resolve_device(torch, cfg.update_device, batch_size_hint=expected_batch)

    model = actor_critic_cls(
        obs_dim=obs_dim,
        hidden_size=cfg.hidden_size,
        merged_dash_slash=cfg.merged_dash_slash,
    ).to(update_device)
    rollout_model = (
        model
        if rollout_device == update_device
        else copy.deepcopy(model).to(rollout_device).eval()
    )
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    obs_rms = RunningMeanStd((obs_dim,)) if cfg.normalize_obs else None
    ret_norm = (
        ReturnNormalizer((num_envs, NUM_PLAYERS), gamma=cfg.gamma)
        if cfg.normalize_returns
        else None
    )

    curriculum = CurriculumScheduler(
        arena_ids,
        enabled=cfg.curriculum,
        default_active_players=cfg.active_players,
        default_powerups=cfg.powerups_enabled,
        self_play_prob=cfg.self_play_prob,
    )
    league = PFSPLeague(max_pool_size=cfg.max_pool_size, pfsp_p=cfg.pfsp_p)
    evaluator = HeldOutEvaluator(
        constants_json,
        arena_jsons,
        arena_ids,
        eval_episodes=cfg.eval_episodes,
        week1=cfg.week1,
        active_players=target_players,
        powerups_enabled=cfg.powerups_enabled if not cfg.curriculum else True,
        merged_dash_slash=cfg.merged_dash_slash,
    )

    tb_writer: Any | None = None
    if cfg.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_writer = SummaryWriter(log_dir=str(out_dir / "tb"))
        except Exception:
            tb_writer = None

    cur_stage = curriculum.stage_for_progress(0.0)
    vec = vec_sim_cls(
        constants_json,
        arena_jsons,
        num_envs,
        seed=cfg.seed,
        active_players=cur_stage.active_players,
        powerups_enabled=cur_stage.powerups_enabled,
        merged_dash_slash=cfg.merged_dash_slash,
        auto_reset=True,
        obs_version=3 if cfg.week1 else 1,
    )
    vec.set_arena_pool(list(cur_stage.arena_indices))
    init_arenas = [int(rng.choice(cur_stage.arena_indices)) for _ in range(num_envs)]
    init_seeds = [cfg.seed + i * 101 for i in range(num_envs)]
    vec.reset_all(
        seeds=init_seeds,
        arena_indices=init_arenas,
        active_players=cur_stage.active_players,
        powerups_enabled=cur_stage.powerups_enabled,
        merged_dash_slash=cfg.merged_dash_slash,
    )

    seat_roles = np.zeros((num_envs, NUM_PLAYERS), dtype=np.int8)
    seat_snap_ids = np.full((num_envs, NUM_PLAYERS), -1, dtype=np.int32)
    bot_types = np.zeros((num_envs, NUM_PLAYERS), dtype=np.int32)
    for ei in range(num_envs):
        _assign_env_seats(
            env_idx=ei,
            active_players=cur_stage.active_players,
            learner_seats_per_env=cfg.learner_seats_per_env,
            self_play_prob=cur_stage.self_play_prob,
            league=league,
            rng=rng,
            seat_roles=seat_roles,
            seat_snap_ids=seat_snap_ids,
            bot_types=bot_types,
        )
    vec.set_bot_types(bot_types)

    obs = vec.get_observations()  # (N, 6, obs_dim) float32
    alive = vec.get_alive()  # (N, 6) bool

    # Pre-allocated rollout buffers (T, N, 6, ...)
    obs_buf = np.zeros((num_steps, num_envs, NUM_PLAYERS, obs_dim), dtype=np.float32)
    act_buf = np.zeros((num_steps, num_envs, NUM_PLAYERS, ACTION_DIM), dtype=np.float32)
    pre_tanh_buf = np.zeros((num_steps, num_envs, NUM_PLAYERS, 2), dtype=np.float32)
    logp_buf = np.zeros((num_steps, num_envs, NUM_PLAYERS), dtype=np.float32)
    rew_buf = np.zeros((num_steps, num_envs, NUM_PLAYERS), dtype=np.float32)
    done_buf = np.zeros((num_steps, num_envs, NUM_PLAYERS), dtype=np.float32)
    val_buf = np.zeros((num_steps, num_envs, NUM_PLAYERS), dtype=np.float32)
    valid_buf = np.zeros((num_steps, num_envs, NUM_PLAYERS), dtype=bool)
    actions = np.zeros((num_envs, NUM_PLAYERS, ACTION_DIM), dtype=np.float32)

    # Per-env episode trackers for learner seats
    ep_return = np.zeros((num_envs, NUM_PLAYERS), dtype=np.float64)
    ep_kills = np.zeros((num_envs, NUM_PLAYERS), dtype=np.int32)
    ep_ticks = np.zeros(num_envs, dtype=np.int32)

    global_agent_steps = 0
    global_env_steps = 0
    episodes_completed = 0
    best_eval_pts = -float("inf")
    metrics_path = out_dir / "metrics.jsonl"
    start_time = time.perf_counter()

    update = 0

    print(
        f"Starting VecPPO + PFSP | num_envs={num_envs} | num_steps={num_steps} | "
        f"rollout={rollout_device} | update={update_device} | threads={n_threads} | "
        f"arenas={len(arena_ids)} | merged_dash_slash={cfg.merged_dash_slash} | "
        f"curriculum={cfg.curriculum} | target_steps={cfg.total_timesteps}"
    )

    while global_agent_steps < cfg.total_timesteps:
        update += 1
        progress = min(1.0, float(global_agent_steps) / float(max(1, cfg.total_timesteps)))
        new_stage = curriculum.stage_for_progress(progress)
        if new_stage.stage_id != cur_stage.stage_id:
            cur_stage = new_stage
            vec.set_arena_pool(list(cur_stage.arena_indices))
            vec.set_env_config(
                active_players=cur_stage.active_players,
                powerups_enabled=cur_stage.powerups_enabled,
                merged_dash_slash=cfg.merged_dash_slash,
            )
            stage_arenas = [int(rng.choice(cur_stage.arena_indices)) for _ in range(num_envs)]
            stage_seeds = [cfg.seed + update * 1009 + i * 37 for i in range(num_envs)]
            vec.reset_all(
                seeds=stage_seeds,
                arena_indices=stage_arenas,
                active_players=cur_stage.active_players,
                powerups_enabled=cur_stage.powerups_enabled,
                merged_dash_slash=cfg.merged_dash_slash,
            )
            for ei in range(num_envs):
                _assign_env_seats(
                    env_idx=ei,
                    active_players=cur_stage.active_players,
                    learner_seats_per_env=cfg.learner_seats_per_env,
                    self_play_prob=cur_stage.self_play_prob,
                    league=league,
                    rng=rng,
                    seat_roles=seat_roles,
                    seat_snap_ids=seat_snap_ids,
                    bot_types=bot_types,
                )
            vec.set_bot_types(bot_types)
            obs = vec.get_observations()
            alive = vec.get_alive()
            ep_return.fill(0.0)
            ep_kills.fill(0)
            ep_ticks.fill(0)
            if ret_norm is not None:
                ret_norm.returns.fill(0.0)

        lr = _compute_lr(cfg, progress)
        ent_coef = _compute_ent_coef(cfg, progress)
        optimizer.param_groups[0]["lr"] = lr

        if rollout_model is not model:
            rollout_model.load_state_dict(model.state_dict())
        rollout_model.eval()

        # Per-update telemetry accumulators
        comp_totals = {
            k: 0.0
            for k in (
                "kill",
                "win",
                "death",
                "self_kill",
                "hazard",
                "sd",
                "parry",
                "shield_break",
                "pickup",
                "fall_save",
                "placement",
            )
        }
        stat_counts = {
            "kills": 0,
            "death_boom": 0,
            "death_slash": 0,
            "death_explosion": 0,
            "death_hazard": 0,
            "death_sd": 0,
            "death_self": 0,
            "parries": 0,
            "shield_breaks": 0,
            "pickups": 0,
            "falls_saved": 0,
            "throws": 0,
            "dashes": 0,
            "slashes": 0,
        }
        act_move_mag_sum = 0.0
        act_throw_sum = 0.0
        act_dash_sum = 0.0
        act_slash_sum = 0.0
        act_count = 0

        ep_lens_upd: list[int] = []
        ep_rets_upd: list[float] = []
        ep_kills_upd: list[int] = []
        ep_wins_upd: list[int] = []

        valid_buf.fill(False)
        done_buf.fill(0.0)
        rew_buf.fill(0.0)
        sim_s = 0.0
        infer_s = 0.0
        t_collect0 = time.perf_counter()

        for step_idx in range(num_steps):
            alive_before = alive
            learner_mask = alive_before & (seat_roles == ROLE_LEARNER)
            snap_mask = alive_before & (seat_roles == ROLE_SNAPSHOT)
            actions.fill(0.0)

            t_inf0 = time.perf_counter()
            if bool(np.any(learner_mask)):
                l_raw_obs = obs[learner_mask]
                if obs_rms is not None:
                    obs_rms.update(l_raw_obs)
                l_norm_obs = sanitize_obs(l_raw_obs, obs_rms)
                obs_buf[step_idx, learner_mask] = l_norm_obs

                with torch.inference_mode():
                    obs_t = torch.from_numpy(l_norm_obs).to(rollout_device)
                    act_t, pt_t, logp_t, val_t = rollout_model.act_rollout(obs_t)

                l_act = np.clip(act_t.cpu().numpy(), ACTION_LOW, ACTION_HIGH).astype(np.float32)
                actions[learner_mask] = l_act
                act_buf[step_idx, learner_mask] = l_act
                pre_tanh_buf[step_idx, learner_mask] = pt_t.cpu().numpy().astype(np.float32)
                logp_buf[step_idx, learner_mask] = logp_t.cpu().numpy().astype(np.float32)
                val_buf[step_idx, learner_mask] = val_t.cpu().numpy().astype(np.float32)
                valid_buf[step_idx] = learner_mask

                # Action distribution telemetry
                act_move_mag_sum += float(np.sum(np.hypot(l_act[:, 0], l_act[:, 1])))
                act_throw_sum += float(np.sum(l_act[:, 2]))
                act_dash_sum += float(np.sum(l_act[:, 3]))
                act_slash_sum += float(np.sum(l_act[:, 4]))
                act_count += int(l_act.shape[0])

            if bool(np.any(snap_mask)):
                snap_ids_active = seat_snap_ids[snap_mask]
                unique_ids = np.unique(snap_ids_active)
                for sid in unique_ids:
                    entry = league.get(int(sid))
                    if entry is None:
                        continue
                    s_mask = snap_mask & (seat_snap_ids == sid)
                    actions[s_mask] = entry.policy.act_batch(
                        obs[s_mask],
                        rng=rng,
                        noise_std=cfg.opponent_noise_std,
                        btn_temp=cfg.opponent_btn_temp,
                    )
            infer_s += time.perf_counter() - t_inf0

            t_sim0 = time.perf_counter()
            (
                next_obs,
                _rust_rewards,
                alive_after,
                terminated,
                truncated,
                winner_ids,
                tick_stats,
                final_obs,
            ) = vec.step(actions)
            sim_s += time.perf_counter() - t_sim0

            global_env_steps += num_envs
            ep_ticks += 1

            # Single-source reward computation from Rust per-tick event counts
            raw_rew, comps = compute_rewards_from_stats(
                tick_stats, alive_before, alive_after, winner_ids, active_reward_cfg
            )

            # Accumulate telemetry strictly over active learner transitions
            if bool(np.any(learner_mask)):
                for k in comp_totals:
                    comp_totals[k] += float(np.sum(comps[k][learner_mask]))
                ls = tick_stats[learner_mask]
                stat_counts["kills"] += int(np.sum(ls[:, STAT_KILLS]))
                stat_counts["death_boom"] += int(np.sum(ls[:, STAT_BOOM_DEATHS]))
                stat_counts["death_slash"] += int(np.sum(ls[:, STAT_SLASH_DEATHS]))
                stat_counts["death_explosion"] += int(np.sum(ls[:, STAT_EXPLOSION_DEATHS]))
                stat_counts["death_hazard"] += int(np.sum(ls[:, STAT_HAZARD_DEATHS]))
                stat_counts["death_sd"] += int(np.sum(ls[:, STAT_SD_DEATHS]))
                stat_counts["death_self"] += int(np.sum(ls[:, STAT_SELF_KILLS]))
                stat_counts["parries"] += int(np.sum(ls[:, STAT_PARRIES]))
                stat_counts["shield_breaks"] += int(np.sum(ls[:, STAT_SHIELD_BREAKS]))
                stat_counts["pickups"] += int(np.sum(ls[:, STAT_PICKUPS]))
                stat_counts["falls_saved"] += int(np.sum(ls[:, STAT_FALLS_SAVED]))
                stat_counts["throws"] += int(np.sum(ls[:, STAT_THROWS]))
                stat_counts["dashes"] += int(np.sum(ls[:, STAT_DASHES]))
                stat_counts["slashes"] += int(np.sum(ls[:, STAT_SLASHES]))

            ep_return += np.where(learner_mask, raw_rew, 0.0)
            ep_kills += np.where(learner_mask, tick_stats[:, :, STAT_KILLS], 0)

            env_done = terminated | truncated
            seat_term = (~alive_after) | terminated[:, None]
            seat_trunc = truncated[:, None] & (~seat_term)
            seat_done = seat_term | seat_trunc

            if ret_norm is not None:
                scaled_rew = ret_norm.scale_and_update(raw_rew, seat_done, learner_mask)
            else:
                scaled_rew = raw_rew

            # Proper truncated-episode GAE bootstrap using pre-reset `final_obs`
            trunc_learner = learner_mask & seat_trunc
            if bool(np.any(trunc_learner)):
                t_inf1 = time.perf_counter()
                f_norm = sanitize_obs(final_obs[trunc_learner], obs_rms)
                with torch.inference_mode():
                    v_final = (
                        rollout_model.get_value(torch.from_numpy(f_norm).to(rollout_device))
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                infer_s += time.perf_counter() - t_inf1
                scaled_rew[trunc_learner] += cfg.gamma * v_final

            rew_buf[step_idx] = np.where(learner_mask, scaled_rew, 0.0)
            done_buf[step_idx] = np.where(learner_mask & seat_done, 1.0, 0.0)

            # Record completed episodes & reassign roles for auto-reset envs
            if bool(np.any(env_done)):
                done_indices = np.flatnonzero(env_done)
                roles_changed = False
                for ei_raw in done_indices:
                    ei = int(ei_raw)
                    episodes_completed += 1
                    w_id = int(winner_ids[ei])
                    learner_won = w_id >= 0 and seat_roles[ei, w_id] == ROLE_LEARNER

                    for si in range(cur_stage.active_players):
                        role = int(seat_roles[ei, si])
                        if role == ROLE_LEARNER:
                            ep_lens_upd.append(int(ep_ticks[ei]))
                            ep_rets_upd.append(float(ep_return[ei, si]))
                            ep_kills_upd.append(int(ep_kills[ei, si]))
                            ep_wins_upd.append(1 if w_id == si else 0)
                        elif role == ROLE_SNAPSHOT:
                            sid = int(seat_snap_ids[ei, si])
                            if sid >= 0:
                                league.record_outcome(sid, learner_won=learner_won)

                    ep_return[ei, :] = 0.0
                    ep_kills[ei, :] = 0
                    ep_ticks[ei] = 0
                    _assign_env_seats(
                        env_idx=ei,
                        active_players=cur_stage.active_players,
                        learner_seats_per_env=cfg.learner_seats_per_env,
                        self_play_prob=cur_stage.self_play_prob,
                        league=league,
                        rng=rng,
                        seat_roles=seat_roles,
                        seat_snap_ids=seat_snap_ids,
                        bot_types=bot_types,
                    )
                    roles_changed = True
                if roles_changed:
                    vec.set_bot_types(bot_types)
                alive = vec.get_alive()
            else:
                alive = alive_after

            obs = next_obs

        collect_s = time.perf_counter() - t_collect0

        # Bootstrap remaining alive learner seats at rollout boundary
        next_val = np.zeros((num_envs, NUM_PLAYERS), dtype=np.float32)
        boot_mask = alive & (seat_roles == ROLE_LEARNER)
        if bool(np.any(boot_mask)):
            t_inf2 = time.perf_counter()
            b_norm = sanitize_obs(obs[boot_mask], obs_rms)
            with torch.inference_mode():
                next_val[boot_mask] = (
                    rollout_model.get_value(torch.from_numpy(b_norm).to(rollout_device))
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
            infer_s += time.perf_counter() - t_inf2

        advantages, returns = compute_gae_vectorized(
            rew_buf, val_buf, done_buf, next_val, cfg.gamma, cfg.gae_lambda
        )

        # Pack only valid active learner transitions
        b_obs_np = obs_buf[valid_buf]
        b_act_np = act_buf[valid_buf]
        b_pre_tanh_np = pre_tanh_buf[valid_buf]
        b_logp_np = logp_buf[valid_buf]
        b_val_np = val_buf[valid_buf]
        b_adv_np = advantages[valid_buf]
        b_ret_np = returns[valid_buf]

        batch_transitions = int(b_obs_np.shape[0])
        global_agent_steps += batch_transitions

        t_upd0 = time.perf_counter()
        ppo_stats = _run_ppo_update(
            torch=torch,
            model=model,
            optimizer=optimizer,
            update_device=update_device,
            cfg=cfg,
            ent_coef=ent_coef,
            b_obs_np=b_obs_np,
            b_act_np=b_act_np,
            b_pre_tanh_np=b_pre_tanh_np,
            b_logp_np=b_logp_np,
            b_val_np=b_val_np,
            b_adv_np=b_adv_np,
            b_ret_np=b_ret_np,
        )
        update_s = time.perf_counter() - t_upd0

        # Refresh PFSP snapshot pool
        if update % max(1, cfg.snapshot_interval) == 0:
            snap = SnapshotPolicy.from_actor(
                model.actor, obs_rms, merged_dash_slash=cfg.merged_dash_slash
            )
            is_milestone = update % max(1, cfg.snapshot_interval * 10) == 0
            league.add_snapshot(snap, global_agent_steps, is_milestone=is_milestone)

        # Periodic fixed-seed deterministic held-out evaluation for `policy_best`
        eval_metrics: dict[str, float] = {}
        eval_s = 0.0
        is_final_update = global_agent_steps >= cfg.total_timesteps
        if update % max(1, cfg.eval_interval) == 0 or is_final_update:
            t_ev0 = time.perf_counter()
            cand = SnapshotPolicy.from_actor(
                model.actor, obs_rms, merged_dash_slash=cfg.merged_dash_slash
            )
            eval_metrics = evaluator.evaluate(cand, league.milestones(limit=2))
            eval_s = time.perf_counter() - t_ev0
            pts = eval_metrics["eval_tournament_pts"]
            if pts >= best_eval_pts:
                best_eval_pts = pts
                save_checkpoints(
                    torch=torch,
                    model=model,
                    exportable_cls=exportable_cls,
                    obs_rms=obs_rms,
                    cfg=cfg,
                    reward_cfg=active_reward_cfg,
                    out_dir=out_dir,
                    stem="policy_best",
                    step=global_agent_steps,
                    export_onnx=cfg.export_onnx,
                )
            eval_metrics["eval_best"] = best_eval_pts

        elapsed = max(1e-6, time.perf_counter() - start_time)
        sps = global_agent_steps / elapsed
        env_sps = global_env_steps / elapsed
        inv_act = 1.0 / float(max(1, act_count))
        ep_len_mean = float(np.mean(ep_lens_upd)) if ep_lens_upd else 0.0
        ep_ret_mean = float(np.mean(ep_rets_upd)) if ep_rets_upd else 0.0
        kills_per_ep = float(np.mean(ep_kills_upd)) if ep_kills_upd else 0.0
        win_rate = float(np.mean(ep_wins_upd)) if ep_wins_upd else 0.0

        record: dict[str, Any] = {
            "update": update,
            "step": global_agent_steps,
            "env_steps": global_env_steps,
            "batch_size": batch_transitions,
            "stage": cur_stage.stage_id,
            "active_players": cur_stage.active_players,
            "lr": lr,
            "ent_coef": ent_coef,
            "ret_scale": ret_norm.current_scale if ret_norm is not None else 1.0,
            "pool_size": len(league),
            # PPO diagnostics
            **ppo_stats,
            # Reward decomposition
            **{f"rew_{k}": v for k, v in comp_totals.items()},
            "rew_total": sum(comp_totals.values()),
            # Gameplay & action telemetry
            "ep_len_mean": ep_len_mean,
            "ep_return_mean": ep_ret_mean,
            "kills_per_ep": kills_per_ep,
            "win_rate": win_rate,
            **stat_counts,
            "move_mag": act_move_mag_sum * inv_act,
            "throw_rate": act_throw_sum * inv_act,
            "dash_rate": act_dash_sum * inv_act,
            "slash_rate": act_slash_sum * inv_act,
            # Profiling & throughput
            "sps": sps,
            "env_sps": env_sps,
            "collect_s": collect_s,
            "sim_s": sim_s,
            "infer_s": infer_s,
            "update_s": update_s,
            "eval_s": eval_s,
            # Held-out evaluation (present on eval updates)
            **eval_metrics,
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        if tb_writer is not None:
            for k, v in record.items():
                if isinstance(v, (int, float)):
                    tb_writer.add_scalar(k, v, global_agent_steps)

        eval_str = (
            f" | eval_pts={eval_metrics['eval_tournament_pts']:.2f} "
            f"(wr={eval_metrics['eval_win_rate']:.2f}, k={eval_metrics['eval_kills']:.2f}, "
            f"best={best_eval_pts:.2f})"
            if eval_metrics
            else ""
        )
        print(
            f"[upd {update:>4}] step={global_agent_steps:>8} | sps={sps:>7.0f} "
            f"(env={env_sps:>6.0f}) | stg={cur_stage.stage_id} | ret={ep_ret_mean:>6.2f} | "
            f"wr={win_rate:.2f} | k={kills_per_ep:.2f} | kl={ppo_stats['approx_kl']:.4f} | "
            f"ev={ppo_stats['explained_variance']:.2f} | pool={len(league)}{eval_str}"
        )

    if tb_writer is not None:
        tb_writer.close()

    final_artifacts = save_checkpoints(
        torch=torch,
        model=model,
        exportable_cls=exportable_cls,
        obs_rms=obs_rms,
        cfg=cfg,
        reward_cfg=active_reward_cfg,
        out_dir=out_dir,
        stem="policy_latest",
        step=global_agent_steps,
        export_onnx=cfg.export_onnx,
    )
    elapsed_total = max(1e-6, time.perf_counter() - start_time)
    summary = {
        "obs_version": 3 if cfg.week1 else 1,
        "delay_ticks": 3 if cfg.week1 else 0,
        "total_steps": global_agent_steps,
        "total_env_steps": global_env_steps,
        "updates": update,
        "episodes_completed": episodes_completed,
        "elapsed_seconds": round(elapsed_total, 2),
        "mean_sps": round(global_agent_steps / elapsed_total, 1),
        "mean_env_sps": round(global_env_steps / elapsed_total, 1),
        "best_eval_tournament_pts": round(best_eval_pts, 4),
        "metrics_jsonl": str(metrics_path),
        "artifacts": final_artifacts,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training complete ({summary['mean_sps']:.0f} agent-SPS). Saved to {out_dir}")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vectorized multi-seat PPO + PFSP self-play trainer for Boomerang Fu."
    )
    parser.add_argument("--total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--num-steps", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--lr-schedule", type=str, default="cosine", choices=["cosine", "linear", "none"])
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--no-clip-vloss", action="store_true")
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--ent-coef-start", type=float, default=0.015)
    parser.add_argument("--ent-coef-end", type=float, default=0.002)
    parser.add_argument("--ent-coef", type=float, default=None, help="Override constant entropy coef.")
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=128)

    # Self-play & curriculum
    parser.add_argument("--snapshot-interval", type=int, default=5)
    parser.add_argument("--max-pool-size", type=int, default=50)
    parser.add_argument("--pfsp-p", type=float, default=2.0)
    parser.add_argument("--self-play-prob", type=float, default=0.7)
    parser.add_argument("--learner-seats-per-env", type=int, default=4)
    parser.add_argument("--week1", action="store_true", help="Use the v3 duel contract, three-tick delay and fixed Week 1 arenas.")
    parser.add_argument("--curriculum", action="store_true", default=True)
    parser.add_argument("--no-curriculum", action="store_false", dest="curriculum")
    parser.add_argument("--active-players", type=int, default=6)
    parser.add_argument("--no-powerups", action="store_true")

    # Action contract & normalization
    parser.add_argument(
        "--merged-dash-slash",
        action="store_true",
        help="Enable legacy 2-button merged dash-slash mode (masks action[4] out of PPO).",
    )
    parser.add_argument(
        "--normalize-obs",
        action="store_true",
        default=False,
        help="Opt-in RunningMeanStd observation normalization (disabled by default).",
    )
    parser.add_argument("--no-normalize-obs", action="store_false", dest="normalize_obs")
    parser.add_argument("--no-normalize-returns", action="store_true")

    # Evaluation
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=12)

    # Devices & runtime
    parser.add_argument(
        "--rollout-device", type=str, default="cpu", choices=["auto", "cpu", "cuda", "mps"]
    )
    parser.add_argument(
        "--update-device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"]
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["auto", "cpu", "cuda", "mps"],
        help="Legacy alias overriding `--update-device`.",
    )
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--no-vec", action="store_true", help="Force single-env fallback.")

    # IO & misc
    parser.add_argument("--arenas", type=str, default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="runs/ppo_v2")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ent_start = args.ent_coef if args.ent_coef is not None else args.ent_coef_start
    ent_end = args.ent_coef if args.ent_coef is not None else args.ent_coef_end
    update_device = args.device if args.device is not None else args.update_device

    cfg = PPOConfig(
        week1=args.week1,
        total_timesteps=args.total_timesteps,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        learning_rate=args.learning_rate,
        lr_schedule=args.lr_schedule,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_coef=args.clip_coef,
        clip_vloss=not args.no_clip_vloss,
        target_kl=args.target_kl,
        ent_coef_start=ent_start,
        ent_coef_end=ent_end,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        update_epochs=args.update_epochs,
        num_minibatches=args.num_minibatches,
        hidden_size=args.hidden_size,
        normalize_obs=bool(args.normalize_obs),
        normalize_returns=not args.no_normalize_returns,
        merged_dash_slash=bool(args.merged_dash_slash),
        snapshot_interval=args.snapshot_interval,
        max_pool_size=args.max_pool_size,
        pfsp_p=args.pfsp_p,
        self_play_prob=args.self_play_prob,
        learner_seats_per_env=args.learner_seats_per_env,
        curriculum=bool(args.curriculum),
        active_players=args.active_players,
        powerups_enabled=not args.no_powerups,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        rollout_device=args.rollout_device,
        update_device=update_device,
        cpu_threads=args.cpu_threads,
        use_vec_env=not args.no_vec,
        seed=args.seed,
        arenas=args.arenas,
        out_dir=args.out_dir,
        export_onnx=args.export_onnx,
        tensorboard=args.tensorboard,
        smoke_test=args.smoke_test,
    )
    try:
        train(cfg)
    except (ImportError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
