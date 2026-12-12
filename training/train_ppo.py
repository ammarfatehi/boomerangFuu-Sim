#!/usr/bin/env python3
"""CleanRL-style PPO + Self-Play trainer for Boomerang Fu AI Competition.

Trains a hybrid continuous/binary policy on `bfu_sim.env.BoomerangFuEnv` against
a mixed opponent pool of built-in heuristic bots (`RandomBot`, `ChaserBot`,
`BoomerangSpammerBot`) and frozen historical policy snapshots.

Exports:
- CPU-safe PyTorch checkpoint (`policy_latest.pt`, `policy_best.pt`) loadable via `TorchAgent`
- Pure-NumPy weights (`policy_latest.npz`, `policy_best.npz`) loadable via `NumpyMLPSubmission`
- Optional ONNX model (`policy_latest.onnx`) loadable via `OnnxAgent` (CPUExecutionProvider)
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.agents import ACTION_DIM, ACTION_HIGH, ACTION_LOW, OBS_DIM


@dataclass
class RewardConfig:
    """Shaped reward weights for single-learner PPO training."""

    env_reward_scale: float = 1.0
    kill_bonus: float = 5.0
    win_bonus: float = 5.0
    shield_break_bonus: float = 1.5
    parry_bonus: float = 1.0
    powerup_pickup_bonus: float = 0.5
    survival_bonus: float = 0.002
    death_penalty: float = -3.0
    sudden_death_penalty: float = -1.0
    self_kill_penalty: float = -2.0


@dataclass
class TrainConfig:
    """Hyperparameters and run settings for PPO + self-play."""

    total_timesteps: int = 500_000
    num_steps: int = 2048
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    num_minibatches: int = 8
    hidden_size: int = 128
    anneal_lr: bool = True
    normalize_obs: bool = True
    snapshot_interval: int = 5
    max_pool_size: int = 8
    self_play_prob: float = 0.6
    max_episode_ticks: int = 5400
    seed: int = 42
    device: str = "auto"
    arenas: str = "all"
    out_dir: str = "runs/ppo_baseline"
    export_onnx: bool = False
    smoke_test: bool = False


class RunningMeanStd:
    """Welford running mean/variance tracker for observation normalization."""

    def __init__(self, shape: tuple[int, ...], eps: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(eps)

    def update(self, batch: np.ndarray) -> None:
        arr = np.asarray(batch, dtype=np.float64)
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


def discover_arenas(arenas_arg: str) -> list[str]:
    """Resolve arena IDs from CLI arg (`all` or comma-separated list)."""
    arenas_dir = REPO_ROOT / "data" / "arenas"
    available = sorted(p.stem for p in arenas_dir.glob("*.json")) if arenas_dir.is_dir() else []

    if arenas_arg.strip().lower() == "all":
        return available if available else ["bamboo_courtyard"]

    requested = [a.strip() for a in arenas_arg.split(",") if a.strip()]
    if not requested:
        return available if available else ["bamboo_courtyard"]
    if available:
        missing = [a for a in requested if a not in available]
        if missing:
            raise ValueError(
                f"Unknown arena(s): {missing}. Available in data/arenas/: {available}"
            )
    return requested


def resolve_device(torch: Any, requested: str) -> Any:
    """Select training device (`auto`, `cuda`, `mps`, or `cpu`)."""
    req = requested.lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def _compute_shaped_reward(
    *,
    learner_idx: int,
    base_reward: float,
    was_alive: bool,
    snapshot: dict[str, Any] | None,
    reward_cfg: RewardConfig,
) -> tuple[float, bool, dict[str, int]]:
    """Compute shaped reward for `learner_idx` from the per-tick snapshot and base reward."""
    reward = float(base_reward) * reward_cfg.env_reward_scale
    stats = {"kills": 0, "parries": 0, "shield_breaks": 0, "powerups": 0, "died": 0}

    if snapshot is None:
        return reward, was_alive, stats

    players = snapshot.get("players", [])
    is_alive = was_alive
    for p in players:
        if int(p.get("id", -1)) == learner_idx:
            is_alive = bool(p.get("alive", False))
            break

    if is_alive:
        reward += reward_cfg.survival_bonus

    events = snapshot.get("events", [])
    sudden_death_causes = {"sudden_death", "zone", "hazard", "water", "cliff"}
    for ev in events:
        ev_type = str(ev.get("type", ""))
        killer_id = ev.get("killer_id")
        victim_id = ev.get("victim_id")
        cause = str(ev.get("cause") or "").lower()

        if ev_type == "kill":
            if killer_id == learner_idx and victim_id != learner_idx:
                reward += reward_cfg.kill_bonus
                stats["kills"] += 1
            elif killer_id == learner_idx and victim_id == learner_idx:
                reward += reward_cfg.self_kill_penalty
            if victim_id == learner_idx and cause in sudden_death_causes:
                reward += reward_cfg.sudden_death_penalty
        elif ev_type == "shield_break" and killer_id == learner_idx:
            reward += reward_cfg.shield_break_bonus
            stats["shield_breaks"] += 1
        elif ev_type == "parry" and (killer_id == learner_idx or victim_id == learner_idx):
            reward += reward_cfg.parry_bonus
            stats["parries"] += 1
        elif ev_type == "powerup_pickup" and (
            killer_id == learner_idx or victim_id == learner_idx
        ):
            reward += reward_cfg.powerup_pickup_bonus
            stats["powerups"] += 1

    if was_alive and not is_alive:
        reward += reward_cfg.death_penalty
        stats["died"] = 1

    return reward, is_alive, stats


def _build_ppo_modules(torch: Any) -> tuple[type, type]:
    """Define `ActorCritic` and `ExportableActor` lazily once PyTorch is imported."""
    from torch import nn
    from torch.distributions import Bernoulli, Normal

    def _ortho_init(layer: Any, std: float = float(np.sqrt(2.0)), bias_const: float = 0.0) -> Any:
        nn.init.orthogonal_(layer.weight, std)
        nn.init.constant_(layer.bias, bias_const)
        return layer

    class ActorCritic(nn.Module):
        """Hybrid continuous (move_x, move_y) + Bernoulli (throw, dash, slash) PPO policy."""

        def __init__(self, obs_dim: int = OBS_DIM, hidden_size: int = 128) -> None:
            super().__init__()
            self.hidden_sizes = [hidden_size, hidden_size]
            # Sequential layout matches `training.agents._build_torch_mlp` for weights_only=True load.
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

        def get_action_and_value(
            self,
            obs: Any,
            action: Any | None = None,
            *,
            deterministic: bool = False,
        ) -> tuple[Any, Any, Any, Any]:
            raw = self.actor(obs)
            move_mean = torch.tanh(raw[..., :2])
            move_std = torch.exp(torch.clamp(self.move_logstd, -3.0, 0.5)).expand_as(move_mean)
            move_dist = Normal(move_mean, move_std)

            btn_logits = torch.clamp(raw[..., 2:5], -10.0, 10.0)
            btn_dist = Bernoulli(logits=btn_logits)

            if action is None:
                if deterministic:
                    move_act = move_mean
                    btn_act = (btn_logits > 0.0).to(obs.dtype)
                else:
                    move_act = torch.clamp(move_dist.sample(), -1.0, 1.0)
                    btn_act = btn_dist.sample()
                action = torch.cat([move_act, btn_act], dim=-1)
            else:
                move_act = action[..., :2]
                btn_act = action[..., 2:5]

            log_prob = move_dist.log_prob(move_act).sum(dim=-1) + btn_dist.log_prob(btn_act).sum(
                dim=-1
            )
            entropy = move_dist.entropy().sum(dim=-1) + btn_dist.entropy().sum(dim=-1)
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
            if obs_mean is not None and obs_var is not None:
                mean_t = torch.tensor(obs_mean, dtype=torch.float32)
                inv_std_t = torch.tensor(
                    1.0 / np.sqrt(np.maximum(obs_var, 1e-8)), dtype=torch.float32
                )
            else:
                mean_t = torch.zeros(OBS_DIM, dtype=torch.float32)
                inv_std_t = torch.ones(OBS_DIM, dtype=torch.float32)
            self.register_buffer("obs_mean", mean_t)
            self.register_buffer("obs_inv_std", inv_std_t)

        def forward(self, obs: Any) -> Any:
            x = torch.clamp(obs, -100.0, 100.0)
            x = torch.clamp((x - self.obs_mean) * self.obs_inv_std, -10.0, 10.0)
            raw = self.actor(x)
            move = torch.tanh(raw[..., :2])
            btns = (raw[..., 2:5] > 0.0).to(raw.dtype)
            return torch.cat([move, btns], dim=-1)

    return ActorCritic, ExportableActor


class SnapshotOpponent:
    """Frozen CPU policy snapshot used inside the self-play opponent pool."""

    def __init__(
        self,
        torch: Any,
        actor: Any,
        obs_rms: RunningMeanStd | None,
    ) -> None:
        self._torch = torch
        self._actor = copy.deepcopy(actor).to("cpu").eval()
        self._obs_rms = copy.deepcopy(obs_rms) if obs_rms is not None else None

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        vec = np.asarray(obs, dtype=np.float32).reshape(OBS_DIM)
        if self._obs_rms is not None:
            vec = self._obs_rms.normalize(vec)
        else:
            vec = np.clip(np.nan_to_num(vec, nan=0.0), -100.0, 100.0).astype(np.float32)
        tensor = self._torch.from_numpy(vec).unsqueeze(0)
        with self._torch.inference_mode():
            raw = self._actor(tensor).squeeze(0).cpu().numpy()
        out = np.empty(ACTION_DIM, dtype=np.float32)
        out[0] = np.tanh(raw[0])
        out[1] = np.tanh(raw[1])
        out[2:5] = (raw[2:5] > 0.0).astype(np.float32)
        return np.clip(out, ACTION_LOW, ACTION_HIGH).astype(np.float32)


def save_checkpoints(
    *,
    torch: Any,
    model: Any,
    exportable_cls: type,
    obs_rms: RunningMeanStd | None,
    cfg: TrainConfig,
    reward_cfg: RewardConfig,
    out_dir: Path,
    stem: str,
    step: int,
    export_onnx: bool,
) -> dict[str, str]:
    """Save CPU-safe `.pt`, pure-NumPy `.npz`, and optional `.onnx` artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    actor_cpu_sd = {k: v.detach().cpu().clone() for k, v in model.actor.state_dict().items()}
    pt_path = out_dir / f"{stem}.pt"
    payload: dict[str, Any] = {
        "format": "bfu_ppo_v1",
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "hidden_sizes": list(model.hidden_sizes),
        "activation": "tanh",
        "actor_state_dict": actor_cpu_sd,
        "step": int(step),
        "train_config": asdict(cfg),
        "reward_config": asdict(reward_cfg),
    }
    if obs_rms is not None:
        payload["obs_mean"] = obs_rms.mean.astype(np.float32)
        payload["obs_var"] = obs_rms.var.astype(np.float32)
    torch.save(payload, pt_path)
    saved["pt"] = str(pt_path)

    # Also export a zero-dependency NumPy `.npz` file compatible with `NumpyMLPSubmission`.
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
    np.savez(npz_path, **npz_arrays)
    saved["npz"] = str(npz_path)

    if export_onnx:
        onnx_path = out_dir / f"{stem}.onnx"
        wrapper = exportable_cls(
            model.actor,
            obs_mean=obs_rms.mean if obs_rms is not None else None,
            obs_var=obs_rms.var if obs_rms is not None else None,
        )
        dummy = torch.zeros(1, OBS_DIM, dtype=torch.float32)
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


def train(cfg: TrainConfig, reward_cfg: RewardConfig) -> dict[str, Any]:
    """Run PPO + self-play training loop and return final metrics summary."""
    try:
        import torch
        from torch import nn, optim
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to run `training/train_ppo.py`. "
            "Install training dependencies with `uv sync --extra train` or `pip install torch onnxruntime`."
        ) from exc

    try:
        from bfu_sim import bots as bfu_bots
        from bfu_sim.env import BoomerangFuEnv
    except ImportError as exc:
        raise ImportError(
            "`bfu_sim` is required to run training. Build the simulator first with "
            "`maturin develop --release`."
        ) from exc

    if cfg.smoke_test:
        cfg.total_timesteps = min(cfg.total_timesteps, 512)
        cfg.num_steps = min(cfg.num_steps, 256)
        cfg.update_epochs = 2
        cfg.num_minibatches = 2
        cfg.snapshot_interval = 1

    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = resolve_device(torch, cfg.device)
    arenas = discover_arenas(cfg.arenas)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    actor_critic_cls, exportable_cls = _build_ppo_modules(torch)
    model = actor_critic_cls(obs_dim=OBS_DIM, hidden_size=cfg.hidden_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    obs_rms = RunningMeanStd((OBS_DIM,)) if cfg.normalize_obs else None

    builtin_factories = [
        bfu_bots.RandomBot,
        bfu_bots.ChaserBot,
        bfu_bots.BoomerangSpammerBot,
    ]
    snapshot_pool: list[SnapshotOpponent] = []

    def _sample_opponent() -> Any:
        if snapshot_pool and rng.random() < cfg.self_play_prob:
            # Bias 50% toward latest snapshot, 50% uniform across history
            if rng.random() < 0.5:
                return snapshot_pool[-1]
            return snapshot_pool[int(rng.integers(0, len(snapshot_pool)))]
        factory = builtin_factories[int(rng.integers(0, len(builtin_factories)))]
        return factory()

    def _make_episode(ep_idx: int) -> tuple[Any, int, dict[str, Any], dict[str, np.ndarray]]:
        arena_id = arenas[ep_idx % len(arenas)]
        env = BoomerangFuEnv(arena_id=arena_id, record_replay=False)
        observations, _ = env.reset(seed=cfg.seed + ep_idx * 97)
        learner_idx = int(rng.integers(0, 6))
        opponents: dict[str, Any] = {}
        for i in range(6):
            if i == learner_idx:
                continue
            opp = _sample_opponent()
            if hasattr(opp, "reset") and callable(opp.reset):
                opp.reset()
            opponents[f"player_{i}"] = opp
        return env, learner_idx, opponents, observations

    # Rollout buffers
    obs_buf = np.zeros((cfg.num_steps, OBS_DIM), dtype=np.float32)
    act_buf = np.zeros((cfg.num_steps, ACTION_DIM), dtype=np.float32)
    logp_buf = np.zeros(cfg.num_steps, dtype=np.float32)
    rew_buf = np.zeros(cfg.num_steps, dtype=np.float32)
    done_buf = np.zeros(cfg.num_steps, dtype=np.float32)
    val_buf = np.zeros(cfg.num_steps, dtype=np.float32)

    episode_idx = 0
    env, learner_idx, opponents, observations = _make_episode(episode_idx)
    learner_name = f"player_{learner_idx}"
    was_alive = True
    ep_ticks = 0
    ep_return = 0.0
    ep_kills = 0
    ep_wins = 0

    recent_returns: list[float] = []
    recent_kills: list[int] = []
    recent_wins: list[int] = []
    best_mean_return = -float("inf")

    num_updates = max(1, cfg.total_timesteps // cfg.num_steps)
    global_step = 0
    start_time = time.perf_counter()

    print(
        f"Starting PPO + self-play | device={device} | arenas={arenas} | "
        f"total_timesteps={cfg.total_timesteps} | updates={num_updates}"
    )

    for update in range(1, num_updates + 1):
        if cfg.anneal_lr:
            frac = 1.0 - (update - 1.0) / float(num_updates)
            optimizer.param_groups[0]["lr"] = frac * cfg.learning_rate

        model.eval()
        for step_idx in range(cfg.num_steps):
            raw_obs = np.asarray(observations[learner_name], dtype=np.float32).reshape(OBS_DIM)
            if obs_rms is not None:
                obs_rms.update(raw_obs)
                norm_obs = obs_rms.normalize(raw_obs)
            else:
                norm_obs = np.clip(np.nan_to_num(raw_obs, nan=0.0), -100.0, 100.0).astype(
                    np.float32
                )

            obs_buf[step_idx] = norm_obs
            with torch.inference_mode():
                obs_t = torch.from_numpy(norm_obs).unsqueeze(0).to(device)
                act_t, logp_t, _, val_t = model.get_action_and_value(obs_t)

            learner_act = np.clip(
                act_t.squeeze(0).cpu().numpy().astype(np.float32), ACTION_LOW, ACTION_HIGH
            )
            act_buf[step_idx] = learner_act
            logp_buf[step_idx] = float(logp_t.item())
            val_buf[step_idx] = float(val_t.item())

            actions: dict[str, np.ndarray] = {}
            for agent_id in env.agents:
                if agent_id == learner_name:
                    actions[agent_id] = learner_act
                else:
                    opp_obs = np.asarray(observations[agent_id], dtype=np.float32)
                    actions[agent_id] = opponents[agent_id].act(opp_obs)

            next_obs, rewards, terminations, truncations, infos = env.step(actions)
            ep_ticks += 1
            global_step += 1

            snapshot = env.get_snapshot() if hasattr(env, "get_snapshot") else None
            base_rew = float(rewards.get(learner_name, 0.0))
            shaped_rew, is_alive, step_stats = _compute_shaped_reward(
                learner_idx=learner_idx,
                base_reward=base_rew,
                was_alive=was_alive,
                snapshot=snapshot,
                reward_cfg=reward_cfg,
            )
            was_alive = is_alive
            ep_kills += step_stats["kills"]

            env_done = (
                (not env.agents)
                or all(
                    terminations.get(a, False) or truncations.get(a, False)
                    for a in env.possible_agents
                )
                or (ep_ticks >= cfg.max_episode_ticks)
            )
            learner_done = bool(
                env_done
                or terminations.get(learner_name, False)
                or truncations.get(learner_name, False)
                or not is_alive
            )

            # Award win bonus if learner won the round
            won_round = False
            if env_done:
                winner_id = None
                if isinstance(infos, dict):
                    learner_info = infos.get(learner_name, {})
                    if isinstance(learner_info, dict) and "winner_id" in learner_info:
                        winner_id = learner_info["winner_id"]
                if winner_id is None and snapshot is not None:
                    alive_ids = [
                        int(p["id"]) for p in snapshot.get("players", []) if p.get("alive")
                    ]
                    if len(alive_ids) == 1:
                        winner_id = alive_ids[0]
                if winner_id == learner_idx:
                    shaped_rew += reward_cfg.win_bonus
                    won_round = True
                    ep_wins += 1

            rew_buf[step_idx] = shaped_rew
            done_buf[step_idx] = 1.0 if learner_done else 0.0
            ep_return += shaped_rew
            observations = next_obs

            if learner_done:
                recent_returns.append(ep_return)
                recent_kills.append(ep_kills)
                recent_wins.append(1 if won_round else 0)
                if len(recent_returns) > 50:
                    recent_returns.pop(0)
                    recent_kills.pop(0)
                    recent_wins.pop(0)

                close_fn = getattr(env, "close", None)
                if callable(close_fn):
                    close_fn()
                episode_idx += 1
                env, learner_idx, opponents, observations = _make_episode(episode_idx)
                learner_name = f"player_{learner_idx}"
                was_alive = True
                ep_ticks = 0
                ep_return = 0.0
                ep_kills = 0

        # Bootstrap value & compute GAE
        with torch.inference_mode():
            next_raw = np.asarray(observations[learner_name], dtype=np.float32).reshape(OBS_DIM)
            next_norm = (
                obs_rms.normalize(next_raw)
                if obs_rms is not None
                else np.clip(np.nan_to_num(next_raw, nan=0.0), -100.0, 100.0).astype(np.float32)
            )
            next_value = float(
                model.get_value(torch.from_numpy(next_norm).unsqueeze(0).to(device)).item()
            )

        advantages = np.zeros(cfg.num_steps, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(cfg.num_steps)):
            next_nonterminal = 1.0 - done_buf[t]
            next_val = next_value if t == cfg.num_steps - 1 else val_buf[t + 1]
            delta = rew_buf[t] + cfg.gamma * next_val * next_nonterminal - val_buf[t]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
            advantages[t] = last_gae
        returns = advantages + val_buf

        # PPO minibatch updates
        model.train()
        b_obs = torch.from_numpy(obs_buf).to(device)
        b_act = torch.from_numpy(act_buf).to(device)
        b_logp = torch.from_numpy(logp_buf).to(device)
        b_adv = torch.from_numpy(advantages).to(device)
        b_ret = torch.from_numpy(returns).to(device)

        batch_size = cfg.num_steps
        minibatch_size = max(1, batch_size // cfg.num_minibatches)
        pg_loss_val = 0.0
        v_loss_val = 0.0
        ent_loss_val = 0.0

        for _ in range(cfg.update_epochs):
            inds = rng.permutation(batch_size)
            for start in range(0, batch_size, minibatch_size):
                mb_inds = inds[start : start + minibatch_size]
                _, new_logp, entropy, new_val = model.get_action_and_value(
                    b_obs[mb_inds], b_act[mb_inds]
                )
                log_ratio = new_logp - b_logp[mb_inds]
                ratio = torch.exp(log_ratio)

                mb_adv = b_adv[mb_inds]
                if mb_adv.numel() > 1:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss = 0.5 * ((new_val - b_ret[mb_inds]) ** 2).mean()
                ent_loss = entropy.mean()
                loss = pg_loss - cfg.ent_coef * ent_loss + cfg.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

                pg_loss_val = float(pg_loss.item())
                v_loss_val = float(v_loss.item())
                ent_loss_val = float(ent_loss.item())

        # Refresh self-play snapshot pool
        if update % max(1, cfg.snapshot_interval) == 0:
            snapshot_pool.append(SnapshotOpponent(torch, model.actor, obs_rms))
            if len(snapshot_pool) > cfg.max_pool_size:
                snapshot_pool.pop(0)

        mean_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
        mean_kills = float(np.mean(recent_kills)) if recent_kills else 0.0
        win_rate = float(np.mean(recent_wins)) if recent_wins else 0.0
        sps = int(global_step / max(1e-6, time.perf_counter() - start_time))

        print(
            f"[update {update:>4}/{num_updates}] step={global_step:>7} | sps={sps:>5} | "
            f"ret={mean_ret:>6.2f} | kills={mean_kills:.2f} | win={win_rate:.2f} | "
            f"pg={pg_loss_val:.3f} | vf={v_loss_val:.3f} | ent={ent_loss_val:.3f} | "
            f"pool={len(snapshot_pool)}"
        )

        if mean_ret >= best_mean_return:
            best_mean_return = mean_ret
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

    close_fn = getattr(env, "close", None)
    if callable(close_fn):
        close_fn()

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
        "best_mean_return": round(best_mean_return, 4),
        "recent_mean_return": round(float(np.mean(recent_returns)) if recent_returns else 0.0, 4),
        "recent_win_rate": round(float(np.mean(recent_wins)) if recent_wins else 0.0, 4),
        "total_wins": ep_wins,
        "artifacts": final_artifacts,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training complete. Saved artifacts to {out_dir}: {final_artifacts}")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CleanRL-style PPO + self-play baseline trainer for Boomerang Fu."
    )
    parser.add_argument("--total-timesteps", type=int, default=500_000)
    parser.add_argument("--num-steps", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--snapshot-interval", type=int, default=5)
    parser.add_argument("--max-pool-size", type=int, default=8)
    parser.add_argument("--self-play-prob", type=float, default=0.6)
    parser.add_argument("--arenas", type=str, default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="runs/ppo_baseline")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
    )
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Also export deterministic ONNX policy (`policy_latest.onnx` / `policy_best.onnx`).",
    )
    parser.add_argument(
        "--no-normalize-obs",
        action="store_true",
        help="Disable running observation mean/variance normalization.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 512-step smoke test to verify training, checkpointing, and export.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = TrainConfig(
        total_timesteps=args.total_timesteps,
        num_steps=args.num_steps,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_coef=args.clip_coef,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        update_epochs=args.update_epochs,
        num_minibatches=args.num_minibatches,
        hidden_size=args.hidden_size,
        normalize_obs=not args.no_normalize_obs,
        snapshot_interval=args.snapshot_interval,
        max_pool_size=args.max_pool_size,
        self_play_prob=args.self_play_prob,
        arenas=args.arenas,
        seed=args.seed,
        out_dir=args.out_dir,
        device=args.device,
        export_onnx=args.export_onnx,
        smoke_test=args.smoke_test,
    )
    reward_cfg = RewardConfig()
    try:
        train(cfg, reward_cfg)
    except (ImportError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
