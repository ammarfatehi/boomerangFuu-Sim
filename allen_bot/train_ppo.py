"""CleanRL-style PPO loop for allen-bot on obs v2 (replaces PuffeRL, D24).

Key properties (HANDOFF.md step 1):
- Uses allen_bot.env.AllenVecEnv on obs v2 (269 floats), frame_skip=2, gamma=0.998, ent=0.001.
- Masks dead learner rows cleanly out of GAE, advantage normalization, actor loss, and critic loss.
- Adaptive actor learning rate targeting approx-KL ~ 0.01 (no blind cosine decay to zero).
- Separate actor & critic optimizers so critic runs more epochs than actor (default 4 actor + 2 extra critic = 6)
  without perturbing actor representations.

Usage:
    python -m allen_bot.train_ppo --total 2_000_000 --envs 128 --out runs/v2_smoke
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from allen_bot.env import ACTION_NVEC, OBS_DIM_V2, AllenVecEnv
from allen_bot.features import TOTAL_FEAT_DIM
from allen_bot.policy import AllenPolicy, HIDDEN
from allen_bot.reward import RewardCfg


def compute_masked_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminals: torch.Tensor,
    masks: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and returns with dead-row masking.

    All inputs have shape (T, B) except next_value (B,).
    - Where masks[t] is False (seat already dead before step t): adv[t] = 0, ret[t] = 0, and
      the running GAE trace resets so future-round returns never leak backward through dead ticks.
    - Where masks[t] is True and terminals[t] is True (seat died or round ended on step t):
      next_value is zeroed and running GAE resets cleanly.
    """
    T, B = rewards.shape
    advantages = torch.zeros((T, B), dtype=torch.float32, device=rewards.device)
    lastgaelam = torch.zeros(B, dtype=torch.float32, device=rewards.device)
    mask_f = masks.float()
    term_f = terminals.float()
    for t in reversed(range(T)):
        nxt_val = next_value if t == T - 1 else values[t + 1]
        nonterminal = (1.0 - term_f[t]) * mask_f[t]
        delta = (rewards[t] + gamma * nxt_val * nonterminal - values[t]) * mask_f[t]
        lastgaelam = (delta + gamma * gae_lambda * nonterminal * lastgaelam) * mask_f[t]
        advantages[t] = lastgaelam
    returns = (advantages + values) * mask_f
    return advantages, returns


def adapt_lr_for_kl(
    lr: float,
    approx_kl: float,
    target_kl: float,
    lr_min: float = 1e-5,
    lr_max: float = 3e-3,
    factor: float = 1.5,
) -> float:
    """IsaacGym/Schulman adaptive-KL LR controller with [0.5x, 2.0x] deadband."""
    if approx_kl > target_kl * 2.0:
        return max(lr_min, lr / factor)
    if approx_kl < target_kl * 0.5:
        return min(lr_max, lr * factor)
    return lr


def ppo_update(
    policy: AllenPolicy,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    b_obs: torch.Tensor,
    b_actions: torch.Tensor,
    b_logprobs: torch.Tensor,
    b_advantages: torch.Tensor,
    b_returns: torch.Tensor,
    b_masks: torch.Tensor,
    *,
    update_epochs: int = 4,
    critic_extra_epochs: int = 2,
    minibatch_size: int = 4096,
    clip_coef: float = 0.2,
    ent_coef: float = 0.001,
    max_grad_norm: float = 0.5,
    target_kl: float = 0.01,
    lr_min: float = 1e-5,
    lr_max: float = 3e-3,
    kl_adapt_factor: float = 1.5,
    critic_only: bool = False,
) -> dict[str, float]:
    """Run one PPO update strictly over alive (`b_masks == True`) rows."""
    active = b_masks.reshape(-1)
    alive_frac = float(active.float().mean().item())
    obs_a = b_obs.reshape(-1, b_obs.shape[-1])[active]
    act_a = b_actions.reshape(-1, b_actions.shape[-1])[active]
    logp_a = b_logprobs.reshape(-1)[active]
    adv_a = b_advantages.reshape(-1)[active]
    ret_a = b_returns.reshape(-1)[active]
    n_active = obs_a.shape[0]
    if n_active == 0:
        return {"alive_frac": 0.0, "n_active": 0}

    mb = min(minibatch_size, n_active)
    pg_losses, v_losses, ent_losses, kls, clipfracs = [], [], [], [], []
    actor_epochs_done = 0
    early_stopped = False

    # --- Phase 1: Joint actor + critic epochs (update_epochs, default 4)
    for _epoch in range(update_epochs):
        perm = torch.randperm(n_active, device=obs_a.device)
        epoch_kls = []
        for start in range(0, n_active, mb):
            idx = perm[start : start + mb]
            if idx.numel() < 2:
                continue
            mb_obs = obs_a[idx]
            mb_act = act_a[idx]
            mb_old_logp = logp_a[idx]
            mb_ret = ret_a[idx]

            # Critic step (always runs)
            new_val = policy.get_value(mb_obs)
            v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()
            critic_opt.zero_grad(set_to_none=True)
            v_loss.backward()
            nn.utils.clip_grad_norm_(policy.critic_parameters(), max_grad_norm)
            critic_opt.step()
            v_losses.append(float(v_loss.item()))

            # Actor step
            if not critic_only:
                logits = policy.actor_logits(mb_obs)
                dists = [torch.distributions.Categorical(logits=lg) for lg in logits]
                new_logp = sum(d.log_prob(mb_act[:, i]) for i, d in enumerate(dists))
                entropy = sum(d.entropy() for d in dists)

                logratio = new_logp - mb_old_logp
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    clipfrac = ((ratio - 1.0).abs() > clip_coef).float().mean()
                    epoch_kls.append(float(approx_kl.item()))
                    kls.append(float(approx_kl.item()))
                    clipfracs.append(float(clipfrac.item()))

                mb_adv = adv_a[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                ent_loss = entropy.mean()
                loss = pg_loss - ent_coef * ent_loss

                actor_opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.actor_parameters(), max_grad_norm)
                actor_opt.step()

                pg_losses.append(float(pg_loss.item()))
                ent_losses.append(float(ent_loss.item()))

        if not critic_only:
            actor_epochs_done += 1
            if epoch_kls and float(np.mean(epoch_kls)) > target_kl * 2.5:
                early_stopped = True
                break

    # --- Phase 2: Extra critic-only epochs (never touches actor weights)
    extra_v_epochs = critic_extra_epochs + (update_epochs - actor_epochs_done if early_stopped else 0)
    for _epoch in range(extra_v_epochs):
        perm = torch.randperm(n_active, device=obs_a.device)
        for start in range(0, n_active, mb):
            idx = perm[start : start + mb]
            if idx.numel() < 2:
                continue
            new_val = policy.get_value(obs_a[idx])
            v_loss = 0.5 * ((new_val - ret_a[idx]) ** 2).mean()
            critic_opt.zero_grad(set_to_none=True)
            v_loss.backward()
            nn.utils.clip_grad_norm_(policy.critic_parameters(), max_grad_norm)
            critic_opt.step()
            v_losses.append(float(v_loss.item()))

    # --- Adaptive LR targeting approx-KL
    mean_kl = float(np.mean(kls)) if kls else 0.0
    cur_lr = float(actor_opt.param_groups[0]["lr"])
    if not critic_only and kls:
        new_lr = adapt_lr_for_kl(cur_lr, mean_kl, target_kl, lr_min=lr_min, lr_max=lr_max, factor=kl_adapt_factor)
        actor_opt.param_groups[0]["lr"] = new_lr
    else:
        new_lr = cur_lr

    # Explained variance on active rows
    with torch.no_grad():
        pred_v = policy.get_value(obs_a)
        var_y = ret_a.var()
        ev = float((1.0 - (ret_a - pred_v).var() / (var_y + 1e-8)).item()) if var_y > 1e-8 else 0.0

    return {
        "alive_frac": alive_frac,
        "n_active": int(n_active),
        "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "v_loss": float(np.mean(v_losses)) if v_losses else 0.0,
        "entropy": float(np.mean(ent_losses)) if ent_losses else 0.0,
        "approx_kl": mean_kl,
        "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
        "explained_variance": ev,
        "lr": new_lr,
        "actor_epochs": float(actor_epochs_done),
        "critic_epochs": float(actor_epochs_done + extra_v_epochs if not critic_only else update_epochs + critic_extra_epochs),
    }


@torch.no_grad()
def evaluate_vs(
    policy: AllenPolicy,
    device: str | torch.device,
    opponent: str,
    learner_seats: int = 1,
    envs: int = 64,
    ticks: int = 4600,
    seed: int = 1234,
    frame_skip: int = 2,
    greedy: bool = False,
) -> dict[str, float]:
    """Evaluate 1 learner seat vs 5 fixed opponents on obs v2."""
    mix = {"aimbot": (1, 0, 0), "chaser": (0, 1, 0), "spammer": (0, 0, 1)}[opponent]
    env = AllenVecEnv(
        num_envs=envs,
        learner_seats=learner_seats,
        opp_mix=mix,
        aimbot_skill=(1.0, 1.0),
        seed=seed,
        frame_skip=frame_skip,
        obs_version=2,
        use_features=(policy.obs_dim == TOTAL_FEAT_DIM),
    )
    env.shaping_scale = 0.0
    obs = env.reset()
    for _ in range(ticks // frame_skip):
        logits = policy.actor_logits(torch.as_tensor(obs, device=device))
        if greedy:
            act = torch.stack([lg.argmax(dim=-1) for lg in logits], dim=-1)
        else:
            act = torch.stack([torch.distributions.Categorical(logits=lg).sample() for lg in logits], dim=-1)
        obs, *_ = env.step(act.cpu().numpy())
    infos = env.pop_infos()
    if not infos:
        return {"episodes": 0}
    wins = float(np.mean([i["win"] for i in infos]))
    return {
        "episodes": len(infos),
        "win_per_seat": float(wins / learner_seats),
        "kills_per_seat": float(np.mean([i["kills"] for i in infos]) / learner_seats),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=2_000_000)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--learner-seats", type=int, default=3)
    ap.add_argument("--num-steps", type=int, default=128)
    ap.add_argument("--opp-mix", type=float, nargs=3, default=(0.6, 0.2, 0.2))
    ap.add_argument("--skill", type=float, nargs=2, default=(0.3, 1.0))
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--critic-lr", type=float, default=5e-4)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--lr-max", type=float, default=3e-3)
    ap.add_argument("--target-kl", type=float, default=0.01)
    ap.add_argument("--kl-adapt-factor", type=float, default=1.5)
    ap.add_argument("--update-epochs", type=int, default=4)
    ap.add_argument("--critic-extra-epochs", type=int, default=2)
    ap.add_argument("--minibatch-size", type=int, default=4096)
    ap.add_argument("--clip-coef", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.001)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--frame-skip", type=int, default=2)
    ap.add_argument("--shaping-anneal", type=float, default=0.6)
    ap.add_argument("--shaping-floor", type=float, default=0.1)
    ap.add_argument("--eval-every-steps", type=int, default=1_000_000)
    ap.add_argument("--eval-envs", type=int, default=48)
    ap.add_argument("--eval-ticks", type=int, default=4600)
    ap.add_argument("--out", default="runs/ppo_v2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None)
    ap.add_argument("--critic-warmup-updates", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)

    env = AllenVecEnv(
        num_envs=args.envs,
        learner_seats=args.learner_seats,
        opp_mix=tuple(args.opp_mix),
        aimbot_skill=tuple(args.skill),
        seed=args.seed,
        reward_cfg=RewardCfg(gamma=args.gamma),
        frame_skip=args.frame_skip,
        obs_version=2,
    )
    policy = AllenPolicy(hidden=HIDDEN, obs_dim=env.obs_dim).to(device)
    if args.init:
        policy.load_state_dict(torch.load(args.init, map_location=device, weights_only=True))

    actor_opt = torch.optim.Adam(policy.actor_parameters(), lr=args.lr, eps=1e-5)
    critic_opt = torch.optim.Adam(policy.critic_parameters(), lr=args.critic_lr, eps=1e-5)

    T = args.num_steps
    B = env.num_agents
    n_heads = len(ACTION_NVEC)
    b_obs = torch.zeros((T, B, env.obs_dim), dtype=torch.float32, device=device)
    b_acts = torch.zeros((T, B, n_heads), dtype=torch.int64, device=device)
    b_logp = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_vals = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_rews = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_terms = torch.zeros((T, B), dtype=torch.bool, device=device)
    b_masks = torch.zeros((T, B), dtype=torch.bool, device=device)

    obs_np = env.reset(args.seed)
    global_step = 0
    update = 0
    best_score = -1.0
    next_eval = args.eval_every_steps
    recent: list[dict] = []
    t0 = time.time()

    with open(out / "metrics.jsonl", "a") as log_f:
        while global_step < args.total:
            update += 1
            frac = global_step / max(args.total, 1)
            env.shaping_scale = max(args.shaping_floor, 1.0 - frac / max(args.shaping_anneal, 1e-6))

            # --- Collect rollout
            t_col = time.time()
            policy.eval()
            with torch.no_grad():
                for t in range(T):
                    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                    b_obs[t] = obs_t
                    act_t, logp_t, _ent, val_t = policy.get_action_and_value(obs_t)
                    b_acts[t] = act_t
                    b_logp[t] = logp_t
                    b_vals[t] = val_t

                    obs_np, rew_np, term_np, _trunc_np, mask_np = env.step(act_t.cpu().numpy())
                    b_rews[t] = torch.as_tensor(rew_np, dtype=torch.float32, device=device)
                    b_terms[t] = torch.as_tensor(term_np, dtype=torch.bool, device=device)
                    b_masks[t] = torch.as_tensor(mask_np, dtype=torch.bool, device=device)

                next_obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                next_val = policy.get_value(next_obs_t) * torch.as_tensor(
                    env.current_alive(), dtype=torch.float32, device=device
                )

            global_step += T * B
            collect_s = time.time() - t_col

            infos = env.pop_infos()
            recent.extend(infos)
            recent = recent[-400:]

            # --- Masked GAE + PPO update
            t_upd = time.time()
            b_adv, b_ret = compute_masked_gae(
                b_rews, b_vals, b_terms, b_masks, next_val, gamma=args.gamma, gae_lambda=args.gae_lambda
            )
            policy.train()
            upd_stats = ppo_update(
                policy,
                actor_opt,
                critic_opt,
                b_obs,
                b_acts,
                b_logp,
                b_adv,
                b_ret,
                b_masks,
                update_epochs=args.update_epochs,
                critic_extra_epochs=args.critic_extra_epochs,
                minibatch_size=args.minibatch_size,
                clip_coef=args.clip_coef,
                ent_coef=args.ent,
                max_grad_norm=args.max_grad_norm,
                target_kl=args.target_kl,
                lr_min=args.lr_min,
                lr_max=args.lr_max,
                kl_adapt_factor=args.kl_adapt_factor,
                critic_only=update <= args.critic_warmup_updates,
            )
            update_s = time.time() - t_upd

            rec: dict[str, float | int] = {
                "step": global_step,
                "update": update,
                "sps": global_step / max(time.time() - t0, 1e-6),
                "collect_s": collect_s,
                "update_s": update_s,
                "shaping": env.shaping_scale,
                "time": time.time() - t0,
                **{f"loss/{k}": v for k, v in upd_stats.items()},
            }
            if recent:
                for k in ("win", "learner_return", "kills"):
                    rec[f"train/{k}"] = float(np.mean([r[k] for r in recent if k in r]))
            rec["train/episodes_window"] = len(recent)

            if global_step >= next_eval or global_step >= args.total:
                next_eval += args.eval_every_steps
                policy.eval()
                for opp in ("aimbot", "chaser"):
                    for greedy in (False, True):
                        ev_res = evaluate_vs(
                            policy, device, opp, envs=args.eval_envs, ticks=args.eval_ticks,
                            frame_skip=args.frame_skip, greedy=greedy
                        )
                        tag = f"eval_{opp}" + ("_greedy" if greedy else "")
                        rec.update({f"{tag}/{k}": v for k, v in ev_res.items()})
                policy.train()
                score = max(rec.get("eval_aimbot/win_per_seat", 0.0), rec.get("eval_aimbot_greedy/win_per_seat", 0.0)) + \
                    0.5 * max(rec.get("eval_chaser/win_per_seat", 0.0), rec.get("eval_chaser_greedy/win_per_seat", 0.0))
                torch.save(policy.state_dict(), out / "latest.pt")
                if score > best_score:
                    best_score = score
                    torch.save(policy.state_dict(), out / "best.pt")
                print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
            elif update % 5 == 0 or update == 1:
                summary = {k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()
                           if k in ("step", "update", "sps", "train/win", "train/kills", "train/learner_return",
                                    "loss/alive_frac", "loss/approx_kl", "loss/lr", "loss/entropy",
                                    "loss/explained_variance", "loss/v_loss")}
                print(json.dumps(summary), flush=True)

            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()

    torch.save(policy.state_dict(), out / "final.pt")


if __name__ == "__main__":
    main()
