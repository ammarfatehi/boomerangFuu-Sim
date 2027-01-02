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
import math
import os
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from allen_bot import awake, speedups
from allen_bot.cardplay import foes_too, plays as card_plays
from allen_bot.graphed import Later, Steps, Taped, fused, set_lr, wanted
from allen_bot.env import ACTION_NVEC, OBS_DIM_V2, PACE, PACE_SLOTS, AllenVecEnv
from allen_bot.scenarios import scenario_jsons
from allen_bot.drills import zone_drill_jsons
from allen_bot.features import PATH_START, TOTAL_FEAT_DIM, TOTAL_FEAT_DIM_GRID, TOTAL_FEAT_DIM_OOB, TOTAL_FEAT_DIM_PATH
from allen_bot.goals import CHOOSE, N_GOALS, spread as goal_spread
from allen_bot.recall import GOAL_W
from allen_bot.policy import SELF_ENV_DIM, AllenPolicy, DEFAULT_CRITIC_GRID, HIDDEN, LABEL_DIM, arch_from_state_dict, critic_grid_of, is_oracle, force_press, joint_logp_entropy
from allen_bot.reward import RewardCfg
from allen_bot.teachers import OldSelf, Teachers, same_inputs, teach_kl




def late_pay(rew: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """D68: pay for a kill after his own death arrives on a dead row (mask False): it goes to that seat's last live row. (T, B) each.
    If he died in the rollout before, that row is learned from already: the pay is dropped (0 of the 3 late kills of 352 rounds that were counted)."""
    rew, last = rew.astype(np.float32), np.full(rew.shape[1], -1)
    for t, m in enumerate(mask):
        late = ~m & (rew[t] != 0)
        if late.any():
            i = np.flatnonzero(late & (last >= 0))
            rew[last[i], i] += rew[t, i]
            rew[t, late] = 0.0
        last = np.where(m, t, last)
    return rew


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


def _mean(xs: list) -> float:
    """Mean of a list of scalar tensors, read from the device once."""
    return float(torch.stack(xs).mean()) if xs else 0.0


def make_actor_opt(policy: AllenPolicy, lr: float, wd: float) -> torch.optim.Optimizer:
    if wd <= 0:
        return torch.optim.Adam(policy.actor_parameters(), lr=lr, eps=1e-5, **fused(policy.actor_parameters()))
    ps = policy.actor_parameters()  # D116: decoupled decay on matrices only
    return torch.optim.AdamW([{"params": [p for p in ps if p.ndim > 1], "weight_decay": wd},
                              {"params": [p for p in ps if p.ndim <= 1], "weight_decay": 0.0}], lr=lr, eps=1e-5)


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
    b_priv: torch.Tensor | None = None,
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
    rehearse: "Rehearsal | None" = None,
    route_bc: float = 0.0,
    route_far: float = 6.0,
    route_throw_far: float = 0.0,
    b_temp: torch.Tensor | None = None,
    b_press: torch.Tensor | None = None,
    b_decided: torch.Tensor | None = None,
    button_ent: float = 1.0,
    b_teach: torch.Tensor | None = None,
    teach_coef: float = 0.0,
    rnn=None,
    goals: tuple | None = None,
    rated: tuple | None = None,
    b_logp_now: torch.Tensor | None = None,
    steps=None,
    later: bool = False,
    explain: bool = True,
    beside=None,
) -> dict[str, float]:
    """Run one PPO update strictly over alive (`b_masks == True`) rows. steps: graphed.Steps, the same steps replayed from recordings on the card.
    later: the critic's steps are not taken but handed back under "later" (graphed.Later).
    explain: how much of the returns the critic foresees, for the log: it reads the whole rollout once more for that.
    beside: beside.Critic, the critic learns on the processor, at the same time; handed back under "later" too."""
    active = b_masks.reshape(-1)
    live_rows = active.nonzero().reshape(-1)
    n_active = live_rows.shape[0]
    if goals is not None:  # D177: (log-prob of the place alone, pay for walking there, its weight, how many times --ent for the place)
        g_logp_a, g_walk_a = goals[0].reshape(-1)[active], goals[1].reshape(-1)[active] * goals[2]
        g_ents: list[torch.Tensor] = []
    alive_frac = float(active.float().mean().item()) if steps is None else n_active / active.numel()
    ret_a = b_returns.reshape(-1)[live_rows]
    if steps is None:  # the recorded steps have copies of their own
        obs_a = b_obs.reshape(-1, b_obs.shape[-1])[active]
        priv_a = b_priv.reshape(-1, b_priv.shape[-1])[active] if b_priv is not None else None
        act_a = b_actions.reshape(-1, b_actions.shape[-1])[active]
        logp_a = b_logprobs.reshape(-1)[active]
        now_a = logp_a if b_logp_now is None else b_logp_now.reshape(-1)[active]  # --overlap: the net this update starts from, not the one that played
        adv_a = b_advantages.reshape(-1)[active]
        temp_a = b_temp.reshape(-1)[active] if b_temp is not None else None
    press_a = b_press.reshape(-1)[active] if b_press is not None else None  # D118
    dec_a = b_decided.reshape(-1)[active] if b_decided is not None else None
    teach_a = b_teach.reshape(-1, b_teach.shape[-1])[active] if b_teach is not None and steps is None else None  # D102, D249
    teach_kls: list[torch.Tensor] = []
    if n_active == 0:
        return {"alive_frac": 0.0, "n_active": 0}

    jobs: list = []
    if beside is not None:
        from allen_bot.beside import Steps as Beside
        jobs, live_here = Beside(beside, b_returns.reshape(-1).cpu()), live_rows.cpu()
    later = later or beside is not None
    draw = lambda perm: perm if beside is None else live_here[perm.cpu()]  # the rows of the critic's steps, where it learns
    mb = min(minibatch_size, n_active)
    pg_losses, v_losses, ent_losses, kls, clipfracs = [], [], [], [], []
    rbc_losses, rbc_acc = [], []
    reh_kls: list[float] = []
    actor_epochs_done = 0
    auxs: list[torch.Tensor] = []
    pulls: list[torch.Tensor] = []
    if rnn is not None:  # D158: the actor learns from whole stretches of play; the critic keeps its shuffled rows
        alive_np = b_masks.cpu().numpy()
        row_of = (torch.cumsum(active.long(), 0) - 1).reshape(b_masks.shape)
    early_stopped = False
    if steps is not None:
        assert critic_extra_epochs == 0 and not critic_only and rnn is not None
        steps.load(b_obs, b_priv, b_actions, b_logprobs, b_logprobs if b_logp_now is None else b_logp_now, b_advantages, b_returns, b_temp, b_teach, b_decided, goals)

    def critic_step(idx) -> torch.Tensor:
        """uses privileged state when enabled"""
        if steps is not None:
            return steps.critic(live_rows[idx], mb)
        new_val = policy.get_value(obs_a[idx], priv=priv_a[idx] if priv_a is not None else None)
        v_loss = 0.5 * ((new_val - ret_a[idx]) ** 2).mean()
        critic_opt.zero_grad(set_to_none=True)
        v_loss.backward()
        nn.utils.clip_grad_norm_(policy.critic_parameters(), max_grad_norm)
        critic_opt.step()
        return v_loss.detach()

    # --- Phase 1: Joint actor + critic epochs (update_epochs, default 4)
    for _epoch in range(update_epochs):
        perm = torch.randperm(n_active, device=b_obs.device)
        for_critic = draw(perm)
        epoch_kls = []
        stretches = None
        if rnn is not None:
            drawn = rnn.batches(alive_np, mb)[:n_active // mb + (n_active % mb >= 2)]  # one for each step of the critic below
            if critic_only:
                stretches = iter(())
            elif rehearse is None and rated is None:
                stretches = iter(rnn.prepare(drawn))
            else:  # those two draw random numbers of their own in between
                stretches = (rnn.prepare([b])[0] for b in drawn)
        for start in range(0, n_active, mb):
            idx = perm[start : start + mb]
            if idx.numel() < 2:
                continue
            if later:
                jobs.append(for_critic[start : start + mb])
            else:  # always, also when only the critic learns
                v_losses.append(critic_step(idx))
            if steps is not None:
                if (cut := next(stretches, None)) is not None:
                    got = steps.actor(cut)
                    if goals is not None:
                        g_ents.append(got[-1])
                        got = got[:-1]
                    if b_teach is not None:
                        teach_kls.append(got[-1])
                        got = got[:-1]
                    for l, v in zip((pg_losses, ent_losses, kls, clipfracs), got):
                        l.append(v)
                    epoch_kls.append(got[2])
                    if len(got) > 4:
                        auxs.append(got[4:])
                continue
            mb_obs = obs_a[idx]
            mb_priv = priv_a[idx] if priv_a is not None else None
            mb_act = act_a[idx]
            mb_old_logp = logp_a[idx]

            # Actor step
            if stretches is not None and not critic_only:
                if (cut := next(stretches, None)) is None:
                    continue
                idx = row_of[:, cut["seats"]].reshape(-1)[cut["picks"]]
                mb_obs, mb_act, mb_old_logp = obs_a[idx], act_a[idx], logp_a[idx]
            if not critic_only:
                logits = rnn.logits(cut) if rnn is not None else policy.actor_logits(mb_obs, mb_priv)
                said = logits
                if temp_a is not None:  # D87: same temperature as when these actions were sampled, so ratios start at 1
                    logits = [lg / temp_a[idx][:, None] for lg in logits]
                if press_a is not None:
                    logits = force_press(logits, press_a[idx])
                dists = [torch.distributions.Categorical(logits=lg) for lg in logits]
                new_logp, entropy = joint_logp_entropy(dists, mb_act, dec_a[idx] if dec_a is not None else None, button_ent)

                logratio = new_logp - mb_old_logp
                ratio = logratio.exp()
                with torch.no_grad():
                    moved = logratio if b_logp_now is None else new_logp - now_a[idx]
                    approx_kl = ((ratio - 1.0) - logratio).mean() if b_logp_now is None else ((moved.exp() - 1.0) - moved).mean()
                    clipfrac = ((ratio - 1.0).abs() > clip_coef).float().mean()
                    epoch_kls.append(approx_kl)
                    kls.append(approx_kl)
                    clipfracs.append(clipfrac)

                mb_adv = adv_a[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                ent_loss = entropy.mean()
                if goals is not None:  # D177: the moves are paid for the walk too, the place only by kills and deaths
                    r_goal = dists[1].log_prob(mb_act[:, 1]) - g_logp_a[idx]
                    clipped = lambda lr, adv: torch.max(-adv * lr.exp(), -adv * torch.clamp(lr.exp(), 1.0 - clip_coef, 1.0 + clip_coef))
                    g_ent = goal_spread(dists[1].logits, obs_a[idx]).mean()
                    pg_loss = clipped(logratio - r_goal, mb_adv + g_walk_a[idx]).mean() + clipped(r_goal, mb_adv).mean()
                    ent_loss = dists[0].entropy().mean() + g_ent * goals[3]
                    g_ents.append(g_ent.detach())
                loss = pg_loss - ent_coef * ent_loss
                if rated is not None and (r_loss := rated[0].loss(policy)) is not None:  # D186: (the rated moments, weight)
                    if not pulls:  # how hard each of the two pushes the net, once per update
                        _n = lambda l: torch.sqrt(sum((g ** 2).sum() for g in torch.autograd.grad(l, policy.actor_parameters(), retain_graph=True, allow_unused=True) if g is not None)).detach()
                        pushes = _n(loss), _n(rated[1] * r_loss)
                    loss = loss + rated[1] * r_loss
                    pulls.append(r_loss.detach())
                if teach_a is not None:  # D102: pull towards the teacher for this round's enemy
                    t_kl = teach_kl(said, teach_a[idx])
                    loss = loss + teach_coef * t_kl
                    teach_kls.append(t_kl.detach())
                if rehearse is not None:  # D54: keep the teacher's behaviour on recorded 6p fight states
                    reh_kl = rehearse.kl(policy)
                    loss = loss + rehearse.coef * reh_kl
                    reh_kls.append(reh_kl.detach())
                if route_bc > 0 and mb_obs.shape[-1] == TOTAL_FEAT_DIM_PATH:  # D62: imitation of the route when far
                    pf = mb_obs[:, PATH_START:PATH_START + 5]
                    far = (pf[:, 0] > 0.5) & (pf[:, 3] * 40.0 > route_far) & ((pf[:, 1].abs() + pf[:, 2].abs()) > 0)
                    if far.any():
                        n_dirs = logits[0].shape[-1] - 1
                        ang = torch.atan2(pf[far, 2], pf[far, 1])
                        tgt = torch.remainder(torch.round(ang / (2 * math.pi / n_dirs)), n_dirs).long()
                        lg0 = logits[0][far]
                        rbc = nn.functional.cross_entropy(lg0, tgt)
                        hint = pf[:, 4] > 0.5  # slash when a crate / needed switch is right there
                        if hint.any():
                            rbc = rbc + nn.functional.cross_entropy(logits[3][hint], torch.ones(int(hint.sum()), dtype=torch.long, device=pf.device))
                        if route_throw_far > 0:  # D64: don't walk around charging a throw while far (it slows you)
                            tf = pf[:, 0].gt(0.5) & (pf[:, 3] * 40.0 > route_throw_far)
                            if tf.any():
                                rbc = rbc + nn.functional.cross_entropy(logits[1][tf], torch.zeros(int(tf.sum()), dtype=torch.long, device=pf.device))
                        loss = loss + route_bc * rbc
                        rbc_losses.append(rbc.detach())
                        rbc_acc.append((lg0.argmax(-1) == tgt).float().mean())

                actor_opt.zero_grad(set_to_none=True)
                if rnn is not None and rnn.aux is not None:  # D159
                    rnn.head_opt.zero_grad(set_to_none=True)
                    loss = loss + rnn.aux_loss()
                    auxs.append(rnn.aux.detach())
                loss.backward()
                nn.utils.clip_grad_norm_(policy.actor_parameters(), max_grad_norm)
                actor_opt.step()
                if rnn is not None and rnn.aux is not None:
                    rnn.head_opt.step()

                pg_losses.append(pg_loss.detach())
                ent_losses.append(ent_loss.detach())

        if not critic_only:
            actor_epochs_done += 1
            if epoch_kls and _mean(epoch_kls) > target_kl * 2.5:
                early_stopped = True
                break

    # --- Phase 2: Extra critic-only epochs (never touches actor weights)
    extra_v_epochs = critic_extra_epochs + (update_epochs - actor_epochs_done if early_stopped else 0)
    for _epoch in range(extra_v_epochs):
        perm = torch.randperm(n_active, device=b_obs.device)
        for_critic = draw(perm)
        for start in range(0, n_active, mb):
            idx = perm[start : start + mb]
            if idx.numel() < 2:
                continue
            if later:
                jobs.append(for_critic[start : start + mb])
            else:
                v_losses.append(critic_step(idx))

    # --- Adaptive LR targeting approx-KL
    mean_kl = _mean(kls)
    cur_lr = float(actor_opt.param_groups[0]["lr"])
    if not critic_only and kls:
        new_lr = adapt_lr_for_kl(cur_lr, mean_kl, target_kl, lr_min=lr_min, lr_max=lr_max, factor=kl_adapt_factor)
        set_lr(actor_opt, new_lr)
    else:
        new_lr = cur_lr

    def critic_done(v_losses) -> dict[str, float]:
        if not explain:
            return {"v_loss": _mean(v_losses)}
        if beside is not None:
            return {"v_loss": _mean(v_losses), "explained_variance": beside.explained(live_here)}
        # Explained variance on active rows
        with torch.no_grad():
            pred_v = policy.get_value(obs_a, priv=priv_a) if steps is None else policy.get_value(steps.fix["obs"][live_rows], priv=steps.fix["priv"][live_rows])
            var_y = ret_a.var()
            ev = float((1.0 - (ret_a - pred_v).var() / (var_y + 1e-8)).item()) if var_y > 1e-8 else 0.0
        return {"v_loss": _mean(v_losses), "explained_variance": ev}

    if beside is not None:
        jobs.end = critic_done
        critic = {"v_loss": 0.0, "later": jobs}
    elif later:
        critic = {"v_loss": 0.0, "later": Later(critic_step, jobs, critic_done)}
    else:
        critic = critic_done(v_losses)
    return {
        "alive_frac": alive_frac,
        "n_active": int(n_active),
        "pg_loss": _mean(pg_losses),
        "v_loss": critic["v_loss"],
        "entropy": _mean(ent_losses),
        "approx_kl": mean_kl,
        "clipfrac": _mean(clipfracs),
        **({"explained_variance": critic["explained_variance"]} if "explained_variance" in critic else {}),
        **({"later": critic["later"]} if later else {}),
        "lr": new_lr,
        "actor_epochs": float(actor_epochs_done),
        "rehearse_kl": _mean(reh_kls),
        "teach_kl": _mean(teach_kls),
        **({"foresee": [round(float(v), 3) for v in torch.stack(auxs).mean(0)]} if auxs else {}),
        **({"goal_entropy": _mean(g_ents)} if goals is not None else {}),
        **({"rewind_pull": _mean(pulls), "push_ppo": float(pushes[0]), "push_rewind": float(pushes[1])} if pulls else {}),
        "route_bc": _mean(rbc_losses),
        "route_acc": _mean(rbc_acc),
        "critic_epochs": float(actor_epochs_done + extra_v_epochs if not critic_only else update_epochs + critic_extra_epochs),
    }


class Rehearsal:
    """D54: fixed buffer of 6-player league states with the teacher's action distributions.

    Scenario-only training made the D51 net forget how to fight (15-35% 1v1 vs old mains). Adding
    coef * KL(teacher || student) on these states to the actor loss keeps fight behaviour while PPO learns
    the scenarios. States come from the teacher playing 6p (3 learner seats, half the others = itself)."""

    def __init__(self, teacher_ckpt: str, n_states: int, coef: float, obs_dim: int, device, batch: int = 2048,
                 envs: int = 64, seed: int = 4321) -> None:
        self.coef, self.batch, self.device = coef, batch, device
        teacher = AllenPolicy.from_checkpoint(teacher_ckpt, obs_dim=obs_dim, device=device, actor_only=True).eval()
        env = AllenVecEnv(num_envs=envs, learner_seats=3, active_players=6, seed=seed, frame_skip=2, obs_version=2,
                          use_features=True, oob_feats=True,
                          grid_feats=(obs_dim in (TOTAL_FEAT_DIM_GRID, TOTAL_FEAT_DIM_PATH)),
                          path_feats=(obs_dim == TOTAL_FEAT_DIM_PATH))
        from allen_bot.snapshot import SnapshotPool
        pool = SnapshotPool(copy.deepcopy(teacher), device, max_size=4, seed=seed)
        pool.add_net(teacher)
        env.pool, env.snapshot_prob = pool, 0.5
        env.shaping_scale = 0.0
        obs_np = env.reset(seed)
        obs_l, logp_l, got, t = [], None, 0, 0
        with torch.no_grad():
            while got < n_states:
                o = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                lg = teacher.actor_logits(o)
                act = torch.stack([torch.distributions.Categorical(logits=x).sample() for x in lg], -1)
                alive = torch.as_tensor(env.alive.reshape(-1), device=device)
                if t % 8 == 0 and alive.any():  # every 8th decision: less correlated, covers the whole round
                    obs_l.append(o[alive].half())
                    lp = [torch.log_softmax(x[alive], -1).half() for x in lg]
                    logp_l = [[q] for q in lp] if logp_l is None else [a + [q] for a, q in zip(logp_l, lp)]
                    got += int(alive.sum())
                obs_np, *_ = env.step(act.cpu().numpy())
                t += 1
        self.obs = torch.cat(obs_l)[:n_states]
        self.logp = [torch.cat(x)[:n_states] for x in logp_l]
        print(f"rehearse: {self.obs.shape[0]} 6p states from {teacher_ckpt} ({t} decisions), coef {coef}", flush=True)

    def kl(self, policy: AllenPolicy) -> torch.Tensor:
        idx = torch.randint(0, self.obs.shape[0], (self.batch,), device=self.obs.device)
        lg = policy.actor_logits(self.obs[idx].float())
        tot = 0.0
        keep = None
        far = getattr(self, "free_move_far", 0.0)
        if far > 0 and self.obs.shape[-1] == TOTAL_FEAT_DIM_PATH:  # D63: route-following moves are not anchored
            pf = self.obs[idx, PATH_START:PATH_START + 5].float()
            keep = ~((pf[:, 0] > 0.5) & (pf[:, 3] * 40.0 > far))
        for h, (tl, sl) in enumerate(zip(self.logp, lg)):
            tlp = tl[idx].float()
            kl = (tlp.exp() * (tlp - torch.log_softmax(sl, -1))).sum(-1)
            if h == 0 and keep is not None:
                tot = tot + (kl * keep).sum() / keep.sum().clamp(min=1)
            else:
                tot = tot + kl.mean()
        return tot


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
        use_features=(policy.obs_dim in (TOTAL_FEAT_DIM, TOTAL_FEAT_DIM_OOB, TOTAL_FEAT_DIM_GRID, TOTAL_FEAT_DIM_PATH)),
        oob_feats=(policy.obs_dim in (TOTAL_FEAT_DIM_OOB, TOTAL_FEAT_DIM_GRID, TOTAL_FEAT_DIM_PATH)),
        grid_feats=(policy.obs_dim in (TOTAL_FEAT_DIM_GRID, TOTAL_FEAT_DIM_PATH)),
        path_feats=(policy.obs_dim == TOTAL_FEAT_DIM_PATH),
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


def _weights(policy) -> dict:
    """The actor as numpy copies (D142)."""
    return {k: v.detach().cpu().numpy().copy() for k, v in policy.actor_state_dict().items()}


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
    ap.add_argument("--critic-grid", choices=("own", "small", "actor", "none"), default=None,
                    help="Critic map input (default: whatever --init's critic used, else 'small'). D85: own conv encoder | own, ~10x cheaper | the actor's grid embedding (no gradient) | none")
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
    ap.add_argument("--snapshot-prob", type=float, default=0.0, help="Per opponent seat: chance of a frozen past self (D36)")
    ap.add_argument("--snapshot-every", type=int, default=None,
                    help="Add the current policy to the pool every N steps (default: 2M, or never with --pool-ckpts)")
    ap.add_argument("--self-every", type=int, default=1_000_000,
                    help="D142: pool members called 'self' are past versions of this net; a new version is saved every N decisions")
    ap.add_argument("--snapshot-max", type=int, default=8)
    ap.add_argument("--pool-ckpts", nargs="*", default=[],
                    help="Frozen opponent checkpoints for the pool (league). With these, the pool starts with ONLY them "
                         "and the current policy is not added unless --snapshot-every is reached")
    ap.add_argument("--rollout-workers", action=argparse.BooleanOptionalAction, default=True,
                    help="D84: with --workers > 1, each worker runs the actor itself and returns whole rollouts")
    ap.add_argument("--workers", type=int, default=1, help="D67: rollout worker processes (envs split evenly)")
    ap.add_argument("--worker-players", type=int, nargs="*", default=None, help="D72: player count per worker, e.g. 2 2 3 4 6 (overrides --workers)")
    ap.add_argument("--worker-envs", type=int, nargs="*", default=None, help="D72: env count per worker (sets the game mix)")
    ap.add_argument("--pool-live", action="store_true", help="D66: PFSP weights from the live win rate vs each pool net")
    ap.add_argument("--pool-live-window", type=float, default=200.0)
    ap.add_argument("--pool-keep", type=float, nargs=2, default=None, metavar=("N", "SHARE"), help="D218: with --pool-live, the first N members of the pool keep SHARE of the time together")
    ap.add_argument("--pool-keep-as", type=float, nargs="+", default=None, metavar="W", help="D222: and those N share it among themselves by these fixed weights, not by who beats us (N numbers)")
    ap.add_argument("--pool-split", type=float, nargs=4, default=None, metavar=("PRACTICE", "STRONG", "REST", "SLIPPING"), help="D303: with --pool-live, fixed shares of the time for four groups of opponents, together 1. SLIPPING: for those we lose to more than we once did; what they do not need goes to STRONG")
    ap.add_argument("--pool-groups", type=int, nargs=2, default=None, metavar=("N", "M"), help="D303: the pool begins with N practice bots, then M strong ones; the others are the rest. `bfu start` fills it in")
    ap.add_argument("--pool-family", type=int, nargs="*", default=None, metavar="ID", help="row 230: with --pool-live, one number for every opponent; those with the same number are the same bot at several steps of its training and share one bot's time. `bfu start` fills it in from league.toml")
    ap.add_argument("--allow-unweighted-pool", action="store_true")
    ap.add_argument("--pool-weights", type=float, nargs="*", default=[],
                    help="Sampling weight per --pool-ckpts entry (PFSP, e.g. (1-p_win)^2)")
    ap.add_argument("--pool-by-time", action="store_true",
                    help="D93: pool weights are shares of time played, not of rounds. By rounds, 44%% Mick was 13%% of the training data "
                         "because his rounds are short, and a net that beat him forgot how")
    ap.add_argument("--opp-ramp", type=int, default=0, metavar="TICKS",
                    help="D94: every pool opponent starts out acting this many ticks late (12 = 0.2 s) and speeds up as we win; 25%% of the "
                         "rounds are always at full speed, and train/* and opp/win count only those")
    ap.add_argument("--active-players", type=int, default=6, help="Players per match (2 = 1v1 duels)")
    ap.add_argument("--grid-feats", action="store_true", help="D51: egocentric map grids (implies --oob-feats)")
    ap.add_argument("--zone-drills", type=int, default=0, help="D60: N solo zone drills on the real maps")
    ap.add_argument("--path-feats", action="store_true", help="D58: route-to-zone vector (implies --grid-feats)")
    ap.add_argument("--route-bc", type=float, default=0.0, help="D62: CE weight pulling the move head toward the route dir when far")
    ap.add_argument("--rehearse-free-move", type=float, default=0.0, help="D63: no rehearsal KL on the move head when the route distance exceeds this (pd)")
    ap.add_argument("--route-throw-far", type=float, default=0.0, help="D64: imitation pulls throw-hold to 0 beyond this route distance (pd)")
    ap.add_argument("--route-far", type=float, default=6.0, help="D62: route imitation only when the route distance exceeds this (pd)")
    ap.add_argument("--force-script", default=None, help="D75: e.g. juker:0.3 = that share of 1v1 games vs that scripted pool member")
    ap.add_argument("--bait-whiff", type=float, default=0.0, help="D70: reward when an enemy's slash ends within 7 of us and we're unhurt")
    ap.add_argument("--bait-punish", type=float, default=0.0, help="D70: extra reward per kill of an enemy on cooldown")
    ap.add_argument("--vuln-death", type=float, default=0.0, help="D67: extra reward on death while own slash/dash is on cooldown (e.g. -0.1)")
    ap.add_argument("--slash-bonus", type=float, default=0.0, help="D61: reward when a hinted slash breaks a crate / hits a switch")
    ap.add_argument("--bias", nargs="*", default=[], metavar="KEY=VAL",
                    help="D156: extra pay that gives a PRACTICE opponent its own style, e.g. slash_kill=-0.75 throw=0.05 (env.BIASES). Never for our own net")
    ap.add_argument("--pool-active", type=int, default=0,
                    help="D156: of a big pool only this many play at a time in each worker (a new few every 400 rounds); 0 = all")
    ap.add_argument("--dash-cost", type=float, default=0.0, help="D61: reward cost per decision with dash pressed")
    ap.add_argument("--zone-shaping", type=float, default=0.0, help="D58: reward per metre walked toward the live zone")
    ap.add_argument("--scenarios", type=int, default=0,
                    help="D51: train on N solo map-interaction scenario arenas (use --active-players 1 --learner-seats 1)")
    ap.add_argument("--oob-feats", action="store_true",
                    help="D48: append out-of-bounds inputs (787-dim obs); 770-dim checkpoints are zero-padded on load")
    ap.add_argument("--combat-delay", type=float, default=1.2, help="D83: seconds before players get their disc (tournament: 1.2)")
    ap.add_argument("--spawn-jitter", type=float, default=1.5, help="D83: start up to this far from the spawn point (tournament: 1.5)")
    ap.add_argument("--seat-flip", type=float, default=None,
                    help="D146: share of the envs in which the learner is the game's second player. Default 0.5 in duels, 0 where it is not supported")
    ap.add_argument("--seat-swap", type=float, default=0.5, help="D83: share of duels in which the two players trade spawn points")
    ap.add_argument("--round-end-delay", type=float, default=1.45, help="D86: seconds a round goes on after the last death (tournament: 1.45)")
    ap.add_argument("--full-round-end", action="store_true",
                    help="D86: always play that window out. Default: stop it once no enemy disc is in the air (saves ~100 ticks per "
                         "duel; misses the ~0.5%% of rounds where the survivor then dies on its own)")
    ap.add_argument("--mid-starts", type=float, default=0.0,
                    help="D87: share of rounds that start from a saved moment (before a death, around a parry); 0 = off. train/win counts full rounds only")
    ap.add_argument("--mid-mix", type=float, nargs=3, default=[0.5, 0.2, 0.3], metavar=("DEATH", "BEFORE", "AFTER"),
                    help="D87: how often each kind of moment is drawn: before a death, before a parry, after a parry")
    ap.add_argument("--reverse", type=float, default=0.0, metavar="SHARE",
                    help="D98 reverse curriculum: this share of the games practises from just before one of our own kills, starting further "
                         "back as it succeeds (per opponent). train/* and opp/win count full rounds only")
    ap.add_argument("--wild-starts", type=float, default=0.0, metavar="SHARE",
                    help="D208: this share of the rounds begins with 0.3 to 4 s of random play of both players; only what comes after is learned from. train/* and opp/win count full rounds only")
    ap.add_argument("--wild-when", default="", metavar="START",
                    help="D216: those rounds begin in this situation (wildstart.STARTS), reached by random play; they then count in train/*, for they are what the bot is for")
    ap.add_argument("--move-hold", type=int, default=None,
                    help="D88: hold each walking direction for N decisions (33 ms each); buttons stay free, and with --menu a dash, slash or throw ends it. Saved in the checkpoint")
    ap.add_argument("--ent-buttons", type=float, default=None,
                    help="D90: exploration bonus for throw / dash / slash only (default: same as --ent, which must be > 0). At 0.01 the "
                         "throw button flickers ~6x a second and nets slash to keep the disc in hand (D92)")
    ap.add_argument("--trunk-norm", action="store_true",
                    help="D116: normalise the actor's hidden layers. For a net from scratch (one trained without it cannot switch)")
    ap.add_argument("--actor-wd", type=float, default=0.0, help="D116: weight decay on the actor's weight matrices (AdamW, biases left alone)")
    ap.add_argument("--press-min-until", type=float, default=1.0, help="D170: --press-min ends at this share of the run")
    ap.add_argument("--press-min", type=float, default=0.0,
                    help="D117: while training, dash and slash are pressed (and not pressed) with at least this chance per decision (0 = off)")
    ap.add_argument("--attn", type=int, default=None,
                    help="D89: N transformer blocks in which me, the enemies and the discs attend to each other (default 0, or as in --init)")
    ap.add_argument("--recall-feats", action="store_true",
                    help="D119: inputs for the throw button (held, how long, pulling) and for who is recalling which disc; works with an older --init")
    ap.add_argument("--menu", action="store_true", help="D140: the net picks one whole move relative to the enemy (menu.py); needs --recall-feats")
    ap.add_argument("--hold", action="store_true", help="D168, with --menu: while he charges or recalls, two outputs of their own say keep holding or stop (menu.py)")
    ap.add_argument("--start-recalls", action="store_true", help="the --init net holds recall by itself, so box_recall_* may pay without --hold (G1_CR_many, G1_RW_81: D297)")
    ap.add_argument("--kill-input", action="store_true", help="D151, with --ready-inputs: one input is the time the enemy has to react to a slash now (killsense.py)")
    ap.add_argument("--goals", action="store_true", help="D177, with --menu: the net chooses where to walk (goals.py); its moves are paid for getting closer")
    ap.add_argument("--stop-at", type=int, default=0, metavar="N", help="end after N decisions, on the schedule of --total: comparable with a checkpoint of a full run")
    ap.add_argument("--rewind", type=int, default=0, metavar="N", help="D186: after every N rollouts try other moves from the same moment; the critic rates where they lead (rewind.py)")
    ap.add_argument("--rewind-coef", type=float, default=0.015, help="at .015 it pushes the net about half as hard as PPO does (loss/push_*)")
    ap.add_argument("--own-router", action="store_true", help="D185, with --goals: the auto router is a net of its own with its own training (router.py)")
    ap.add_argument("--router-from", default=None, metavar="FIT.pt", help="D187, with --own-router: the auto router comes from routerfit.py (kind own), taught by rated places, and stays as it is")
    ap.add_argument("--router-lstm", type=int, default=0, metavar="W", help="D185: give it a memory of its own")
    ap.add_argument("--goal-pay", type=float, default=0.25, help="D177: weight of that pay next to the normalised advantage")
    ap.add_argument("--goal-pay-fade", action="store_true", help="D195: that pay fades like the recipe's own walking pay (--shaping-anneal, --shaping-floor); without it, it stays in full to the end")
    ap.add_argument("--goal-ent", type=float, default=0.0075, help="D177: --ent for the choice of the place")
    ap.add_argument("--dash-ahead", action="store_true", help="D175, with --menu --true-inputs: where each of the 8 dashes would end (wall, shore, enemy, water), and who has water behind him if we clash")
    ap.add_argument("--dash-right", action="store_true", help="D275: scripted bots and old button nets in the pool turn first and dash one tick later, so the dash goes where they mean it (dashright.py)")
    ap.add_argument("--fight-inputs", action="store_true", help="D153, with --true-inputs: stun clocks, can he slash now, clear line, how long I have to react to his slash")
    ap.add_argument("--nav-input", action="store_true", help="D286, with --true-inputs --menu: which way the navigator leads, to the place the auto router names (navigator.py; --init: widen.py nav)")
    ap.add_argument("--map-input", action="store_true", help="D308, with --true-inputs --menu: which map this is (mapindex.py; --init: widen.py index)")
    ap.add_argument("--change-input", action="store_true", help="row 228, with --true-inputs --menu: a switch was hit, the walls are moving (mapchange.py; --init: widen.py change)")
    ap.add_argument("--nav-pay", type=float, default=0.0, help="D286, with --nav-input: weight of the pay for walking there next to the normalised advantage (as --goal-pay)")
    ap.add_argument("--edge-input", action="store_true", help="D264, with --true-inputs --menu: where each of the 8 dashes lands and how near a drop it comes (--init: widen.py edge)")
    ap.add_argument("--push-input", action="store_true", help="D262, with --true-inputs --menu: who is thrown into water or over the border if we clash (--init: widen.py push)")
    ap.add_argument("--shield-input", action="store_true", help="D240, with --true-inputs: who has a shield (--init: widen.py shield). Needs --shield-rounds, or it would always say no")
    ap.add_argument("--shield-rounds", type=float, default=0.0, help="D240: share of the rounds in which one of the players, drawn at random, starts with a shield")
    ap.add_argument("--portal-foe", action="store_true", help="D318, with --map-truth: enemies and discs seen through a portal are where one sees them (beyond.py; --init: standard.py teaches it)")
    ap.add_argument("--body-route", action="store_true", help="D272, with --true-inputs: the arrow to the enemy, and with --goals the navigator, only lead where his body fits (--init: widen.py route)")
    ap.add_argument("--disc-way", action="store_true", help="D270, with --true-inputs: the direction to its own disc is the way to walk there, not the straight line (--init: widen.py way)")
    ap.add_argument("--map-truth", action="store_true", help="D243, with --true-inputs: rays go on through open borders, the water rays end where the floor ends, how far it is to the edge of the zone (--init: widen.py map)")
    ap.add_argument("--true-critic", action="store_true", help="D243: the critic gets the game's own clocks, who recalls and the right rays, the reward term for water too. Training only: the net that comes out plays as any other")
    ap.add_argument("--dash-clock", action="store_true", help="D239, with --true-inputs: the dash clocks give back what a slash cuts off a dash, as the game does (--init: widen.py clock)")
    ap.add_argument("--seat-input", action="store_true", help="D237, with --true-inputs: one input says whether the game moves us before the enemy or after him (--init: widen.py seat)")
    ap.add_argument("--input-scales", default=None, help="D152: npz of inputscale.py; every input of the first layers gets mean 0 and spread 1")
    ap.add_argument("--ready-inputs", action="store_true", help="D150, with --true-inputs: two inputs say whether a slash / a throw pressed now goes off at once")
    ap.add_argument("--lstm", type=int, default=0, metavar="W", help="D158: an LSTM of width W between the actor's trunk and its heads")
    ap.add_argument("--foresee", type=float, default=0.0, metavar="C", help="D159, with --lstm: also guess what happens in the next half second (foresee.py), at this weight")
    ap.add_argument("--seer", default=None, metavar="FILE", help="D178: the actor is told what a separate, finished net says happens next (seer.py fit)")
    ap.add_argument("--save-play", default="auto", metavar="DIR", help="on by itself (~/bfu-play/train), `none` turns it off. D178: keep the play of 16 of the matches (1 GB per 20M decisions), so that nets of their own can learn from it later (seer.py)")
    ap.add_argument("--foresee-more", action="store_true", help="D161: three more guesses: he / I hold a disc in half a second, and does the slash I make now kill")
    ap.add_argument("--overlap", action="store_true", help="the workers play the next rollout while the net learns from the last one: they play with weights that are one update old. "
                    "PPO's ratios are taken against the net that played, the KL that steers the learning rate against the net each update starts from")
    ap.add_argument("--lstm-context", type=int, default=112, help="D158: how many earlier decisions of the round the update runs the LSTM over (30 a second)")
    ap.add_argument("--true-inputs", action="store_true", help="D148: disarmed discs, slash cooldowns and disc predictions put right (inputfix.py)")
    ap.add_argument("--aim-lock", action="store_true", help="D197, with --menu: while he cannot turn, only the throw and the slash that go where he faces are on offer")
    ap.add_argument("--stick-lock", action="store_true", help="D179, with --menu: no walks on offer while the stick does nothing (after a dash, in a slash, stunned)")
    ap.add_argument("--rel-inputs", action="store_true", help="D140: the main inputs once more, turned so that the enemy is straight ahead")
    ap.add_argument("--throw-toggle", action="store_true",
                    help="D119: the throw output says whether to SWITCH the button instead of whether to hold it (needs --recall-feats)")
    ap.add_argument("--memory", type=int, default=0,
                    help="D91: attention also reads the last K stored frames, one per 133 ms (16 = 2.1 s). Needs --attn")
    ap.add_argument("--opp-label", action="store_true",
                    help="D97 experiment, duels only: tell actor and critic which pool member they play. Can't be deployed; shows what knowing the enemy is worth")
    ap.add_argument("--opp-style", default="", metavar="NPZ",
                    help="D255, duels only: tell actor and critic how the enemy plays (stylein.py; a row of draws for every pool member). --init: widen.py style N")
    ap.add_argument("--style-heads", type=int, default=0, help="D255: this many more move heads, mixed by what --opp-style tells")
    ap.add_argument("--style-unknown", type=float, default=0.15, help="D255: share of the rounds in which nothing is told")
    ap.add_argument("--no-history", action="store_true", help="D88 experiment: hide the older frames from the actor (timers stay)")
    ap.add_argument("--oracle-actor", action="store_true",
                    help="D88 experiment: the actor also sees the critic's hidden state. Can't be deployed; shows what perfect state is worth")
    ap.add_argument("--mid-window", type=float, nargs=2, default=[0.0, 1.0], metavar=("FROM", "TO"),
                    help="D87: use --mid-starts only in this part of training, e.g. 0 0.3 = drills first, 0.7 1 = drills last")
    ap.add_argument("--mid-lag", type=float, nargs=2, default=[0.3, 2.0], metavar=("LO_S", "HI_S"),
                    help="D87: how long before a death those rounds start")
    ap.add_argument("--mid-temp", type=float, default=1.0,
                    help="D87: sampling temperature in rounds that start <= 1.25 s before a death, until the time of that death")
    ap.add_argument("--mid-temp-lag", type=float, default=1.25, metavar="S",
                    help="D199: --mid-temp and --mid-press work in rounds that start at most this long before a death")
    ap.add_argument("--mid-from-win", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="D199: --mid-starts grows with the win rate in full rounds: nothing up to LO, all of it from HI on")
    ap.add_argument("--mid-press", type=float, default=0.0, metavar="P",
                    help="D118: in those same decisions (rounds restarted <= 1.25 s before a death) dash and slash keep at least chance P")
    ap.add_argument("--device", default=None, help="cuda / mps / cpu (default: best available)")
    ap.add_argument("--two-step", action="store_true", help="D192, with --menu: first what to do (6), then its direction or aim")
    ap.add_argument("--no-slash", action="store_true", help="throw-only specialist: the learner cannot slash")
    ap.add_argument("--sd-curriculum", type=float, nargs=3, default=None, metavar=("PROB", "LO_S", "HI_S"),
                    help="D47: with prob PROB per episode, sudden death starts at U(LO_S, HI_S) s instead of 45 s")
    ap.add_argument("--reward", nargs="*", default=[], metavar="KEY=VAL",
                    help="RewardCfg overrides, e.g. --reward death=-0.15 kill=0.333 (D41)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", type=int, nargs=4, default=None, metavar=("HIDDEN", "EMB", "SELF_W", "DEPTH"),
                    help="D50: net size (default: read from --init, else 256 64 128 2)")
    ap.add_argument("--res", type=int, default=0, metavar="N", help="D235: N residual blocks with normalization behind the trunk of actor and critic, here for a net from nothing")
    ap.add_argument("--init", default=None, help="Actor/full checkpoint to initialize from (e.g. BC/DAgger or prior PPO)")
    ap.add_argument("--privileged-critic", action=argparse.BooleanOptionalAction, default=True,
                    help="Feed full training-only sim state into the critic (never used by actor/submission)")
    ap.add_argument("--critic-init", default=None,
                    help="Path to long-lived critic checkpoint to warm-start from (created if missing)")
    ap.add_argument("--critic-out", default=None,
                    help="Path to save updated long-lived critic checkpoint (defaults to --critic-init if set)")
    ap.add_argument("--no-critic-opt-load", action="store_true",
                    help="When warm-starting critic, load weights only (reset critic Adam state)")
    ap.add_argument("--critic-warmup-updates", type=int, default=0)
    ap.add_argument("--save-every-steps", type=int, default=4_000_000,
                    help="Save milestone ckpt_XM.pt every N decisions (0 disables)")
    ap.add_argument("--resume-every-steps", type=int, default=1_000_000,
                    help="Write <out>/resume.pt (weights+optimizers+counters) every N decisions; a rerun with the same "
                         "--out continues from it. A finished run (final.pt present) is skipped.")
    ap.add_argument("--rehearse", default=None,
                    help="D54: teacher ckpt for rehearsal ('init' = same as --init); adds coef*KL on recorded 6p states")
    ap.add_argument("--teach", nargs="*", default=[], metavar="CKPT@K,K",
                    help="D102: pull the net towards this teacher in rounds against pool members K,K; every member needs one. Duels only")
    ap.add_argument("--teach-coef", type=float, default=1.0, help="D102: strength of the pull at the start")
    ap.add_argument("--teach-until", type=float, default=0.5, help="D102: share of the run after which the pull is gone (falls in a straight line)")
    ap.add_argument("--unlike", nargs="+", default=None, metavar="CKPT", help="D312, with --lstm and --menu: paid for kinds of moves that no mix of these older nets would choose there")
    ap.add_argument("--unlike-coef", type=float, default=0.0, help="D312: pay for one unit (nat) of difference in one decision; 0: only counted")
    ap.add_argument("--unlike-kills", action="store_true", help="D312: only a kill pays, up to --unlike-coef, by how unlike the older nets the moves before it were")
    ap.add_argument("--pull-to", default=None, metavar="CKPT", help="D249, with --lstm: stay near this older net in rounds against the first --pull-first pool members ('init' = same as --init)")
    ap.add_argument("--pull-coef", type=float, default=0.2, help="D249: strength, the same for the whole run (D125: .2)")
    ap.add_argument("--pull-first", type=int, default=0, metavar="N", help="D249: how many pool members, from the front; default: those of --pool-keep")
    ap.add_argument("--teach-floor", type=float, default=0.0, help="D123: the pull never falls below this, to the end of the run")
    ap.add_argument("--labels", nargs="*", default=[], metavar="NPZ", help="D137: positions with a better move found by lookahead.py; adds --labels-coef x cross-entropy")
    ap.add_argument("--labels-coef", type=float, default=0.1)
    ap.add_argument("--rehearse-states", type=int, default=60_000)
    ap.add_argument("--rehearse-coef", type=float, default=1.0)
    ap.add_argument("--no-resume", action="store_true", help="Ignore resume.pt / final.pt and train from scratch")
    args = ap.parse_args()
    from allen_bot.cores import first
    first()  # Speed 10
    speedups.check()  # never on code older than the newest speedup this machine has seen

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_resume and (out / "final.pt").exists():
        print(f"resume: {out}/final.pt exists, run already finished; skipping", flush=True)
        return
    if args.snapshot_every is None:
        args.snapshot_every = 10**18 if args.pool_ckpts else 2_000_000
    if args.pool_ckpts and args.snapshot_every < args.total:  # D86: these combinations used to do something else silently
        if args.workers > 1 or args.worker_players:
            raise SystemExit("--snapshot-every with --workers/--worker-players: workers never receive the new snapshots; not supported")
        if args.pool_weights or args.pool_live:
            raise SystemExit("--snapshot-every with --pool-weights/--pool-live: a grown pool falls back to sampling by list order; not supported")
    if args.seat_flip is None:
        ok = args.active_players == 2 and args.learner_seats == 1 and not args.reverse
        args.seat_flip = 0.5 if ok else 0.0
        if not ok:
            print("seat flip off: the learner is always the first player in this setup (D146)", flush=True)
    if args.reverse and args.opp_ramp:
        raise SystemExit("--reverse with --opp-ramp: a saved moment does not hold the slowed enemy's last decisions; not supported")
    if args.mid_starts and args.opp_ramp:
        raise SystemExit("--mid-starts with --opp-ramp: a saved moment does not hold the slowed enemy's last decisions; not supported")
    if args.pool_keep and not args.pool_live:
        raise SystemExit("--pool-keep goes with --pool-live")
    if bool(args.pool_split) != bool(args.pool_groups) or args.pool_split and (not args.pool_live or args.pool_keep):
        raise SystemExit("--pool-split goes with --pool-groups and --pool-live, and not with --pool-keep")
    if args.pool_family and (not args.pool_live or len(args.pool_family) != len(args.pool_ckpts)):
        raise SystemExit("--pool-family goes with --pool-live and has one number for every one of --pool-ckpts")
    if args.pool_keep_as and (not args.pool_keep or len(args.pool_keep_as) != int(args.pool_keep[0])):
        raise SystemExit("--pool-keep-as wants --pool-keep N SHARE and N weights")
    if "self" in args.pool_ckpts and not (args.rollout_workers and args.workers > 1 and args.no_resume and not args.pool_live):
        raise SystemExit("pool member 'self' needs rollout workers and --no-resume (the saved versions are not in resume.pt), and no --pool-live")
    args.snapshot_max = max(args.snapshot_max, len(args.pool_ckpts))  # a full pool drops members and their weights
    env_vars = {k: v for k, v in sorted(os.environ.items()) if k.startswith("ALLEN_")}  # they change the maps and inputs
    (out / "args.json").write_text(json.dumps({**vars(args), "env_vars": env_vars}, indent=2))
    torch.distributions.Distribution.set_default_validate_args(False)  # validation forces a device sync per call

    # What a run that carries on needs before its first round is drawn. With the seed of its start it would play that start's rounds
    # again, all matches in step, against a mix of opponents that knew neither who beats us nor how long a round takes.
    was = torch.load(out / "resume.pt", map_location="cpu", weights_only=False) if not args.no_resume and (out / "resume.pt").exists() else {}
    seed = (args.seed + 100_003 * was.get("update", 0)) % 2**31
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
    torch.set_num_threads(2)
    look = os.environ.get("ALLEN_LOOK", "0")  # Speed 12: only up to the first round, small and without workers: do the settings, the start net and the opponents fit together?
    look, met = look in ("1", "2"), look == "2"  # 2: without loading the opponents. Another look with the same ones and the same inputs does that (bfu_there.Runner.look, Speed 17)
    if look:
        device = torch.device("cpu")

    env_cls = AllenVecEnv
    env_extra = {}
    if args.worker_players:
        args.workers = len(args.worker_players)
    if args.workers > 1 or args.worker_players:  # D67: rollouts in worker processes
        from allen_bot.parallel_env import ParallelAllenEnv
        env_cls, env_extra = ParallelAllenEnv, {"workers": args.workers, "worker_players": args.worker_players,
                                                "worker_envs": args.worker_envs}
        if args.worker_envs:
            args.envs = sum(args.worker_envs)
    if look:
        env_cls, env_extra = AllenVecEnv, {}
    env = env_cls(
        **env_extra,
        num_envs=2 if look else args.envs,
        learner_seats=args.learner_seats,
        opp_mix=tuple(args.opp_mix),
        aimbot_skill=tuple(args.skill),
        seed=seed,
        reward_cfg=RewardCfg(gamma=args.gamma, **{k: float(v) for k, v in (kv.split('=') for kv in args.reward)}),
        frame_skip=args.frame_skip,
        obs_version=2,
        active_players=args.active_players,
        sd_curriculum=tuple(args.sd_curriculum) if args.sd_curriculum else None,
        combat_delay_s=args.combat_delay,
        spawn_jitter=args.spawn_jitter,
        no_slash=args.no_slash,
        seat_swap=args.seat_swap,
        seat_flip=args.seat_flip,
        round_end_delay_s=args.round_end_delay,
        round_end_early=not args.full_round_end,
        mid_starts=args.mid_starts,
        mid_mix=tuple(args.mid_mix),
        mid_lag=tuple(args.mid_lag),
        mid_temp=args.mid_temp,
        mid_press=args.mid_press,
        mid_temp_lag=args.mid_temp_lag,
        reverse=args.reverse,
        wild_starts=args.wild_starts,
        wild_when=args.wild_when,
        memory=args.memory,
        recall_feats=args.recall_feats,
        throw_toggle=args.throw_toggle,
        menu=args.menu,
        true_inputs=args.true_inputs,
        ready_inputs=args.ready_inputs,
        kill_input=args.kill_input,
        fight_inputs=args.fight_inputs,
        dash_right=args.dash_right,
        seat_input=args.seat_input,
        dash_clock=args.dash_clock,
        map_truth=args.map_truth,
        disc_way=args.disc_way,
        body_route=args.body_route,
        portal_foe=args.portal_foe,
        true_critic=args.true_critic,
        shield_input=args.shield_input,
        push_input=args.push_input,
        edge_input=args.edge_input,
        nav_input=args.nav_input,
        map_input=args.map_input,
        change_input=args.change_input,
        shield_prob=args.shield_rounds,
        dash_ahead=args.dash_ahead,
        goals=args.goals,
        bias={k: float(v) for k, v in (kv.split("=") for kv in args.bias)},
        opp_label=args.opp_label,
        opp_style=args.opp_style,
        style_unknown=args.style_unknown,
        oob_feats=args.oob_feats or args.grid_feats or args.path_feats,
        grid_feats=args.grid_feats or args.path_feats,
        path_feats=args.path_feats,
        zone_shaping=args.zone_shaping,
        dash_cost=args.dash_cost,
        slash_bonus=args.slash_bonus,
        vuln_death=args.vuln_death,
        bait_whiff=args.bait_whiff,
        force_script=args.force_script,
        bait_punish=args.bait_punish,
        arena_jsons=((scenario_jsons(args.scenarios) if args.scenarios else [])
                     + (zone_drill_jsons(args.zone_drills) if args.zone_drills else [])) or None,
    )
    print('reward', env.cfg, 'active_players', args.active_players, flush=True)
    critic_priv_dim = env.priv_dim if args.privileged_critic else 0
    if args.arch:
        arch = dict(zip(("hidden", "emb", "self_w", "depth"), args.arch))
    elif args.init:
        arch = arch_from_state_dict(torch.load(args.init, map_location="cpu", weights_only=True))
    else:
        arch = {"hidden": HIDDEN}
    if args.attn is not None:
        arch["attn"] = args.attn
    if args.trunk_norm:
        if args.init and not arch.get("norm"):
            raise SystemExit("--trunk-norm: --init was trained without it")
        arch["norm"] = True
    if args.res:  # a net that goes on has its blocks in the file (widen.py OUT IN res N)
        if args.init and arch.get("res", 0) != args.res:
            raise SystemExit("--res: the --init net has another number of residual blocks")
        arch["res"] = args.res
    if args.init and bool(arch.get("toggle")) != args.throw_toggle:
        raise SystemExit("--throw-toggle: the --init net was trained the other way, its throw output means something else")
    arch["toggle"] = args.throw_toggle
    if args.init and (bool(arch.get("menu")), bool(arch.get("rel"))) != (args.menu, args.rel_inputs):
        raise SystemExit("--menu / --rel-inputs: the --init net was trained the other way")
    arch["menu"], arch["rel"] = args.menu, args.rel_inputs
    if args.init and bool(arch.get("keep")) != args.hold:
        raise SystemExit("--hold: the --init net was trained the other way")
    if args.hold and not args.menu:
        raise SystemExit("--hold needs --menu")
    if args.menu and not (args.hold or args.init and args.start_recalls) and any(x.startswith("box_recall") for x in args.bias):
        raise SystemExit("box_recall_* pays only for a recall made with the button (D297), and nothing moves before it is down for .22 s: a net that draws anew 30 times a second never gets there. Add --hold, or --start-recalls if the --init net already holds it (recall (button %) in `bfu style`; D298)")
    arch["keep"] = args.hold
    if args.two_step and not args.menu:
        raise SystemExit("--two-step needs --menu")
    if args.init and bool(arch.get("two_step")) != args.two_step:
        raise SystemExit("--two-step must match the --init net")
    arch["two_step"] = args.two_step
    if args.menu:  # D191: with the menu the moves themselves go, so the saved net is a thrower everywhere
        if args.init and bool(arch.get("no_slash")) != args.no_slash:
            raise SystemExit("--no-slash must match the --init net")
        arch["no_slash"] = args.no_slash
    if args.init and bool(arch.get("true")) != args.true_inputs:
        raise SystemExit("--true-inputs: the --init net was trained the other way")
    arch["true"] = args.true_inputs
    if args.init and bool(arch.get("lock")) != args.stick_lock:
        raise SystemExit("--stick-lock: the --init net was trained the other way")
    arch["lock"] = args.stick_lock
    if args.init and bool(arch.get("aim")) != args.aim_lock:
        raise SystemExit("--aim-lock: the --init net was trained the other way")
    arch["aim"] = args.aim_lock
    if args.init and bool(arch.get("ready")) != args.ready_inputs:
        raise SystemExit("--ready-inputs: the --init net was trained the other way")
    if args.ready_inputs and (args.no_history or not args.true_inputs):
        raise SystemExit("--ready-inputs needs --true-inputs and does not go with --no-history (they sit in the place of two old frames)")
    arch["ready"] = args.ready_inputs
    if args.init and bool(arch.get("kill")) != args.kill_input:
        raise SystemExit("--kill-input: the --init net was trained the other way")
    if args.kill_input and not args.ready_inputs:
        raise SystemExit("--kill-input needs --ready-inputs")
    arch["kill"] = args.kill_input
    if args.init and bool(arch.get("fight")) != args.fight_inputs:
        raise SystemExit("--fight-inputs: the --init net was trained the other way")
    if args.fight_inputs and (args.no_history or not args.true_inputs):
        raise SystemExit("--fight-inputs needs --true-inputs and does not go with --no-history")
    arch["fight"] = args.fight_inputs
    if args.init and bool(arch.get("seat")) != args.seat_input:
        raise SystemExit("--seat-input: the --init net was trained the other way (python -m allen_bot.widen OUT.pt IN.pt seat)")
    if args.seat_input and (args.no_history or not args.true_inputs):
        raise SystemExit("--seat-input needs --true-inputs and does not go with --no-history")
    arch["seat"] = args.seat_input
    if args.init and bool(arch.get("map")) != args.map_truth:
        raise SystemExit("--map-truth: the --init net was trained the other way (python -m allen_bot.widen OUT.pt IN.pt map)")
    if args.init and bool(arch.get("way")) != args.disc_way:
        raise SystemExit("--disc-way: the --init net was trained the other way (python -m allen_bot.widen OUT.pt IN.pt way)")
    if args.disc_way and not args.true_inputs:
        raise SystemExit("--disc-way needs --true-inputs")
    arch["way"] = args.disc_way
    if args.init and bool(arch.get("route")) != args.body_route:
        raise SystemExit("--body-route: the --init net was trained the other way (python -m allen_bot.widen OUT.pt IN.pt route)")
    if args.body_route and not args.true_inputs:
        raise SystemExit("--body-route needs --true-inputs")
    arch["route"] = args.body_route
    if args.init and bool(arch.get("foe")) != args.portal_foe:
        raise SystemExit("--portal-foe: the --init net was trained the other way (standard.py teaches it)")
    if args.portal_foe and (not args.map_truth or args.goals or args.dash_ahead):
        raise SystemExit("--portal-foe needs --map-truth and does not go with --goals or --dash-ahead")
    arch["foe"] = args.portal_foe
    if args.map_truth and not args.true_inputs:
        raise SystemExit("--map-truth needs --true-inputs")
    arch["map"] = args.map_truth
    if args.init and bool(arch.get("clock")) != args.dash_clock:
        raise SystemExit("--dash-clock: the --init net was trained the other way (python -m allen_bot.widen OUT.pt IN.pt clock)")
    if args.dash_clock and not args.true_inputs:
        raise SystemExit("--dash-clock needs --true-inputs")
    arch["clock"] = args.dash_clock
    if args.init and bool(arch.get("shield")) != args.shield_input:
        raise SystemExit("--shield-input: the --init net was trained the other way (python -m allen_bot.widen OUT.pt IN.pt shield)")
    if args.shield_input and (args.no_history or not args.true_inputs or not 0 < args.shield_rounds <= 1):
        raise SystemExit("--shield-input needs --true-inputs, history inputs and --shield-rounds (without them nobody ever has one in training)")
    arch["shield"] = args.shield_input
    if args.init and bool(arch.get("push")) != args.push_input:
        raise SystemExit("--push-input: the --init net was trained the other way (python -m allen_bot.widen OUT.pt IN.pt push)")
    if args.push_input and (args.no_history or not (args.true_inputs and args.menu)):
        raise SystemExit("--push-input needs --true-inputs and --menu and does not go with --no-history")
    arch["push"] = args.push_input
    if args.init and bool(arch.get("edge")) != args.edge_input:
        raise SystemExit("--edge-input: the --init net was trained the other way (python -m allen_bot.widen OUT.pt IN.pt edge)")
    if args.edge_input and (args.no_history or not (args.true_inputs and args.menu)):
        raise SystemExit("--edge-input needs --true-inputs and --menu and does not go with --no-history")
    arch["edge"] = args.edge_input
    if args.disc_way and (args.nav_input or args.goals):
        raise SystemExit("--disc-way tells the walk to his disc in the place of where it lies, and the places of the router are worked out from where it lies (D328): not with --nav-input or --goals")
    if args.init and bool(arch.get("nav")) != args.nav_input:
        raise SystemExit("--nav-input: the --init net was trained the other way (python -m allen_bot.widen OUT.pt IN.pt nav)")
    if args.nav_pay and not (args.nav_input and args.rollout_workers and args.workers > 1 and args.learner_seats == 1):
        raise SystemExit("--nav-pay needs --nav-input, rollout workers and one learner seat")
    if args.nav_pay and env.cfg.w_nav > 0:
        raise SystemExit("--nav-pay: set w_nav=0 (NAV = 0 in the plan), or he is paid for walking to two places")
    arch["nav"] = args.nav_input
    if args.init and bool(arch.get("index")) != args.map_input:
        raise SystemExit("--map-input: the --init net was trained the other way (python -m allen_bot.widen OUT.pt IN.pt index)")
    if args.map_input and (args.no_history or not (args.true_inputs and args.menu)):
        raise SystemExit("--map-input needs --true-inputs and --menu and does not go with --no-history")
    arch["index"] = args.map_input
    if args.init and bool(arch.get("change")) != args.change_input:
        raise SystemExit("--change-input: the --init net was trained the other way (python -m allen_bot.widen OUT.pt IN.pt change)")
    if args.change_input and (args.no_history or not (args.true_inputs and args.menu)):
        raise SystemExit("--change-input needs --true-inputs and --menu and does not go with --no-history")
    arch["change"] = args.change_input
    if args.init and bool(arch.get("dash")) != args.dash_ahead:
        raise SystemExit("--dash-ahead: the --init net was trained the other way")
    arch["dash"] = args.dash_ahead
    if args.init and bool(arch.get("goals")) != args.goals:
        raise SystemExit("--goals: the --init net was trained the other way")
    if args.goals and not (args.rollout_workers and args.workers > 1 and args.learner_seats == 1):
        raise SystemExit("--goals needs rollout workers and one learner seat")
    if args.goals and env.cfg.w_nav > 0:
        raise SystemExit("--goals: set w_nav=0. Pay for closing in on the enemy teaches the auto router to choose nothing else (D177)")
    arch["goals"] = args.goals
    if (args.own_router or args.router_lstm) and args.init or args.router_lstm and not args.own_router:
        raise SystemExit("--own-router does not go with --init, --router-lstm needs --own-router")
    if args.router_from and (not args.own_router or args.router_lstm):
        raise SystemExit("--router-from needs --own-router and goes without --router-lstm")
    arch["router"], arch["router_lstm"] = args.own_router, args.router_lstm
    if args.seer and args.init:
        raise SystemExit("--seer does not go with --init")
    if args.seer:
        arch["seer"] = int(torch.load(args.seer, map_location="cpu", weights_only=True)["w"])
    if args.init and bool(arch.get("scale")) != bool(args.input_scales):
        raise SystemExit("--input-scales: the --init net was trained the other way")
    arch["scale"] = bool(args.input_scales)
    if args.foresee and not (args.lstm and args.active_players == 2 and args.learner_seats == 1):
        raise SystemExit("--foresee needs --lstm and duels")
    if args.foresee and args.num_steps < 15:
        raise SystemExit("--foresee looks half a second ahead: --num-steps must be 15 or more")
    if args.foresee:  # "I kill" is read off the pay (foresee.facts)
        _pay, _own = {"win": RewardCfg.win, "kill": RewardCfg.kill, **dict(kv.split("=") for kv in args.reward)}, dict(kv.split("=") for kv in args.bias)
        if float(_pay["win"]) + float(_pay["kill"]) + min(0.0, *(float(_own.get(k, 0)) for k in ("slash_kill", "disc_kill"))) < 0.5:
            raise SystemExit("--foresee takes pay of .5 or more for a kill: with these --reward and --bias a kill pays less")
    if args.menu:  # D243: these ran, crashed or taught wrong moves without a word: they read or press the stick and the three buttons, which a menu net does not have
        for on, what in ((args.mid_press > 0, "--mid-press"), (args.route_bc > 0, "--route-bc"), (args.ent_buttons is not None, "--ent-buttons"),
                         (args.eval_every_steps <= args.total, "the evaluations against Aimbot (give --eval-every-steps a number above --total)")):
            if on:
                raise SystemExit(f"--menu does not go with {what}")
    if args.lstm and args.eval_every_steps <= args.total:
        raise SystemExit("--lstm does not go with the evaluations against Aimbot (give --eval-every-steps a number above --total)")
    if args.ent_buttons is not None and not args.ent > 0:
        raise SystemExit("--ent-buttons is measured in units of --ent: that has to be above 0")
    if args.foresee_more and not (args.foresee and args.menu):
        raise SystemExit("--foresee-more needs --foresee and --menu")
    if args.lstm:
        if arch.get("lstm") not in (None, 0, args.lstm):
            raise SystemExit("--lstm: the --init net has another width")
        if not (args.rollout_workers and args.workers > 1) or args.mid_press > 0 or args.teach or args.rehearse or args.labels or args.route_bc or ((args.move_hold or 1) > 1 and not args.menu) or args.pool_ckpts.count("self"):
            raise SystemExit("--lstm needs rollout workers and is not built for --mid-press, --teach, --rehearse, --labels, --route-bc, --move-hold or past selves")
        arch["lstm"] = args.lstm
    elif arch.get("lstm"):
        raise SystemExit("--init has an LSTM: pass --lstm")
    if arch.get("label") and not args.opp_label:
        raise SystemExit("--init was trained with --opp-label: pass it again")
    arch["label"] = args.opp_label
    if bool(args.opp_style) != (args.style_heads > 0) or (args.init and arch.get("style", 0) != args.style_heads):
        raise SystemExit("--opp-style FILE and --style-heads N go together, and the --init net needs the same N heads (python -m allen_bot.widen OUT.pt IN.pt style N)")
    if args.opp_style:
        from allen_bot.stylein import Bank
        if Bank(args.opp_style).pool != list(args.pool_ckpts):
            raise SystemExit("--opp-style: its rows are not the members of --pool-ckpts, in that order")
    arch["style"] = args.style_heads
    if args.opp_label and len(args.pool_ckpts) > LABEL_DIM:
        raise SystemExit(f"--opp-label tells at most {LABEL_DIM} pool members apart")
    print("arch", arch, flush=True)
    init_sd = torch.load(args.init, map_location="cpu", weights_only=True) if args.init else None
    init_grid = critic_grid_of(init_sd) if init_sd is not None else None
    critic_grid = args.critic_grid or init_grid or DEFAULT_CRITIC_GRID
    print(f"critic map input: {critic_grid}", flush=True)
    policy = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=critic_priv_dim, critic_grid=critic_grid,
                         oracle_actor=args.oracle_actor or (init_sd is not None and is_oracle(init_sd)), **arch).to(device)
    from allen_bot.features import SEAT_AT
    from allen_bot.pushes import PUSH_AT
    new_places = (*[SEAT_AT] * bool(args.seat_input), *PUSH_AT * bool(args.push_input))  # D269: finished nets inside this one, taught before these inputs, do not listen there
    if args.seer:
        policy.actor_enc.seer.take(args.seer, unheard=new_places)
        print(f"what happens next comes from {args.seer}", flush=True)
    if args.input_scales and not args.init:  # with --init the checkpoint brings them
        policy.set_input_scales(np.load(args.input_scales))
    if args.move_hold is not None or args.no_history:
        policy.set_options(args.move_hold, args.no_history)
    actor_opt = make_actor_opt(policy, args.lr, args.actor_wd)
    critic_opt = torch.optim.Adam(policy.critic_parameters(), lr=args.critic_lr, eps=1e-5, **fused(policy.critic_parameters()))

    critic_steps_prior = 0
    critic_init_path = Path(args.critic_init) if args.critic_init else None
    critic_out_path = Path(args.critic_out) if args.critic_out else critic_init_path
    loaded_external_critic = False

    if critic_init_path is not None and critic_init_path.exists():
        cb = torch.load(critic_init_path, map_location=device, weights_only=False)
        critic_steps_prior = policy.load_critic_bundle(
            cb, critic_opt=critic_opt, load_opt=not args.no_critic_opt_load
        )
        loaded_external_critic = True
        print(f"Warm-started long-lived critic from {critic_init_path} (prior_steps={critic_steps_prior})", flush=True)
    elif critic_init_path is not None:
        print(f"Long-lived critic {critic_init_path} not found yet; starting fresh and will save there.", flush=True)

    if args.init:
        sd = {**init_sd, **{f"actor_enc.{k}": getattr(policy.actor_enc, k).cpu() for k in ("move_hold", "obs_mask")
                            if (args.move_hold is not None if k == "move_hold" else args.no_history)}}  # flags win over the checkpoint
        if set(PACE) & {kv.split("=")[0] for kv in args.bias} and (w := sd.get("critic_enc.self_enc.0.weight")) is not None:  # D280: the start net's critic never saw these two numbers, their weights are chance
            sd["critic_enc.self_enc.0.weight"] = w.clone().index_fill_(1, torch.tensor(PACE_SLOTS) + SELF_ENV_DIM, 0.0)
        if loaded_external_critic:
            policy.load_actor_state_dict(sd)
            print(f"Loaded actor weights from {args.init} (kept warm-started critic)", flush=True)
        elif critic_priv_dim > 0 and init_grid is not None and init_grid != critic_grid:
            policy.load_actor_state_dict(sd)  # D86: a strict load that fails has already copied the tensors that fit
            print(f"Loaded actor weights from {args.init}; FRESH critic (map input {init_grid} -> {critic_grid})", flush=True)
        else:
            try:
                policy.load_state_dict(sd, strict=True)
                print(f"Loaded full policy (actor+critic) from {args.init}", flush=True)
            except RuntimeError:
                policy.load_actor_state_dict(sd)
                print(f"Loaded actor weights from {args.init} (fresh privileged critic)", flush=True)

    policy.set_options(press_min=args.press_min)  # D117: this run's setting, whatever the checkpoint had

    self_slots = [i for i, c in enumerate(args.pool_ckpts) if c == "self"]
    selves = [_weights(policy)] if self_slots else []
    next_self = args.self_every if self_slots else float("inf")
    pool = None
    next_snap = float("inf")
    if args.snapshot_prob > 0:
        from allen_bot.snapshot import SnapshotPool
        pool = SnapshotPool(copy.deepcopy(policy), device, max_size=args.snapshot_max, seed=seed)
        if args.pool_ckpts:
            if met:
                pool.nets = [pool.template] * len(args.pool_ckpts)
            for ck in args.pool_ckpts if not met else ():
                from allen_bot.snapshot import pool_member, self_net
                tmp = self_net(policy.actor_state_dict(), env.obs_dim, device) if ck == "self" else \
                    pool_member(ck, obs_dim=env.obs_dim, device=device)  # D50; D68 'aimbot:1.0' = scripted member
                pool.add_net(tmp)
                print(f"pool: frozen opponent {ck}", flush=True)
            if args.pool_weights:
                assert len(args.pool_weights) == len(args.pool_ckpts), "one weight per pool ckpt"
                pool.fixed_weights = list(args.pool_weights)
                print(f"pool weights {pool.fixed_weights}", flush=True)
            pool.by_time, pool.ramp_start, pool.active = args.pool_by_time, args.opp_ramp, args.pool_active
            if args.pool_live:  # D66: init p_win from the measured weights (w = (1-p)^2), then update every game
                init = [1.0 - min(1.0, max(0.0, w)) ** 0.5 for w in args.pool_weights] if args.pool_weights else None
                pool.enable_live(init, window=args.pool_live_window, keep=args.pool_keep, keep_as=args.pool_keep_as, split=args.pool_split, groups=args.pool_groups, family=args.pool_family)
                if was.get("pool_live") and len(was["pool_live"][0]) == len(pool.p_win):
                    pool.p_win, pool.n_games = map(list, was["pool_live"])
                    pool.carry_slip(was.get("pool_slip"))
                print(f"pool: LIVE PFSP on, init p_win {[round(p, 2) for p in pool.p_win]}", flush=True)
            else:
                assert args.pool_weights or args.allow_unweighted_pool, \
                    "--pool-ckpts without --pool-weights/--pool-live samples by list ORDER (D66 bug); pass --allow-unweighted-pool to do that on purpose"
        else:
            pool.add(policy.state_dict())
        if was.get("pool_ticks") and len(was["pool_ticks"][0]) <= len(pool.nets):
            pool.avg_ticks, pool.n_timed = map(list, was["pool_ticks"])
        if args.workers > 1:
            assert args.pool_ckpts, "--workers > 1 needs --pool-ckpts (workers rebuild the pool from checkpoints)"
        if args.workers > 1 and not look:
            env.set_pool(pool, {"ckpts": list(args.pool_ckpts), "weights": list(args.pool_weights) or None,
                                "by_time": args.pool_by_time, "active": args.pool_active, "ramp": args.opp_ramp, "live": bool(args.pool_live), "p_win": list(pool.p_win) if pool.live else None,
                                "window": args.pool_live_window, "keep": args.pool_keep, "keep_as": args.pool_keep_as, "split": args.pool_split, "groups": args.pool_groups, "family": args.pool_family, "slip": list(pool.slip) if pool.live else None, "prob": args.snapshot_prob, "ticks": (pool.avg_ticks, pool.n_timed),
                                "max_size": args.snapshot_max, "tmpl_ckpt": args.init, "card": card_plays(args, policy, device) and foes_too(), "self_sd": _weights(policy) if "self" in args.pool_ckpts else None})
        else:
            env.pool, env.snapshot_prob = pool, args.snapshot_prob
        next_snap = args.snapshot_every

    rehearse = None
    if args.rehearse:
        rehearse = Rehearsal(args.init if args.rehearse == "init" else args.rehearse, args.rehearse_states,
                             args.rehearse_coef, env.obs_dim, device)
        rehearse.free_move_far = args.rehearse_free_move  # D63
    if args.labels:  # D137
        if rehearse is not None:
            raise SystemExit("--labels and --rehearse use the same place in the update: pick one")
        from allen_bot.lookahead import Labels
        rehearse = Labels(args.labels, args.labels_coef, device)

    teachers = None
    if args.teach:  # D102
        if args.active_players != 2 or args.worker_players or not (args.rollout_workers and args.workers > 1):
            raise SystemExit("--teach needs duels and rollout workers (--workers > 1)")
        teachers = Teachers(args.teach, len(args.pool_ckpts), env.obs_dim, device, args.teach_coef, args.teach_until, args.teach_floor)
        for t in teachers.nets:
            same_inputs(t, policy.arch, "--teach")

    old_self = None
    if args.pull_to:  # D249
        if not (args.lstm and args.menu and args.pool_ckpts) or args.goals or args.rewind or args.mid_starts > 0 or args.pull_coef <= 0:
            raise SystemExit("--pull-to needs --lstm, --menu, a pool and a --pull-coef above 0, and does not go with --goals, --rewind or --mid-starts")
        first = args.pull_first or int(args.pool_keep[0] if args.pool_keep else args.pool_groups[0] if args.pool_groups else 0)
        if first > len(args.pool_ckpts):
            raise SystemExit(f"--pull-first {first}: the pool has {len(args.pool_ckpts)} members")
        old_self = OldSelf(args.init if args.pull_to == "init" else args.pull_to, first, env.obs_dim, device, args.pull_coef)
        same_inputs(old_self.net, policy.arch, f"--pull-to {args.pull_to}")
    unlike = None
    if args.unlike:  # D312
        if not (args.lstm and args.menu and args.rollout_workers and args.workers > 1) or args.goals or args.rewind or args.mid_starts > 0 or args.hold or args.two_step or args.overlap:
            raise SystemExit("--unlike needs --lstm, --menu and rollout workers, and does not go with --goals, --rewind, --mid-starts, --hold, --two-step or --overlap")
        from allen_bot.unlike import Unlike
        unlike = Unlike(args.unlike, env.obs_dim, device, args.unlike_coef, args.unlike_kills)
        for c, t in zip(args.unlike, unlike.nets):
            same_inputs(t, policy.arch, f"--unlike {c}")
    if look:
        print("everything fits together", flush=True)
        return

    T = args.num_steps
    B = env.num_agents
    n_heads = len(ACTION_NVEC)
    b_obs = torch.zeros((T, B, env.obs_dim), dtype=torch.float32, device=device)
    b_priv = torch.zeros((T, B, critic_priv_dim), dtype=torch.float32, device=device) if critic_priv_dim > 0 else None
    b_acts = torch.zeros((T, B, n_heads), dtype=torch.int64, device=device)
    if args.menu and policy.hold > 1 and (not args.stick_lock or not args.lstm or args.goals or args.rewind or args.pull_to or args.two_step or args.hold):
        raise SystemExit("--menu with --move-hold (or an --init net trained with it) needs --stick-lock and --lstm, and is not built for --goals, --rewind, --pull-to, --two-step or --hold")
    b_decided = torch.ones((T, B), dtype=torch.bool, device=device) if policy.hold > 1 else None
    roll_mode = bool(args.rollout_workers) and hasattr(env, "setup_rollouts")
    if args.mid_starts > 0 and args.mid_temp != 1.0 and args.workers > 1 and not roll_mode:
        raise SystemExit("--mid-temp with --workers needs the rollout workers")
    b_temp = torch.ones((T, B), dtype=torch.float32, device=device) if args.mid_starts > 0 and args.mid_temp != 1.0 else None
    b_press = torch.zeros((T, B), dtype=torch.float32, device=device) if args.mid_starts > 0 and args.mid_press > 0 else None
    b_logp = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_vals = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_rews = torch.zeros((T, B), dtype=torch.float32, device=device)
    b_terms = torch.zeros((T, B), dtype=torch.bool, device=device)
    b_masks = torch.zeros((T, B), dtype=torch.bool, device=device)

    infer_s = 0.0
    rnn = None
    if policy.lstm:
        from allen_bot.lstm import Replay
        rnn = Replay(policy, T, args.lstm_context, args.foresee, args.foresee_more)
    steps = None  # the learning step recorded on the card (graphed.py), where this run does nothing it cannot record
    plain = (rnn is not None and roll_mode and b_priv is not None and b_press is None and not args.rewind
              and args.critic_extra_epochs == 0 and args.critic_warmup_updates == 0 and args.route_bc == 0 and rehearse is None and teachers is None)
    graphs = wanted(device) and plain
    slow = rnn is not None and device.type != "cpu" and not rnn.packed  # Speed 16: nets with a memory of 384 learned at half the speed for two days, and nothing said so
    print("learning step:", "recorded on the card" if graphs else "job by job" + (", the memory with torch's own LSTM: SLOW, see metal_lstm.available" if slow else ""), flush=True)
    score = None
    if graphs:  # the critic over the rollout and what every move was worth, in one recording: 150 small jobs

        def _score(nobs, npriv, alive):
            o, p = b_obs.reshape(T * B, -1), b_priv.reshape(T * B, -1)
            b_vals.copy_(torch.cat([policy.get_value(o[i:i + 16384], priv=p[i:i + 16384]) for i in range(0, T * B, 16384)]).view(T, B))
            nval = policy.get_value(nobs, priv=npriv) * alive
            return *compute_masked_gae(b_rews, b_vals, b_terms, b_masks, nval, gamma=args.gamma, gae_lambda=args.gae_lambda), nval
        score = Taped(_score)
    from allen_bot import beside as by
    beside = None  # Speed 44: the critic on the laptop's processor
    if plain and not graphs and not args.overlap and os.environ.get("ALLEN_CRITIC_LATER", "1") != "0" and by.wanted(device, policy):
        beside = by.Critic(policy, critic_opt, T * B, env.obs_dim, args.max_grad_norm)
        critic_opt = beside.opt
        print("the critic learns on the processor, beside the actor", flush=True)
    rated, rated_stats = None, {}
    if args.overlap:
        if rnn is None or not roll_mode or args.rewind or args.own_router:
            raise SystemExit("--overlap needs --lstm and --workers, and does not go with --rewind or --own-router: those ask the net that plays now")
        rnn.player = copy.deepcopy(policy).eval()
    if args.rewind:
        if not (roll_mode and args.menu and args.lstm):
            raise SystemExit("--rewind needs --menu, --lstm and rollout workers")
        from allen_bot.rewind import Rated
        rated = Rated()
    coach, place_stats = None, {}
    if args.router_from:
        from allen_bot.router import taught
        taught(policy.actor_enc.router, args.router_from, unheard=new_places); print(f"auto router: taught by rated places, fixed ({args.router_from})", flush=True)
    elif args.own_router:
        from allen_bot.router import Coach
        coach = Coach(policy.actor_enc.router, T, args.gamma, args.goal_ent)
    saver = None
    if args.save_play == "auto":  # every run keeps its play unless told not to: as a switch it was forgotten in all but one script
        args.save_play = "none" if not (roll_mode and args.active_players == 2 and args.learner_seats == 1 and args.recall_feats and args.menu and env.priv_dim) else str(Path.home() / "bfu-play" / "train")
        print("[play] NOT kept: only duels with the menu, rollout workers and the privileged critic can" if args.save_play == "none" else f"[play] kept in {args.save_play}", flush=True)
    if args.save_play and args.save_play != "none":
        if not (roll_mode and args.active_players == 2 and args.learner_seats == 1 and args.recall_feats and args.menu and env.priv_dim):
            raise SystemExit("--save-play is for duels with the menu, rollout workers and the privileged critic")
        from allen_bot.seer import Saver
        saver = Saver(args.save_play, out.name, args.seed)
    if roll_mode:
        env.setup_rollouts(T, policy.mem_w, bool(args.rewind), 2 if args.overlap else 1)
        if card_plays(args, policy, device):
            env.play_on_card(policy)
            if unlike is not None:
                env.card.listen(unlike.nets)
        print(f"rollout workers: {args.workers} processes, the nets " + ("on the card, all matches at once" if env.card else "in each of them") + f", T={T}, B={B}", flush=True)
    obs_np = env.reset(args.seed)
    priv_np = env.privileged_obs() if critic_priv_dim > 0 else None
    global_step = 0
    update = 0
    best_score = -1.0
    next_eval = args.eval_every_steps
    next_save = args.save_every_steps if args.save_every_steps > 0 else float("inf")
    recent: list[dict] = []
    recent_mid: list[dict] = []  # D87: rounds that started from a saved moment, kept out of every train/* number
    recent_opp: list[tuple[int, float, int, int]] = []  # D93: (pool member, win, ticks, delay) of the last rounds
    mid_ticks = all_ticks = 0
    t0 = time.time()
    resume_path = out / "resume.pt"
    next_resume = args.resume_every_steps if args.resume_every_steps > 0 else float("inf")

    watch = awake.Watch(out)

    def _save_resume() -> None:
        tmp = resume_path.with_suffix(".pt.tmp")
        torch.save({"policy": policy.state_dict(), "actor_opt": actor_opt.state_dict(),
                    "critic_opt": critic_opt.state_dict(), "global_step": global_step, "update": update,
                    "critic_steps_prior": critic_steps_prior,
                    "foresee": (rnn.head.state_dict(), rnn.head_opt.state_dict()) if rnn is not None and rnn.coef else None,
                    "best_score": best_score, "next_eval": next_eval, "next_save": next_save,
                    "next_resume": next_resume, "next_snap": next_snap, "elapsed": time.time() - t0,
                    "pool_live": (list(pool.p_win), list(pool.n_games)) if pool is not None and pool.live else None,
                    "pool_slip": (list(pool.p_last), list(pool.p_best)) if pool is not None and pool.live else None,
                    "pool_ticks": (list(pool.avg_ticks), list(pool.n_timed)) if pool is not None else None,
                    "recent": (recent, recent_opp, recent_mid, mid_ticks, all_ticks)}, tmp)
        tmp.replace(resume_path)  # atomic: a crash mid-write never corrupts the last good resume point
        watch.was_saved(global_step)

    if not args.no_resume and resume_path.exists():
        rs = torch.load(resume_path, map_location=device, weights_only=False)
        policy.load_state_dict(rs["policy"])
        actor_opt.load_state_dict(rs["actor_opt"])
        critic_opt.load_state_dict(rs["critic_opt"])
        global_step, update, best_score = rs["global_step"], rs["update"], rs["best_score"]
        next_eval, next_save, next_resume = rs["next_eval"], rs["next_save"], rs["next_resume"]
        next_snap = rs.get("next_snap", next_snap)
        critic_steps_prior = rs.get("critic_steps_prior", critic_steps_prior)  # --critic-init may be the file this very run wrote: those steps are in global_step already
        if args.overlap:
            rnn.player.load_state_dict(policy.state_dict())  # the first rollout is played with these
        if rs.get("foresee") and rnn is not None and rnn.coef:
            rnn.head.load_state_dict(rs["foresee"][0]); rnn.head_opt.load_state_dict(rs["foresee"][1])
        recent, recent_opp, recent_mid, mid_ticks, all_ticks = rs.get("recent") or (recent, recent_opp, recent_mid, mid_ticks, all_ticks)
        t0 -= rs.get("elapsed", 0.0)  # so steps/s covers the whole run
        if rs.get("pool_live") and pool is not None and pool.live and len(rs["pool_live"][0]) == len(pool.p_win):
            pool.p_win, pool.n_games = list(rs["pool_live"][0]), list(rs["pool_live"][1])
            pool.carry_slip(rs.get("pool_slip"))
            if hasattr(env, "sync_pool"):
                env.sync_pool()
        watch.was_saved(global_step)
        print(f"resume: continuing {out} from step {global_step} (update {update})", flush=True)
        if (out / "metrics.jsonl").exists():  # what was played after the last resume point is played again: its lines would count twice
            lines = (out / "metrics.jsonl").read_text().splitlines(keepends=True)
            kept = [x for x in lines if x.endswith("\n") and json.loads(x).get("step", 0) <= global_step]
            if len(kept) < len(lines):
                with open(out / "metrics_lost.jsonl", "a") as f:
                    f.writelines(x for x in lines if x not in set(kept))
                (out / "metrics.jsonl").write_text("".join(kept))

    def _save_critic(cur_step: int) -> None:
        bundle = policy.critic_bundle(critic_opt=critic_opt, steps_trained=critic_steps_prior + cur_step)
        torch.save(bundle, out / "critic.pt")
        if critic_out_path is not None:
            critic_out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = critic_out_path.with_suffix(critic_out_path.suffix + ".tmp")
            torch.save(bundle, tmp)
            tmp.replace(critic_out_path)

    def _policy_sd() -> dict:
        """Weights to save. D86: with --no-slash the env hides the slash button, so bake "never slash" into the saved net;
        otherwise the exported bot would press it."""
        sd = policy.state_dict()
        if args.no_slash and not args.menu:
            sd = dict(sd)
            sd["actor_heads.3.weight"] = torch.zeros_like(sd["actor_heads.3.weight"])
            sd["actor_heads.3.bias"] = torch.tensor([20.0, -20.0], device=device)
        return sd

    def _say(rec: dict, update: int) -> None:
        summary = {k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()
                   if k in ("step", "update", "sps", "train/win", "train/kills", "train/baits", "train/punish_kills", "train/learner_return",
                            "loss/alive_frac", "loss/approx_kl", "loss/lr", "loss/entropy",
                            "loss/explained_variance", "loss/v_loss", "goal/share", "goal/changes", "goal/pay", "loss/goal_entropy", "loss/rehearse_kl", "loss/route_bc", "loss/route_acc", "loss/teach_kl", "loss/teach_coef")}
        print(json.dumps(summary), flush=True)
        if "opp/win" in rec and update % 100 == 0:
            print(json.dumps({"step": rec["step"], **{k: v for k, v in rec.items() if k.startswith("opp/")}}), flush=True)
        if pool is not None and getattr(pool, "live", False) and update % 25 == 0:
            w = pool.live_weights()
            print(json.dumps({"step": rec["step"], "pool/p_win": [round(p, 2) for p in pool.p_win],
                              "pool/share": [round(x, 3) for x in (w / w.sum()).tolist()],
                              **({"pool/slip": [round(x, 3) for x in pool.slip]} if pool.split else {}), "pool/games": pool.n_games}), flush=True)

    after = held = None  # graphed.Later: the critic's steps of the last update, and its line in the log, which waits for them
    put_off = os.environ.get("ALLEN_CRITIC_LATER", "1") != "0" and plain and torch.device(device).type != "cpu" and not args.overlap
    evals_on = args.eval_every_steps <= args.total  # D86: a larger value means none, the final one (3-4 minutes) included
    with open(out / "metrics.jsonl", "a" if global_step > 0 else "w") as log_f:  # a fresh run never appends to an old one
        while global_step < min(args.total, args.stop_at or args.total):
            update += 1
            watch.beat(global_step)
            frac = global_step / max(args.total, 1)
            if args.press_min > 0 and frac >= args.press_min_until and policy.press_c > 0:  # D170
                policy.set_options(press_min=0.0)
            env.shaping_scale = max(args.shaping_floor, 1.0 - frac / max(args.shaping_anneal, 1e-6))
            if args.mid_starts > 0:
                mid_share = args.mid_starts if args.mid_window[0] <= frac < args.mid_window[1] else 0.0
                if args.mid_from_win:  # D199: the last 400 full rounds; the first ones wait until there are 100
                    lo, hi = args.mid_from_win
                    mid_share *= min(max((float(np.mean([i["win"] for i in recent])) - lo) / max(hi - lo, 1e-6), 0.0), 1.0) if len(recent) >= 100 else 0.0
                env.set_mid_share(mid_share)

            # --- Collect rollout
            t_col = time.time()
            policy.eval()
            with torch.no_grad():
                last_live = torch.full((B,), -1, dtype=torch.long, device=device)
                if roll_mode:  # D84: workers ran the actor themselves; the parent only scores the rollout
                    if not args.overlap:
                        if env.card:
                            env.card.meanwhile = after and after.one
                        if env.card or after is None or beside is not None:
                            roll, infer_s = env.rollout(policy.actor_state_dict())
                        else:
                            env.start_rollout(policy.actor_state_dict())
                            while after.one():
                                pass
                            roll, infer_s = env.finish_rollout()
                        if after is not None:
                            held[0].update({f"loss/{k}": v for k, v in after.finish().items()})
                            if held[1] % 5 == 0:
                                _say(*held)
                            log_f.write(json.dumps(held[0]) + "\n")
                            log_f.flush()
                            after = None
                    else:
                        if not env._busy:  # the very first one
                            env.start_rollout(policy.actor_state_dict())
                        roll, infer_s = env.finish_rollout()
                        wait_s = time.time() - t_col
                        if global_step + T * B < min(args.total, args.stop_at or args.total):
                            env.start_rollout(policy.actor_state_dict())
                    if beside is not None:  # while the chip looks at the same rollout
                        beside.look(*(torch.from_numpy(x) for x in (roll["obs"][:T], roll["priv"][:T], roll["obs"][T], roll["priv"][T])))
                    b_obs.copy_(env.card.seen if getattr(env, "card", None) else torch.from_numpy(roll["obs"][:T]))
                    b_acts.copy_(torch.from_numpy(roll["act"]))
                    b_rews.copy_(torch.from_numpy(late_pay(roll["rew"], roll["mask"])))
                    b_terms.copy_(torch.from_numpy(roll["term"]))
                    b_masks.copy_(torch.from_numpy(roll["mask"]))
                    if b_temp is not None:
                        b_temp.copy_(torch.from_numpy(roll["temp"]))
                    _ft = b_temp.reshape(T * B) if b_temp is not None else None
                    if b_press is not None:
                        b_press.copy_(torch.from_numpy(roll["press"]))
                    _fr = b_press.reshape(T * B) if b_press is not None else None
                    if b_decided is not None:
                        b_decided.copy_(torch.from_numpy(roll["decided"]))
                    _fd = b_decided.reshape(T * B) if b_decided is not None else None
                    if b_priv is not None:
                        b_priv.copy_(torch.from_numpy(roll["priv"][:T]))
                    _fo, _fa = b_obs.reshape(T * B, -1), b_acts.reshape(T * B, -1)
                    _fp = b_priv.reshape(T * B, -1) if b_priv is not None else None
                    _lp, _vl = b_logp.reshape(-1), b_vals.reshape(-1)
                    if saver is not None:
                        saver.add(roll)
                    if rnn is not None:
                        fc = None
                        if args.foresee:
                            from allen_bot.foresee import facts, more_facts
                            fc = facts(*(roll[k][:T] for k in ("obs", "priv", "rew", "died", "mask", "fresh")), death=env.kw["reward_cfg"].death if hasattr(env, "kw") else 0.0)
                            if args.foresee_more:
                                fc = more_facts(fc, roll["obs"][:T], roll["act"][..., 0])
                        kept = getattr(getattr(env, "card", None), "enc", None)  # the card played it: trunk outputs and logits are still there
                        rnn.add(b_obs, roll["fresh"], torch.from_numpy(roll["state"][..., :policy.lstm]).to(device), fc, kept)
                        _played = rnn.behaviour() if kept is None else env.card.played()
                        _dd = [torch.distributions.Categorical(logits=x if _ft is None else x / _ft[:, None]) for x in _played]  # D199: at the temperature it was drawn with
                        _lp.copy_(joint_logp_entropy(_dd, _fa, _fd)[0])
                        if unlike is not None:
                            b_rews += unlike.pay(b_obs, roll["fresh"], _played[0], b_acts[..., 0], b_masks, b_rews > 0.5, getattr(getattr(env, "card", None), "heard", None))  # a kill pays 1, his own death takes .15
                        if args.overlap:
                            _now = [torch.distributions.Categorical(logits=x if _ft is None else x / _ft[:, None]) for x in rnn.today()]
                            logp_now = joint_logp_entropy(_now, _fa, _fd)[0].reshape(T, B)
                            rnn.player.load_state_dict(policy.state_dict())  # the rollout under way is played with these
                        if args.goals:
                            goal_logp = _dd[1].log_prob(_fa[:, 1]).reshape(T, B)
                        if beside is not None:
                            _v, _next = beside.values()
                            b_vals.copy_(_v)
                        for _i in range(0, 0 if score or beside is not None else T * B, 16384):
                            _vl[_i:_i + 16384] = policy.get_value(_fo[_i:_i + 16384], priv=_fp[_i:_i + 16384] if _fp is not None else None)
                    for _i in range(0, T * B if rnn is None else 0, 16384):
                        _, _lp[_i:_i + 16384], _, _vl[_i:_i + 16384] = policy.get_action_and_value(
                            _fo[_i:_i + 16384], action=_fa[_i:_i + 16384], priv=_fp[_i:_i + 16384] if _fp is not None else None,
                            temp=_ft[_i:_i + 16384] if _ft is not None else None,
                            press=_fr[_i:_i + 16384] if _fr is not None else None,
                            decided=_fd[_i:_i + 16384] if _fd is not None else None)
                    obs_np = roll["obs"][T]
                    priv_np = roll["priv"][T] if b_priv is not None else None
                if not roll_mode and policy.hold > 1:
                    raise SystemExit("--move-hold needs --workers > 1 (rollout workers)")
                for t in range(0 if roll_mode else T):
                    obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                    b_obs[t] = obs_t
                    if b_priv is not None:
                        priv_t = torch.as_tensor(priv_np, dtype=torch.float32, device=device)
                        b_priv[t] = priv_t
                    else:
                        priv_t = None
                    if b_temp is not None:
                        b_temp[t] = torch.as_tensor(env.decision_temp(), device=device)
                    if b_press is not None:
                        b_press[t] = torch.as_tensor(env.decision_press(), device=device)
                    act_t, logp_t, _ent, val_t = policy.get_action_and_value(obs_t, priv=priv_t, temp=b_temp[t] if b_temp is not None else None,
                                                                             press=b_press[t] if b_press is not None else None)
                    b_acts[t] = act_t
                    b_logp[t] = logp_t
                    b_vals[t] = val_t

                    obs_np, rew_np, term_np, _trunc_np, mask_np = env.step(act_t.cpu().numpy())
                    if b_priv is not None:
                        priv_np = env.privileged_obs()
                    b_rews[t] = torch.as_tensor(rew_np, dtype=torch.float32, device=device)
                    b_terms[t] = torch.as_tensor(term_np, dtype=torch.bool, device=device)
                    b_masks[t] = torch.as_tensor(mask_np, dtype=torch.bool, device=device)
                    # D68: post-death kill pay arrives on a dead row; credit it to that seat's last live step
                    _m = b_masks[t]
                    _post = (~_m) & (b_rews[t] != 0)
                    if bool(_post.any()):
                        _idx = torch.nonzero(_post & (last_live >= 0)).flatten()
                        b_rews[last_live[_idx], _idx] += b_rews[t, _idx]
                        b_rews[t, _post] = 0.0
                    last_live = torch.where(_m, torch.full_like(last_live, t), last_live)

                next_obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                next_priv_t = (
                    torch.as_tensor(priv_np, dtype=torch.float32, device=device) if b_priv is not None else None
                )
                alive_t = torch.as_tensor(env.current_alive(), dtype=torch.float32, device=device)
                if score:
                    b_adv, b_ret, next_val = score(next_obs_t, next_priv_t, alive_t)
                else:
                    next_val = (policy.get_value(next_obs_t, priv=next_priv_t) if beside is None else _next.to(device)) * alive_t

            global_step += T * B
            if global_step >= next_self:  # D142
                from allen_bot.snapshot import pick_selves
                next_self += args.self_every
                selves.append(_weights(policy))
                who = pick_selves(len(selves), len(self_slots))
                env.set_selves({s: selves[w] for s, w in zip(self_slots, who)})
                print(f"past selves at {global_step}: versions {who} of {len(selves)}", flush=True)
            if pool is not None and global_step >= next_snap:
                pool.add(policy.state_dict())
                next_snap += args.snapshot_every
                print(f"snapshot pool size {len(pool)} at {global_step}", flush=True)
            collect_s = time.time() - t_col

            infos = env.pop_infos()
            if hasattr(env, "sync_pool"):
                env.sync_pool()
            if pool is not None and args.workers > 1:  # the workers count for themselves; this one is for resume.pt
                for i in infos:
                    if 0 <= i.get("opp", -1) < len(pool.nets):
                        pool.note_ticks(i["opp"], i["ticks"] - i["start_tick"])
            recent.extend(i for i in infos if not i.get("mid") and not i.get("opp_delay"))
            recent = recent[-400:]
            recent_opp.extend((i["opp"], i["win"], i["ticks"] - i["start_tick"], i["opp_delay"]) for i in infos if not i.get("mid") and i.get("opp", -1) >= 0)
            recent_opp = recent_opp[-3000:]
            recent_mid.extend(i for i in infos if i.get("mid"))
            recent_mid = recent_mid[-400:]
            mid_ticks += sum(i["ticks"] - i["start_tick"] for i in infos if i.get("mid"))
            all_ticks += sum(i["ticks"] - i["start_tick"] for i in infos)

            # --- Masked GAE + PPO update
            t_upd = time.time()
            if not score:
                b_adv, b_ret = compute_masked_gae(
                    b_rews, b_vals, b_terms, b_masks, next_val, gamma=args.gamma, gae_lambda=args.gae_lambda
                )
            if coach is not None:  # D185: before anything learns, with the net that played
                _t = lambda k: torch.from_numpy(roll[k][:T]).to(device)
                coach.add(b_obs, b_acts[..., 1], b_vals, b_rews, b_terms, b_masks, _t("died"), _t("fresh"), torch.from_numpy(roll["state"][..., policy.lstm:]).to(device))
                place_stats = coach.update(next_val) or place_stats
            if rated is not None and update % args.rewind == 0:  # D186
                _t = time.time()
                rated_stats = {**rated.add(policy, env.rewind(args.seed * 100_003 + update, args.gamma), args.gamma), "s": time.time() - _t}
            teach_coef = teachers.coef_at(frac) if teachers is not None else 0.0
            b_teach = teachers.targets(b_obs, torch.as_tensor(np.array(roll["opp"]), device=device), b_masks) if teach_coef > 0 else None
            if old_self is not None:  # every rollout, also one that is not learnt from: it keeps a memory of the rounds
                teach_coef, b_teach = old_self.coef, old_self.targets(b_obs, roll["fresh"], torch.as_tensor(np.array(roll["opp"]), device=device), b_masks)
            goal_in = None
            nav_adv = b_adv
            if args.goals or args.nav_pay:  # D177, D286
                from allen_bot.goals import walk_advantage
                from allen_bot.menu import KIND, STAND, stuck
                walked = walk_advantage(torch.from_numpy(roll["walk"]).to(device), torch.from_numpy(roll["end"] | roll["died"]).to(device), slid=torch.from_numpy(np.stack([stuck(roll["obs"][t]) for t in range(T)]) & (KIND[roll["act"][..., 0]] == STAND)).to(device) if args.stick_lock else None, live=b_masks)
                if args.goals:
                    goal_in = goal_logp, walked, args.goal_pay * (env.shaping_scale if args.goal_pay_fade else 1.0), args.goal_ent / max(args.ent, 1e-9)
                else:  # no place in the net: all of it goes to the move, next to the normalised advantage, as there
                    nav_adv = (b_adv - b_adv[b_masks.bool()].mean()) / (b_adv[b_masks.bool()].std() + 1e-8) + args.nav_pay * (env.shaping_scale if args.goal_pay_fade else 1.0) * walked
            policy.train()
            if graphs and steps is None and Steps.fits(rnn):
                steps = Steps(policy, actor_opt, critic_opt, rnn, clip_coef=args.clip_coef, ent_coef=args.ent, max_grad_norm=args.max_grad_norm,
                              button_ent=1.0 if args.ent_buttons is None else args.ent_buttons / args.ent, pull=old_self.coef if old_self is not None else 0.0, places=goal_in[3] if goal_in is not None else None)
            upd_stats = ppo_update(
                policy,
                actor_opt,
                critic_opt,
                b_obs,
                b_acts,
                b_logp,
                nav_adv,
                b_ret,
                b_masks,
                b_priv=b_priv,
                b_temp=b_temp,
                b_press=b_press,
                b_decided=b_decided,
                update_epochs=args.update_epochs,
                critic_extra_epochs=args.critic_extra_epochs,
                minibatch_size=args.minibatch_size,
                clip_coef=args.clip_coef,
                ent_coef=args.ent,
                button_ent=1.0 if args.ent_buttons is None else args.ent_buttons / args.ent,
                max_grad_norm=args.max_grad_norm,
                target_kl=args.target_kl,
                route_bc=args.route_bc,
                route_far=args.route_far,
                route_throw_far=args.route_throw_far,
                lr_min=args.lr_min,
                lr_max=args.lr_max,
                kl_adapt_factor=args.kl_adapt_factor,
                critic_only=update <= args.critic_warmup_updates,
                rehearse=rehearse,
                b_teach=b_teach,
                teach_coef=teach_coef,
                rnn=rnn,
                b_logp_now=logp_now if args.overlap else None,
                steps=steps,
                later=put_off and (steps is not None or not graphs),
                explain=update % 5 == 0 or update == 1,  # those are printed
                beside=beside,
                goals=goal_in,
                rated=(rated, args.rewind_coef) if rated is not None else None,
            )
            after = upd_stats.pop("later", None)
            save_now = watch.asked()
            if after is not None and (save_now or global_step >= min(args.total, args.stop_at or args.total, next_save, next_resume) or evals_on and global_step >= next_eval):
                upd_stats.update(after.finish())  # the critic is saved or used now
                after = None
            upd_stats["teach_coef"] = teach_coef
            if args.labels and update % 50 == 1:  # D137: positions it never trains on
                upd_stats.update({f"label_{k}": v for k, v in rehearse.held_out(policy).items()})
            update_s = time.time() - t_upd

            rec: dict[str, float | int] = {
                "step": global_step,
                "update": update,
                "sps": global_step / max(time.time() - t0, 1e-6),
                "collect_s": collect_s,
                "update_s": update_s,
                "infer_s": infer_s,
                **({"wait_s": wait_s} if args.overlap else {}),
                "shaping": env.shaping_scale,
                "time": time.time() - t0,
                **{f"loss/{k}": v for k, v in upd_stats.items()},
            }
            if args.menu:  # D179: share of the decisions in which he stands still, by choice or because nothing else is open (it said "could choose at all" here: not that)
                rec["menu/one"] = float(((b_acts[..., 0] == 16) & b_masks.bool()).sum() / b_masks.sum().clamp(min=1))
            rec.update({f"rewind/{k}": v for k, v in rated_stats.items()})
            rec.update(unlike.stats if unlike is not None else {})
            if args.goals and roll_mode:  # D177: where he wants to go (share of the time), how often he changes his mind, and does he go there
                _g, _m = roll["act"][..., 1], roll["mask"] & (roll["obs"][:T, :, -GOAL_W + CHOOSE] < 0.5)
                rec["goal/share"] = [round(float((_g[roll["mask"]] == g).mean()), 3) for g in range(N_GOALS)]
                rec["goal/changes"] = float(1 - np.take_along_axis(roll["obs"][:T, :, -GOAL_W + 4 * N_GOALS:-GOAL_W + 5 * N_GOALS], _g[..., None].astype(np.int64), -1)[..., 0][_m].mean())
                rec["goal/pay"] = float(roll["walk"][roll["mask"]].mean())
                rec.update({f"goal/own_{k}": v for k, v in place_stats.items()})
            if args.nav_input and roll_mode:  # D286: does he go where the navigator leads
                rec["nav/pay"] = float(roll["walk"][roll["mask"]].mean())
            if recent:
                for k in ("win", "learner_return", "kills", "throws", "parries", "baits", "punish_kills", "vuln_deaths"):
                    rec[f"train/{k}"] = float(np.mean([r[k] for r in recent if k in r]))
                tot_d = sum(r.get("deaths", 0.0) for r in recent)
                tot_ud = sum(r.get("unarmed_deaths", 0.0) for r in recent)
                if tot_d > 0:
                    rec["train/unarmed_death_frac"] = float(tot_ud / tot_d)
            rec["train/episodes_window"] = len(recent)
            if recent_opp and (len(args.pool_ckpts) > 1 or args.opp_ramp):  # D93: who we play, for how long, and how it goes
                _o = np.array(recent_opp, dtype=np.float64)
                _m = [_o[_o[:, 0] == k] for k in range(len(args.pool_ckpts))]
                _full = [x[x[:, 3] == 0] for x in _m]  # D94: at full speed
                rec["opp/win"] = [round(float(x[:, 1].mean()), 3) if len(x) else None for x in _full]
                if args.opp_ramp:  # mean delay of each member's last 100 slowed rounds, and how those went
                    _slow = [x[x[:, 3] > 0][-100:] for x in _m]
                    rec["opp/delay"] = [round(float(x[:, 3].mean()), 1) if len(x) else 0.0 for x in _slow]
                    rec["opp/win_slow"] = [round(float(x[:, 1].mean()), 3) if len(x) else None for x in _slow]
                _r0 = _full[0][-400:]; rec["opp/first"] = [round(float(_r0[:, 1].mean()), 3) if len(_r0) else None, len(_r0)]  # D216: how the last rounds against the first member went (earlystop.py)
                rec["opp/time_share"] = [round(float(x[:, 2].sum() / max(_o[:, 2].sum(), 1.0)), 3) for x in _m]
                rec["opp/seconds"] = [round(float(x[:, 2].mean()) / 60, 1) if len(x) else None for x in _m]
            if recent_mid:
                rec["mid/share"] = args.wild_starts or (mid_share if args.mid_starts else args.reverse)  # 0: only enemies met in their own circumstances (D216)
                rec["mid/time_share"] = mid_ticks / max(all_ticks, 1)
                if b_press is not None:  # D118
                    rec["mid/press_share"] = float((b_press > 0).float().mean())
                rec["mid/hot_share"] = float((b_temp != 1.0).float().mean()) if b_temp is not None else 0.0
                if args.reverse:  # D98, per pool member: seconds before the kill practice starts at, and how often it gets the kill
                    _r = [[r for r in recent_mid if r["opp"] == k] for k in range(len(args.pool_ckpts))]
                    rec["rev/front_s"] = [round(float(np.mean([r["mid_front"] for r in x[-60:]])), 2) if x else 0.0 for x in _r]
                    rec["rev/kill"] = [round(float(np.mean([r["kills"] > 0 for r in x])), 3) if x else None for x in _r]
                for k in () if args.reverse else ("wild", "wild_early") if args.wild_starts or not args.mid_starts else ("death", "before", "after"):
                    w = [r["win"] for r in recent_mid if r["mid"] == k]
                    rec[f"mid/win_{k}"], rec[f"mid/n_{k}"] = (float(np.mean(w)) if w else 0.0), len(w)

            if global_step >= args.total:
                if saver is not None:
                    saver.close()
                torch.save(_policy_sd(), out / "final.pt")
            if evals_on and (global_step >= next_eval or global_step >= args.total):
                next_eval += args.eval_every_steps
                policy.eval()
                for opp in ("aimbot", "chaser"):
                    for greedy in (False, True):
                        watch.beat(global_step)
                        ev_res = evaluate_vs(
                            policy, device, opp, envs=args.eval_envs, ticks=args.eval_ticks,
                            frame_skip=args.frame_skip, greedy=greedy
                        )
                        tag = f"eval_{opp}" + ("_greedy" if greedy else "")
                        rec.update({f"{tag}/{k}": v for k, v in ev_res.items()})
                policy.train()
                won = max(rec.get("eval_aimbot/win_per_seat", 0.0), rec.get("eval_aimbot_greedy/win_per_seat", 0.0)) + \
                    0.5 * max(rec.get("eval_chaser/win_per_seat", 0.0), rec.get("eval_chaser_greedy/win_per_seat", 0.0))
                torch.save(_policy_sd(), out / "latest.pt")
                _save_critic(global_step)
                if won > best_score:
                    best_score = won
                    torch.save(_policy_sd(), out / "best.pt")
                print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
            elif after is None and (update % 5 == 0 or update == 1):
                _say(rec, update)

            if global_step >= next_save:
                m_tag = int(round(global_step / 1_000_000))
                torch.save(_policy_sd(), out / f"ckpt_{m_tag}M.pt")
                _save_critic(global_step)
                next_save += args.save_every_steps

            if after is None:
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
            else:
                held = rec, update

            if global_step >= next_resume:
                next_resume += args.resume_every_steps
                save_now = True
            if save_now:
                _save_resume()

    watch.rest()
    if saver is not None:
        saver.close()
    torch.save(_policy_sd(), out / "final.pt")
    _save_critic(global_step)
    if hasattr(env, "close"):
        env.close()


if __name__ == "__main__":
    main()
