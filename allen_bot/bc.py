"""Behavior-cloning + DAgger warm start for obs v2 MLP+stack+physics policy (HANDOFF.md step 7).

Teaches `AllenPolicy`'s actor (770-dim stacked + engineered + physics features, no LSTM) to imitate
the scripted `AimBot` teacher on obs v2, then hands the actor weights to PPO (with the privileged
critic warm-started separately).

Key differences from legacy v1 LSTM bc.py:
  - Student receives `env.learner_obs()` (770-dim stacked + physics features);
  - Teacher receives `env.raw_learner_obs()` (269-dim obs v2) + exact 60 Hz `dash_ready`/`slash_ready`
    from `env.learner_cooldown_ready()`;
  - Pure feed-forward MLP -> collects and shuffles strictly alive rows (no sequence chunking, 2-3x less RAM);
  - Trains `policy.actor_parameters()` only, with rare-press class weighting on throw/dash/slash heads.

Example:
    python -m allen_bot.bc --decisions 3000 --envs 64 --epochs 20 --dagger-iters 4 --dagger-decisions 2000 --dagger-epochs 10 --out runs/dagger_v2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from allen_bot.aimbot import AimBot
from allen_bot.env import ACTION_NVEC, AllenVecEnv, N_DIRS
from allen_bot.policy import AllenPolicy, HIDDEN
from allen_bot.train_ppo import evaluate_vs


def discretize(a5: np.ndarray) -> np.ndarray:
    """(M, 5) aimbot float action -> (M, 4) MultiDiscrete, nearest of 16 directions or no-move."""
    mag = np.hypot(a5[:, 0], a5[:, 1])
    d = np.round(np.arctan2(a5[:, 1], a5[:, 0]) / (2 * np.pi / N_DIRS)).astype(np.int64) % N_DIRS
    d[mag < 0.3] = N_DIRS
    return np.stack([d, a5[:, 2] > 0.5, a5[:, 3] > 0.5, a5[:, 4] > 0.5], axis=1).astype(np.int64)


def collect(
    envs: int,
    decisions: int,
    seed: int,
    skill: float = 1.0,
    frame_skip: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Roll out pure AimBot teacher on obs v2 and return strictly alive (feat_obs, action_labels)."""
    env = AllenVecEnv(num_envs=envs, learner_seats=3, seed=seed, frame_skip=frame_skip, obs_version=2)
    teacher = AimBot(skill=skill, seed=seed + 99)
    obs_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    total_rows = 0
    alive_rows = 0

    for _ in range(decisions):
        wh_rep = np.repeat(env.arena_wh[env.get_arena_indices()], env.L, axis=0)
        feat = env.learner_obs()
        raw = env.raw_learner_obs()
        dr, sr = env.learner_cooldown_ready()
        a = discretize(teacher.act(raw, wh_rep, dash_ready=dr, slash_ready=sr))
        alive = env.current_alive()
        total_rows += alive.size
        if alive.any():
            obs_chunks.append(feat[alive])
            act_chunks.append(a[alive])
            alive_rows += int(alive.sum())
        env.step(a)

    infos = env.pop_infos()
    O = np.concatenate(obs_chunks, axis=0).astype(np.float32, copy=False)
    A = np.concatenate(act_chunks, axis=0).astype(np.int64, copy=False)
    win_rate = float(np.mean([i["win"] for i in infos])) if infos else float("nan")
    print(
        f"collected BC: {decisions}x{env.num_agents} -> {alive_rows} alive rows "
        f"({alive_rows / max(total_rows, 1):.2f}); teacher win(any of 3) {win_rate:.3f} over {len(infos)} matches",
        flush=True,
    )
    return O, A


@torch.no_grad()
def collect_dagger(
    policy: AllenPolicy,
    device: str | torch.device,
    envs: int,
    decisions: int,
    seed: int,
    beta: float,
    skill: float = 1.0,
    frame_skip: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """DAgger rollout: student drives (teacher override with prob `beta` per row), teacher labels every state."""
    env = AllenVecEnv(num_envs=envs, learner_seats=3, seed=seed, frame_skip=frame_skip, obs_version=2)
    teacher = AimBot(skill=skill, seed=seed + 99)
    rng = np.random.default_rng(seed)
    n = env.num_agents
    obs_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    total_rows = 0
    alive_rows = 0

    policy.eval()
    for _ in range(decisions):
        wh_rep = np.repeat(env.arena_wh[env.get_arena_indices()], env.L, axis=0)
        feat = env.learner_obs()
        raw = env.raw_learner_obs()
        dr, sr = env.learner_cooldown_ready()
        label = discretize(teacher.act(raw, wh_rep, dash_ready=dr, slash_ready=sr))

        logits = policy.actor_logits(torch.as_tensor(feat, dtype=torch.float32, device=device))
        student = torch.stack([lg.argmax(dim=-1) for lg in logits], dim=-1).cpu().numpy()

        alive = env.current_alive()
        total_rows += alive.size
        if alive.any():
            obs_chunks.append(feat[alive])
            act_chunks.append(label[alive])
            alive_rows += int(alive.sum())

        use_teacher = rng.random(n) < beta
        env.step(np.where(use_teacher[:, None], label, student))

    infos = env.pop_infos()
    O = np.concatenate(obs_chunks, axis=0).astype(np.float32, copy=False)
    A = np.concatenate(act_chunks, axis=0).astype(np.int64, copy=False)
    win_rate = float(np.mean([i["win"] for i in infos])) if infos else float("nan")
    print(
        f"dagger beta={beta:.3f}: {decisions}x{n} -> {alive_rows} alive rows "
        f"({alive_rows / max(total_rows, 1):.2f}); driver win(any of 3) {win_rate:.3f} over {len(infos)} matches",
        flush=True,
    )
    return O, A


def train_bc(
    policy: AllenPolicy,
    O: np.ndarray,
    A: np.ndarray,
    epochs: int,
    device: str | torch.device,
    batch: int = 2048,
    lr: float = 1e-3,
    weight_cap: float = 20.0,
) -> dict[str, float]:
    """Train policy actor via class-weighted cross-entropy over alive rows."""
    O_t = torch.as_tensor(O, dtype=torch.float32)
    A_t = torch.as_tensor(A, dtype=torch.int64)
    n = O_t.shape[0]
    if n == 0:
        raise ValueError("Empty BC dataset")

    weights = []
    for k, nk in enumerate(ACTION_NVEC):
        cnt = torch.bincount(A_t[:, k], minlength=nk).float().clamp(min=1.0)
        w = (cnt.sum() / (nk * cnt)).clamp(max=weight_cap) if k > 0 else torch.ones(nk)
        weights.append(w.to(device))
    print("class weights:", [w.cpu().numpy().round(2).tolist() for w in weights], flush=True)

    opt = torch.optim.Adam(policy.actor_parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    policy.train()

    last_stats: dict[str, float] = {}
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot_loss = 0.0
        n_batches = 0
        acc = np.zeros(4, dtype=np.float64)
        tp = np.zeros(4, dtype=np.float64)
        pos = np.zeros(4, dtype=np.float64)
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            o = O_t[idx].to(device, non_blocking=True)
            a = A_t[idx].to(device, non_blocking=True)
            logits = policy.actor_logits(o)
            loss = torch.zeros((), device=device)
            for k, lg in enumerate(logits):
                loss = loss + F.cross_entropy(lg, a[:, k], weight=weights[k])
                hit = lg.argmax(dim=-1) == a[:, k]
                acc[k] += float(hit.sum().item())
                if k > 0:
                    p_ = a[:, k] == 1
                    pos[k] += float(p_.sum().item())
                    tp[k] += float((hit & p_).sum().item())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.actor_parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_batches += 1
        sched.step()
        last_stats = {
            "loss": tot_loss / max(n_batches, 1),
            "acc_stick": acc[0] / n,
            "acc_throw": acc[1] / n,
            "acc_dash": acc[2] / n,
            "acc_slash": acc[3] / n,
            "rec_throw": tp[1] / max(pos[1], 1.0),
            "rec_dash": tp[2] / max(pos[2], 1.0),
            "rec_slash": tp[3] / max(pos[3], 1.0),
        }
        if ep == 0 or ep == epochs - 1 or (ep + 1) % 5 == 0:
            print(
                f"bc epoch {ep:2d}/{epochs}: loss {last_stats['loss']:.3f}  "
                f"acc stick {last_stats['acc_stick']:.3f} throw {last_stats['acc_throw']:.3f} "
                f"dash {last_stats['acc_dash']:.3f} slash {last_stats['acc_slash']:.3f} | "
                f"recall throw {last_stats['rec_throw']:.2f} dash {last_stats['rec_dash']:.2f} "
                f"slash {last_stats['rec_slash']:.2f}",
                flush=True,
            )
    return last_stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", type=int, default=3000)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dagger-lr", type=float, default=5e-4)
    ap.add_argument("--frame-skip", type=int, default=2)
    ap.add_argument("--skill", type=float, default=1.0)
    ap.add_argument("--out", default="runs/dagger_v2")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--init", default=None, help="Optional checkpoint to warm-start actor from")
    ap.add_argument("--dagger-iters", type=int, default=4)
    ap.add_argument("--dagger-decisions", type=int, default=2000)
    ap.add_argument("--dagger-epochs", type=int, default=10)
    ap.add_argument("--max-datasets", type=int, default=4, help="Keep newest K datasets aggregated in RAM")
    ap.add_argument("--eval-envs", type=int, default=48)
    ap.add_argument("--eval-ticks", type=int, default=4600)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)

    policy = AllenPolicy(hidden=HIDDEN).to(device)
    data: list[tuple[np.ndarray, np.ndarray]] = []
    history: list[dict] = []

    if args.init:
        sd = torch.load(args.init, map_location=device, weights_only=True)
        policy.load_actor_state_dict(sd)
        print(f"Loaded actor init from {args.init}", flush=True)
    else:
        O, A = collect(args.envs, args.decisions, args.seed, skill=args.skill, frame_skip=args.frame_skip)
        st = train_bc(policy, O, A, args.epochs, device, batch=args.batch, lr=args.lr)
        history.append({"stage": "bc", "rows": int(O.shape[0]), **st})
        torch.save(policy.state_dict(), out / "bc_init.pt")
        data.append((O, A))

    for it in range(args.dagger_iters):
        beta = 0.5 * (0.5 ** it)  # 0.5, 0.25, 0.125, 0.0625
        O_d, A_d = collect_dagger(
            policy, device, args.envs, args.dagger_decisions, args.seed + 1000 * (it + 1),
            beta=beta, skill=args.skill, frame_skip=args.frame_skip,
        )
        data.append((O_d, A_d))
        data = data[-args.max_datasets :]
        O_all = np.concatenate([d[0] for d in data], axis=0)
        A_all = np.concatenate([d[1] for d in data], axis=0)
        st = train_bc(policy, O_all, A_all, args.dagger_epochs, device, batch=args.batch, lr=args.dagger_lr)
        history.append({"stage": f"dagger_{it}", "beta": beta, "rows": int(O_all.shape[0]), **st})
        torch.save(policy.state_dict(), out / f"dagger{it}.pt")

    torch.save(policy.state_dict(), out / "bc.pt")
    summary: dict = {"elapsed_s": round(time.time() - t0, 1), "history": history}

    if not args.skip_eval:
        policy.eval()
        ev: dict = {}
        for opp in ("aimbot", "chaser"):
            for greedy in (False, True):
                tag = f"{opp}_{'greedy' if greedy else 'sampled'}"
                ev[tag] = evaluate_vs(
                    policy, device, opp, envs=args.eval_envs, ticks=args.eval_ticks,
                    frame_skip=args.frame_skip, greedy=greedy,
                )
        summary["eval"] = ev
        print("DAgger eval (1 seat vs 5; chance 0.167):", json.dumps(ev, indent=2), flush=True)

    (out / "eval.json").write_text(json.dumps(summary, indent=2))
    print(f"Done in {summary['elapsed_s']}s -> {out / 'bc.pt'}", flush=True)


if __name__ == "__main__":
    main()
