"""Behavior-cloning warm start: teach the LSTM policy to imitate the scripted aimbot, then hand it to PPO.

Why: from a random init, PPO must discover parry timing and lead aiming from sparse rewards. The aimbot
already does both (67% vs chaser, 83% vs spammer), so cloning it gives PPO a competent starting point and
leaves PPO to fix the aimbot's weaknesses (hazard deaths, predictability).

python -m allen_bot.bc --decisions 3000 --envs 64 --epochs 6 --out runs/bc
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from allen_bot.aimbot import AimBot
from allen_bot.env import ACTION_NVEC, AllenVecEnv, N_DIRS


def discretize(a5: np.ndarray) -> np.ndarray:
    """(M, 5) aimbot float action -> (M, 4) MultiDiscrete, nearest of 16 directions or no-move."""
    mag = np.hypot(a5[:, 0], a5[:, 1])
    d = np.round(np.arctan2(a5[:, 1], a5[:, 0]) / (2 * np.pi / N_DIRS)).astype(np.int64) % N_DIRS
    d[mag < 0.3] = N_DIRS
    return np.stack([d, a5[:, 2] > 0.5, a5[:, 3] > 0.5, a5[:, 4] > 0.5], 1).astype(np.int64)


def collect(envs: int, decisions: int, seed: int, skill: float = 1.0):
    env = AllenVecEnv(num_envs=envs, learner_seats=3, seed=seed)
    teacher = AimBot(skill=skill, seed=seed + 99)
    O = np.zeros((decisions, env.num_agents, 179), np.float32)
    A = np.zeros((decisions, env.num_agents, 4), np.int64)
    M = np.zeros((decisions, env.num_agents), bool)
    for t in range(decisions):
        wh = env.arena_wh[np.asarray(env.vec.get_arena_indices())]
        obs = env.learner_obs()
        a = discretize(teacher.act(obs, np.repeat(wh, env.L, 0)))
        O[t], A[t], M[t] = obs, a, env.alive.reshape(-1)
        env.step(a)
    infos = env.pop_infos()
    print(f"collected {decisions}x{env.num_agents}; teacher win(any of 3 seats) {np.mean([i['win'] for i in infos]):.2f} "
          f"over {len(infos)} matches; alive frac {M.mean():.2f}")
    return O, A, M


@torch.no_grad()
def collect_dagger(policy, device, envs: int, decisions: int, seed: int, beta: float, skill: float = 1.0):
    """DAgger: the STUDENT drives (teacher action with prob beta per row), every state is labeled by the TEACHER.
    Fixes BC's distribution shift: the student gets corrected in the states its own mistakes lead to."""
    from allen_bot.policy import HIDDEN
    import pufferlib.pytorch
    env = AllenVecEnv(num_envs=envs, learner_seats=3, seed=seed)
    teacher = AimBot(skill=skill, seed=seed + 99)
    rng = np.random.default_rng(seed)
    n = env.num_agents
    h = torch.zeros(n, HIDDEN, device=device)
    c = torch.zeros(n, HIDDEN, device=device)
    O = np.zeros((decisions, n, 179), np.float32)
    A = np.zeros((decisions, n, 4), np.int64)
    M = np.zeros((decisions, n), bool)
    for t in range(decisions):
        wh = env.arena_wh[np.asarray(env.vec.get_arena_indices())]
        obs = env.learner_obs()
        label = discretize(teacher.act(obs, np.repeat(wh, env.L, 0)))
        st = {"lstm_h": h, "lstm_c": c}
        logits, _ = policy.forward_eval(torch.as_tensor(obs, device=device), st)
        h, c = st["lstm_h"], st["lstm_c"]
        student = torch.stack([lg.argmax(-1) for lg in logits], -1).cpu().numpy()
        use_teacher = rng.random(n) < beta
        O[t], A[t], M[t] = obs, label, env.alive.reshape(-1)
        env.step(np.where(use_teacher[:, None], label, student))
    infos = env.pop_infos()
    print(f"dagger beta={beta:.2f}: {decisions}x{n}; driver win(any of 3) {np.mean([i['win'] for i in infos]) if infos else float('nan'):.2f}", flush=True)
    return O, A, M


def train_bc(policy, O, A, M, epochs: int, device, horizon: int = 64, batch: int = 256, lr: float = 1e-3):
    T, R = O.shape[:2]
    nseg = T // horizon
    O = torch.as_tensor(O[: nseg * horizon]).reshape(nseg, horizon, R, 179).permute(0, 2, 1, 3).reshape(-1, horizon, 179)
    A = torch.as_tensor(A[: nseg * horizon]).reshape(nseg, horizon, R, 4).permute(0, 2, 1, 3).reshape(-1, horizon, 4)
    M = torch.as_tensor(M[: nseg * horizon]).reshape(nseg, horizon, R).permute(0, 2, 1).reshape(-1, horizon)
    n = O.shape[0]
    # rare-press reweighting: a button pressed 1% of the time is otherwise learned as "never press"
    weights = []
    for k, nk in enumerate(ACTION_NVEC):
        cnt = torch.bincount(A[..., k][M].reshape(-1), minlength=nk).float().clamp(min=1)
        w = (cnt.sum() / (nk * cnt)).clamp(max=20.0) if k > 0 else torch.ones(nk)
        weights.append(w.to(device))
    print("class weights:", [w.cpu().numpy().round(2).tolist() for w in weights])
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot, acc, cnt = 0.0, np.zeros(4), 0
        tp, pos = np.zeros(4), np.zeros(4)
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            o, a, m = O[idx].to(device), A[idx].to(device), M[idx].to(device).float()
            logits, _ = policy(o, {"lstm_h": None, "lstm_c": None})
            loss = 0.0
            for k, lg in enumerate(logits):
                lg = lg.reshape(o.shape[0], horizon, -1)
                ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), a[..., k].reshape(-1), weight=weights[k], reduction="none")
                loss = loss + (ce * m.reshape(-1)).sum() / m.sum().clamp(min=1)
                hit = (lg.argmax(-1) == a[..., k]).float() * m
                acc[k] += hit.sum().item()
                if k > 0:
                    p_ = (a[..., k] == 1).float() * m
                    pos[k] += p_.sum().item()
                    tp[k] += (hit * p_).sum().item()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            cnt += m.sum().item()
        print(f"bc epoch {ep}: loss {tot / max(1, n // batch):.3f}  acc stick {acc[0] / cnt:.3f} throw {acc[1] / cnt:.3f} "
              f"dash {acc[2] / cnt:.3f} slash {acc[3] / cnt:.3f} | press recall throw {tp[1] / max(pos[1], 1):.2f} "
              f"dash {tp[2] / max(pos[2], 1):.2f} slash {tp[3] / max(pos[3], 1):.2f}", flush=True)
        sched.step()


def main():
    from allen_bot.train_puffer import PufferAllenEnv, evaluate_vs, make_policy

    ap = argparse.ArgumentParser()
    ap.add_argument("--decisions", type=int, default=3000)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default="runs/bc")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--init", default=None, help="start from this checkpoint (e.g. a previous BC run)")
    ap.add_argument("--dagger-iters", type=int, default=0)
    ap.add_argument("--dagger-decisions", type=int, default=2000)
    ap.add_argument("--dagger-epochs", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    policy = make_policy(PufferAllenEnv(num_envs=1, learner_seats=1), device)
    if args.init:
        policy.load_state_dict(torch.load(args.init, map_location=device))
        data = []
    else:
        O, A, M = collect(args.envs, args.decisions, args.seed)
        train_bc(policy, O, A, M, args.epochs, device)
        data = [(O, A, M)]
    for it in range(args.dagger_iters):
        beta = 0.5 * (0.5 ** it)  # teacher share decays: 0.5, 0.25, 0.125, ...
        policy.eval()
        data.append(collect_dagger(policy, device, args.envs, args.dagger_decisions, args.seed + 1000 * (it + 1), beta))
        data = data[-4:]  # keep RAM bounded: newest 4 datasets
        policy.train()
        cat = lambda i: np.concatenate([d[i] for d in data], axis=1)  # stack along rows (same T per dataset needed)
        T = min(d[0].shape[0] for d in data)
        data = [(d[0][:T], d[1][:T], d[2][:T]) for d in data]
        train_bc(policy, cat(0), cat(1), cat(2), args.dagger_epochs, device, lr=5e-4)
        torch.save(policy.state_dict(), out / f"dagger{it}.pt")
    torch.save(policy.state_dict(), out / "bc.pt")
    policy.eval()
    res = {opp: evaluate_vs(policy, device, opp, envs=48) for opp in ("aimbot", "chaser")}
    print("BC eval (1 seat vs 5; chance 0.167):", json.dumps(res))
    (out / "eval.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
