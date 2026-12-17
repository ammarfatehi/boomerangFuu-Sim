"""D50: distill a trained policy (teacher) into a wider/deeper student, actor AND critic, online.

The teacher plays the league-main setting (6p, half the opponent seats from the league pool) exactly like
PPO collection. Every chunk of T steps:
  - actor: student minimises KL(teacher || student) per action head on the visited states
  - critic: student regresses masked GAE(lambda) returns computed with the TEACHER's value function, i.e.
    the same targets PPO would use for the teacher's policy, so the student critic starts warm for PPO.
DAgger: from --dagger-from (fraction of the run) the student drives half the chunks, the teacher still labels
(critic loss only on teacher-driven chunks, where returns belong to the teacher policy).

    python -m allen_bot.distill --teacher runs/league/r5/M/final.pt --arch 512 128 256 3 \
        --pool-ckpts ... --pool-weights ... --total 10000000 --out runs/wide/distill
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from allen_bot.env import AllenVecEnv
from allen_bot.policy import AllenPolicy
from allen_bot.reward import RewardCfg
from allen_bot.train_ppo import compute_masked_gae


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--arch", type=int, nargs=4, required=True, metavar=("HIDDEN", "EMB", "SELF_W", "DEPTH"))
    ap.add_argument("--pool-ckpts", nargs="*", default=[])
    ap.add_argument("--pool-weights", type=float, nargs="*", default=[])
    ap.add_argument("--snapshot-prob", type=float, default=0.5)
    ap.add_argument("--reward", nargs="*", default=[], metavar="KEY=VAL")
    ap.add_argument("--sd-curriculum", type=float, nargs=3, default=None)
    ap.add_argument("--total", type=int, default=10_000_000)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--learner-seats", type=int, default=3)
    ap.add_argument("--num-steps", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--shaping", type=float, default=0.1, help="env.shaping_scale (league runs sit at the 0.1 floor)")
    ap.add_argument("--dagger-from", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--critic-out", default=None, help="Also write a critic bundle here (league --critic)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    env = AllenVecEnv(
        num_envs=args.envs, learner_seats=args.learner_seats, seed=args.seed,
        reward_cfg=RewardCfg(gamma=args.gamma, **{k: float(v) for k, v in (kv.split("=") for kv in args.reward)}),
        frame_skip=2, obs_version=2, active_players=6,
        sd_curriculum=tuple(args.sd_curriculum) if args.sd_curriculum else None, oob_feats=True,
    )
    env.shaping_scale = args.shaping
    teacher = AllenPolicy.from_checkpoint(args.teacher, obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, device=device)
    teacher.eval()
    arch = dict(zip(("hidden", "emb", "self_w", "depth"), args.arch))
    student = AllenPolicy(obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, **arch).to(device)
    print("teacher", teacher.arch, "student", arch, "obs", env.obs_dim, "priv", env.priv_dim, flush=True)
    opt = torch.optim.Adam(student.parameters(), lr=args.lr, eps=1e-5)

    if args.pool_ckpts:
        from allen_bot.snapshot import SnapshotPool

        pool = SnapshotPool(copy.deepcopy(teacher), device, max_size=64, seed=args.seed)
        for ck in args.pool_ckpts:
            pool.add_net(AllenPolicy.from_checkpoint(ck, obs_dim=env.obs_dim, device=device, actor_only=True))
        if args.pool_weights:
            pool.fixed_weights = list(args.pool_weights)
        env.pool, env.snapshot_prob = pool, args.snapshot_prob

    T, B = args.num_steps, env.num_agents
    b_obs = torch.zeros((T, B, env.obs_dim), device=device)
    b_priv = torch.zeros((T, B, env.priv_dim), device=device)
    b_tlog = None
    b_vals = torch.zeros((T, B), device=device)
    b_rews = torch.zeros((T, B), device=device)
    b_terms = torch.zeros((T, B), dtype=torch.bool, device=device)
    b_masks = torch.zeros((T, B), dtype=torch.bool, device=device)

    obs_np = env.reset(args.seed)
    priv_np = env.privileged_obs()
    step, upd, t0 = 0, 0, time.time()
    log_f = open(out / "metrics.jsonl", "a")
    while step < args.total:
        upd += 1
        student_drives = step >= args.dagger_from * args.total and upd % 2 == 0
        driver = student if student_drives else teacher
        student.eval()
        with torch.no_grad():
            for t in range(T):
                o = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
                pv = torch.as_tensor(priv_np, dtype=torch.float32, device=device)
                b_obs[t], b_priv[t] = o, pv
                tl = teacher.actor_logits(o)
                if b_tlog is None:
                    b_tlog = [torch.zeros((T, B, lg.shape[-1]), device=device) for lg in tl]
                for k, lg in enumerate(tl):
                    b_tlog[k][t] = lg
                b_vals[t] = teacher.get_value(o, priv=pv)
                lg_d = tl if driver is teacher else student.actor_logits(o)
                act = torch.stack([torch.distributions.Categorical(logits=lg).sample() for lg in lg_d], -1)
                obs_np, rew, term, _tr, mask = env.step(act.cpu().numpy())
                priv_np = env.privileged_obs()
                b_rews[t] = torch.as_tensor(rew, device=device)
                b_terms[t] = torch.as_tensor(term, device=device)
                b_masks[t] = torch.as_tensor(mask, device=device)
            nv = teacher.get_value(torch.as_tensor(obs_np, dtype=torch.float32, device=device),
                                   priv=torch.as_tensor(priv_np, dtype=torch.float32, device=device))
            nv = nv * torch.as_tensor(env.current_alive(), dtype=torch.float32, device=device)
            _adv, b_ret = compute_masked_gae(b_rews, b_vals, b_terms, b_masks, nv,
                                             gamma=args.gamma, gae_lambda=args.gae_lambda)
        step += T * B

        m = b_masks.reshape(-1)
        idx_all = torch.nonzero(m).squeeze(-1)
        fo, fp, fr = b_obs.reshape(-1, env.obs_dim), b_priv.reshape(-1, env.priv_dim), b_ret.reshape(-1)
        ftl = [x.reshape(-1, x.shape[-1]) for x in b_tlog]
        student.train()
        kls, vls, agrees = [], [], []
        for _ in range(args.epochs):
            perm = idx_all[torch.randperm(len(idx_all), device=device)]
            for s in range(0, len(perm), args.minibatch_size):
                mb = perm[s:s + args.minibatch_size]
                slog = student.actor_logits(fo[mb])
                kl = sum(F.kl_div(F.log_softmax(sl, -1), F.log_softmax(ftl[k][mb], -1), log_target=True,
                                  reduction="batchmean") for k, sl in enumerate(slog))
                loss = kl
                if not student_drives:
                    v = student.get_value(fo[mb], priv=fp[mb])
                    vl = 0.5 * (v - fr[mb]).pow(2).mean()
                    loss = loss + vl
                    vls.append(float(vl.detach()))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                kls.append(float(kl.detach()))
                agrees.append(float(np.mean([(sl.argmax(-1) == ftl[k][mb].argmax(-1)).float().mean().item()
                                             for k, sl in enumerate(slog)])))
        with torch.no_grad():
            sub = idx_all[:8192]
            v_s = student.get_value(fo[sub], priv=fp[sub])
            var = fr[sub].var()
            ev_s = float(1 - (fr[sub] - v_s).var() / var) if var > 0 else float("nan")
            ev_t = float(1 - (fr[sub] - b_vals.reshape(-1)[sub]).var() / var) if var > 0 else float("nan")
        rec = {"step": step, "update": upd, "sps": step / (time.time() - t0), "student_drives": bool(student_drives),
               "kl": float(np.mean(kls[-10:])), "agree": float(np.mean(agrees[-10:])),
               "v_loss": float(np.mean(vls)) if vls else None, "ev_student": ev_s, "ev_teacher": ev_t}
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        if upd % 10 == 1:
            print(json.dumps(rec), flush=True)
        if upd % 50 == 0:
            torch.save(student.state_dict(), out / "latest.pt")

    torch.save(student.state_dict(), out / "final.pt")
    if args.critic_out:
        torch.save(student.critic_bundle(None, steps_trained=0), args.critic_out)
    print("saved", out / "final.pt", flush=True)


if __name__ == "__main__":
    main()
