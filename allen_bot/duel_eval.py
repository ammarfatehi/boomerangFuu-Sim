"""1v1 duel eval: checkpoint A (learner seat 0) vs frozen checkpoint B (seat 1), both greedy.

    python -m allen_bot.duel_eval --a runs/x/final.pt --b runs/ppo_v2_ft5/final.pt --episodes 400

For old nets (no menu, no memory): anything newer is refused when it is loaded; use quickexam or gate for those.
Prints A's win rate (+/- 95% CI), kills/deaths per episode, and draw/timeout rate.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from allen_bot.env import AllenVecEnv
from allen_bot.gate import _ci, fair
from allen_bot.policy import HIDDEN, AllenPolicy
from allen_bot.snapshot import SnapshotPool


def _load(path: str, env: AllenVecEnv, device: str) -> AllenPolicy:
    pol = AllenPolicy.from_checkpoint(path, obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, device=device)
    pol.eval()
    return pol


@torch.no_grad()
def duel(a: str, b: str, episodes: int = 400, envs: int = 128, seed: int = 4321, device: str | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    from allen_bot.policy import ckpt_has_grid, ckpt_has_path
    env = AllenVecEnv(num_envs=envs, learner_seats=1, active_players=2, seed=seed, obs_version=2, track_nav=True,
                      oob_feats=True, grid_feats=ckpt_has_grid(a) or ckpt_has_grid(b),
                      path_feats=ckpt_has_path(a) or ckpt_has_path(b))  # D48: old 770 ckpts are zero-padded, so this is exact for them
    env.shaping_scale = 0.0
    pa = _load(a, env, device)
    pool = SnapshotPool(_load(b, env, device), device, seed=seed)
    pool.add(pool.template.state_dict())
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(envs):
        env._draw_opponents(e)
    obs = env.reset()
    infos: list[dict] = []
    steps, need = 0, -(-episodes // envs)
    while fair(infos, envs, need) is None and steps < 200_000:
        logits = pa.actor_logits(torch.as_tensor(obs, device=device))
        act = torch.stack([lg.argmax(dim=-1) for lg in logits], dim=-1)
        obs, *_ = env.step(act.cpu().numpy())
        infos += env.pop_infos()
        steps += 1
    infos = fair(infos, envs) or infos
    win = np.array([i["win"] for i in infos], dtype=np.float64)
    n = len(win)
    p = float(win.mean()) if n else 0.0
    return {
        "a": a,
        "b": b,
        "episodes": n,
        "a_win": f"{100 * p:.1f}% +/- {100 * _ci(p, n):.1f}%",
        "draw": round(float(np.mean([i["draw"] for i in infos])), 3) if n else 0.0,
        "a_kills_per_ep": round(float(np.mean([i["kills"] for i in infos])), 3) if n else 0.0,
        "a_deaths_per_ep": round(float(np.mean([i["deaths"] for i in infos])), 3) if n else 0.0,
        "a_zone_deaths_per_ep": round(float(np.mean([i.get("zone_deaths", 0.0) for i in infos])), 3) if n else 0.0,
        "reached_sd": round(float(np.mean([i.get("reached_sd", 0.0) for i in infos])), 3) if n else 0.0,
        "a_idle_far": round(float(np.mean([i.get("idle_far", 0.0) for i in infos])), 3) if n else 0.0,
        "a_vuln_deaths_per_ep": round(float(np.mean([i.get("vuln_deaths", 0.0) for i in infos])), 3) if n else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = []
    for b in args.b:
        r = duel(args.a, b, args.episodes, args.envs)
        print(json.dumps(r), flush=True)
        rows.append(r)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2)


if __name__ == "__main__":
    main()
