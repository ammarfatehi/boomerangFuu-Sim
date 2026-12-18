"""Stuck score (D61): 1v1 vs a fixed opponent, greedy, per checkpoint.

A decision counts as STUCK when the agent is alive, pushes the stick (not no-move, dash or throw-hold), its real
speed is < 20% of normal, and the walkable grid is blocked ~1 pd ahead in the push direction (pressing a wall). Only streaks of >= 3 decisions count (filters bumps).
WALL_SLASH = stuck and slash pressed while the nearest enemy is > 3 pd away (slashing at the wall).

    python -m allen_bot.stuck_eval --ckpts runs/a/final.pt runs/b/final.pt --opp runs/league/r5/M/final.pt
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from allen_bot.env import DIR_TABLE, N_DIRS, AllenVecEnv
from allen_bot.nav import CELL, walkable_grid
from allen_bot.policy import AllenPolicy, ckpt_has_grid, ckpt_has_path
from allen_bot.snapshot import SnapshotPool

MIN_STREAK = 3


@torch.no_grad()
def stuck(a: str, opp: str, episodes: int = 200, envs: int = 64, seed: int = 777, device: str | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    grid = ckpt_has_grid(a) or ckpt_has_grid(opp)
    path = ckpt_has_path(a) or ckpt_has_path(opp)
    env = AllenVecEnv(num_envs=envs, learner_seats=1, active_players=2, seed=seed, obs_version=2, track_nav=True,
                      oob_feats=True, grid_feats=grid, path_feats=path)
    env.shaping_scale = 0.0
    ld = lambda p: AllenPolicy.from_checkpoint(p, obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, device=device).eval()
    pa = ld(a)
    pool = SnapshotPool(ld(opp), device, seed=seed)
    pool.add(pool.template.state_dict())
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(envs):
        env._draw_opponents(e)
    obs = env.reset()
    dt = env.frame_skip / 60.0
    grids = [walkable_grid(mi) for mi in env.arena_infos]

    def blocked(ai, p, d):  # True if the cell ~1 pd ahead in the push direction is not walkable
        out = np.zeros(len(ai), dtype=bool)
        for k in range(len(ai)):
            ok, x0, y0 = grids[ai[k]]
            for r in (0.6, 1.2):
                i = int((p[k, 0] + d[k, 0] * r - x0) // CELL); j = int((p[k, 1] + d[k, 1] * r - y0) // CELL)
                if not (0 <= i < ok.shape[0] and 0 <= j < ok.shape[1]) or not ok[i, j]:
                    out[k] = True
                    break
        return out
    streak = np.zeros(envs, dtype=np.int64)
    pend = np.zeros(envs, dtype=np.int64)       # stuck decisions in the current streak
    pend_ws = np.zeros(envs, dtype=np.int64)
    alive_n = stuck_n = ws_n = 0
    speeds: list[np.ndarray] = []
    infos: list[dict] = []
    steps = 0
    while len(infos) < episodes and steps < 100_000:
        logits = pa.actor_logits(torch.as_tensor(obs, device=device))
        act = torch.stack([lg.argmax(dim=-1) for lg in logits], dim=-1).cpu().numpy()
        wh = env.arena_wh[env.get_arena_indices()]
        raw0 = env.obs[:, 0].copy()
        p0 = raw0[:, 0:2] * wh * 0.5
        d_en = env._nearest_enemy_path(raw0, env.get_arena_indices(), wh)
        a0 = env.alive[:, 0].copy()
        obs, *_ = env.step(act)
        new = env.pop_infos()
        infos += new
        p1 = env.obs[:, 0, 0:2] * wh * 0.5
        sp = np.linalg.norm(p1 - p0, axis=-1) / dt
        ok = a0 & env.alive[:, 0] & (np.abs(p1 - p0).sum(-1) < 5.0)  # drop resets/teleports
        pushing = (act[:, 0] < N_DIRS) & (act[:, 2] == 0)
        if steps > 5:
            speeds.append(sp[ok & pushing])
        vmax = np.percentile(np.concatenate(speeds), 90) if speeds and len(np.concatenate(speeds)) > 50 else 6.0
        cand = ok & pushing & (sp < 0.2 * vmax) & (act[:, 1] == 0)
        st = np.zeros_like(cand)
        if cand.any():
            ix = np.where(cand)[0]
            dv = DIR_TABLE[np.minimum(act[ix, 0], N_DIRS - 1)][:, 0:2]
            st[ix] = blocked(env.get_arena_indices()[ix], p0[ix], dv)
        ws = st & (act[:, 3] == 1) & (d_en > 3.0)
        alive_n += int(ok.sum())
        streak = np.where(st, streak + 1, 0)
        pend = np.where(st, pend + 1, pend)
        pend_ws = np.where(st, pend_ws + ws, pend_ws)
        close = ~st | (len(new) > 0)
        keep = close & (pend >= MIN_STREAK)
        stuck_n += int(pend[keep].sum()); ws_n += int(pend_ws[keep].sum())
        pend = np.where(close, 0, pend); pend_ws = np.where(close, 0, pend_ws)
        steps += 1
    infos = infos[:episodes]
    return {
        "ckpt": a,
        "episodes": len(infos),
        "stuck_pct": round(100 * stuck_n / max(alive_n, 1), 2),
        "wall_slash_pct": round(100 * ws_n / max(alive_n, 1), 2),
        "win_vs_opp": round(float(np.mean([i["win"] for i in infos])), 3) if infos else 0.0,
        "idle_far": round(float(np.mean([i.get("idle_far", 0.0) for i in infos])), 3) if infos else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--opp", default="runs/league/r5/M/final.pt")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = []
    for c in args.ckpts:
        try:
            r = stuck(c, args.opp, args.episodes)
        except Exception as ex:  # old/incompatible ckpts
            r = {"ckpt": c, "error": str(ex)[:120]}
        print(json.dumps(r), flush=True)
        rows.append(r)
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
