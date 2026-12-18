"""D61: reach drills: get to an enemy that stands still behind walls (real maps).

Each drill = a real arena json with 2 spawns: the learner and a still target far away by WALKING distance,
preferring spots where walls make the walk >= 1.25x the straight line. No sudden death (sd_start after max_s).
Success = walking distance to the target <= REACH pd (or the target dies) within LIMIT_S seconds.

    ALLEN_BIAS_DIR=1 python -m allen_bot.reach --ckpts oracle idle runs/league/r5/M/final.pt
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from allen_bot.nav import CELL, walkable_grid
from allen_bot.zonenav import _field

REACH = 3.0
LIMIT_S = 10.0


def make_reach(base: dict, mi: dict, rng: np.random.Generator) -> dict | None:
    ok, x0, y0 = walkable_grid(mi)
    from allen_bot.zonenav import ZoneNav  # D61: never spawn on/against an intact crate (sim wedges the player)
    _zn = ZoneNav([mi])
    for _b in _zn.crates[0]:
        if _b is not None:
            ok = ok & ~_b
    cells = np.argwhere(ok)
    if len(cells) < 40:
        return None
    xs = x0 + (np.arange(ok.shape[0]) + 0.5) * CELL
    ys = y0 + (np.arange(ok.shape[1]) + 0.5) * CELL
    for _ in range(20):
        t = cells[rng.integers(len(cells))]
        tgt = np.zeros_like(ok)
        tgt[t[0], t[1]] = True
        f = _field(ok, tgt)
        fin = np.isfinite(f) & ok & (f > 10.0)
        if fin.sum() < 5:
            continue
        idx = np.argwhere(fin)
        fd = f[fin]
        eu = np.hypot(xs[idx[:, 0]] - xs[t[0]], ys[idx[:, 1]] - ys[t[1]])
        far = fd >= max(np.quantile(fd, 0.4), 10.0)
        twisty = far & (fd >= 1.25 * eu)
        pick = twisty if (twisty.any() and rng.random() < 0.75) else far
        k = rng.choice(np.nonzero(pick)[0])
        d = dict(base)
        d["player_spawns"] = [{"x": float(xs[idx[k, 0]]), "y": float(ys[idx[k, 1]])},
                              {"x": float(xs[t[0]]), "y": float(ys[t[1]])}]
        d["scenario"] = {"sd_start_s": 99.0, "target_x": float(xs[t[0]]), "target_y": float(ys[t[1]]), "max_s": LIMIT_S + 1.0}
        d["id"] = f"{base.get('id', 'map')}_reach"
        d["_meta"] = {"kind": "reach", "walk": float(fd[k]), "straight": float(eu[k])}
        return d
    return None


def reach_jsons(n: int = 120, seed: int = 0) -> list[str]:
    from allen_bot.env import load_world
    from training.map_info import build_map_info

    const, jsons, _ = load_world()
    cd = json.loads(const)
    rng = np.random.default_rng(seed)
    bases = [json.loads(j) for j in jsons]
    mis = [build_map_info(b, cd) for b in bases]
    out: list[str] = []
    i = 0
    while len(out) < n and i < 20 * n:
        a = int(rng.integers(len(bases)))
        d = make_reach(bases[a], mis[a], rng)
        if d is not None:
            d["id"] = f"{d['id']}_{len(out)}"
            out.append(json.dumps(d))
        i += 1
    return out


class StillPool:
    """Opponent 'pool' whose seats never act (stand still)."""
    def __len__(self):
        return 1

    def ensure_state(self, N):
        pass

    def reset_env(self, e):
        pass

    def sample_index(self):
        return 0

    def act_env(self, env):
        return np.zeros((env.N, 6, 5), np.float32)


@torch.no_grad()
def reach_eval(pol: str, n: int = 240, envs: int = 60, seed: int = 7) -> dict:
    from allen_bot.env import N_DIRS, AllenVecEnv
    from allen_bot.features import PATH_START
    from allen_bot.policy import AllenPolicy, ckpt_has_grid, ckpt_has_path

    jsons = reach_jsons(120, seed=seed)
    metas = [json.loads(j)["_meta"] for j in jsons]
    net = None
    path = pol.startswith("oracle") or (pol != "idle" and ckpt_has_path(pol))
    grid = path or (pol not in ("idle",) and not pol.startswith("oracle") and ckpt_has_grid(pol))
    env = AllenVecEnv(num_envs=envs, learner_seats=1, active_players=2, seed=seed, obs_version=2, track_nav=True,
                      oob_feats=True, grid_feats=grid, path_feats=path, bias_dir=True if pol.startswith("oracle") else None,
                      arena_jsons=jsons)
    env.shaping_scale = 0.0
    env.pool, env.snapshot_prob = StillPool(), 1.0
    for e in range(envs):
        env._draw_opponents(e)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if pol not in ("idle",) and not pol.startswith("oracle"):
        net = AllenPolicy.from_checkpoint(pol, obs_dim=env.obs_dim, device=dev, actor_only=True).eval()
    obs = env.reset(seed)
    dt = env.frame_skip / 60.0
    t = np.zeros(envs)
    done = np.zeros(envs, bool)
    dash_n = np.zeros(envs)
    dec = np.zeros(envs)
    res: list[tuple[float, float, float, float]] = []  # (walk, reached, time, dash frac)
    steps = 0
    while len(res) < n and steps < 50_000:
        if pol == "idle":
            a = np.zeros((envs, 4), np.int64); a[:, 0] = N_DIRS
        elif pol.startswith("oracle"):
            pf = obs[:, PATH_START:PATH_START + 5]
            ang = np.arctan2(pf[:, 2], pf[:, 1])
            d = np.round(ang / (2 * np.pi / N_DIRS)).astype(np.int64) % N_DIRS
            d = np.where((pf[:, 0] > 0.5) & (np.abs(pf[:, 1]) + np.abs(pf[:, 2]) > 0), d, N_DIRS)
            a = np.zeros((envs, 4), np.int64); a[:, 0] = d; a[:, 3] = (pf[:, 4] > 0.5)  # slash when hinted
        else:
            a = torch.stack([x.argmax(-1) for x in net.actor_logits(torch.as_tensor(obs, device=dev))], -1).cpu().numpy()
            if __import__("os").environ.get("NO_THROW"):  # diagnostic only
                a[:, 1] = 0
        ai = env.get_arena_indices().copy()
        obs, *_ = env.step(a)
        steps += 1
        t += dt
        dash_n += (a[:, 2] == 1)
        dec += 1
        wh = env.arena_wh[ai]
        me = env.obs[:, 0, 0:2] * wh * 0.5
        q = env.obs[:, 1, 0:2] * wh * 0.5
        dw = env.nav.path_dist(ai, me, q)
        ended = {inf["env"]: inf for inf in env.pop_infos()}
        for e in range(envs):
            if not done[e]:
                if e in ended:
                    ok_ = float(ended[e]["win"] > 0.5)
                elif dw[e] <= REACH:
                    ok_ = 1.0
                elif t[e] >= LIMIT_S:
                    ok_ = 0.0
                else:
                    ok_ = None
                if ok_ is not None:
                    res.append((metas[ai[e]]["walk"], ok_, float(t[e]), float(dash_n[e] / max(dec[e], 1))))
                    done[e] = True
            if e in ended:  # new episode starts on this env
                t[e] = 0.0; done[e] = False; dash_n[e] = 0; dec[e] = 0
    r = np.array(res[:n])
    w, ok, tt, dsh = r.T
    buckets = [(lo, round(float(ok[(w >= lo) & (w < hi)].mean()), 2), int(((w >= lo) & (w < hi)).sum()))
               for lo, hi in ((10, 20), (20, 30), (30, 99)) if ((w >= lo) & (w < hi)).any()]
    return {"pol": pol, "n": len(r), "reach": round(float(ok.mean()), 3),
            "median_s": round(float(np.median(tt[ok > 0])) if (ok > 0).any() else -1, 2),
            "dash_frac": round(float(dsh.mean()), 3), "by_walk": buckets}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=240)
    args = ap.parse_args()
    for c in args.ckpts:
        print(json.dumps(reach_eval(c, args.n)), flush=True)


if __name__ == "__main__":
    main()
