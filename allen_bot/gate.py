"""Correctness gate (D83): the same net vs the same opponent must score the same inside the training env
and in the real tournament harness (`tournament.backends.SimBackend`, the code the event ran).

Usage: python -m allen_bot.gate CKPT.pt OPP [--episodes 600] [--procs 8] [--greedy] [--tol 0.07]
  OPP: mickbot | juker | another checkpoint (.pt). 1v1, maps from ALLEN_ARENAS.
Prints one JSON line per side and a verdict. Exit code 1 when the two win rates differ by more than
`tol` (and more than their combined 95% interval): the training env is then not measuring the real game.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
from multiprocessing import get_context

import numpy as np


def _train_side(args):
    ck, opp, episodes, seed, greedy, envs = args
    import torch

    torch.set_num_threads(1)
    from allen_bot.env import AllenVecEnv
    from allen_bot.policy import AllenPolicy, ckpt_has_grid, ckpt_has_path
    from allen_bot.snapshot import SnapshotPool, pool_member

    g, p = ckpt_has_grid(ck), ckpt_has_path(ck)
    env = AllenVecEnv(num_envs=envs, learner_seats=1, active_players=2, seed=seed, obs_version=2, frame_skip=2,
                      oob_feats=True, grid_feats=g, path_feats=p)
    env.shaping_scale = 0.0
    pa = AllenPolicy.from_checkpoint(ck, obs_dim=env.obs_dim, critic_priv_dim=env.priv_dim, device="cpu")
    pa.eval()
    pool = SnapshotPool(copy.deepcopy(pa), "cpu", seed=seed)
    pool.add_net(pool_member(opp, obs_dim=env.obs_dim, device="cpu"))
    env.pool, env.snapshot_prob = pool, 1.0
    for e in range(envs):
        env._draw_opponents(e)
    env.pop_infos()
    obs = env.reset(seed)
    gen = torch.Generator().manual_seed(seed)
    infos, steps, skip = [], 0, envs  # the first episode of every env started before the pool was set
    with torch.no_grad():
        while len(infos) < episodes + skip and steps < 400000:
            lg = pa.actor_logits(torch.as_tensor(obs))
            if greedy:
                act = torch.stack([x.argmax(-1) for x in lg], -1)
            else:
                act = torch.stack([torch.multinomial(torch.softmax(x, -1), 1, generator=gen)[:, 0] for x in lg], -1)
            obs, *_ = env.step(act.numpy())
            infos += env.pop_infos()
            steps += 1
    return [(i["win"], i.get("draw", 0.0), i.get("ticks", 0), i["kills"], i.get("throws", 0.0), i["arena"]) for i in infos[skip:skip + episodes]]


_H: dict = {}


def _harness_side(args):
    npz, opp, k, seed, greedy, arenas = args
    from tournament.backends import SimBackend
    from allen_bot.submission_v2 import AllenBotV2

    if "be" not in _H:
        _H["be"] = {}
    arena = arenas[k % len(arenas)]
    be = _H["be"].setdefault(arena, SimBackend(record_replays=False))
    me = AllenBotV2(weights_path=npz, seed=seed, greedy=greedy)
    if opp == "mickbot":
        from allen_bot.mickbot import MickBot
        ob = MickBot(seed=seed + 101)
    elif opp == "juker":
        from allen_bot.juker import Juker
        ob = Juker(seed=seed + 101)
    else:
        ob = AllenBotV2(weights_path=opp, seed=seed + 101)  # pool nets act greedily in training too
    seat = k % 2
    agents = [me, ob] if seat == 0 else [ob, me]
    r = be.play_round(agents, arena, seed)
    return (float(r.winner_seat == seat), float(r.winner_seat is None), r.ticks, r.kills[seat], seat, arena)


def _ci(p: float, n: int) -> float:
    return 1.96 * math.sqrt(max(p * (1 - p), 1e-9) / max(n, 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("opp")
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--tol", type=float, default=0.07)
    ap.add_argument("--seed", type=int, default=20261221)
    a = ap.parse_args()
    from allen_bot.submission_v2 import export

    tmp = tempfile.mkdtemp()
    npz = os.path.join(tmp, "me.npz")
    export(a.ckpt, npz)
    opp_h = a.opp
    if a.opp.endswith(".pt"):
        opp_h = os.path.join(tmp, "opp.npz")
        export(a.opp, opp_h)
    arenas = [x.strip() for x in os.environ.get("ALLEN_ARENAS", "rooms,maze,enclosed").split(",") if x.strip()]
    per = math.ceil(a.episodes / a.procs)
    ctx = get_context("spawn")
    with ctx.Pool(a.procs) as pool:
        tr = [x for part in pool.map(_train_side, [(a.ckpt, a.opp, per, a.seed + 7919 * i, a.greedy, 16) for i in range(a.procs)]) for x in part]
        hr = pool.map(_harness_side, [(npz, opp_h, k, a.seed + k, a.greedy, arenas) for k in range(a.episodes)], chunksize=4)
    T, H = np.asarray([x[:5] for x in tr], float), np.asarray([x[:5] for x in hr], float)
    name = lambda s: s.split("runs/")[-1]
    out_t = dict(side="training_env", net=name(a.ckpt), opp=name(a.opp), n=len(T), win=round(T[:, 0].mean(), 3), ci95=round(_ci(T[:, 0].mean(), len(T)), 3),
                 draw=round(T[:, 1].mean(), 3), ticks=round(T[:, 2].mean(), 1), kills=round(T[:, 3].mean(), 3), throws=round(T[:, 4].mean(), 2))
    out_h = dict(side="tournament_harness", n=len(H), win=round(H[:, 0].mean(), 3), ci95=round(_ci(H[:, 0].mean(), len(H)), 3),
                 draw=round(H[:, 1].mean(), 3), ticks=round(H[:, 2].mean(), 1), kills=round(H[:, 3].mean(), 3),
                 win_seat0=round(H[H[:, 4] == 0, 0].mean(), 3), win_seat1=round(H[H[:, 4] == 1, 0].mean(), 3),
                 per_arena={ar: round(float(np.mean([x[0] for x in hr if x[5] == ar])), 3) for ar in arenas})
    print(json.dumps(out_t), flush=True)
    print(json.dumps(out_h), flush=True)
    gap = abs(out_t["win"] - out_h["win"])
    ok = gap <= max(a.tol, out_t["ci95"] + out_h["ci95"])
    print(f"GATE {'PASS' if ok else 'FAIL'}: training {out_t['win']:.3f} vs harness {out_h['win']:.3f} (gap {gap:.3f}, tol {a.tol})", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
