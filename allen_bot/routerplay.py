"""D187: the auto router that learned from rated places chooses, the main net plays. Real rounds, the same seeds for each way.
  python -m allen_bot.routerplay PROCS ROUNDS NET.pt OPP,OPP WAY,WAY       WAY: own | FIT.pt@EVERY[@MARGIN] (a routerfit file; a new choice every EVERY decisions, his own place kept unless another is MARGIN better)
SEEDS=41,42 in the environment: other rounds."""
import os
import sys
from multiprocessing import get_context

import numpy as np


def go(a):
    net, opp, way, rounds, seed, N = a
    import torch
    from allen_bot import routerfit as R
    from allen_bot.goals import GOALS, N_GOALS
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, opp, N, seed, flip=0); run = Runner(p, N); r = None
    if way != "own":
        f, every, *m = way.split("@"); every, m = int(every), float(m[0]) if m else 0.; d = torch.load(f, map_location="cpu", weights_only=True); k = d["kind"]
        r = (R.Inside(net, k == "inside") if k in ("head", "inside") else R.Own(d["net"], k == "own")).eval(); r.load_state_dict(d["router"])
    W, quota, done, left, keep, share, n = [], rounds // N, np.zeros(N, int), np.zeros(N, int), np.zeros(N, int), np.zeros(N_GOALS), 0; i = np.arange(N)
    with torch.no_grad():
        for _ in range(60000):
            o = torch.from_numpy(np.array(env.learner_obs())); st = run.state[:, :, :128].transpose(0, 1).clone(); L = run.logits(o); a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1); ok = L[1].numpy() > -1e6 if p.goals else None
            if r is not None:
                new = (left <= 0) | ~ok[i, keep]
                if new.any():
                    v = np.where(ok, r.score(r.hid(o, st), o).numpy(), -1e9); b = v.argmax(1); b = np.where(v[i, b] > v[i, a[:, 1]] + m, b, a[:, 1]); keep = np.where(new, b, keep); left = np.where(new, every, left)
                left -= 1; a[:, 1] = keep
            live = env.alive[:, 0]; share += np.bincount(a[live, 1], minlength=N_GOALS) if p.goals else 1; env.step(a); run.reset(env.ended); left = np.where(env.ended, 0, left)
            for x in env.pop_infos():
                e = x["env"]
                if done[e] < quota: W.append(.5 if x["draw"] else float(x["win"])); done[e] += 1
            if (done >= quota).all(): break
    s = share / share.sum(); return opp, way, seed, W, ", ".join(f"{GOALS[j]} {s[j]:.0%}" for j in s.argsort()[::-1][:4])


if __name__ == "__main__":
    procs, rounds, net, opps, ways = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4].split(","), sys.argv[5].split(","); D = {}
    with get_context("spawn").Pool(procs) as P:
        for o, w, s, W, sh in P.imap_unordered(go, [(net, o, w, rounds // len(os.environ.get("SEEDS", "41,42").split(",")), s, 64) for s in map(int, os.environ.get("SEEDS", "41,42").split(",")) for o in opps for w in ways]):
            D.setdefault((o, w), []).extend(W); print(f"  {o[-22:]} {w[-18:]} seed {s}: {np.mean(W):.3f} ({len(W)}) | {sh}", flush=True)
    for w in ways:
        g = [np.mean(D[o, w]) for o in opps]; se = [np.var(D[o, w]) / len(D[o, w]) for o in opps]; b = [np.mean(D[o, ways[0]]) for o in opps]; sb = [np.var(D[o, ways[0]]) / len(D[o, ways[0]]) for o in opps]
        print(f"{w[-22:]:22s} " + " ".join(f"{x:.3f}" for x in g) + f" | mean {np.mean(g):.3f}, over own {np.mean(g) - np.mean(b):+.3f} +- {1.96 * (sum(se) + sum(sb)) ** .5 / len(opps):.3f}", flush=True)
    print("PLAYDONE")
