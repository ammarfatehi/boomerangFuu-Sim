"""Offline check of the bandit's priors: simulate first-to-3 duels by resampling recorded single-expert rounds.

Every expert resets every round, so a round's outcome given (expert, opponent, arena) is an independent draw;
a selector match can be replayed by drawing round outcomes from the pools of the sel_eval matrix files
m_<expert>_<opp>.npz. Label noise of the outcome model is applied with the measured flip rate FLIP (default 0.05).
Usage: python -m allen_bot.sel_offline DIR  -> match win per opponent for several prior / explore settings.
This only tunes the knobs; the reported numbers come from real played matches (sel_eval with AGENT=sel).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

EX = ("net", "juker", "mick")
FILE_EX = {"d71": "net", "juker": "juker", "mick": "mick"}


def pools(d):
    P = {}
    for f in glob.glob(os.path.join(d, "m_*.npz")):
        b = os.path.basename(f)[2:-4]
        ex, opp = b.split("_", 1)
        if ex not in FILE_EX:
            continue
        R = json.loads(str(np.load(f)["rounds"]))
        for k, m in enumerate(R):
            ar = k % 3
            for x in m:
                y = 0.5 if x["draw"] else float(x["win"])
                P.setdefault((opp, FILE_EX[ex], ar), []).append(y)
    return P


def sim(P, opp, prior, explore, n=4000, flip=0.05, seed=0):
    rng = np.random.default_rng(seed)
    if isinstance(prior, str):
        return sim_mix(P, opp, prior, n, flip, seed)
    wins = 0
    rw = rt = 0
    for i in range(n):
        ar = i % 3
        post = {e: list(prior[e]) for e in EX}
        W = L = 0
        r = 0
        while W < 3 and L < 3 and r < 9:
            d = {e: rng.beta(post[e][0] / explore, post[e][1] / explore) for e in EX}
            e = max(EX, key=lambda k: d[k])
            pool = P[(opp, e, ar)]
            y = pool[int(rng.integers(len(pool)))]
            rw += y == 1.0
            rt += 1
            obs = y
            if y != 0.5 and rng.random() < flip:
                obs = 1 - y
            post[e][0] += obs
            post[e][1] += 1 - obs
            if y == 1:
                W += 1
            elif y == 0:
                L += 1
            r += 1
        wins += W >= 3 or (W > L)
    return wins / n, rw / rt


def sim_mix(P, opp, spec, n, flip, seed):
    """mixture prior (selector.MixPrior) with the archetypes from selector.ARCHETYPES (spec = 'mix' or 'mix:<excluded opp>')."""
    from allen_bot.selector import MixPrior
    rng = np.random.default_rng(seed)
    excl = spec.split(":")[1] if ":" in spec else None
    wins = rw = rt = 0
    for i in range(n):
        ar = i % 3
        mp = MixPrior(EX, exclude=excl)
        W = L = r = 0
        while W < 3 and L < 3 and r < 9:
            e = mp.choose(rng)
            pool = P[(opp, e, ar)]
            y = pool[int(rng.integers(len(pool)))]
            rw += y == 1.0
            rt += 1
            obs = y
            if y != 0.5 and rng.random() < flip:
                obs = 1 - y
            mp.update(e, obs)
            W += y == 1
            L += y == 0
            r += 1
        wins += W > L
    return wins / n, rw / rt


def fixed(P, opp, e, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    wins = 0
    for i in range(n):
        pool = P[(opp, e, i % 3)]
        W = L = r = 0
        while W < 3 and L < 3 and r < 9:
            y = pool[int(rng.integers(len(pool)))]
            W += y == 1
            L += y == 0
            r += 1
        wins += W > L
    return wins / n


if __name__ == "__main__":
    P = pools(sys.argv[1])
    opps = sorted({k[0] for k in P})
    print("opps", opps)
    for e in EX:
        r = [fixed(P, o, e) for o in opps]
        print(f"fixed {e:6s}", " ".join(f"{o}:{x:.3f}" for o, x in zip(opps, r)), f"| min {min(r):.3f} mean {np.mean(r):.3f}")
    cfgs = {
        "flat": {e: (1, 1) for e in EX},
        "net2": {"net": (2, 1), "juker": (1, 1), "mick": (1, 1)},
        "mick2": {"net": (1, 1), "juker": (1, 1), "mick": (2, 1)},
        "half": {e: (0.5, 0.5) for e in EX},
        "mix": "mix",
    }
    # leave-one-archetype-out: the opponent's own column removed from the mixture (unseen-style proxy)
    r = [sim(P, o, "mix:" + o, 1.0) for o in opps]
    print("mix-LOO      ", " ".join(f"{o}:{x[0]:.3f}" for o, x in zip(opps, r)), f"| min {min(x[0] for x in r):.3f} mean {np.mean([x[0] for x in r]):.3f}", flush=True)
    for name, pr in cfgs.items():
        for ex in ((1.0,) if isinstance(pr, str) else (0.5, 1.0, 2.0)):
            r = [sim(P, o, pr, ex) for o in opps]
            print(f"{name:6s} explore {ex}", " ".join(f"{o}:{x[0]:.3f}" for o, x in zip(opps, r)),
                  f"| min {min(x[0] for x in r):.3f} mean {np.mean([x[0] for x in r]):.3f}", flush=True)
