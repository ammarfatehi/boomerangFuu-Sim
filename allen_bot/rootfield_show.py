"""D132: read what rootfield.py measured. python -m allen_bot.rootfield_show OUT.pkl [OUT2.pkl ..]"""
import pickle
import sys
from collections import defaultdict

import numpy as np

from allen_bot.rootfield import LAGS, OPT_LAGS, OPTS, SUBS

R = [r for f in sys.argv[1:] for r in pickle.load(open(f, "rb"))]
rng = np.random.default_rng(0)
ok = lambda v: np.asarray(v, float)[np.isfinite(np.asarray(v, float))]


def pm(v):
    v = ok(v)
    return f"{v.mean():+.2f}±{1.96 * v.std() / len(v) ** .5:.2f}" if len(v) else "     -    "


bad = [x for r in R for x in r[5] if x[1] == "same" and x[3] != r[3]]
print(f"{len(R)} rounds, {sum(len(r[5]) for r in R)} copies; copies that change nothing and still end differently: {len(bad)}; lost copies {sum(x[3] is None for r in R for x in r[5])}")
for on in [*dict.fromkeys(r[0] for r in R), "ALL"]:
    rs = [r for r in R if on in ("ALL", r[0])]
    print(f"\n=== {on}: {len(rs)} rounds, won {np.mean([r[3][0] for r in rs]):.2f}")
    W = lambda r, lag, kind, z=None: np.array([x[3][0] for x in r[5] if x[0] == lag and x[1] == kind and (z is None or x[2] == z) and x[3] is not None])
    m = lambda v: v.mean() if len(v) else np.nan
    for lag in LAGS:
        q = [r for r in rs if len(W(r, lag, "own"))]
        if len(q) < 3:
            continue
        own = np.array([m(W(r, lag, "own")) for r in q])
        lost = np.array([r[3][0] == 0 for r in q])
        print(f"  {lag:3.1f} s before the end n{len(q):3d} | our chance: all {pm(own)}, rounds lost {pm(own[lost])} | with another bot in our seat, minus ours: " + ", ".join(f"{s} {pm([m(W(r, lag, 'sub', s)) - o for r, o in zip(q, own)])}" for s in SUBS))
        if lag not in OPT_LAGS:
            continue
        gain, mean, pick = [], defaultdict(list), defaultdict(float)
        for r, o in zip(q, own):
            A = {k: W(r, lag, "opt", k) for k in range(len(OPTS))}
            for k, x in A.items():
                mean[k].append(m(x) - o)
            if min(map(len, A.values())) < 2:
                continue
            g = []
            for _ in range(40):  # choose on one half, score on the other
                h = {k: rng.permutation(x) for k, x in A.items()}
                k = max(h, key=lambda z: h[z][:len(h[z]) // 2].mean() + 1e-6 * rng.random())
                g.append(h[k][len(h[k]) // 2:].mean() - o)
                pick[k] += 1 / 40 / len(q)
            gain.append(np.mean(g))
        print(f"      best other move, chosen on half the copies and scored on the rest: {pm(gain)}")
        print("      always the same move: " + ", ".join(f"{OPTS[k]} {pm(v)}" for k, v in sorted(mean.items(), key=lambda z: -np.mean(ok(z[1])))))
        P = [r[6][lag].get("probs") for r in q]
        P = [p for p in P if p is not None]
        arm = np.mean([r[6][lag]["P"][r[1] % 2]["boomerangs_held"] > 0 for r in q])
        dc = np.mean([r[6][lag]["P"][r[1] % 2]["dash_cd"] <= 0 for r in q])
        dist = np.median([np.hypot(r[6][lag]["P"][0]["x"] - r[6][lag]["P"][1]["x"], r[6][lag]["P"][0]["y"] - r[6][lag]["P"][1]["y"]) for r in q])
        print(f"      the net there: throw button {np.mean([p[1][1] for p in P]):.0%}, dash {np.mean([p[2][1] for p in P]):.1%}, slash {np.mean([p[3][1] for p in P]):.1%} | has its disc {arm:.0%}, dash ready {dc:.0%}, distance {dist:.1f}")
