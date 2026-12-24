"""D132: read what rootcause.py measured. python -m allen_bot.rootcause_show OUT.pkl SWAPNAME .."""
import pickle
import sys
from collections import defaultdict

import numpy as np

from allen_bot.rootcause import LAGS, OPT_LAGS, OPTS

SHORT = lambda s: s.replace("runs/xs/", "").replace("/final.pt", "").replace("ckpt/", "").replace(".pt", "")
R = pickle.load(open(sys.argv[1], "rb"))
sw = ["itself", *sys.argv[2:]]
by = defaultdict(list)
for r in R:
    by[r[0]].append(r)
ok = lambda v: np.asarray(v, float)[np.isfinite(np.asarray(v, float))]
se = lambda v: 1.96 * np.std(ok(v)) / max(len(ok(v)), 1) ** .5
pm = lambda v: f"{np.mean(ok(v)):.2f}±{se(v):.2f}" if len(ok(v)) else "   -    "
mn = lambda x: x.mean() if len(x) else np.nan
rng = np.random.default_rng(0)
for opp, rs in by.items():
    rows = []
    for _, base, M, info, out, _ in rs:
        for m, mo in enumerate(M):
            o = out[out[:, 0] == m]
            if m in info and len(o):
                rows.append((mo, info[m], o))
    W = np.array([r[0]["win"] for r in rows])
    print(f"\n=== against {SHORT(opp)}: won {np.mean([r[1][0] for r in rs]):.2f} of {sum(r[1][1] for r in rs)} rounds; {len({(i, r[0]['rnd']) for i, r in enumerate(rows)})} moments")
    print("  seconds before the end |  real chance (all rounds, lost rounds) | same opponent again | " + " | ".join(f"{s} takes over" for s in sw[1:]) + " | critic: guess vs real return, correlation")
    for lag in LAGS:
        q = [r for r in rows if r[0]["lag"] == lag]
        if len(q) < 4:
            continue
        own = [mn(r[2][r[2][:, 1] == 0][:, 3]) for r in q]
        lost = [x for x, r in zip(own, q) if not r[0]["win"]]
        sv = [[mn(r[2][(r[2][:, 1] == 1) & (r[2][:, 2] == w)][:, 3]) for r in q] for w in range(len(sw))]
        v, ret = np.array([r[1][0] for r in q]), np.array([mn(r[2][r[2][:, 1] == 0][:, 6]) for r in q]); z = np.isfinite(ret); v, ret = v[z], ret[z]
        print(f"  {lag:4.1f}  n{len(q):3d} | {pm(own)}  {pm(lost)} | {pm(sv[0])} | " + " | ".join(pm(x) for x in sv[1:]) + f" | {v.mean():+.2f} vs {ret.mean():+.2f}, {np.corrcoef(v, ret)[0, 1]:+.2f}")
    for lag in OPT_LAGS:
        q = [r for r in rows if r[0]["lag"] == lag]
        if len(q) < 4:
            continue
        gain, mean, better = [], defaultdict(list), defaultdict(int)
        for mo, inf, o in q:
            w0 = o[o[:, 1] == 0][:, 3]
            A = {k: o[(o[:, 1] == 2) & (o[:, 2] == k)][:, 3] for k in range(len(OPTS))}
            if len(w0) < 4:
                continue
            for k, x in A.items():
                mean[k].append(mn(x) - w0.mean())
            g = []
            if sum(len(x) >= 4 for k, x in A.items() if k < 13) < 8:
                continue
            for _ in range(20):  # choose on one half of the replays, score on the other: no winner's curse
                h = {k: rng.permutation(x) for k, x in A.items() if k < 13 and len(x) >= 4}
                k = max(h, key=lambda z: h[z][:len(h[z]) // 2].mean())
                g.append(h[k][len(h[k]) // 2:].mean() - w0.mean())
                better[k] += 1 / 20
            gain.append(np.mean(g))
        top = sorted(better, key=lambda k: -better[k])[:4]
        print(f"  {lag} s before the end: best other move is worth {pm(gain)} | always: " + ", ".join(f"{OPTS[k]} {np.mean(ok(v)):+.2f}" for k, v in sorted(mean.items(), key=lambda z: -np.mean(ok(z[1])))) + f" | se {np.mean([se(v) for v in mean.values()]):.2f} | chosen most: " + ", ".join(f"{OPTS[k]} {better[k] / len(q):.0%}" for k in top))
        I = np.array([r[1] for r in q])  # what the net itself does there
        print(f"      the net itself: walks to it {I[:, 1].mean():.0%}, away {I[:, 2].mean():.0%}, sideways {(I[:, 3] + I[:, 4]).mean():.0%}, stands {I[:, 5].mean():.0%}; holds the throw button {I[:, 6].mean():.0%}, dash {I[:, 7].mean():.1%}, slash {I[:, 8].mean():.1%} | has its disc {I[:, 9].mean():.0%}, dash ready {I[:, 10].mean():.0%}, slash ready {I[:, 11].mean():.0%}, distance {np.median(I[:, 12]):.1f}")
        a = [i for i, r in enumerate(q) if r[1][9] > .5]
        thr = [mn(q[i][2][(q[i][2][:, 1] == 2) & (q[i][2][:, 2] == 10)][:, 3]) - mn(q[i][2][q[i][2][:, 1] == 0][:, 3]) for i in a]
        print(f"      throw at it, only when it has its disc: {pm(thr)} (n{len(a)})")
