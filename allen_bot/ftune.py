"""D134: tune one fighter's numbers against the practice panel only (mick, d73, TK_s0). python -m allen_bot.ftune NAME PROCS [SECONDS] [SEED]
Random values first, then changes to the best ones; every round adds games to the leaders, so luck does not pick the winner.
The last line scores the winner and the hand-set numbers on fresh rounds."""
import os
import sys
import tempfile
import time
from multiprocessing import get_context

import numpy as np


def play(a):
    from allen_bot import fmatrix as M
    M.F._C.pop(("me", a[0], False), None)
    return M.one(a)[0]


if __name__ == "__main__":
    from allen_bot.fighters import KINDS
    from allen_bot.submission_v2 import export
    name, procs, secs = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 60
    rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    cls = KINDS["f_" + name]
    B = {**cls.BASE, **cls.P}
    d = tempfile.mkdtemp()
    export("ckpt/d73.pt", d + "/d73.npz"), export("runs/xs/TK_s0/final.pt", d + "/tk.npz")
    panel = ["mick", d + "/d73.npz", d + "/tk.npz"]
    spec = lambda c: f"fighter:{name}?" + ";".join(f"{k}={v:.3g}" for k, v in c.items())
    hand = {k: v[0] for k, v in B.items()}
    C, R, seed = [hand], [[]], 0

    def child(p, wide):
        q = dict(p)
        for k in B:
            if rng.random() < (1.0 if wide else 0.4):
                lo, hi = B[k][1:]
                q[k] = float(np.clip(rng.uniform(lo, hi) if wide else q[k] + rng.normal(0, 0.2) * (hi - lo), lo, hi))
        return q
    score = lambda i: (sum(R[i]) + 2 * 0.25) / (len(R[i]) + 2)  # few games: pulled towards .25
    with get_context("spawn").Pool(procs) as P:
        def games(ids, n):  # n rounds per opponent, the same rounds for everyone in this batch
            global seed
            J = [(i, (spec(C[i]), o, k, 9000 + 7 * (seed + k))) for i in ids for o in panel for k in range(n)]
            seed += n
            for (i, _), w in zip(J, P.map(play, [j for _, j in J], chunksize=2)):
                R[i].append(w)
        t0 = time.time()
        for _ in range(7):
            C.append(child(hand, True)), R.append([])
        games(range(8), 12)
        while time.time() - t0 < secs:
            top = sorted(range(len(C)), key=score, reverse=True)[:3]
            new = []
            for t in (top[0], top[0], top[1], top[2]):
                new.append(len(C)), C.append(child(C[t], False)), R.append([])
            new.append(len(C)), C.append(child(hand, True)), R.append([])
            games(new + top, 12)
        best = max((i for i in range(len(C)) if len(R[i]) >= 72), key=score)
        seed = 5000
        old = len(R[best])
        R.append([]), R.append([]), C.append(C[best]), C.append(hand)
        games([len(C) - 2, len(C) - 1], 48)
    a, b = np.mean(R[-2]), np.mean(R[-1])
    print(f"{name:9s} tried {len(C) - 2}, winner {np.mean(R[best]):.3f} over {old} | fresh 144 rounds: tuned {a:.3f}, by hand {b:.3f}, by opponent "
          + " ".join(f"{o} {np.mean(R[-2][i * 48:(i + 1) * 48]):.2f}/{np.mean(R[-1][i * 48:(i + 1) * 48]):.2f}" for i, o in enumerate(("mick", "d73", "TK_s0"))) + f" | {spec(C[best])}", flush=True)
