"""D79: fit the BPR style model (opponent type classifier + density for 'unknown') from recog data.

python -m allen_bot.bpr_fit OUT.npz RECOG.npz [...]
Features: style.StyleTracker round-cumulative feats at t in TIMES and at the round's end, + observer one-hot.
Exports: LR (mu, sd, W, b) over types (net, mick, juker) and a per-type diagonal Gaussian (gm, gs) in the
standardised space; ll_thr = 1st percentile of in-type max log-density (below -> evidence of an unknown type).
Prints leave-one-opponent-spec-out accuracy and how the aimbot rounds score.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from allen_bot.recog import OBSERVERS, _fit_lr

TYPES = ["net", "mick", "juker"]
TIMES = [1.5, 2.0, 2.5, 3.0, 4.0, 6.0]


def rows_from(files):
    from allen_bot.style import StyleTracker
    rows = []
    for f in files:
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        off = np.concatenate([[0], np.cumsum(z["lens"])])
        for i, (ob, spec, style, arena) in enumerate(meta):
            obs = z["obs"][off[i]:off[i + 1]].astype(np.float32)
            st = StyleTracker()
            pid = None
            want = {int(round(t * 60)): t for t in TIMES}
            for k in range(len(obs)):
                o = obs[k]
                st.update(o, z["sizes"][i], (k + 1) / 60.0)
                if pid is None and o[19] > 0.5:
                    pid = int(round(o[30]))
                if (k + 1) in want:
                    rows.append((ob, spec, style, want[k + 1], st.round_feats(pid if pid is not None else -1)))
            if len(obs) >= 90:
                rows.append((ob, spec, style, "end", st.round_feats(pid if pid is not None else -1)))
    return rows


def X_of(r):
    return np.concatenate([r[4], np.eye(3)[OBSERVERS.index(r[0])]])


def gauss(m, X, y):
    mu, sd = m[0], m[1]
    Z = (X - mu) / sd
    gm = np.stack([Z[y == k].mean(0) for k in range(3)])
    gs = np.stack([Z[y == k].std(0) + 0.15 for k in range(3)])
    return gm, gs


def loglik(x, mu, sd, gm, gs):
    z = (x - mu) / sd
    return (-0.5 * ((z[None] - gm) / gs) ** 2 - np.log(gs)).sum(1)


def main():
    out, files = sys.argv[1], sys.argv[2:]
    rows = rows_from(files)
    lab = [r for r in rows if r[2] in ("mick", "net", "juker")]
    y_of = lambda r: TYPES.index(r[2])
    # LOSO check of the pooled-time model
    specs = sorted({r[1] for r in lab})
    acc = {}
    for t in TIMES + ["end"]:
        c = n = 0
        for sp in specs:
            tr = [r for r in lab if r[1] != sp]
            te = [r for r in lab if r[1] == sp and r[3] == t]
            if not te:
                continue
            m = _fit_lr(np.stack([X_of(r) for r in tr]), np.array([y_of(r) for r in tr]), 3)
            mu, sd, W, b = m
            p = np.argmax(((np.stack([X_of(r) for r in te]) - mu) / sd) @ W + b, 1)
            c += int((p == np.array([y_of(r) for r in te])).sum())
            n += len(te)
        acc[str(t)] = round(c / max(n, 1), 3)
    print("LOSO acc (pooled-time model) by t:", json.dumps(acc), flush=True)
    X = np.stack([X_of(r) for r in lab])
    y = np.array([y_of(r) for r in lab])
    m = _fit_lr(X, y, 3)
    gm, gs = gauss(m, X, y)
    ll_in = np.array([loglik(x, m[0], m[1], gm, gs).max() for x in X])
    thr = float(np.percentile(ll_in, 1))
    oth = [r for r in rows if r[2] == "other"]
    if oth:
        for t in ("2.0", "3.0", "end"):
            R = [r for r in oth if str(r[3]) == t]
            if R:
                ll = np.array([loglik(X_of(r), m[0], m[1], gm, gs).max() for r in R])
                print(f"aimbot t={t}: frac below ll_thr {np.mean(ll < thr):.2f} (n {len(R)}); in-type below: "
                      f"{np.mean(ll_in < thr):.2f}", flush=True)
    np.savez(out, mu=m[0], sd=m[1], W=m[2], b=m[3], gm=gm, gs=gs, ll_thr=np.float32(thr))
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
