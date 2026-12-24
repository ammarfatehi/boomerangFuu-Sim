"""D138: do more labels help on moments the net was not taught? Pure supervised, whole moments held out, no RL, no pull.
python -m allen_bot.labelcurve NET.pt FOLD NPZ...    prints held-out cross-entropy (first decision of the move) by number of taught moments."""
import sys

import numpy as np
import torch

from allen_bot.lookahead import _env

net, fold, files = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
torch.manual_seed(fold); torch.set_num_threads(1)
Z = [np.load(f) for f in files]
g = np.concatenate([z["group"] for z in Z]); obs = np.concatenate([z["obs"] for z in Z]).astype(np.float32); act = np.concatenate([z["act"] for z in Z])
own = np.concatenate([np.full(len(z["obs"]), "/s0-" in f) for z, f in zip(Z, files)])  # held-out moments are always this net's own
mine = np.unique(g[own]) if "GN_s0" in net else np.unique(g[~own])
R = np.random.default_rng(5); mine = R.permutation(mine); test = mine[fold::5]
rest = np.setdiff1d(np.unique(g), test); rest = np.random.default_rng(fold).permutation(rest)
first = np.r_[True, g[1:] != g[:-1]]
T = lambda x: torch.as_tensor(x)
ti = np.nonzero(np.isin(g, test) & first)[0]; tx, ta = T(obs[ti]), T(act[ti]).long()


def ce(p, x, a):
    return torch.stack([-torch.log_softmax(l, -1).gather(1, a[:, i:i + 1])[:, 0] for i, l in enumerate(p.actor_logits(x))], 1)


for n in (0, 60, 120, 240, len(rest)):
    if n > len(rest):
        continue
    _, p = _env(net, [("juker", 1.0)], 1, 2)
    if n == 0:
        with torch.no_grad():
            c = ce(p, tx, ta)
        marg = [np.bincount(act[np.isin(g, rest) & first][:, i], minlength=l.shape[1]) + 1.0 for i, l in enumerate(p.actor_logits(tx[:1]))]
        m = sum(-np.log(q[ta[:, i].numpy()] / q.sum()) for i, q in enumerate(marg))
        print("RES", fold, 0, *(f"{v:.3f}" for v in c.mean(0).tolist()), f"{c.sum(1).mean():.3f}", "constant", f"{m.mean():.3f}", flush=True)
        continue
    tr = np.nonzero(np.isin(g, rest[:n]))[0]
    _, inv, cnt = np.unique(g[tr], return_inverse=True, return_counts=True)
    w = T(1.0 / cnt[inv]); X, A = T(obs[tr]), T(act[tr]).long()
    opt = torch.optim.Adam(p.actor_parameters(), lr=1e-4); best = (1e9,)
    for s in range(601):
        if s % 20 == 0:
            with torch.no_grad():
                c = ce(p, tx, ta); t = float(ce(p, X[:512], A[:512]).sum(1).mean())
            if float(c.sum(1).mean()) < best[0]:
                best = (float(c.sum(1).mean()), s, t, c.mean(0).tolist())
        i = torch.multinomial(w, 128, replacement=True)
        opt.zero_grad(); ce(p, X[i], A[i]).sum(1).mean().backward(); opt.step()
    print("RES", fold, n, *(f"{v:.3f}" for v in best[3]), f"{best[0]:.3f}", "at step", best[1], f"taught ones {best[2]:.2f}", f"| end {float(c.sum(1).mean()):.2f}", flush=True)
