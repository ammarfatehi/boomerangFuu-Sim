"""D133: do some styles beat a net? Every env keeps one style for the whole run; the toughest tenth is picked on odd rounds and scored on even ones.
python -m allen_bot.stylesearch OUT.npz NET.pt PROCS BATCHES BASE.pt [BASE.pt ..]     (96 styles a batch)"""
import sys
from multiprocessing import get_context

import numpy as np

STEPS = 2600


def go(a):
    net, base, seed = a
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.distributions.Distribution.set_default_validate_args(False)
    from allen_bot import preflight as F
    from allen_bot.styles import Styles
    env, p = F._duel(net, "style:" + base if seed >= 0 else base, 96)
    env.pool.seed = abs(seed)
    s1 = env.opp_seats[0]
    draw0, first = Styles.draw, {}

    def draw(self, r):  # the first style of a seat is its only one
        keep = {k: v.copy() for k, v in self.p.items()}
        draw0(self, r)
        old = np.array([x in first for x in r], bool)
        for k in self.p:
            self.p[k][r[old]] = keep[k][r[old]]
        first.update(dict.fromkeys(r.tolist()))
    Styles.draw = draw
    W = [[] for _ in range(96)]
    with torch.no_grad():
        for _ in range(STEPS):
            P = [torch.softmax(x, -1) for x in p.actor_logits(torch.from_numpy(np.array(env.learner_obs())))]
            env.step(np.stack([torch.multinomial(x, 1)[:, 0].numpy() for x in P], -1))
            for i in env.pop_infos():
                W[i["env"]].append(i["win"])
    Styles.draw = draw0
    st = env.pool.styles
    X = np.array([[st.p[k][e * 5 + s1 - 1] for k in st.p] for e in range(96)]) if st is not None else np.zeros((96, 0))
    return base, seed, X, W


if __name__ == "__main__":
    from allen_bot.styles import FIELDS
    out, net, pr, nb, bases = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
    G, plain = {}, {}
    with get_context("spawn").Pool(pr) as P:
        for b, s, X, W in P.imap_unordered(go, [(net, b, s) for b in bases for s in [-1, *range(1, nb + 1)]]):
            if s < 0:
                plain[b] = np.concatenate([w for w in W if w])
            else:
                G.setdefault(b, []).append((X, W))
    save = {}
    for b in bases:
        X = np.concatenate([g[0] for g in G[b]])
        W = [w for g in G[b] for w in g[1]]
        h = np.array([[np.mean(w[1::2]), np.mean(w[::2])] if len(w) >= 6 else [np.nan] * 2 for w in W])
        ok = np.isfinite(h[:, 0])
        o, e = h[ok].T
        c = np.corrcoef(o, e)[0, 1]
        top = np.argsort(o + 1e-6 * np.arange(len(o)))[: max(len(o) // 10, 5)]
        print(f"{b:28s} net wins: plain {plain[b].mean():.2f} | all styles {np.concatenate([w for w in W if w]).mean():.2f} | styles {ok.sum()} of {len(W)}, rounds each {np.median([len(w) for w in W]):.0f}"
              f" | real spread between styles {np.sqrt(max(np.cov(o, e)[0, 1], 0)):.2f} (halves agree {c:+.2f}) | toughest tenth, on fresh rounds {e[top].mean():.2f} +-{1.96 * e[top].std() / len(top) ** .5:.2f}", flush=True)
        XX, m = X[ok], (o + e) / 2
        cs = sorted(((np.corrcoef(XX[:, j], m)[0, 1], k) for j, k in enumerate(FIELDS) if XX[:, j].std() > 0), key=lambda z: z[0])
        print("      tougher with more: " + ", ".join(f"{k} {v:+.2f}" for v, k in cs[:5]) + " | easier with more: " + ", ".join(f"{k} {v:+.2f}" for v, k in cs[::-1][:5]), flush=True)
        save[b.split("/")[-2] + "_X"], save[b.split("/")[-2] + "_h"] = X, h
    np.savez(out, **save)
