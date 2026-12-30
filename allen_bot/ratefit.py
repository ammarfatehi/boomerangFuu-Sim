"""D165: can a small net guess how good every move is, in moments it has never seen? Learns from trymoves.py collect.

  python -m allen_bot.ratefit save OUT.pt DATA.npz...     python -m allen_bot.ratefit play NET.pt OUT.pt OPP SEED STEPS BETA...  (his move odds x exp(BETA x rating))
  python -m allen_bot.ratefit DATA.npz...     [WHEN=2: rated .5 s (0), 1 s (1) or 2 s (2) after the moment]
Held out: whole games (match slots). A pick is worth its rating minus the rating of the bot's own play, both from tries the net has not seen."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from torch import nn

from allen_bot.menu import KIND


class Rater(nn.Module):
    """-> (B, 1 + moves): the rating of his own play and of each move = how good the moment is + what the move changes."""

    def __init__(self, d, m, w=128, drop=.2):
        super().__init__(); self.register_buffer("mu", torch.zeros(d)); self.register_buffer("sd", torch.ones(d))
        self.body = nn.Sequential(nn.Dropout(drop), nn.Linear(d, w), nn.ReLU(), nn.Dropout(drop), nn.Linear(w, w), nn.ReLU()); self.base, self.move = nn.Linear(w, 1), nn.Linear(w, m)

    def forward(self, x):
        z = self.body(((x - self.mu) / self.sd).clamp(-5, 5)); return self.base(z) + self.move(z)


def fit(X, Y, G, seed=0, epochs=60, wd=.03, move_w=4.):
    """Early stop on a sixth of the games it is given. The differences between moves count extra: they are what picks."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); g = rng.permutation(np.unique(G)); va = np.isin(G, g[: max(1, len(g) // 6)])
    n = Rater(X.shape[1], Y.shape[1]); n.mu[:] = X[~va].mean(0); n.sd[:] = X[~va].std(0) + 1e-3
    o = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=wd); tr = np.nonzero(~va)[0]; best = (9e9, None, 0); ok = ~torch.isnan(Y); Y0 = torch.nan_to_num(Y)

    def loss(i):
        p, y, m = n(X[i]), Y0[i], ok[i].float(); c = lambda v: v - (v * m).sum(1, True) / m.sum(1, True)
        return (((p - y) ** 2 * m).sum() + move_w * ((c(p) - c(y)) ** 2 * m).sum()) / m.sum()
    for ep in range(epochs):
        n.train(); perm = rng.permutation(tr)
        for i in range(0, len(perm), 64): o.zero_grad(); loss(perm[i:i + 64]).backward(); o.step()
        n.eval()
        with torch.no_grad(): v = float(loss(np.nonzero(va)[0]))
        if v < best[0]: best = (v, {k: t.clone() for k, t in n.state_dict().items()}, ep)
        elif ep - best[2] > 10: break
    n.load_state_dict(best[1]); return n.eval(), best[2]


def main(files):
    torch.set_num_threads(2); when = int(os.environ.get("WHEN", 2)); D = [np.load(f) for f in files]
    x, h, T, l = (np.concatenate([d[k] for d in D]) for k in ("x", "h", "T", "l")); G = np.concatenate([d["env"] + 100 * i for i, d in enumerate(D)]).astype(int); F = np.concatenate([np.full(len(d["x"]), i) for i, d in enumerate(D)])
    Y = torch.from_numpy(T[:, when]); R = T[:, 2]; N = len(x); a = np.arange(N); print(f"{N} moments, {len(np.unique(G))} games, learns ratings {(.5, 1, 2)[when]} s ahead, judged 2 s ahead")
    ci = lambda v: 1.96 * np.std([v[G == g].sum() for g in np.unique(G)], ddof=1) * len(np.unique(G)) ** .5 / N  # moments of one game belong together
    folds = np.random.default_rng(0).permutation(np.unique(G)); folds = [np.isin(G, folds[i::5]) for i in range(5)]
    noise = R[:, 1:54][a, [np.random.default_rng(int(i)).choice(np.nonzero(np.isfinite(R[i, 1:54]))[0]) for i in a]] - R[:, 0]
    print(f"own play {R[:, 0].mean():+.3f} | a random open move against it {noise.mean():+.3f} +- {ci(noise):.3f}")
    fixed = np.zeros(N)
    for te in folds:
        adv = np.nanmean(R[~te][:, 1:54] - R[~te][:, :1], 0); s = np.where(np.isfinite(R[te][:, 1:54]), adv, -9.); fixed[te] = R[te][np.arange(te.sum()), 1 + s.argmax(1)] - R[te][:, 0]
    print(f"always the move that is best on average, of those open: {fixed.mean():+.3f} +- {ci(fixed):.3f}")
    print("sees | taught on | pick - own | pick - best fixed | where it expects .1 more: share, expected, real | ranks moves within a moment (correlation) | steps")
    sets = {"inputs": x, "inputs + hidden layer": np.concatenate([x, h], 1)}; keep = {}
    for name, z in sets.items():
        Z = torch.from_numpy(z)
        for share in (.25, .5, 1.):
            P = np.zeros(R.shape); eps = []
            for k, te in enumerate(folds):
                gs = np.random.default_rng(k).permutation(np.unique(G[~te])); tr = np.isin(G, gs[: int(len(gs) * share)])
                for s in range(3 if share == 1 else 1):
                    n, ep = fit(Z[tr], Y[tr], G[tr], seed=s); eps.append(ep)
                    with torch.no_grad(): P[te] += n(Z[te]).numpy() / (3 if share == 1 else 1)
            op = np.where(np.isfinite(R[:, 1:54]), P[:, 1:54], -9.); b = 1 + op.argmax(1); g = R[a, b] - R[:, 0]; e = P[a, b] - P[:, 0]; u = e > .1
            c = [np.corrcoef(P[i, 1:54][m], R[i, 1:54][m])[0, 1] for i in range(N) if (m := np.isfinite(R[i, 1:54])).sum() > 5 and R[i, 1:54][m].std() > .02]
            print(f"{name} | {share:.0%} | {g.mean():+.3f} +- {ci(g):.3f} | {(g - fixed).mean():+.3f} +- {ci(g - fixed):.3f} | {u.mean():.0%}, {e[u].mean():+.2f}, {g[u].mean():+.3f} | {np.mean(c):.3f} | {np.mean(eps):.0f}", flush=True)
            keep[name] = (b, g)
    b, g = keep["inputs + hidden layer"]; kinds = ("walk", "stand", "dash", "slash", "throw", "charge", "recall")
    print("by opponent file:", ", ".join(f"{os.path.basename(files[i])} {g[F == i].mean():+.3f} ({(F == i).sum()})" for i in range(len(files)))); print("picks:", {k: int((KIND[b - 1] == i).sum()) for i, k in enumerate(kinds)})


def save(out, files, nets=5):
    torch.set_num_threads(4); D = [np.load(f) for f in files]; G = np.concatenate([d["env"] + 100 * i for i, d in enumerate(D)]).astype(int)
    X = torch.from_numpy(np.concatenate([np.concatenate([d["x"], d["h"]], 1) for d in D])); Y = torch.from_numpy(np.concatenate([d["T"][:, 2] for d in D]))
    torch.save([fit(X, Y, G, seed=s)[0].state_dict() for s in range(nets)], out); print("taught on", len(X), "moments")


def play(net, rater, opp, seed, steps, betas, N=64):
    """Real rounds with the advice; the same seed for every BETA."""
    from allen_bot.lstm import Runner
    from allen_bot.movescore import sees
    from allen_bot.preflight import _duel
    torch.distributions.Distribution.set_default_validate_args(False); sds = torch.load(rater, weights_only=True); ns = []
    for sd in sds: ns.append(Rater(len(sd["mu"]), len(sd["move.bias"])).eval()); ns[-1].load_state_dict(sd)
    for beta in betas:
        torch.manual_seed(seed); env, p = _duel(net, opp, N, seed=seed, flip=0); run, hid, R, moved = Runner(p, N), {}, [], []; p.actor_heads[0].register_forward_hook(lambda m, i, o: hid.__setitem__("h", i[0]))
        with torch.no_grad():
            for _ in range(steps):
                o = torch.from_numpy(np.array(env.learner_obs())); L = run.logits(o)
                if beta:
                    x = torch.cat([sees(o), hid["h"]], -1); t = sum(n(x) for n in ns)[:, 1:54] / len(ns); old = torch.softmax(L[0], -1); L[0] = L[0] + beta * (t - (old * t).sum(1, True)); moved.append(float((torch.softmax(L[0], -1) - old).abs().sum(1).mean()) / 2)
                env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); run.reset(env.ended); R += [.5 if i["draw"] else float(i["win"]) for i in env.pop_infos()]
        print(f"{'/'.join(opp.split('/')[-2:])} seed {seed} | advice x{beta:g} | won {np.mean(R):.3f} | {len(R)} rounds | moves changed {np.mean(moved) if moved else 0:.0%}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    save(a[1], a[2:]) if a[0] == "save" else play(a[1], a[2], a[3], int(a[4]), int(a[5]), [float(b) for b in a[6:]]) if a[0] == "play" else main(a)
