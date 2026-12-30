"""D162: a small net that rates every move of a finished bot (does it kill, does it get me killed, within a second), learned from that bot's own
recorded fights, and the bot playing with its advice. Off-policy: only the move that was made is graded, as in Matt Steele's Smash bot (2026-12).
  python -m allen_bot.movescore fit SECONDS out.pt data.npz ...        (data: outcome_check collect)
  python -m allen_bot.movescore play net.pt scorer.pt OPP BETA KIND [steps] [seed]     KIND: both | kill | die | slash (only slashes are touched)"""
import sys

import numpy as np
import torch
import torch.nn as nn

from allen_bot.menu import KIND, N_MOVES, SLASH

torch.set_num_threads(1)
W = 30  # decisions, one second


def sees(o):
    return torch.cat([o[:, :150], o[:, 326:400], o[:, 2522:]], -1)


class Scorer(nn.Module):
    """-> (B, 2): kill, die whatever I do; (B, 53, 2): how much each move changes that. Logits."""

    def __init__(self, d, per_move=True):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d)); self.register_buffer("sd", torch.ones(d))
        self.body = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, 128), nn.GELU())
        self.base, self.move = nn.Linear(128, 2), nn.Linear(128, 2 * N_MOVES) if per_move else None

    def forward(self, x):
        z = self.body(((x - self.mu) / self.sd).clamp(-8, 8)); b = self.base(z)
        return b, self.move(z).reshape(-1, N_MOVES, 2) if self.move is not None else torch.zeros(len(x), N_MOVES, 2)


def labels(d):
    f, e = d["f"], d["e"]
    T = len(f) - W; rnd = np.cumsum(f[..., 11] > .5, 0)
    within = lambda ev: np.maximum.reduce([(ev[j:j + T] > 0) & (rnd[j:j + T] == rnd[:T]) for j in range(W)])
    return np.stack([within(np.maximum(e[..., 0] + e[..., 1], f[..., 9])), within(e[..., 2:].sum(-1))], -1), (f[:T, :, 10] > .5) & (f[:T, :, 12] > .5)


def fit(seconds, out, files):
    import time
    from allen_bot.outcome_check import auc
    torch.manual_seed(0); rng = np.random.default_rng(0); X, A, Y, G = [], [], [], []
    for p in files:
        d = np.load(p); y, ok = labels(d); T, B = ok.shape
        X.append(np.concatenate([d["x"][:T][ok], d["h"][:T][ok]], -1)); A.append(d["a"][:T][ok]); Y.append(y[ok]); G.append(np.broadcast_to(np.arange(B) >= B * 3 // 4, (T, B))[ok])
    X, A, Y, G = np.concatenate(X), np.concatenate(A).astype(np.int64), np.concatenate(Y).astype(np.float32), np.concatenate(G)
    tr, te = np.nonzero(~G)[0], np.nonzero(G)[0]; te = rng.choice(te, min(len(te), 60000), False)
    print("rows", len(X), "inputs", X.shape[1], "kill, die share", Y.mean(0).round(3), flush=True)
    S = X[::50].astype(np.float32); mu, sd = torch.from_numpy(S.mean(0)), torch.from_numpy(S.std(0) + .05)
    for per_move in (False, True):
        torch.manual_seed(1); n = Scorer(X.shape[1], per_move); n.mu.copy_(mu); n.sd.copy_(sd)
        opt = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=.01); best, t0, k = 9., time.time(), 0
        while time.time() - t0 < seconds:
            i = rng.choice(tr, 2048); b, m = n.train()(torch.from_numpy(X[i].astype(np.float32)))
            z = b + m[torch.arange(len(i)), torch.from_numpy(A[i])]
            (nn.functional.binary_cross_entropy_with_logits(z, torch.from_numpy(Y[i])) + .01 * (m ** 2).mean()).backward(); opt.step(); opt.zero_grad(); k += 1
            if k % 200 == 0:
                n.eval(); q = []
                with torch.no_grad():
                    for j in np.array_split(te, 12):
                        b, m = n(torch.from_numpy(X[j].astype(np.float32))); q.append(b + m[torch.arange(len(j)), torch.from_numpy(A[j])])
                q = torch.cat(q); l = nn.functional.binary_cross_entropy_with_logits(q, torch.from_numpy(Y[te]), reduction="none").mean(0)
                if float(l.sum()) < best:
                    best = float(l.sum()); say = f"loss kill {l[0]:.4f} die {l[1]:.4f}  ranks right kill {auc(q[:, 0].numpy(), Y[te, 0] > .5):.3f} die {auc(q[:, 1].numpy(), Y[te, 1] > .5):.3f}"
                    sl = KIND[A[te]] == SLASH; say += f" | slashes only ({sl.sum()}): kill {auc(q[sl, 0].numpy(), Y[te][sl, 0] > .5):.3f} die {auc(q[sl, 1].numpy(), Y[te][sl, 1] > .5):.3f}"
                    torch.save({k: v.clone() for k, v in n.state_dict().items()}, out if per_move else out + '.moment')  # the second one rates moments only
        print("knows the move" if per_move else "only the moment", "steps", k, say, flush=True)


def play(net, scorer, opp, beta, kind="both", steps=1200, seed=501, N=64):
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(int(seed)); beta = float(beta)
    env, p = _duel(net, opp, N, seed=int(seed), flip=0); sd = torch.load(scorer, weights_only=True)
    s = Scorer(len(sd["mu"]), "move.weight" in sd).eval(); s.load_state_dict(sd); run, hid, R, moved = Runner(p, N), {}, [], []
    p.actor_heads[0].register_forward_hook(lambda m, i, o: hid.__setitem__("h", i[0]))
    sl = torch.from_numpy(KIND == SLASH)
    with torch.no_grad():
        for _ in range(int(steps)):
            o = torch.from_numpy(np.array(env.learner_obs())); L = run.logits(o)
            if beta:
                b, m = s(torch.cat([sees(o), hid["h"]], -1)); q = torch.sigmoid(b[:, None] + m)
                t = {"kill": q[..., 0], "die": -q[..., 1]}.get(kind, q[..., 0] - q[..., 1])
                old = torch.softmax(L[0], -1); t = t - (old * t).sum(1, keepdim=True)
                if kind == "slash": t = t * sl
                L[0] = L[0] + beta * t; moved.append(float((torch.softmax(L[0], -1) - old).abs().sum(1).mean()) / 2)
            env.step(np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in L], -1)); run.reset(env.ended)
            R += [(i["win"], i["draw"]) for i in env.pop_infos()]
    R = np.array(R); print(f"{opp.split('/')[-2] if '/' in opp else opp:10} {kind:5} beta {beta:4.0f} win {R[:, 0].mean():.3f} draw {R[:, 1].mean():.3f} rounds {len(R)} moved {np.mean(moved) if moved else 0:.3f}", flush=True)


if __name__ == "__main__":
    fit(float(sys.argv[2]), sys.argv[3], sys.argv[4:]) if sys.argv[1] == "fit" else play(*sys.argv[2:9])
