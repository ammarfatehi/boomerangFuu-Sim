"""D159, before any training run: can the next half second be guessed better than from what a net sees now, if it remembers the round?
  python -m allen_bot.foresee_check collect net.pt OPP out.npz        python -m allen_bot.foresee_check fit linear|now|memory|who SECONDS data.npz ..."""
import sys

import numpy as np
import torch
import torch.nn as nn

from allen_bot import foresee as Q

torch.set_num_threads(1)


def collect(net, opp, out, N=48, steps=1300):
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    torch.distributions.Distribution.set_default_validate_args(False); torch.manual_seed(5)
    env, p = _duel(net, opp, N, seed=77)
    run, fresh, F, X, V, L = Runner(p, N), np.ones(N, bool), [], [], [], []
    hid = {}
    p.actor_heads[0].register_forward_hook(lambda m, i, o: hid.__setitem__("h", i[0]))
    with torch.no_grad():
        for _ in range(steps):
            o, v = np.array(env.learner_obs()), np.array(env.privileged_obs())
            P = run.logits(torch.from_numpy(o))
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in P], -1)
            _, r, _, _, mask = env.step(a)
            F.append(Q.facts(o[None], v[None], r[None], env.died[:, 0][None], mask[None], fresh[None])[0])
            X.append(np.concatenate([o[:, :150], o[:, 326:400], o[:, 2522:]], -1).astype(np.float16)); L.append(hid["h"].numpy().astype(np.float16))
            fresh = env.ended.copy(); run.reset(fresh); env.pop_infos()
    np.savez(out, f=np.stack(F), x=np.stack(X), h=np.stack(L)); print(opp, np.stack(F).shape, "rounds", int(np.stack(F)[..., 11].sum()), flush=True)


class Guess(nn.Module):
    def __init__(self, d, mem, k):
        super().__init__()
        from allen_bot.lstm import Core
        self.a = nn.Sequential(nn.Linear(d + k, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.core = Core(256, 128) if mem else None
        self.o = nn.Linear(256, Q.N_YES + Q.N_XY)

    def forward(self, x, fresh):
        z = self.a(x)
        if self.core is not None:  # rounds are cut at their starts: run them one after the other
            T, B, _ = z.shape
            y, s, cut = [], torch.zeros(2, B, 128), [0, *(np.nonzero(fresh[1:].any(1))[0] + 1), T]
            for a, b in zip(cut[:-1], cut[1:]):
                s = s * torch.from_numpy(~fresh[a])[None, :, None]
                q, s = self.core(z[a:b], s); y.append(q)
            z = torch.cat(y)
        return self.o(z)


def loss(out, yes, ok, xy, oxy):
    b = nn.functional.binary_cross_entropy_with_logits(out[..., :Q.N_YES], yes, reduction="none") * ok
    m = nn.functional.smooth_l1_loss(out[..., Q.N_YES:], xy, reduction="none") * oxy
    return b.sum((0, 1)) / ok.sum((0, 1)).clamp(min=1), m.sum((0, 1)) / oxy.sum((0, 1)).clamp(min=1)


def fit(kind, files, seconds=75):
    import time
    torch.manual_seed(0); rng = np.random.default_rng(0)
    D = [np.load(f) for f in files]
    A = [Q.answers(d["f"]) for d in D]; T = A[0][0].shape[0]
    X = [np.concatenate([d["x"][:T], d["h"][:T]], -1) for d in D] if kind != "linear" else [d["h"][:T] for d in D]
    B = X[0].shape[1]; te = np.arange(B) >= B * 3 // 4  # other games
    mu, sd = np.concatenate([x[::20].reshape(-1, x.shape[-1]) for x in X]).astype(np.float32).mean(0), np.concatenate([x[::20].reshape(-1, x.shape[-1]) for x in X]).astype(np.float32).std(0) + 0.05
    who = len(D) if kind == "who" else 0
    p = Guess(X[0].shape[-1], kind == "memory", who) if kind != "linear" else None
    if p is None:
        p = nn.Linear(X[0].shape[-1], Q.N_YES + Q.N_XY); g = lambda x, f: p(x)
    else:
        g = p
    opt = torch.optim.Adam(p.parameters(), 1e-3)

    def batch(i, s, t0, n):
        x = torch.from_numpy(((X[i][t0:t0 + n][:, s].astype(np.float32) - mu) / sd).clip(-8, 8))
        if who:
            x = torch.cat([x, torch.eye(who)[i].expand(*x.shape[:2], who)], -1)
        return x, D[i]["f"][t0:t0 + n][:, s, 11] > 0.5, [torch.from_numpy(a[t0:t0 + n][:, s].astype(np.float32)) for a in A[i]]

    def test():
        with torch.no_grad():
            R = []
            for i in range(len(D)):
                x, f, y = batch(i, te, 0, T); b, m = loss(g(x, f), *y); R.append(np.concatenate([b.numpy(), m.numpy()]))
        return np.stack(R)
    t, best, n = time.time(), None, 0
    D = [{"f": d["f"]} for d in D]
    while time.time() - t < seconds:
        x, f, y = zip(*[batch(i, rng.choice(np.nonzero(~te)[0], 12, False), int(rng.integers(0, T - 256)), 256) for i in range(len(D))])
        b, m = loss(g(torch.cat(x, 1), np.concatenate(f, 1)), *[torch.cat(q, 1) for q in zip(*y)])
        l = b.sum() + 2 * m.sum(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(p.parameters(), 1.0); opt.step(); n += 1
        if n % 60 == 0:
            r = test()
            if best is None or r.mean() < best.mean():
                best = r
    base = []
    for i in range(len(D)):
        yes, ok, xy, oxy = (a[:, te] for a in A[i]); q = (yes * ok).sum((0, 1)) / ok.sum((0, 1)).clip(1); q = q.clip(1e-6, 1 - 1e-6)
        base.append(-(q * np.log(q) + (1 - q) * np.log(1 - q)))
    r = best.mean(0)
    print(f"{kind:7} steps {n:5} ", " ".join(f"{k}: {v:.4f}" for k, v in zip(Q.YES_NO, r)), "| where (sum of x, y):", " ".join(f"{k}: {v:.4f}" for k, v in zip(Q.WHERE, r[Q.N_YES:].reshape(-1, 2).sum(1))),
          "| knowing only how often, per enemy:", np.stack(base).mean(0).round(4) if kind == "now" else "", flush=True)


if __name__ == "__main__":
    collect(*sys.argv[2:5]) if sys.argv[1] == "collect" else fit(sys.argv[2], sys.argv[4:], float(sys.argv[3]))
