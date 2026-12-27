"""D170: when is charging right, at any distance, and does it need a way out? (Allen: "surely there's advantageous situations?")
Random moments of running duels in which he could charge. From each: his own play / throw now / charge .5 s or 1 s and throw, come what may /
charge up to 1 s, but as soon as there is danger (an enemy disc or body that reaches him within .35 s at the speed it is closing in, or an
enemy nearer than 3): dash away, which throws the disc (our menu today) or calls the charge off and keeps it
(the real game, env.dash_cancel). Aim of the throw and direction of the dash: what his own net likes best then. Played out in fresh rounds.

  python -m allen_bot.holdtest run OUT.npz NET.pt SCORER.pt.moment OPP SEED SECONDS     python -m allen_bot.holdtest show OUT.npz...
  python -m allen_bot.holdtest collect (same as run: many moments, rated)              python -m allen_bot.holdtest known OUT.npz...
Needs BFU_SERIAL=1 (os.fork)."""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

from allen_bot.features import DISC_FEAT_DIM as W, DISC_SLICE_START as D, OPP_SLICE_START as O
from allen_bot.menu import DASH, KIND, THROW
from allen_bot.trymoves import OWN, _C, Duels

WAYS = ("own play", "throw now", "charge .5 s", "charge 1 s", "charge 1 s, danger: dash, disc flies off", "charge 1 s, danger: dash, keep the disc", "charge .5 s, danger: dash, keep the disc")
ROUNDS, STEPS, SOON, NEAR = 6, 240, .35, 3.  # 8 s, not over = half


def best(L, kind):
    x = L[0].numpy(); y = np.where(KIND == kind, x, -np.inf); i = y.argmax(1); return i, x[np.arange(len(x)), i] > -1e6


def go(d, L, way, ok, seed, steps=STEPS, rate=False):
    """-> share won (N,), how his plan ended (N,): 0 not at all, 1 thrown as planned, 2 broken off, 3 dead or round over before"""
    torch.manual_seed(seed); d.env.pool.rng = np.random.default_rng(seed + 5); N = d.N; was = gaps(d); end = np.where(ok, np.nan, 0.); on = ok & (way > 0); how = np.zeros(N); d.env.dash_cancel = way >= 5; n = (0, 0, 15, 30, 30, 30, 15)[way]
    for t in range(steps):
        f = np.full(N, OWN); now = gaps(d)
        if on.any():
            aim, can = best(L, THROW); x = L[0].numpy(); lost = on & ~can; on &= can; how[lost] = 3
            danger = on & (way >= 4) & (((now < 90) & (was < 90) & ((was - now) * 30 * SOON > now)).any(1) | (now[:, -1] < NEAR))
            dash, free = best(L, DASH); run = danger & free; f[on] = _C; f[run] = dash[run]; how[run] = 2; on &= ~run
            if t == n: f[on] = aim[on]; how[on] = 1; on[:] = False
        was = now
        for e, w in d.step(L, f):
            if np.isnan(end[e]):
                end[e] = w
                if on[e]: how[e], on[e] = 3, False
        if not np.isnan(end).any(): break
        L = d.think()
    if rate and np.isnan(end).any(): return np.where(np.isnan(end), (d.rate() + 1) / 2, end), how  # the scorer: 0 dies, 1 kills within the next second
    return np.where(np.isnan(end), .5, end), how


def gaps(d):
    """(N, 2): distance to the nearest disc in the air that is not mine, and to the nearest enemy. 99 = none"""
    wh = np.stack([np.asarray(i["size"], np.float32) for i in d.env.arena_infos])[np.asarray(d.env.get_arena_indices())]; o = d.o.numpy()
    q = o[:, D:D + 12 * W].reshape(d.N, 12, W); g = np.where((q[..., 6] > .5) & (q[..., 7] < .5), np.hypot(*(q[..., :2] * wh[:, None]).transpose(2, 0, 1)), 99.).min(1)
    return np.stack([g, np.where(o[:, O + 4] > .5, np.hypot(*(o[:, O:O + 2] * wh).T), 99.)], 1)


RATED, TRIES = (0, 1, 5, 6), 4


def collect(out, net, scorer, opp, seed, secs, N=64):
    """Many moments, cheaply: own play, throw now, charge 1 s / .5 s with the way out, rated 2.5 s later instead of played out. With what the net saw."""
    from allen_bot.movescore import sees
    d = Duels(net, scorer, opp, N, seed); t0 = time.time()
    if os.environ.get("DRAWS"): d.env.pool.nets[-1].draws = True  # the opponent draws its moves instead of always taking the likeliest, with fresh dice in every try
    R = {k: [] for k in ("x", "h", "win", "env", "k")}; n = 0
    while time.time() - t0 < secs:
        for _ in range(40): d.step(d.think())
        L = d.think(); ok = (L[0].numpy()[:, _C] > -1e6) & best(L, THROW)[1] & d.env.alive[:, 0] & (d.o[:, O + 4].numpy() > .5); x, h, res = sees(d.o).numpy(), d.hid["h"].numpy().copy(), []
        for way in RATED:
            for r in range(TRIES):
                rd, wr = os.pipe(); pid = os.fork()
                if not pid:
                    try:
                        os.close(rd); os.write(wr, go(d, L, way, ok, 1000 * n + r, 75, True)[0].astype(np.float64).tobytes()); os._exit(0)
                    finally: os._exit(1)
                os.close(wr); b = b""
                while c := os.read(rd, 65536): b += c
                os.close(rd); assert os.waitpid(pid, 0)[1] == 0 and len(b) == 8 * N, "a copy failed"; res.append(np.frombuffer(b))
        w = np.stack(res).reshape(len(RATED), TRIES, N).transpose(2, 0, 1); n += 1
        for k, v in (("x", x), ("h", h), ("win", w), ("env", np.arange(N)), ("k", np.full(N, n))): R[k].append(v[ok].astype(np.float32))
        np.savez(out + ".tmp.npz", **{k: np.concatenate(v) for k, v in R.items()}); os.replace(out + ".tmp.npz", out)
    print(f"{opp[-26:]} seed {seed}: {sum(map(len, R['k']))} moments, {time.time() - t0:.0f} s", flush=True)


def known(files):
    """Can a net tell from its inputs when a charge is better than his own play? Held out: whole games."""
    from torch import nn
    torch.set_num_threads(4); D = [np.load(f) for f in files]; w = np.concatenate([d["win"] for d in D]); X = np.concatenate([np.concatenate([d["x"], d["h"]], 1) for d in D]); G = np.concatenate([d["env"] + 100 * i for i, d in enumerate(D)]).astype(int)
    m = w.mean(2); ci = lambda v: 1.96 * v.std(ddof=1) / len(v) ** .5; print(len(m), "moments; rated (0 to 1):", ", ".join(f"{WAYS[RATED[i]]} {m[:, i].mean():.3f}" for i in range(4)))
    fold = np.random.default_rng(0).permutation(G.max() + 1)[G] % 5
    for i in (2, 3):
        y = m[:, i] - m[:, 0]; a, b = w[:, i, ::2].mean(1) - w[:, 0, ::2].mean(1), w[:, i, 1::2].mean(1) - w[:, 0, 1::2].mean(1); s = a >= .3
        print(f"{WAYS[RATED[i]]} - own play {y.mean():+.3f} | the two halves of the tries agree {np.corrcoef(a, b)[0, 1]:.2f} | moments that look .3 better by one half: {s.mean():.0%}, really {b[s].mean():+.3f} +- {ci(b[s]):.3f}")
        for share in (.25, .5, 1.):
            P = np.zeros(len(y))
            for f in range(5):
                tr = np.nonzero((fold != f) & (np.random.default_rng(1).random(G.max() + 1)[G] < share))[0]; te = fold == f; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-3; Z = torch.from_numpy(((X - mu) / sd).clip(-5, 5).astype(np.float32)); Y = torch.from_numpy(y.astype(np.float32)); va = np.isin(G[tr], np.unique(G[tr])[::6]); v, t = tr[va], tr[~va]
                for seed in range(3):
                    torch.manual_seed(seed); q = nn.Sequential(nn.Dropout(.2), nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 1)); o = torch.optim.AdamW(q.parameters(), 1e-3, weight_decay=.05); top = (9., None); bad = 0
                    for ep in range(60):
                        q.train(); pe = torch.from_numpy(np.random.default_rng(ep).permutation(t))
                        for j in range(0, len(pe), 128): o.zero_grad(); ((q(Z[pe[j:j + 128]])[:, 0] - Y[pe[j:j + 128]]) ** 2).mean().backward(); o.step()
                        q.eval()
                        with torch.no_grad(): l = float(((q(Z[v])[:, 0] - Y[v]) ** 2).mean())
                        if l < top[0]: top, bad = (l, {k: x.clone() for k, x in q.state_dict().items()}), 0
                        elif (bad := bad + 1) > 8: break
                    q.load_state_dict(top[1]); q.eval()
                    with torch.no_grad(): P[te] += q(Z[te])[:, 0].numpy() / 3
            r = np.argsort(-P); print(f"   taught on {share:.0%}: correlation {np.corrcoef(P, y)[0, 1]:.2f}; the best guessed " + ", ".join(f"{z:.0%}: {y[r[:int(z * len(r))]].mean():+.3f} +- {ci(y[r[:int(z * len(r))]]):.3f}" for z in (.02, .05, .1, .2)) + f"; he would charge in {(P > 0).mean():.0%}, worth {np.where(P > 0, y, 0).mean():+.4f} a moment", flush=True)


def run(out, net, scorer, opp, seed, secs, N=64):
    d = Duels(net, scorer, opp, N, seed); t0 = time.time(); R = {k: [] for k in ("win", "how", "dist", "x", "foe_armed", "foe_stun")}; n = 0
    size = np.stack([np.asarray(i["size"], np.float32) for i in d.env.arena_infos])
    from allen_bot.movescore import sees
    while time.time() - t0 < secs:
        for _ in range(50): d.step(d.think())
        L = d.think(); o = d.o.numpy().copy(); ok = (L[0].numpy()[:, _C] > -1e6) & best(L, THROW)[1] & d.env.alive[:, 0] & (o[:, O + 4] > .5); res = []
        for way in range(len(WAYS)):
            for r in range(ROUNDS):
                rd, wr = os.pipe(); pid = os.fork()
                if not pid:
                    try:
                        os.close(rd); x = np.stack(go(d, L, way, ok, 1000 * n + r)).tobytes()
                        while x: x = x[os.write(wr, x):]
                        os._exit(0)
                    finally: os._exit(1)
                os.close(wr); b = b""
                while c := os.read(rd, 65536): b += c
                os.close(rd); assert os.waitpid(pid, 0)[1] == 0 and len(b) == 16 * N, "a copy failed"; res.append(np.frombuffer(b).reshape(2, N))
        x = np.stack(res).reshape(len(WAYS), ROUNDS, 2, N)[..., ok]; n += 1
        R["win"].append(x[:, :, 0].transpose(2, 0, 1)); R["how"].append(x[:, :, 1].transpose(2, 0, 1)); R["x"].append(sees(d.o).numpy()[ok])
        R["dist"].append(np.hypot(*(o[:, O:O + 2] * size[np.asarray(d.env.get_arena_indices())]).T)[ok]); R["foe_armed"].append(o[ok, O + 7]); R["foe_stun"].append(o[ok, O + 12])
        np.savez(out + ".tmp.npz", **{k: np.concatenate(v) for k, v in R.items()}); os.replace(out + ".tmp.npz", out)
        if n == 1: print(f"{opp[-26:]}: first {ok.sum()} moments after {time.time() - t0:.0f} s", flush=True)
    print(f"{opp[-26:]} seed {seed}: {sum(map(len, R['dist']))} moments, {time.time() - t0:.0f} s", flush=True)


def show(files):
    ds = [np.load(f) for f in files]; w, how, dist = (np.concatenate([x[k] for x in ds]) for k in ("win", "how", "dist")); m = w.mean(2); ci = lambda v: 1.96 * v.std(ddof=1) / len(v) ** .5
    who = np.concatenate([np.full(len(x["dist"]), os.path.basename(f).split("_")[0]) for f, x in zip(files, ds)])
    print("won | " + " | ".join(WAYS))
    for name, k in [("all", dist > -1), ("enemy within 6", dist < 6), ("6 to 9", (dist >= 6) & (dist < 9)), ("9 to 12", (dist >= 9) & (dist < 12)), ("over 12", dist >= 12)] + [(x, who == x) for x in sorted(set(who))]:
        if k.sum() > 5: print(f"{name} ({k.sum()}) | {m[k, 0].mean():.2f} | " + " | ".join(f"{(m[k, i] - m[k, 0]).mean():+.3f} +- {ci(m[k, i] - m[k, 0]):.3f}" for i in range(1, len(WAYS))))
    print("plan carried out / broken off / dead before | " + " | ".join(" ".join(f"{(how[:, i] == j).mean():.0%}" for j in (1, 2, 3)) for i in range(2, len(WAYS))))
    print("the good moments, found with half of the rounds, checked with the other half (over the better of own play and throwing now)")
    for i in range(2, len(WAYS)):
        g = []
        for a, b in ((slice(0, None, 2), slice(1, None, 2)), (slice(1, None, 2), slice(0, None, 2))):
            p, q = w[:, :, a].mean(2), w[:, :, b].mean(2); base = p[:, :2].argmax(1); r = np.arange(len(p)); s = p[:, i] - p[:, :2].max(1) >= .3; g.append(((q[r, i] - q[r, base])[s], s, dist[s]))
        v = np.concatenate([x[0] for x in g]); print(f"  {WAYS[i]}: {np.mean([x[1].mean() for x in g]):.0%} of the moments, real gain {v.mean():+.2f} +- {ci(v):.2f}, over 12 away {np.mean(np.concatenate([x[2] for x in g]) > 12):.0%}")


if __name__ == "__main__":
    a = sys.argv[1:]
    show(a[1:]) if a[0] == "show" else known(a[1:]) if a[0] == "known" else collect(*a[1:5], int(a[5]), float(a[6])) if a[0] == "collect" else run(*a[1:5], int(a[5]), float(a[6]))
