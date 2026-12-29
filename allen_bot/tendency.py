"""D212 (Allen: "Which tendencies beat our bot, and then we can use those to train a bot that beats us, and we can kind of group these together as well, I guess, with like PCA"): what bots do, not
what they were paid for.   collect: every net plays the frozen one; per round all terms of situations.py and who won.   look: the table, the principal axes, the groups, and which tendencies go with winning.
  python -m allen_bot.tendency collect PROCS FROZEN.pt OUT.npz STEPS NAME=NET.pt ...
  python -m allen_bot.tendency look OUT.npz [MORE.npz ...]
A tendency is a rate: times a minute, or the share of the time. What nearly is the result itself (kills, my stuns, his stuns, and what I hit) says nothing about style and is left out."""
import sys

import numpy as np

from allen_bot.situations import GRID2 as GRID, ONCE2 as ONCE, WHAT2 as WHAT, WHEN2 as WHEN

N = 24
RESULT = ("kill", "hurt", "stun", "parry", "sunk")
KEEP = [g for g in GRID if g.partition("@")[0] not in RESULT and g.partition("@")[2] not in ("his_stun", "after_stun", "after_hurt", "after_parry") and g not in ("time",)]
IDX = [(WHAT.index(g.partition("@")[0]), WHEN.index(g.partition("@")[2]) if "@" in g else -1) for g in GRID]


def play(job):
    name, net, frozen, seed, steps = job
    import torch
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    from allen_bot.situations import Situations
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    env, p = _duel(net, "past:" + frozen, N, seed); run = Runner(p, N); env.grid = True; env.bias = {"time": 0.0}; ev = env.events = Situations(N, env.arena_wh, env.arena_centers, env.arena_walls, levers=[[(s["x"], s["y"]) for s in a.get("switches", [])] for a in env.arena_infos]); ev.t0 = env.combat_delay_s
    A, B = np.zeros((N, len(WHAT)), np.float32), np.zeros((N, len(WHAT), len(WHEN)), np.float32); rows, wins, secs = [], [], []; real = ev.terms

    def terms(obs, arena, want, *a):
        w, t = real(obs, arena, None, *a); A[:] += w; B[:] += t
        return {"time": w[:, WHAT.index("time")]}
    ev.terms = terms; over = env._new_round

    def new_round(fin):
        for e in np.flatnonzero(fin):
            rows.append([A[e, i] if j < 0 else B[e, i, j] for i, j in IDX]); A[e] = 0; B[e] = 0
        over(fin)
    env._new_round = new_round
    with torch.no_grad():
        for _ in range(steps):
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(np.array(env.learner_obs())))], -1); env.step(a); run.reset(env.ended)
            wins += [x["win"] for x in env.pop_infos()]
    return name, np.array(rows, np.float32).reshape(-1, len(GRID)), np.array(wins, np.float32)


def collect(a):
    from multiprocessing import get_context
    procs, frozen, out, steps = int(a[0]), a[1], a[2], int(a[3]); nets = [x.split("=") for x in a[4:]]
    with get_context("spawn").Pool(procs) as P: R = P.map(play, [(n, f, frozen, s, steps) for n, f in nets for s in (21, 22)], chunksize=1)
    np.savez_compressed(out, name=np.concatenate([[r[0]] * len(r[1]) for r in R]), X=np.concatenate([r[1] for r in R]), win=np.concatenate([r[2] for r in R]), grid=np.array(GRID))


def table(files):
    Z = [np.load(f) for f in files]; name, X, win = (np.concatenate([z[k] for z in Z]) for k in ("name", "X", "win")); assert all((z["grid"] == np.array(GRID)).all() for z in Z)
    names = list(dict.fromkeys(name)); T = GRID.index("time"); per = np.array([60.0 if g.partition("@")[0] in ONCE else 100.0 for g in GRID]); col = [GRID.index(g) for g in KEEP]
    rate = lambda m: X[m].sum(0) / max(X[m, T].sum(), 1e-6) * per
    F = np.stack([rate(name == n) for n in names])[:, col]; half = []
    for n in names:  # how far two halves of the same bot's rounds are apart: the noise
        i = np.flatnonzero(name == n); half.append((rate(i[::2]) - rate(i[1::2]))[col])
    return names, F, np.array([win[name == n].mean() for n in names]), np.array([(name == n).sum() for n in names]), np.sqrt((np.array(half) ** 2).mean(0) / 4)


def groups(D, far):
    """Average linkage, by hand: join the two nearest groups until the nearest are `far` apart."""
    G = [[i] for i in range(len(D))]
    while len(G) > 1:
        d, a, b = min((np.mean([D[i, j] for i in g for j in h]), x, y) for x, g in enumerate(G) for y, h in enumerate(G) if x < y)
        if d > far: break
        G[a] += G[b]; del G[b]
    return sorted(G, key=len, reverse=True)


def look(files):
    names, F, win, n, noise = table(files); use = (F.std(0) > 3 * noise) & (F.std(0) > 0); terms = [k for k, u in zip(KEEP, use) if u]; Z = (F[:, use] - F[:, use].mean(0)) / F[:, use].std(0)
    ok = n >= 40  # bots that stand off play few rounds: their style counts, their win rate does not
    U, S, V = np.linalg.svd(Z, full_matrices=False); P = U * S; share = S ** 2 / (S ** 2).sum(); k = int(np.searchsorted(np.cumsum(share), .8)) + 1
    print(f"{len(names)} bots, {int(n.sum())} rounds; {len(terms)} of {len(KEEP)} tendencies differ between bots by more than luck; {k} axes hold 80% of it: " + " ".join(f"{x:.0%}" for x in share[:k]))
    for i in range(min(k, 5)):
        o = np.argsort(V[i]); r = np.corrcoef(P[ok, i], win[ok])[0, 1]
        print(f"axis {i + 1} ({share[i]:.0%}), with winning {r:+.2f}\n   one end: {', '.join(terms[j] for j in o[::-1][:7])}\n   other:   {', '.join(terms[j] for j in o[:7])}")
    D = np.sqrt(((Z[:, None] - Z[None]) ** 2).mean(-1)); print("groups (bots nearer than 1 sd on average):")
    for g in groups(D, 1.0):
        m = Z[g].mean(0); o = np.argsort(-np.abs(m))[:7]; print(f"  win {np.average(win[g], weights=n[g]):.0%}  {', '.join(f'{names[i]} {win[i]:.0%} of {n[i]}' for i in g)}\n      " + ", ".join(f"{'much' if m[j] > 0 else 'little'} {terms[j]}" for j in o))
    Y, w0 = Z[ok], win[ok]; Y = (Y - Y.mean(0)) / np.maximum(Y.std(0), 1e-9); r = (Y * ((w0 - w0.mean()) / w0.std())[:, None]).mean(0); rng = np.random.default_rng(0)
    luck = np.quantile([np.abs((Y * ((w - w.mean()) / w.std())[:, None]).mean(0)).max() for w in (rng.permutation(w0) for _ in range(500))], .95)
    print(f"with winning, over the {ok.sum()} bots with 40 rounds or more; by luck alone the best of {len(terms)} reaches {luck:.2f} in one of twenty tries"); o = np.argsort(r)
    for tag, js in (("more", o[::-1][:12]), ("less", o[:12])): print(f"  {tag}: " + ", ".join(f"{terms[j]} {r[j]:+.2f}" for j in js))


if __name__ == "__main__":
    {"collect": collect, "look": look}[sys.argv[1]](sys.argv[2:])
