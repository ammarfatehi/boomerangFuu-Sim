"""D212 (Allen: "Which tendencies beat our bot, and then we can use those to train a bot that beats us, and we can kind of group these together as well, I guess, with like PCA"): what bots do, not
what they were paid for.   collect: every net plays the frozen one; per round all terms of situations.py and who won.   look: the table, the principal axes, the groups, and which tendencies go with winning.
  python -m allen_bot.tendency collect PROCS FROZEN.pt OUT.npz STEPS NAME=NET.pt ...
  python -m allen_bot.tendency look OUT.npz [MORE.npz ...]
  python -m allen_bot.tendency wins OUT.npz [MORE.npz ...]     D215 (Allen: "iteratively look through wins and see what are the tendencies that we haven't covered yet"): the wins the table does not explain, and what happened before those kills
A tendency is a rate: times a minute, or the share of the time. What nearly is the result itself (kills, my stuns, his stuns, and what I hit) says nothing about style and is left out."""
import sys

import numpy as np

from allen_bot.situations import GRID2 as GRID, LAST, ONCE2 as ONCE, WHAT2 as WHAT, WHEN2 as WHEN

N, TAIL = 24, 90
RESULT = ("kill", "hurt", "stun", "parry", "sunk", "bank")
KEEP = [g for g in GRID if g.partition("@")[0] not in RESULT and g.partition("@")[2] not in ("his_stun", "after_stun", "after_hurt", "after_parry") and g not in ("time",)]
IDX = [(WHAT.index(g.partition("@")[0]), WHEN.index(g.partition("@")[2]) if "@" in g else -1) for g in GRID]


def play(job):
    name, net, frozen, seed, steps = job
    import torch
    from allen_bot.fastnet import attach_all
    from allen_bot.lstm import Runner
    from allen_bot.preflight import _duel
    from allen_bot.situations import Situations
    torch.set_num_threads(1); torch.manual_seed(seed); torch.distributions.Distribution.set_default_validate_args(False)
    # D215: nothing counts any more once somebody is dead (the round goes on for up to 1.45 s: a table that sees a dead enemy "knows" who won)
    ring, early = [], []; Aw, Bw = np.zeros((N, len(WHAT)), np.float32), np.zeros((N, len(WHAT), len(WHEN)), np.float32)
    dead = np.zeros(N, bool); lw, lt = np.zeros((N, len(WHAT)), np.float32), np.zeros((N, len(WHAT), len(WHEN)), np.float32); final = np.array([k in LAST for k in WHAT], np.float32)
    since = np.zeros(N, int); env, p = _duel(net, "past:" + frozen, N, seed, early=False); attach_all(env, p); run = Runner(p, N); env.grid = True; env.bias = {"time": 0.0}; ev = env.events = Situations(N, env.arena_wh, env.arena_centers, env.arena_walls, levers=[[(s["x"], s["y"]) for s in a.get("switches", [])] for a in env.arena_infos]); ev.t0 = env.combat_delay_s
    A, B = np.zeros((N, len(WHAT)), np.float32), np.zeros((N, len(WHAT), len(WHEN)), np.float32); rows, wins, tails = [], [], []; real = ev.terms; past = []; tail = [""] * N; ends = [WHAT.index(k) for k in ("kill", "sunk")]; tell = [i for i, k in enumerate(WHAT) if k in ONCE and k not in ("kill", "sunk", "catch")]

    def before(e):  # what had happened until 1.5 s before the end: how the kill itself went says nothing about why
        Aw[e] = A[e] - sum(x[e] for x, _ in ring[-since[e] - 1:]); Bw[e] = B[e] - sum(x[e] for _, x in ring[-since[e] - 1:])

    def terms(obs, arena, want, *a):
        w, t = real(obs, arena, None, *a); died = (w[:, ends] > 0).any(1) | ~np.asarray(env.vec.get_alive())[:, :2].all(1)
        fw, ft = np.where(died[:, None], w * final, w), np.where(died[:, None, None], t * final[:, None], t); live = ~dead; lw[:] = fw * live[:, None]; lt[:] = ft * live[:, None, None]; A[:] += lw; B[:] += lt; past.append(w[:, tell] > 0); del past[:-TAIL]
        for e in np.flatnonzero((w[:, ends] > 0).any(1)):  # what happened in the 1.5 s before the kill, as "ticks before:event"
            if not tail[e]: tail[e] = " ".join(f"{len(past) - 1 - i}:{WHAT[tell[j]]}" for i, x in enumerate(past) for j in np.flatnonzero(x[e]) if len(past) - 1 - i <= since[e]) or "nothing"
        ring.append((lw.copy(), lt.copy())); del ring[:-TAIL]
        for e in np.flatnonzero(died & ~dead): before(e)
        since[:] += 1; dead[:] |= died
        return {"time": w[:, WHAT.index("time")]}
    ev.terms = terms; over = env._new_round

    def new_round(fin):
        for e in np.flatnonzero(fin):
            if not dead[e]: A[e] -= lw[e] * (1 - final); B[e] -= lt[e] * (1 - final)[:, None]; before(e)  # this tick already shows the next round
            dead[e] = False; rows.append([A[e, i] if j < 0 else B[e, i, j] for i, j in IDX]); early.append([Aw[e, i] if j < 0 else Bw[e, i, j] for i, j in IDX]); A[e] = 0; B[e] = 0; tails.append(tail[e]); tail[e] = ""; since[e] = 0
        over(fin)
    env._new_round = new_round
    with torch.no_grad():
        for _ in range(steps):
            a = np.stack([torch.multinomial(torch.softmax(x, -1), 1)[:, 0].numpy() for x in run.logits(torch.from_numpy(np.array(env.learner_obs())))], -1); env.step(a); run.reset(env.ended)
            wins += [x["win"] for x in env.pop_infos()]
    return name, np.array(rows, np.float32).reshape(-1, len(GRID)), np.array(wins, np.float32), np.array(tails, dtype=str), np.array(early, np.float32).reshape(-1, len(GRID))


def collect(a):
    from multiprocessing import get_context
    procs, frozen, out, steps = int(a[0]), a[1], a[2], int(a[3]); nets = [x.split("=") for x in a[4:]]
    with get_context("spawn").Pool(procs) as P: R = P.map(play, [(n, f, frozen, s, steps) for n, f in nets for s in (21, 22)], chunksize=1)
    for r in R:
        if len(r[1]) != len(r[2]): raise SystemExit(f"{r[0]}: {len(r[2])} rounds played but {len(r[1])} counted")  # D217: the fast ticks had passed the counter by, and nobody noticed
    np.savez_compressed(out, name=np.concatenate([[r[0]] * len(r[1]) for r in R]), X=np.concatenate([r[1] for r in R]), win=np.concatenate([r[2] for r in R]), grid=np.array(GRID), tail=np.concatenate([r[3] for r in R]), early=np.concatenate([r[4] for r in R]))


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


def ridge(X, y, l=30.0, steps=12):
    """Logistic regression with a penalty, by Newton's method."""
    X = np.c_[X, np.ones(len(X))]; w = np.zeros(X.shape[1]); P = np.eye(X.shape[1]) * l; P[-1, -1] = 1e-6
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30))); w += np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + P, X.T @ (y - p) - P @ w)
    return w


def expect(X, y, fold):
    """How likely every round was won, by a fit that never saw it."""
    out = np.zeros(len(y))
    for f in np.unique(fold):
        a = fold != f; m, d = X[a].mean(0), X[a].std(0); u = d > 0; Z = np.clip((X[:, u] - m[u]) / d[u], -4, 4); w = ridge(Z[a], y[a]); out[~a] = 1 / (1 + np.exp(-np.clip(np.c_[Z[~a], np.ones((~a).sum())] @ w, -30, 30)))
    return out


def auc(p, y):
    r = np.argsort(np.argsort(p)); n = y.sum(); return (r[y > .5].sum() - n * (n - 1) / 2) / max(n * (len(y) - n), 1)


def wins(files, top=60):
    Z = [np.load(f) for f in files]; name, X, win, tail = (np.concatenate([z[k] for z in Z]) for k in ("name", "early", "win", "tail")); col = [GRID.index(g) for g in KEEP]; T = X[:, GRID.index("time")]; long = T > 1.0; name, X, win, tail, T = name[long], X[long], win[long], tail[long], T[long]  # rounds with a second and more before the last 1.5 s
    R = X[:, col] / T[:, None]; common = (R > 0).mean(0) > .03; fold = np.random.default_rng(0).integers(0, 5, len(win)); p = expect(R[:, common], win, fold); luck = expect(R[:, common], np.random.default_rng(1).permutation(win), fold)
    W = win > .5; kill = W & (tail != ""); odd = kill & (p < np.median(p)); plain = kill & ~odd  # the table expects less of these than of an ordinary round
    print(f"{len(win)} rounds, {W.mean():.0%} won. The table tells a win from a loss in {auc(p, win):.0%} of pairs it never saw (50% = guessing; shuffled {auc(luck, win):.0%}). {odd.sum()} of {kill.sum()} kills are in rounds it held for likelier lost")
    seq = [[(int(a), b) for a, b in (z.split(":") for z in t.split())] if t not in ("", "nothing") else [] for t in tail]; pairs = [set() for _ in seq]
    for i, q in enumerate(seq):  # single events, and one after the other within half a second
        pairs[i] = {b for _, b in q} | {f"{b} > {d}" for a, b in q for c, d in q if 0 <= a - c <= 30 and (a, b) != (c, d) and (a > c or b < d)}
    names = sorted({x for q in pairs for x in q}); M = np.array([[x in q for x in names] for q in pairs]) if names else np.zeros((len(seq), 0), bool); a, b = M[odd].mean(0), M[plain].mean(0); n1, n2 = odd.sum(), plain.sum()
    q = (M[odd].sum(0) + M[plain].sum(0)) / (n1 + n2); z = (a - b) / np.sqrt(np.maximum(q * (1 - q), 1e-9) * (1 / n1 + 1 / n2)); o = [i for i in np.argsort(-z) if M[odd][:, i].sum() >= 8][:18]
    print(f"in the last 1.5 s before the kill, more often in the wins it does not explain (z above {np.sqrt(2 * np.log(max(len(names), 2))):.1f} is more than the best of {len(names)} by luck):")
    for i in o: print(f"  {names[i]:34s} {a[i]:4.0%} against {b[i]:4.0%}   z {z[i]:4.1f}   " + ", ".join(f"{n} {M[odd & (name == n), i].sum()}" for n in dict.fromkeys(name) if M[odd & (name == n), i].any()))
    print("alike ones among them, by their events in order:"); G = {}
    for i in np.flatnonzero(odd):
        k = " > ".join(dict.fromkeys(e for _, e in seq[i] if e not in ("punch", "his_punch", "bounce", "miss", "graze"))) or "nothing"; G.setdefault(k, []).append(i)
    for k, v in sorted(G.items(), key=lambda x: -len(x[1]))[:12]: print(f"  {len(v):4d}  {k}      e.g. {tail[v[0]][:150]}")


if __name__ == "__main__":
    {"collect": collect, "look": look, "wins": wins}[sys.argv[1]](sys.argv[2:])
