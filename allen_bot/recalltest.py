"""D167: unarmed with my disc out: is recalling right, when the enemy stands between us or when both are far away?
Everybody throws once in a random direction, plays on .3 to 1 s, then the moment is taken. No scorer: his own play, recall until it is back, walk to the disc (straight), each played out in fresh rounds.

  python -m allen_bot.recalltest run OUT.npz NET.pt SCORER.pt.moment OPP SEED SECONDS     python -m allen_bot.recalltest show OUT.npz...
Needs BFU_SERIAL=1 (os.fork)."""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

from allen_bot.features import DISC_FEAT_DIM as W, DISC_SLICE_START as D, OPP_SLICE_START as O
from allen_bot.menu import MOVES
from allen_bot.trymoves import OWN, _R, Duels

WAYS, ROUNDS, STEPS = ("own", "recall", "fetch"), 8, 300  # 10 s, not over = half
HOLD_MAX = {"recall": 90, "fetch": 75}
THROWS = [i for i, (k, _) in enumerate(MOVES) if k == "throw"]


def discs(o):
    q = o[:, D:D + 12 * W].reshape(len(o), 12, W); mine = (q[..., 6] > .5) & (q[..., 7] > .9)
    return q[np.arange(len(o)), mine.argmax(1)], mine.any(1)


def go(d, L, way, ok, seed):
    """-> share won (N,), seconds until he holds a disc again (N,; 99 = not before the round ended)"""
    torch.manual_seed(seed); N = d.N; end = np.where(ok, np.nan, 0.); on = ok & (way != "own"); back = np.full(N, 99.)
    for t in range(STEPS):
        o = d.o.numpy(); f = np.full(N, OWN); armed = o[:, 6] > .5; back = np.where(armed & (back > 98) & np.isnan(end), t / 30, back)
        if way == "recall": on &= (L[0].numpy()[:, _R] > -1e6) & (t < HOLD_MAX[way]); f[on] = _R  # stops when it is caught, stunned or taken away
        elif way == "fetch":
            q, has = discs(o); on &= has & ~armed & (t < HOLD_MAX[way])
            w = np.round((np.arctan2(q[:, 12], q[:, 11]) - np.arctan2(o[:, O + 16], o[:, O + 15])) / (np.pi / 8)).astype(int) % 16; f[on] = w[on]
        for e, w in d.step(L, f):
            if np.isnan(end[e]): end[e] = w; on[e] = False
        if not np.isnan(end).any(): break
        L = d.think()
    return np.where(np.isnan(end), .5, end), back


def run(out, net, scorer, opp, seed, secs, N=64):
    d = Duels(net, scorer, opp, N, seed); rng = np.random.default_rng(seed); t0 = time.time(); R = {k: [] for k in ("win", "back", "disc", "foe", "p")}; n = 0
    size = np.stack([np.asarray(i["size"], np.float32) for i in d.env.arena_infos])
    while time.time() - t0 < secs:
        for _ in range(40): d.step(d.think())
        todo = np.ones(N, bool)  # everybody throws once in some direction, so that many are unarmed with a disc out; then he plays on by himself
        for _ in range(10):
            L = d.think(); aim = rng.choice(THROWS, N); go_ = todo & (L[0].numpy()[np.arange(N), aim] > -1e6); d.step(L, np.where(go_, aim, OWN)); todo &= ~go_
        for _ in range(rng.integers(8, 30)): d.step(d.think())
        L = d.think(); ok = (L[0].numpy()[:, _R] > -1e6) & d.env.alive[:, 0] & (d.o[:, O + 4].numpy() > .5); o = d.o.numpy(); wh = size[np.asarray(d.env.get_arena_indices())]; q, _ = discs(o); res = []
        for way in WAYS:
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
        R["win"].append(x[:, :, 0].transpose(2, 0, 1)); R["back"].append(x[:, :, 1].transpose(2, 0, 1)); R["disc"].append((q[:, :2] * wh)[ok]); R["foe"].append((o[:, O:O + 2] * wh)[ok]); R["p"].append(torch.softmax(L[0], -1)[:, _R].numpy()[ok])
        np.savez(out + ".tmp.npz", **{k: np.concatenate(v) for k, v in R.items()}); os.replace(out + ".tmp.npz", out)
    print(f"{opp[-26:]} seed {seed}: {sum(map(len, R['p']))} moments, {time.time() - t0:.0f} s", flush=True)


def show(files):
    ds = [np.load(f) for f in files]; w, b, disc, foe, p = (np.concatenate([x[k] for x in ds]) for k in ("win", "back", "disc", "foe", "p")); who = np.concatenate([np.full(len(x["p"]), os.path.basename(f).split("_")[0]) for f, x in zip(files, ds)])
    dd, df = np.hypot(*disc.T), np.hypot(*foe.T); along = (foe * disc).sum(1) / np.maximum(dd, .1) ** 2; side = np.hypot(*(foe - along[:, None] * disc).T)
    between, far = (along > .1) & (along < .95) & (side < 2), (dd > 6) & (df > 8)
    ci = lambda v: 1.96 * v.std(ddof=1) / len(v) ** .5
    print("situation | moments | won: own / recall / fetch | recall - own | fetch - own | armed again within 2 s: own / recall / fetch | he picks recall himself")
    for name, m in [("enemy between", between), ("both far away", far), ("neither", ~between & ~far), ("all", dd > -1)] + [(f"all, {x}", who == x) for x in sorted(set(who))]:
        if m.sum() < 5: print(name, "|", m.sum(), "| too few"); continue
        x = w[m].mean(2); g = [x[:, i] - x[:, 0] for i in (1, 2)]
        print(f"{name} | {m.sum()} | {' / '.join(f'{v:.2f}' for v in x.mean(0))} | {g[0].mean():+.3f} +- {ci(g[0]):.3f} | {g[1].mean():+.3f} +- {ci(g[1]):.3f} | {' / '.join(f'{v:.0%}' for v in (b[m] <= 2).mean((0, 2)))} | {p[m].mean():.1%}")


if __name__ == "__main__":
    a = sys.argv[1:]
    show(a[1:]) if a[0] == "show" else run(*a[1:5], int(a[5]), float(a[6]))
