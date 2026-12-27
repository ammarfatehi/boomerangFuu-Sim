"""D170: when is charging right, at any distance, and does it need a way out? (Allen: "surely there's advantageous situations?")
Random moments of running duels in which he could charge. From each: his own play / throw now / charge .5 s or 1 s and throw, come what may /
charge up to 1 s, but as soon as there is danger (an enemy disc or body that reaches him within .35 s at the speed it is closing in, or an
enemy nearer than 3): dash away, which throws the disc (our menu today) or calls the charge off and keeps it
(the real game, env.dash_cancel). Aim of the throw and direction of the dash: what his own net likes best then. Played out in fresh rounds.

  python -m allen_bot.holdtest run OUT.npz NET.pt SCORER.pt.moment OPP SEED SECONDS     python -m allen_bot.holdtest show OUT.npz...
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


def go(d, L, way, ok, seed):
    """-> share won (N,), how his plan ended (N,): 0 not at all, 1 thrown as planned, 2 broken off, 3 dead or round over before"""
    torch.manual_seed(seed); N = d.N; was = gaps(d); end = np.where(ok, np.nan, 0.); on = ok & (way > 0); how = np.zeros(N); d.env.dash_cancel = way >= 5; n = (0, 0, 15, 30, 30, 30, 15)[way]
    for t in range(STEPS):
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
    return np.where(np.isnan(end), .5, end), how


def gaps(d):
    """(N, 2): distance to the nearest disc in the air that is not mine, and to the nearest enemy. 99 = none"""
    wh = np.stack([np.asarray(i["size"], np.float32) for i in d.env.arena_infos])[np.asarray(d.env.get_arena_indices())]; o = d.o.numpy()
    q = o[:, D:D + 12 * W].reshape(d.N, 12, W); g = np.where((q[..., 6] > .5) & (q[..., 7] < .5), np.hypot(*(q[..., :2] * wh[:, None]).transpose(2, 0, 1)), 99.).min(1)
    return np.stack([g, np.where(o[:, O + 4] > .5, np.hypot(*(o[:, O:O + 2] * wh).T), 99.)], 1)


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
    show(a[1:]) if a[0] == "show" else run(*a[1:5], int(a[5]), float(a[6]))
