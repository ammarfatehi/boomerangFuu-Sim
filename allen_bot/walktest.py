"""D172 (Allen: "a value scorer for where to walk to? like boomerang, a switch, the enemy, the center"): is some PLACE clearly the right one to walk to?
Random moments of running duels. For up to 1.5 s he walks to one place along a real route; he still dashes, slashes and throws whenever his own net wants to,
only its walking is replaced. Then he plays on by himself. Rated 2.5 s after the moment, or by who won if the round is over. Every try has fresh dice for both
bots, and the opponent draws its moves ("past:"): D170 showed that a fixed opponent makes chance look like insight.

  python -m allen_bot.walktest collect OUT.npz NET.pt SCORER.pt.moment OPP SEED SECONDS     python -m allen_bot.walktest show|known OUT.npz...
Needs BFU_SERIAL=1 (os.fork). Limits: gates and boxes are not in the route, a hole counts as cover."""
from __future__ import annotations

import os
import re
import sys
import time

import numpy as np
import torch

from allen_bot.features import DISC_FEAT_DIM as W, DISC_SLICE_START as D, OPP_SLICE_START as O
from allen_bot.menu import KIND, SLASH, STAND, WALK
from allen_bot.trymoves import OWN, Duels

PLACES = ("own play", "enemy", "my disc", "center", "switch", "cover", "clear shot", "far from the enemy", "random place", "push him to water", "no water behind me")
TRIES, WALKED, RATED = 4, 45, int(os.environ.get("RATED", 75))  # RATED=600: 20 s, so nearly every round is played to its end
USE = [PLACES.index(p) for p in os.environ.get("USE", ",".join(PLACES)).split(",")]  # own play has to be the first
OPP = {121: "KC_s5", 122: "KC_s6", 123: "KC_s2x", 124: "KC_s1y", 125: "KC_s3y", 126: "d73", 127: "KL_s4", 131: "KC_s5", 132: "KC_s2x", 133: "KC_s1y", 134: "d73", 135: "KC_s5", 136: "KC_s2x", 137: "KC_s1y"}  # the seeds of wt.sh, we.sh, we2.sh
SLASH0 = int(np.nonzero(KIND == SLASH)[0][0])
HEAD = np.stack([np.cos(np.arange(16) * np.pi / 8), np.sin(np.arange(16) * np.pi / 8)], -1)


class Places:
    def __init__(self, d, seed):
        from allen_bot.nav import CELL, NavTable
        self.d, self.nav, self.rng = d, d.env.nav or NavTable.build(d.env.arena_infos), np.random.default_rng(seed); I = d.env.arena_infos; self.size = np.stack([np.asarray(i["size"], np.float32) for i in I])
        self.cells = [self.nav.origins[a] + (np.argwhere(g) + .5) * CELL for a, g in enumerate(self.nav.grids)]
        self.switch = [np.array([[s["x"], s["y"]] for s in i.get("switches") or []], np.float32).reshape(-1, 2) for i in I]; self.sees = [self._sees(a) for a in range(len(I))]
        self.wet = [i.get("lethal_hazards") or [] for i in I]
        big = [np.isfinite(self.nav.path_dist(np.full(len(c), a), np.repeat(c[len(c) // 2][None], len(c), 0), c)) for a, c in enumerate(self.cells)]; self.mid = np.stack([c[np.where(b, np.hypot(*c.T), 99.).argmin()] for c, b in zip(self.cells, big)]).astype(np.float32)  # the exact middle can be a pit or a wall

    def _sees(self, a, step=.4):
        """(cells, cells): is the straight line between them free"""
        from allen_bot.nav import CELL
        c, g, org = self.cells[a], self.nav.grids[a], self.nav.origins[a]; n = len(c); out = np.ones((n, n), bool); far = np.hypot(*(c[:, None] - c[None]).transpose(2, 0, 1)).max()
        for t in np.linspace(0, 1, int(far / step)):
            ij = np.floor((c[:, None] * (1 - t) + c[None] * t - org) / CELL).astype(int); out &= g[ij[..., 0].clip(0, g.shape[0] - 1), ij[..., 1].clip(0, g.shape[1] - 1)]
        return out

    def back(self, a, p, u):
        """(M, 2) points, (M, 2) directions -> is there water within 3.3 that way (a clash throws you 3 to 3.5)"""
        from allen_bot.nav import _inside_shape
        w = np.zeros(len(p), bool)
        for b in (.5, 1.5, 2.5, 3.3):
            for h in self.wet[a]: w |= _inside_shape(p[:, 0] + b * u[:, 0], p[:, 1] + b * u[:, 1], h.get("shape", h))
        return w

    def now(self):
        """-> arena, me, enemy, my nearest disc, is there one"""
        o = self.d.o.numpy(); a = np.asarray(self.d.env.get_arena_indices()); wh = self.size[a]; me = o[:, :2] * wh * .5; q = o[:, D:D + 12 * W].reshape(len(o), 12, W)
        r = q[..., :2] * wh[:, None]; g = np.where((q[..., 6] > .5) & (q[..., 7] > .9), np.hypot(r[..., 0], r[..., 1]), 99.); k = g.argmin(1); i = np.arange(len(o))
        return a, me, me + o[:, O:O + 2] * wh, me + r[i, k], g[i, k] < 90

    def pick(self):
        """-> (N, places, 2) where to, (N, places) is there such a place now"""
        a, me, foe, disc, has = self.now(); N = len(a); armed = self.d.o[:, 6].numpy() > .5; to, ok = np.zeros((N, len(PLACES), 2), np.float32), np.zeros((N, len(PLACES)), bool); ok[:, 0] = True
        for e in range(N):
            c = self.cells[a[e]]; full = np.full(len(c), a[e]); mine = self.nav.path_dist(full, np.repeat(me[e:e + 1], len(c), 0), c); his = self.nav.path_dist(full, np.repeat(foe[e:e + 1], len(c), 0), c)
            fc = np.hypot(*(c - foe[e]).T); see = self.sees[a[e]][fc.argmin()]; close = lambda m: np.where(m, mine, np.inf)
            sw = self.switch[a[e]]; ds = self.nav.path_dist(np.full(len(sw), a[e]), np.repeat(me[e:e + 1], len(sw), 0), sw) if len(sw) else np.array([np.inf])
            v = foe[e] - c; u = v / np.maximum(np.hypot(*v.T), 1e-5)[:, None]; w = self.wet[a[e]]; reach = (mine < 8) & see & (fc > 1.5); here = mine.argmin()
            push = self.back(a[e], np.repeat(foe[e:e + 1], len(c), 0), u) & reach & (fc < 5) if w else np.zeros(len(c), bool); behind = self.back(a[e], c, -u) if w else np.zeros(len(c), bool)
            for p, score, t in (("push him to water", close(push), c), ("no water behind me", close(~behind & reach & bool(behind[here])), c), ("cover", close(~see & (mine < 8) & see[mine.argmin()]), c), ("clear shot", close(see & (fc > 6) & (fc < 9) & (mine < 8) & (mine.min() < mine)), c), ("far from the enemy", np.where((mine < 7) & np.isfinite(his), -his, np.inf), c),
                                ("random place", np.where((mine > 2) & (mine < 8), self.rng.random(len(c)), np.inf), c), ("switch", np.where(ds < 10, ds, np.inf), sw)):
                k = PLACES.index(p); j = int(np.argmin(score)); ok[e, k] = np.isfinite(score[j]); to[e, k] = t[j] if ok[e, k] else 0
        for p, t, m in (("enemy", foe, np.ones(N, bool)), ("my disc", disc, has & ~armed), ("center", self.mid[a], self.nav.path_dist(a, me, self.mid[a]) < 60)): k = PLACES.index(p); to[:, k], ok[:, k] = t, m
        return to, ok

    def head(self, to):
        """-> which of the 16 walks of the menu starts the route there (N,), distance left (N,)"""
        a, me, foe, _, _ = self.now(); N = len(a); p = me[:, None] + 1.2 * HEAD[None]; A = np.repeat(a, 16); M = np.repeat(me, 16, 0); left = self.nav.path_dist(a, me, to); air = np.hypot(*(to - me).T)
        step = self.nav.path_dist(A, M, p.reshape(-1, 2)).reshape(N, 16); rest = self.nav.path_dist(A, p.reshape(-1, 2), np.repeat(to, 16, 0)).reshape(N, 16); aim = np.arctan2(*(to - me).T[::-1])
        turn = np.abs(np.angle(np.exp(1j * (np.arange(16) * np.pi / 8 - aim[:, None])))); h = np.where(step > 2.3, 99., rest + .25 * turn).argmin(1)  # among equally good ones the straightest
        h = np.where((air < 1.6) | (left < 1.6), np.round(aim / (np.pi / 8)).astype(int) % 16, h); foe_a = np.arctan2(*(foe - me).T[::-1]); return np.round(h - foe_a / (np.pi / 8)).astype(int) % 16, air


def go(d, pl, L, k, to, ok, seed):
    """-> rating 0..1 (N,), got there (N,)"""
    torch.manual_seed(seed); d.env.pool.rng = np.random.default_rng(seed + 5); N = d.N; end = np.where(ok, np.nan, 0.); on = ok & (k > 0); there = np.zeros(N, bool); to = to.copy(); name = PLACES[k]
    for t in range(RATED):
        f = np.full(N, OWN)
        if t < WALKED and on.any():
            if name in ("enemy", "my disc"):
                _, _, foe, disc, has = pl.now(); to = foe if name == "enemy" else np.where(has[:, None], disc, to)
                if name == "my disc": got = on & (d.o[:, 6].numpy() > .5); there |= got; on &= ~got & has
            h, air = pl.head(to); near = on & (air < (1.6 if name == "switch" else .8)); there |= near
            own = np.array([int(torch.multinomial(torch.softmax(L[0][e], -1), 1)) if on[e] else 0 for e in range(N)]); walks = np.isin(KIND[own], (WALK, STAND)); f[on] = np.where(walks, h, own)[on]
            if name == "switch":
                me, foe = pl.now()[1:3]; w = np.round((np.arctan2(*(to - me).T[::-1]) - np.arctan2(*(foe - me).T[::-1])) / (np.pi / 4)).astype(int) % 8; f[near] = SLASH0 + w[near]
            if name != "enemy": on &= ~near
        for e, w in d.step(L, f):
            if np.isnan(end[e]): end[e] = w; on[e] = False
        if not np.isnan(end).any(): break
        L = d.think()
    return np.where(np.isnan(end), (d.rate() + 1) / 2, end), there


def collect(out, net, scorer, opp, seed, secs, N=64):
    from allen_bot.movescore import sees
    d = Duels(net, scorer, opp, N, seed); pl = Places(d, seed); t0 = time.time(); R = {k: [] for k in ("x", "h", "win", "there", "ok", "left", "armed", "arena", "env", "k", "over")}; n = 0
    while time.time() - t0 < secs:
        for _ in range(50): d.step(d.think())
        L = d.think(); live = d.env.alive[:, 0] & (d.o[:, O + 4].numpy() > .5); to, ok = pl.pick(); ok &= live[:, None]; ok[:, [k for k in range(len(PLACES)) if k not in USE]] = False; x, h = sees(d.o).numpy(), d.hid["h"].numpy().copy(); a, me = pl.now()[:2]; win, there = np.full((N, len(PLACES), TRIES), np.nan), np.zeros((N, len(PLACES), TRIES))
        for k in USE:
            for r in range(TRIES):
                rd, wr = os.pipe(); pid = os.fork()
                if not pid:
                    try:
                        os.close(rd); os.write(wr, np.stack(go(d, pl, L, k, to[:, k], ok[:, k], 100000 * seed + 100 * n + 10 * r + k)).astype(np.float64).tobytes()); os._exit(0)
                    finally: os._exit(1)
                os.close(wr); b = b""
                while c := os.read(rd, 65536): b += c
                os.close(rd); assert os.waitpid(pid, 0)[1] == 0 and len(b) == 16 * N, "a copy failed"; v = np.frombuffer(b).reshape(2, N); win[ok[:, k], k, r] = v[0][ok[:, k]]; there[:, k, r] = v[1]
        n += 1; left = np.stack([self_left(pl, a, me, to[:, k]) for k in range(len(PLACES))], 1)
        for k, v in (("x", x), ("h", h), ("win", win), ("there", there), ("ok", ok), ("left", left), ("armed", d.o[:, 6].numpy() > .5), ("arena", a), ("env", np.arange(N)), ("k", np.full(N, n)), ("over", np.isin(win[:, 0], (0., .5, 1.)).mean(1))): R[k].append(v[live].astype(np.float32))
        np.savez(out + ".tmp.npz", **{k: np.concatenate(v) for k, v in R.items()}); os.replace(out + ".tmp.npz", out)
    print(f"rated after {RATED}, {len(USE)} places, {np.mean(np.concatenate(R['over'])):.0%} of own rounds played out | {opp[-26:]} seed {seed}: {sum(map(len, R['k']))} moments, {time.time() - t0:.0f} s", flush=True)


def self_left(pl, a, me, to): return np.minimum(pl.nav.path_dist(a, me, to), 99)


def show(files):
    ds = [np.load(f) for f in files]; w, th, ok, left, armed = (np.concatenate([x[k] for x in ds]) for k in ("win", "there", "ok", "left", "armed")); ok = ok > .5; armed = armed > .5; ci = lambda v: 1.96 * v.std(ddof=1) / len(v) ** .5
    for name, m in (("all", armed >= 0), ("has his disc", armed), ("unarmed", ~armed)):
        print(f"{name}: {m.sum()} moments, own play {np.nanmean(w[m, 0]):.3f} (0 = dies, 1 = kills)")
        for k in range(1, len(PLACES)):
            u = m & ok[:, k]
            if u.sum() > 20: g = w[u, k].mean(1) - w[u, 0].mean(1); print(f"   {PLACES[k]}: {u.sum()} moments, {g.mean():+.3f} +- {ci(g):.3f}, got there {th[u, k].mean():.0%}, route {np.median(left[u, k]):.1f}")
        halves = []; ctrl = []
        for A, B in (([0, 2], [1, 3]), ([1, 3], [0, 2])):
            p, q = np.where(ok, w[:, :, A].mean(2), -1)[m], w[:, :, B].mean(2)[m]; i = np.arange(len(p)); b = 1 + p[:, 1:].argmax(1); halves.append((q[i, b] - q[:, 0], p[i, b] - p[:, 0], b))
        g, s, b = (np.concatenate(x) for x in zip(*halves)); e = lambda v: ci(v) * 2 ** .5 if len(v) > 5 else np.nan; z = s > .15
        print(f"   best place by half of the tries, checked with the other half: {g.mean():+.3f} +- {e(g):.3f} over own play; where it promises .15 more ({z.mean():.0%} of the moments): {g[z].mean():+.3f} +- {e(g[z]):.3f}, by place " + ", ".join(f"{PLACES[k]} {((b == k) & z).sum() / z.sum():.0%} ({g[z & (b == k)].mean():+.2f})" for k in range(1, len(PLACES)) if (z & (b == k)).any()))
    for name, t in (("own play", w[:, 0]),): print("noise: the halves of", name, "agree %.2f" % np.corrcoef(t[:, ::2].mean(1), t[:, 1::2].mean(1))[0, 1])



def known(files):
    """Can a small net tell which place is best from what the bot sees? Taught on the short ratings (75 ticks), tried on an opponent it was never taught on (his files are all left out),
    and there also on the rounds played to the end. The random place is left out: nothing in the inputs says where it is."""
    from torch import nn
    torch.set_num_threads(4); D = [dict(np.load(f)) for f in files]; who = np.concatenate([np.full(len(d["k"]), int(re.search(r"(\d+)\.npz", f)[1])) for f, d in zip(files, D)]); who = np.array([OPP.get(w, w) for w in who]); long = np.concatenate([np.full(len(d["k"]), "over" in d) for d in D])
    K = [k for k in range(1, len(PLACES)) if PLACES[k] != "random place"]; pad = lambda v, x: np.concatenate([v, np.full((len(v), len(PLACES) - v.shape[1], *v.shape[2:]), x, v.dtype)], 1)
    w, ok, left = (np.concatenate([pad(d[n], x) for d in D]) for n, x in (("win", np.nan), ("ok", 0), ("left", 99))); ok = (ok > .5) & np.isfinite(w[:, :, 0]); X = np.concatenate([np.concatenate([d["x"], d["h"], np.eye(6)[d["arena"].astype(int) % 6]], 1) for d in D]); X = np.concatenate([X, ok[:, K], np.minimum(left[:, K], 30) / 10], 1).astype(np.float32)
    y = (w.mean(2) - w[:, :1].mean(2))[:, K]; ok = ok[:, K]; y = np.where(ok, y, 0).astype(np.float32); P = np.zeros_like(y); ci = lambda v: 1.96 * v.std(ddof=1) / max(len(v), 2) ** .5 if len(v) > 5 else np.nan
    for o in np.unique(who):
        te, tr = who == o, np.nonzero((who != o) & ~long)[0]; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-2; Z, Y, M = torch.from_numpy(((X - mu) / sd).clip(-5, 5)), torch.from_numpy(y), torch.from_numpy(ok.astype(np.float32)); rest = np.unique(who[tr])
        for seed in range(6):
            torch.manual_seed(seed); va = torch.from_numpy(tr[who[tr] == rest[seed % len(rest)]]); t = tr[who[tr] != rest[seed % len(rest)]]; q = nn.Sequential(nn.Dropout(.2), nn.Linear(X.shape[1], 96), nn.ReLU(), nn.Dropout(.3), nn.Linear(96, len(K))); opt = torch.optim.AdamW(q.parameters(), 5e-4, weight_decay=.1); top, bad = (9., None), 0
            loss = lambda i: (((q(Z[i]) - Y[i]) ** 2) * M[i]).sum() / M[i].sum()
            for ep in range(40):
                q.train(); pe = torch.from_numpy(np.random.default_rng(100 * seed + ep).permutation(t))
                for j in range(0, len(pe), 128): opt.zero_grad(); loss(pe[j:j + 128]).backward(); opt.step()
                q.eval()
                with torch.no_grad(): l = float(loss(va))
                if l < top[0]: top, bad = (l, {k: v.clone() for k, v in q.state_dict().items()}), 0
                elif (bad := bad + 1) > 6: break
            q.load_state_dict(top[1]); q.eval()
            with torch.no_grad(): P[te] += q(Z[torch.from_numpy(np.nonzero(te)[0])]).numpy() / 6
    P = np.where(ok, P, -9); b, i = P.argmax(1), np.arange(len(P)); g, s = y[i, b], P[i, b]
    for name, m in (("short ratings", ~long), ("played to the end", long)):
        if not m.any(): continue
        print(f"{name}: {m.sum()} moments; guess and truth over all places: correlation {np.corrcoef(P[m][ok[m]], y[m][ok[m]])[0, 1]:.2f}"); r = np.argsort(-s[m])
        for z in (.05, .1, .2, .4, 1.): u = np.nonzero(m)[0][r[:int(z * len(r))]]; print(f"   walks to the guessed best place in the surest {z:.0%}: {g[u].mean():+.3f} +- {ci(g[u]):.3f} each")
        u = m & (s > 0); print(f"   whenever the guess is above 0 ({u.sum() / m.sum():.0%}): {g[u].mean():+.3f} +- {ci(g[u]):.3f}; by opponent " + ", ".join(f"{o}: {g[u & (who == o)].mean():+.2f}" for o in np.unique(who[u])))


if __name__ == "__main__":
    a = sys.argv[1:]
    show(a[1:]) if a[0] == "show" else known(a[1:]) if a[0] == "known" else collect(*a[1:5], int(a[5]), float(a[6]))
