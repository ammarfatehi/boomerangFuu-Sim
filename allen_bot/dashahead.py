"""D175 (Allen: "a scripted prediction for where the bot will end up when dashing now in a certain direction"): the dash player of D148 (dashpath.py:
walls, water, gates, whoever is in the way), asked before the dash instead of during it, for the 8 dashes of the menu.
  python -m allen_bot.dashahead NET.pt SCORER.pt.moment OPP SEED MOMENTS     what it says against what the simulator does (BFU_SERIAL=1)"""
from __future__ import annotations

import os
import sys

import numpy as np

from allen_bot.dashpath import DASH_DUR_S, _run
from allen_bot.physics import ACTOR_SPEED_LIMIT, DASH_FORCE, DT

TICKS = 30
KICK = 1.5 * ACTOR_SPEED_LIMIT - DASH_FORCE * DT  # a dash starts with 1.5 speed limits on top (Actor.cs:2164); its force only comes from the next tick on, and _run adds it at once
TURN = np.arange(8) * np.pi / 4


def catch_call(fe):
    """Keep what the feature maker hands to its dash player each look: it holds everything needed here."""
    d = fe.fix.dashes; was = d.update; box = {}
    def update(*a): box["a"] = [np.array(x) if isinstance(x, np.ndarray) else x for x in a]; return was(*a)
    d.update = update; box["d"] = d; return box


def ahead(box, rows, toward, he_dashes=False, walk=7.0):
    """rows (R,), toward (R, 2) unit vector to the nearest enemy. he_dashes: what if they dash at me in the same moment.
    -> path of everybody (R, 8, 6, TICKS + 1, 2), who falls (R, 8, 6), stunned at some point (R, 8, 6), I met a wall (R, 8), I stopped at the shore (R, 8)"""
    pos, vel, face, dash, here, stun, me, walls, a_idx = box["a"]; d = box["d"]; R = len(rows); w = np.repeat(rows, 8); i = np.arange(len(w)); m = me[w]
    c, s = np.tile(np.cos(TURN), R), np.tile(np.sin(TURN), R); t = np.repeat(toward, 8, 0); u = np.stack([t[:, 0] * c - t[:, 1] * s, t[:, 1] * c + t[:, 0] * s], -1).astype(np.float32)
    p, v, f, da, tm = pos[w].astype(np.float32), vel[w].astype(np.float32), face[w].astype(np.float32), (dash & here)[w], d.timer[w].copy()
    f /= np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-6)
    p[i, m] += u * walk * DT; v[i, m] = u * (walk + KICK); f[i, m], da[i, m], tm[i, m] = u, True, 0.0
    if he_dashes:
        g = np.linalg.norm(p - p[i, m][:, None], axis=-1) + 1e3 * ~here[w]; g[i, m] = 1e3; k = g.argmin(1); b = p[i, m] - p[i, k]; b /= np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-6)
        p[i, k] += b * walk * DT; v[i, k], f[i, k], da[i, k], tm[i, k] = b * (walk + KICK), b, True, 0.0
    args = [p, v, f, da, tm, here[w], stun[w] & here[w], d.push[w], d.push_dir[w], d.push_t[w], d.push_dur[w], p[i, m]]
    out, kept = _run(*args, None, walls, w, keep=TICKS, last_tick=TICKS - 1); path, stunned = kept[8].copy(), kept[6].copy(); shore = np.zeros(len(w), bool); wall = out[4].copy(); fell = np.zeros(path.shape[:2], bool)
    if hasattr(walls, "over_hazard"):
        wet = walls.has_hazard[walls.ai[w]]; e = out[0]; a, j = np.nonzero(wet[:, None] & da)
        bad = np.zeros(da.shape, bool); bad[a, j] = walls.over_hazard(w[a], e[a, j]) | walls.over_hazard(w[a], p[a, j] + .85 * (e[a, j] - p[a, j])); r = np.nonzero(bad.any(1))[0]
        if r.size:
            o2, k2 = _run(*(z[r] for z in args), bad[r], walls, w[r], keep=TICKS, last_tick=TICKS - 1); path[r], stunned[r], wall[r] = k2[8], k2[6], o2[4]; shore[r] = bad[r, m[r]]
        a, j = np.nonzero(wet[:, None] & here[w])
        for k in range(14, TICKS + 1, 2): fell[a, j] |= walls.over_hazard(w[a], path[a, j, k])
    return path.reshape(R, 8, *path.shape[1:]), fell.reshape(R, 8, 6), stunned.reshape(R, 8, 6), wall[i, m].reshape(R, 8), shore.reshape(R, 8)


def main(net, scorer, opp, seed, moments, N=96):
    import torch
    from allen_bot.features import OPP_SLICE_START as O
    from allen_bot.trymoves import Duels
    d = Duels(net, scorer, opp, N, seed); box = catch_call(d.env.fe); wh = np.stack([np.asarray(i["size"], np.float32) for i in d.env.arena_infos]); rec = []; import time; spent = 0.
    LOOK = 8
    def where(o, w): return np.concatenate([o[:, :2] * w * .5, o[:, 11:13]], -1)
    for n in range(moments):
        for _ in range(23): d.step(d.think())
        L = [x.detach() for x in d.think()]; o = d.o.numpy(); a = np.asarray(d.env.get_arena_indices()); w = wh[a]; ok = np.nonzero(d.env.alive[:, 0] & (o[:, O + 4] > .5) & (L[0].numpy()[:, 17] > -1e6))[0]
        if not len(ok): continue
        g = o[:, O:O + 2] * w; dist = np.hypot(*g.T); t0 = time.time(); pos0 = box['a'][0][ok, box['a'][6][ok]].copy(); path, fell, stun, wall, shore = ahead(box, ok, (g / np.maximum(dist, 1e-5)[:, None])[ok]); spent += time.time() - t0; me = box["a"][6][ok]; r = np.arange(len(ok)); c = np.asarray(d.env.arena_centers)[a][ok] if hasattr(d.env, "arena_centers") else 0
        for k in range(8):
            rd, wr = os.pipe(); pid = os.fork()
            if not pid:
                try:
                    os.close(rd); torch.manual_seed(n * 100 + k); f = np.full(N, 17 + k); dead = np.zeros(N, bool); got = np.zeros((N, 7), np.float32); st = np.zeros(N, bool); fl = np.zeros(N, bool)
                    for t in range(15):
                        d.step(L, f); L = [x.detach() for x in d.think()]; f = np.full(N, 16 if t < 7 else -1); q = where(d.o.numpy(), w); dead |= d.env.ended | ~d.env.alive[:, 0]; st |= (q[:, 2] > .5) & ~dead; fl |= (q[:, 3] > .5) & ~dead
                        if t == LOOK - 1: got[:, :2], got[:, 2] = q[:, :2], dead
                        if t == 13: got[:, 5:7] = q[:, :2]
                    got[:, 3], got[:, 4] = st, fl; os.write(wr, got.tobytes()); os._exit(0)
                finally: os._exit(1)
            os.close(wr); b = b""
            while x := os.read(rd, 65536): b += x
            os.close(rd); assert os.waitpid(pid, 0)[1] == 0; got = np.frombuffer(b, np.float32).reshape(N, 7)[ok]; mine = path[r, k, me]; start = o[ok, :2] * w[ok] * .5; off = pos0 - start
            rec.append(np.column_stack([a[ok], dist[ok], np.full(len(ok), k), got, *[np.hypot(*(mine[:, j] - off - got[:, :2]).T) for j in (13, 14, 15)], np.hypot(*(got[:, :2] - start).T), wall[:, k], shore[:, k], fell[r, k, me], stun[r, k, me], np.hypot(*(mine[:, 15] - off - start).T)]))
    x = np.concatenate(rec); x = x[x[:, 5] < .5]; print(f"{len(x)} dashes that were not cut short; {1000 * spent / moments:.0f} ms for all 8 directions of {N} matches")
    e = x[:, 10:13]; j = np.median(e, 0).argmin(); err = e[:, j]; hit = x[:, 6] > .5; fixed = np.abs(x[:, 13] - np.median(x[~hit, 13])); print("tick", 13 + j, "fits best; medians", np.round(np.median(e, 0), 2))
    clean = np.abs(x[:, 13] - np.percentile(x[~hit, 13], 75)) < .6
    for name, m in (("all", hit >= 0), ("nothing in the way", clean & ~hit), ("shorter than usual, no hit (wall, shore, body)", ~clean & ~hit), ("it says wall", x[:, 14] > .5), ("it says stop at the shore", x[:, 15] > .5), ("a hit or clash happened", hit)):
        if m.sum() > 5: print(f"   {name}: {m.sum()}, within 1 unit {(err[m] < 1).mean():.0%}, median {np.median(err[m]):.2f} | length only, always the same: within 1 {(fixed[m] < 1).mean():.0%}")
    for name, p, q in (("fall", x[:, 16] > .5, x[:, 7] > .5),): print(f"   {name}: said {p.sum()}, happened {q.sum()}, both {(p & q).sum()}")


if __name__ == "__main__":
    a = sys.argv[1:]; main(*a[:3], int(a[3]), int(a[4]))
