"""D175 (Allen: "a scripted prediction for where the bot will end up when dashing now in a certain direction"): the dash player of D148 (dashpath.py:
walls, water, gates, whoever is in the way), asked before the dash instead of during it, for the 8 dashes of the menu.
  python -m allen_bot.dashahead NET.pt SCORER.pt.moment OPP SEED MOMENTS     what it says against what the simulator does (BFU_SERIAL=1)"""
from __future__ import annotations

import os
import sys

import numpy as np

from allen_bot.dashpath import DASH_DUR_S, DM, _run
from allen_bot.recall import DASH_W
from allen_bot.rustcore import core
from allen_bot.physics import ACTOR_SPEED_LIMIT, DASH_FORCE, DT

TICKS = 30
KICK = 1.5 * ACTOR_SPEED_LIMIT - DASH_FORCE * DT  # a dash starts with 1.5 speed limits on top (Actor.cs:2164); its force only comes from the next tick on, and _run adds it at once
TURN = np.arange(8) * np.pi / 4


def catch_call(fe):
    """Keep what the feature maker hands to its dash player each look: it holds everything needed here."""
    fe.fast = None  # the numpy inputs: the ones in Rust don't call this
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


# ---- the same question answered quickly, for training: one cast along the dash, one along the wall it meets ----
WALK, LOOKS = 7.0, 15  # ticks after the kick at which we say where he is
SAFE_AT = tuple(x / 1.7556 + WALK * 0.8 * DM ** 12 for x in (9.45, 11.06))  # Actor.IsDashSafeFromPosition: there the floor has to be


def _table():
    """Way gone after k ticks of a free dash."""
    v, s, out = WALK + 1.5 * ACTOR_SPEED_LIMIT, 0.0, [0.0]
    for k in range(TICKS):
        f = DASH_FORCE * DT * np.cos(0.5 * np.pi * min(k * DT / DASH_DUR_S, 1.0)) if 0 < k * DT < DASH_DUR_S - 1e-6 else 0.0
        v = min((v + f) * DM, 2.0 * ACTOR_SPEED_LIMIT)
        s += v * DT; out.append(s)
    return np.array(out, np.float32)


WAY = _table()
FAR = float(WAY[LOOKS])
GLIDE = float((WAY[LOOKS + 4] - WAY[LOOKS]) / (WAY[LOOKS] - WAY[LOOKS - 1]))  # he slides on a little, and lives if that takes him ashore
ON_IT = np.linspace(0.0, FAR, 13, dtype=np.float32)
BACK = np.arange(0.5, 4.01, 0.5, dtype=np.float32)  # a clash throws you 3 to 3.5


def _slide(walls, w, p, u, far):
    """Straight on, then along the first wall -> (where he meets it (K, 2), way until then, direction after (K, 2), way after, met a wall)"""
    h, d, nx, ny, _ = walls.cast(w, p[:, 0], p[:, 1], u[:, 0], u[:, 1], np.full(len(w), far, np.float32), 0.5)
    d = np.where(h, np.clip(d, 0.0, far), far).astype(np.float32); at = p + u * d[:, None]; n = np.stack([nx, ny], -1)
    t = u - n * (u * n).sum(-1, keepdims=True); m = np.linalg.norm(t, axis=-1); rest = np.where(h, (far - d) * m, 0.0).astype(np.float32); t = np.where(h[:, None], t / np.maximum(m, 1e-6)[:, None], u).astype(np.float32)
    i = np.nonzero(rest > 0.05)[0]
    if i.size:
        h2, d2, *_ = walls.cast(w[i], at[i, 0] + n[i, 0] * .01, at[i, 1] + n[i, 1] * .01, t[i, 0], t[i, 1], rest[i], 0.49); rest[i] = np.where(h2, np.clip(d2, 0.0, rest[i]), rest[i])
    return at, d, t, rest, h


CHUNK = 5  # ticks between two looks at the walls
FORCE = np.array([DASH_FORCE * DT * np.cos(0.5 * np.pi * min(k * DT / DASH_DUR_S, 1.0)) if 0 < k * DT < DASH_DUR_S - 1e-6 else 0.0 for k in range(TICKS)], np.float32)


def _along_walls(walls, w, p, u):
    """Dashes that meet a wall, a few ticks at a time (the push keeps going his way, so past the end of a wall he turns back into it).
    -> where he is after each tick (K, SAFE_TICKS + 1, 2)"""
    at, v, out = p.copy(), u * (WALK + 1.5 * ACTOR_SPEED_LIMIT), [p.copy()]
    for a in range(0, LOOKS, CHUNK):
        ks = range(a, min(a + CHUNK, LOOKS)); mv, start, share = np.zeros_like(p), at.copy(), [0.0]
        for k in ks:
            v = (v + u * FORCE[k]) * DM; mv += v * DT; share.append(1.0)
        for _ in range(2):
            n_ = np.linalg.norm(mv, axis=-1); q = mv / np.maximum(n_, 1e-6)[:, None]
            h, d, nx, ny, _ = walls.cast(w, at[:, 0], at[:, 1], q[:, 0], q[:, 1], n_, 0.5); d = np.where(h, np.maximum(d - 0.006, 0.0), n_).astype(np.float32); at = at + q * d[:, None]; n = np.stack([nx, ny], -1) * h[:, None]
            left = q * (n_ - d)[:, None]; mv = left - n * np.minimum((left * n).sum(-1, keepdims=True), 0.0); v = v - n * np.minimum((v * n).sum(-1, keepdims=True), 0.0)
        out += [start + (at - start) * ((i + 1) / len(ks)) for i in range(len(ks))]
    return np.stack(out, 1).astype(np.float32)


def reach(walls, rows, p, u):
    """How far a dash from p along u (R, 2) gets: walls, and the shore where he would land in water. A cheap one, for the places (D204)."""
    p, u = p.astype(np.float32), u.astype(np.float32); fast = getattr(walls, "fast", None)
    if fast is not None and hasattr(core(), "allen_reach") and os.environ.get("ALLEN_FAST_WAYS") != "0": return fast.reach(rows, p, u, ON_IT.tolist())  # Speed 22: the same in Rust (allen_ways.rs)
    at, d, t, rest, _ = _slide(walls, rows, p, u, np.full(len(rows), FAR, np.float32)); end = at + t * rest[:, None]
    i = np.nonzero(walls.has_hazard[walls.ai[rows]])[0]; i = i[walls.over_hazard(rows[i], end[i])] if i.size else i
    if i.size:
        s = ON_IT[None]; x = p[i][:, None] + u[i][:, None] * np.minimum(s, d[i, None])[..., None] + t[i][:, None] * np.clip(s - d[i, None], 0.0, rest[i, None])[..., None]
        wet = walls.over_hazard(np.repeat(rows[i], 13), x.reshape(-1, 2)).reshape(-1, 13); end[i] = x[np.arange(len(i)), np.maximum(wet.argmax(1) - 1, 0)]
    return np.linalg.norm(end - p, axis=-1)


def water_behind(walls, rows, me, foe):
    """If we clash halfway between us: how far behind me, and behind him, the water is, 0 .. 1 (1 = none before a wall or within 4). (R, 2)"""
    g = foe - me; to = (g / np.maximum(np.linalg.norm(g, axis=-1), 1e-5)[:, None]).astype(np.float32); mid = 0.5 * (me + foe); n, out = len(BACK), np.ones((len(rows), 2), np.float32)
    for j, side in enumerate((-to, to)):
        start = (mid + 0.5 * side).astype(np.float32); h, far, *_ = walls.cast(rows, start[:, 0], start[:, 1], side[:, 0], side[:, 1], np.full(len(rows), 4.0, np.float32), 0.45); far = np.where(h, far, 4.0)
        pts = (start[:, None] + side[:, None] * BACK[None, :, None]).reshape(-1, 2); over = walls.over_hazard(np.repeat(rows, n), pts.astype(np.float32)).reshape(-1, n) & (BACK[None] <= far[:, None])
        out[:, j] = np.where(over.any(1), BACK[over.argmax(1)] / 4.0 - 0.125, 1.0)
    return out


def paths(walls, rows, me, foe, there):
    """Only the way of each of the 8 dashes: where he is after each tick (R * 8, LOOKS + 1, 2), and does he end in the water (R * 8,)."""
    return quick(walls, rows, me, foe, there, only_way=True)


def quick(walls, rows, me, foe, there, only_way=False):
    """walls: LiveMap. rows (R,) of it, me, foe (R, 2), there (R,): is there an enemy.
    -> 8 directions x (how far it gets, stops at the shore, meets a wall, meets the enemy, ends in the water), then: if we clash halfway between us,
    how far behind me and behind him the water is (1 = none within reach). (R, DASH_W); and where each dash ends (R, 8, 2)"""
    R = len(rows); g = foe - me; dist = np.linalg.norm(g, axis=-1); to = np.where((there & (dist > 1e-5))[:, None], g / np.maximum(dist, 1e-5)[:, None], np.array([1.0, 0.0], np.float32)).astype(np.float32)
    c, s = np.tile(np.cos(TURN), R).astype(np.float32), np.tile(np.sin(TURN), R).astype(np.float32); t = np.repeat(to, 8, 0); u = np.stack([t[:, 0] * c - t[:, 1] * s, t[:, 1] * c + t[:, 0] * s], -1); w = np.repeat(rows, 8)
    p = (np.repeat(me, 8, 0) + u * WALK * DT).astype(np.float32); K = len(w); at, d, v, rest, wall = _slide(walls, w, p, u, SAFE_AT[1]); way = np.minimum(d + rest, FAR); wall &= d < FAR
    line = p[:, None] + u[:, None] * WAY[None, :LOOKS + 1, None]; q = np.nonzero(d < FAR)[0]
    if q.size: line[q] = _along_walls(walls, w[q], p[q], u[q])
    along = lambda i, x: np.where((x < d[i])[:, None], p[i] + u[i] * x[:, None], at[i] + v[i] * np.minimum(np.maximum(x - d[i], 0.0), rest[i])[:, None])
    shore, wet = np.zeros(K, bool), np.zeros(K, bool); hz = walls.has_hazard[walls.ai[w]]; i = np.nonzero(hz)[0]
    if i.size:
        bad = np.zeros(i.size, bool)
        for x in SAFE_AT + (0.5 * sum(SAFE_AT),): bad |= walls.over_hazard(w[i], along(i, np.full(i.size, x, np.float32)))
        i = i[bad]; open_ = np.ones(i.size, bool)
        for k in range(7, LOOKS):  # the brake works in the second half of a dash only
            q = i[open_]
            if q.size == 0: break
            a, b = line[q, k], line[q, k + 1]; stop = walls.about_to_fall(w[q], a, (b - a) / DT, DT); q = q[stop]
            line[q, k:] = line[q, k][:, None]; way[q], shore[q] = WAY[k], True; open_ &= ~np.isin(i, q)
        i = np.nonzero(hz)[0]; glide = (line[i, -1] - line[i, -2]) * (~shore[i])[:, None] * GLIDE; wet[i] = walls.over_hazard(w[i], line[i, -1]) & walls.over_hazard(w[i], line[i, -1] + glide)
    if only_way: return line, wet
    f = np.repeat(foe, 8, 0) - p; x = np.clip((f * u).sum(-1), 0.0, np.minimum(np.linalg.norm(line[:, -1] - p, axis=-1), d)); meets = np.repeat(there, 8) & (np.linalg.norm(f - u * x[:, None], axis=-1) < 1.0)
    end = line[:, -1]; way = np.linalg.norm(end - p, axis=-1); out = np.ones((R, DASH_W), np.float32); out[:, :40] = np.stack([way / FAR, shore, wall, meets, wet], -1).reshape(R, 40); i = np.nonzero(there & walls.has_hazard[walls.ai[rows]])[0]
    if i.size: out[i, 40:] = water_behind(walls, rows[i], me[i], foe[i])
    return out, end.reshape(R, 8, 2)


def inputs(walls, feat, obs, wh, center, alive):
    """The DASH_W inputs of every agent, from its other inputs feat (M, ..), obs (M, 269), arena size and centre (M, 2). Where the menu has no dash now, the 40
    about dashes are 0; where the water is behind us is always there. walls: LiveMap, synced to these agents. Training and match bot both call this."""
    from allen_bot.menu import DASH, open_kinds
    me_world, ready = center + feat[:, :2] * wh * 0.5, open_kinds(feat)[DASH]
    from allen_bot.aimbot import N_ENEMY, V2_ENEMY_OFF, V2_ENEMY_W
    M = len(obs); e = obs[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(M, N_ENEMY, V2_ENEMY_W)[:, 0]  # the nearest: the one the menu's angles are about
    foe = (me_world + e[:, :2] * wh).astype(np.float32); there = e[:, 4] > 0.5; out = np.zeros((M, DASH_W), np.float32); out[:, 40:] = 1.0; i = np.nonzero(ready & alive)[0]
    me_world = me_world.astype(np.float32)
    if i.size: out[i, :40] = quick(walls, i, me_world[i], foe[i], there[i])[0][:, :40]
    i = np.nonzero(alive & there & walls.has_hazard[walls.ai])[0]
    if i.size: out[i, 40:] = water_behind(walls, i, me_world[i], foe[i])
    return out


def main(net, scorer, opp, seed, moments, N=96):
    import torch
    from allen_bot.features import OPP_SLICE_START as O
    from allen_bot.trymoves import Duels
    d = Duels(net, scorer, opp, N, seed); box = catch_call(d.env.fe); wh = np.stack([np.asarray(i["size"], np.float32) for i in d.env.arena_infos]); rec = []; import time; spent = quickly = 0.
    LOOK = 8
    def where(o, w): return np.concatenate([o[:, :2] * w * .5, o[:, 11:13]], -1)
    for n in range(moments):
        for _ in range(23): d.step(d.think())
        L = [x.detach() for x in d.think()]; o = d.o.numpy(); a = np.asarray(d.env.get_arena_indices()); w = wh[a]; ok = np.nonzero(d.env.alive[:, 0] & (o[:, O + 4] > .5) & (L[0].numpy()[:, 17] > -1e6))[0]
        if not len(ok): continue
        g = o[:, O:O + 2] * w; dist = np.hypot(*g.T); t0 = time.time(); pos0 = box['a'][0][ok, box['a'][6][ok]].copy(); path, fell, stun, wall, shore = ahead(box, ok, (g / np.maximum(dist, 1e-5)[:, None])[ok]); spent += time.time() - t0; me = box["a"][6][ok]; pre0 = time.time(); fast, fend = quick(box['a'][7], ok, pos0, pos0 + g[ok].astype(np.float32), np.ones(len(ok), bool)); quickly += time.time() - pre0; r = np.arange(len(ok)); c = np.asarray(d.env.arena_centers)[a][ok] if hasattr(d.env, "arena_centers") else 0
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
            rec.append(np.column_stack([a[ok], dist[ok], np.full(len(ok), k), got, *[np.hypot(*(mine[:, j] - off - got[:, :2]).T) for j in (13, 14, 15)], np.hypot(*(got[:, :2] - start).T), wall[:, k], shore[:, k], fell[r, k, me], stun[r, k, me], np.hypot(*(mine[:, 15] - off - start).T), np.hypot(*(fend[:, k] - off - start - (got[:, :2] - start)).T), *fast[:, 5 * k:5 * k + 5].T]))
    x = np.concatenate(rec); x = x[x[:, 5] < .5]; print(f"{len(x)} dashes that were not cut short; {1000 * spent / moments:.0f} ms for all 8 directions of {N} matches")
    e = x[:, 10:13]; j = np.median(e, 0).argmin(); err = e[:, j]; hit = x[:, 6] > .5; fixed = np.abs(x[:, 13] - np.median(x[~hit, 13])); print("tick", 13 + j, "fits best; medians", np.round(np.median(e, 0), 2), f"; quick: {1000 * quickly / moments:.1f} ms"); qe = x[:, 19]; Q = x[:, 20:25] > .5
    clean = np.abs(x[:, 13] - np.percentile(x[~hit, 13], 75)) < .6
    for name, m in (("all", hit >= 0), ("nothing in the way", clean & ~hit), ("shorter than usual, no hit (wall, shore, body)", ~clean & ~hit), ("it says wall", x[:, 14] > .5), ("it says stop at the shore", x[:, 15] > .5), ("a hit or clash happened", hit)):
        if m.sum() > 5: print(f"   {name}: {m.sum()}, within 1 unit {(err[m] < 1).mean():.0%}, median {np.median(err[m]):.2f} | quick {(qe[m] < 1).mean():.0%} | length only, always the same: within 1 {(fixed[m] < 1).mean():.0%}")
    for name, p, q in (("fall", x[:, 16] > .5, x[:, 7] > .5), ("fall, quick", Q[:, 4], x[:, 7] > .5), ("fall without a hit, quick", Q[:, 4] & ~hit, (x[:, 7] > .5) & ~hit), ("shore, quick against slow", Q[:, 1], x[:, 15] > .5), ("wall, quick against slow", Q[:, 2], x[:, 14] > .5)): print(f"   {name}: said {p.sum()}, happened {q.sum()}, both {(p & q).sum()}")


if __name__ == "__main__":
    a = sys.argv[1:]; main(*a[:3], int(a[3]), int(a[4]))
