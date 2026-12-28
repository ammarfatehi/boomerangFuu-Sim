"""D204 (Allen): the dodge spot. X = where the enemy ends if he dashes, walls and shore counted; round it the circle from which a slash is sure;
the spot = the point of that circle nearest to me that is not in the path of the dash.

Two of them: X1 = he dashes the way he faces (or is dashing, or has just dashed: then X1 is where he ends), X2 = he turns and dashes straight at me.
A spot is only there when I can WALK to it, without being run over, before he can move again. With each: the clock = seconds until he can move
(from now while he is in a dash or stuck after one; for a dash he has not begun, all of it)."""
from __future__ import annotations

import numpy as np

from allen_bot.dashahead import FAR, LOOKS, WAY, _slide
from allen_bot.physics import DT

LOCK_S = 0.55  # from the start of a dash until he can walk, turn or dash again
KILL = 2.5  # a slash from here is sure (2.75, less a little for where X really is)
BESIDE, TOUCH = 1.2, 1.05  # so far from his path I stand; closer than this on the way and he has hit me
WALK_V, LAG, SLASH_S = 7.0, 1 / 11, 0.1  # units a second; seconds to get up to speed; the slash has to start this long before he can move
REACT = 2  # ticks until I am moving
RING = np.concatenate([r * np.stack([np.cos(a), np.sin(a)], -1) for r in (KILL, 1.7) for a in [np.arange(24) * np.pi / 12]]).astype(np.float32)
TRY = 4  # the nearest ones are looked at closely
_K = np.arange(LOOKS + 1)


def ends(walls, rows, p, u, gone):
    """He dashes from p along u and has done `gone` ticks of it -> where he is 0 .. LOOKS ticks from now (R, LOOKS + 1, 2); the last is X. walls: LiveMap."""
    s = WAY[np.minimum(gone[:, None] + _K, LOOKS)] - WAY[np.minimum(gone, LOOKS)][:, None]
    at, d, t, rest, _ = _slide(walls, rows, p, u, np.maximum(s[:, -1], 1e-3))
    a = np.minimum(s, d[:, None])[..., None]; b = np.clip(s - d[:, None], 0.0, rest[:, None])[..., None]
    line = (p[:, None] + u[:, None] * a + t[:, None] * b).astype(np.float32); i = np.nonzero(walls.has_hazard[walls.ai[rows]])[0]
    if i.size:  # he stops at the shore, if there is no floor where he would land
        wet = walls.over_hazard(np.repeat(rows[i], LOOKS + 1), line[i].reshape(-1, 2)).reshape(-1, LOOKS + 1); q = wet[:, -1] & ~wet[:, 0]; i, k = i[q], wet[q].argmax(1) - 1
        line[i] = np.where((_K[None] > k[:, None])[..., None], line[i, k][:, None], line[i])
    return line


def spots(walls, rows, me, mine, foe, vel, face, dashing, cd, there):
    """rows (R,) of the LiveMap; me, mine (my speed), foe, vel, face (R, 2), dashing (R,); cd (R,): 1 as his dash begins .. 0 when he can dash again; there (R,): is there an enemy
    -> ok (R, 2), spot (R, 2, 2), clock (R, 2) in seconds, X (R, 2, 2)"""
    R = len(rows); ok, spot, clock, X = np.zeros((R, 2), bool), np.zeros((R, 2, 2), np.float32), np.zeros((R, 2), np.float32), np.zeros((R, 2, 2), np.float32)
    unit = lambda v: (v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)).astype(np.float32)
    busy = cd > 0.05; fast = np.linalg.norm(vel, axis=-1) > 5.0; way = unit(np.where((dashing & fast)[:, None], vel, face)); gone = np.where(busy, np.round((1.0 - cd) * LOCK_S / DT), 0).astype(np.int64)
    gone = np.where(busy & ~dashing, LOOKS, gone); left = np.where(busy, cd * LOCK_S, LOCK_S).astype(np.float32)
    for k, u in enumerate((way, unit(me - foe))):
        i = np.nonzero(there & (~busy if k else True) & (np.linalg.norm(me - foe, axis=-1) < FAR + KILL + LOCK_S * WALK_V))[0]
        if i.size == 0: continue
        line = ends(walls, rows[i], foe[i].astype(np.float32), u[i], gone[i]); x = line[:, -1]; X[i, k], clock[i, k] = x, left[i]
        c = np.concatenate([me[i][:, None], x[:, None] + RING[None]], 1).astype(np.float32); C = c.shape[1]  # where I am counts too: then I just stay
        far = np.linalg.norm(c - me[i][:, None], axis=-1); go = unit(c - me[i][:, None]); lag = LAG * np.clip(1.0 - (go * mine[i][:, None]).sum(-1) / WALK_V, 0.0, 1.5) * (far > .05)  # what I lose by not being at speed that way yet
        good = (far / WALK_V + lag + REACT * DT <= left[i][:, None] - SLASH_S) & (np.linalg.norm(c - x[:, None], axis=-1) <= KILL + .01)
        good &= np.linalg.norm(c[:, :, None] - line[:, None], axis=-1).min(-1) >= BESIDE - .01
        t = np.maximum(_K - REACT, 0) * DT; w_ = WALK_V * (t[None, None] - lag[..., None] * (1.0 - np.exp(-t / LAG))); at = me[i][:, None, None] + go[:, :, None] * np.clip(w_, 0.0, far[..., None])[..., None]
        good &= np.linalg.norm(at - line[:, None], axis=-1).min(-1) >= TOUCH
        n = np.argsort(np.where(good, far, 99.0), 1, kind="stable")[:, :TRY]; j = np.arange(len(i))[:, None]; q = np.nonzero(good[j, n].reshape(-1))[0]
        if q.size == 0: continue
        w = np.repeat(rows[i], TRY)[q]; g = np.repeat(np.arange(len(i)), TRY)[q]; e = c[j, n].reshape(-1, 2)[q]; o = me[i][g].astype(np.float32); f_, d_ = np.linalg.norm(e - o, axis=-1).astype(np.float32), unit(e - o)
        free = ~walls.cast(w, o[:, 0], o[:, 1], d_[:, 0], d_[:, 1], f_, 0.45)[0] | (f_ < .05); v = e - x[g]; l = np.linalg.norm(v, axis=-1).astype(np.float32); v = unit(v)
        free &= ~walls.cast(w, x[g][:, 0], x[g][:, 1], v[:, 0], v[:, 1], l, 0.1)[0]
        h = np.nonzero(free & walls.has_hazard[walls.ai[w]] & (f_ >= .05))[0]
        for s in (.33, .67, 1.0):
            if h.size: free[h] &= ~walls.over_hazard(w[h], o[h] + s * (e[h] - o[h]))
        yes = np.zeros(len(i) * TRY, bool); yes[q] = free; yes = yes.reshape(-1, TRY); b = yes.argmax(1); m = yes.any(1)
        ok[i[m], k] = True; spot[i[m], k] = c[j[:, 0], n[j[:, 0], b]][m]
    return ok, spot, clock, X
