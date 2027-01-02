"""D272 (Allen: "yes close the gap to 0%"): the arrow to the enemy, and to the area that stays in sudden death, never leads into a corner.

zonenav.py looks between its cells with a point, so its arrow can point where his body does not fit: who follows it to the letter sticks for good on 4 to 6% of the ways. Here the same five numbers
    there is one, which way (2), how far / 40, is there something to slash right in front of him
come from ways.py, as the way to his own disc does (D270): every step is as wide as his body and starts where he really stands. Where he can walk straight to the enemy, the arrow is the straight line.
No way at all, or the enemy is over the water and he stands where it is nearest: the straight line, as before.
Whom or what it points at stays as it was: the final box while the arena shrinks, else the nearest enemy by walking, of the ENEMY_K nearest ones. For actor and critic."""
from __future__ import annotations

import math

import numpy as np

from allen_bot import portals
from allen_bot.nav import CELL
from allen_bot.ways import Ways
from allen_bot.zonenav import BOX_MARGIN, DIST_CAP, ENEMY_K


def _box(nav, a: int, o: np.ndarray):
    """The area that stays -> (its corners, its cells (i0, i1, j0, j1)), or None: ZoneNav.feats"""
    c, h = nav.centers[a], nav.half[a]
    T = nav._final_box(a, (o[271] * h[0] + c[0], o[272] * h[1] + c[1], o[273] * h[0] + c[0], o[274] * h[1] + c[1]))
    if T is None:
        return None
    m = BOX_MARGIN if min(T[2] - T[0], T[3] - T[1]) > 2 * BOX_MARGIN + 1.0 else 0.0
    lo, hi = [max(int(math.ceil((T[k] + m - nav.org[a][k]) / CELL - 0.5)), 0) for k in (0, 1)], [min(int(math.floor((T[2 + k] - m - nav.org[a][k]) / CELL - 0.5)), int(nav.shape[a][k]) - 1) for k in (0, 1)]
    if hi[0] < lo[0] or hi[1] < lo[1]:
        lo = hi = list(nav._cellij(a, (0.5 * (T[0] + T[2]), 0.5 * (T[1] + T[3]))))
    return np.array([T[0] + m, T[1] + m, T[2] - m, T[3] - m], np.float32), (lo[0], hi[0], lo[1], hi[1])


def put_route(path, obs277, nav, ai, walls, rows, pb, mw) -> np.ndarray:
    """path (R, 5): what ZoneNav.biased_feats said, for nets with body_route; changed in place where there is a target. obs277 (R, 277) raw; nav: ZoneNav and ai (R,) its maps;
    walls: LiveMap, of which these are the rows; pb, mw (R, ..): broken pots and gates. Training, pool, quick exam and match bot all call this."""
    on = np.nonzero(path[:, 0] > 0.5)[0]
    if on.size == 0:
        return path
    o, ai, rows = np.asarray(obs277, np.float32), np.asarray(ai, np.int64), np.asarray(rows, np.int64)
    if getattr(nav, "ways", None) is None:
        nav.ways = Ways(nav, walls)
    W, h = nav.ways, nav.half[ai]
    if (b := W.rust_arrow(walls)) is not None and W.rust(bare := W.no_pots(walls)) is not None and path.flags.c_contiguous and path.dtype == np.float32:
        c = np.ascontiguousarray
        x = [c(ai), c(rows), c(o), c(pb, np.float32), c(mw, np.float32)]
        left, new = b.put(W.core, walls.fast.core, bare.fast.core, *x, path)
        if new.size:  # gates and pots as Rust has not seen them yet: once more when it has
            y = [v[new] for v in x]
            W._ids(y[0], y[3], y[4])
            some = path[new]
            more, _ = b.put(W.core, walls.fast.core, bare.fast.core, *y, some)
            path[new], left = some, np.concatenate([left, new[more]])
        if left.size:  # over a switch, or through pots that shut him off
            path[left] = _put_route(path[left], o[left], nav, ai[left], walls, rows[left], pb[left], mw[left])
        return path
    return _put_route(path, o, nav, ai, walls, rows, pb, mw)


def _put_route(path, o, nav, ai, walls, rows, pb, mw) -> np.ndarray:
    """.. row by row where it has to be; the reference for allen_arrow.rs"""
    on, W, h = np.nonzero(path[:, 0] > 0.5)[0], nav.ways, nav.half[ai]
    me = (nav.centers[ai] + o[:, :2] * h).astype(np.float32)
    small = (0.5 * (o[:, 273] - o[:, 271]) < 0.995) | (0.5 * (o[:, 274] - o[:, 272]) < 0.995) | (o[:, 275] > 0.5)
    r, to, off, rest, box = [], [], [], [], []  # a row for every target: whose, the target, the straight line there, how far before it he may stop, its corners
    foe = np.zeros(len(o), bool)
    foe[on] = True
    for m in on[small[on]].tolist():
        b = _box(nav, int(ai[m]), o[m])
        if b is None:
            continue
        foe[m] = False
        if W.inside(int(ai[m]), me[m], b[1], pb[m], mw[m]):
            path[m, 1:] = 0.0  # he is there
            continue
        r.append(m); to.append(b[1]); box.append(b[0]); off.append(np.clip(me[m], b[0][:2], b[0][2:]) - me[m]); rest.append(0.0)
    foes = o[:, 15:95].reshape(len(o), 5, 16)
    v = foes[..., :2] * 2.0 * h[:, None]
    far = np.where((foes[..., 4] > 0.5) & foe[:, None], np.hypot(v[..., 0], v[..., 1]), np.inf)
    k = np.argsort(far, 1, kind="stable")[:, :ENEMY_K]
    m, k = np.nonzero(np.isfinite(far[np.arange(len(o))[:, None], k]))[0], k[np.isfinite(far[np.arange(len(o))[:, None], k])]
    v = v[m, k].astype(np.float32)
    if len(r) + len(m) == 0:
        return path
    to += list(me[m] + v); box += list(np.tile(me[m] + v, 2))
    r, off, rest = np.concatenate([np.array(r, np.int64), m]), np.concatenate([np.array(off, np.float32).reshape(-1, 2), v]), np.concatenate([np.array(rest, np.float32), np.full(len(m), 1.2, np.float32)])
    n = np.linalg.norm(off, axis=-1)
    u, far, slash = off / np.maximum(n, 1e-5)[:, None], n.copy(), np.zeros(len(r), bool)
    low = portals.least(W.doors, ai[r], me[r], np.array(box, np.float32).reshape(-1, 4), n); line = W.clear(ai[r], walls, rows[r], me[r], u, n - rest)
    b = np.nonzero(~line | (low < n - 1))[0]  # the way around, or through a portal though he could walk straight there (D318)
    if b.size:
        v, f, s = W.route(ai[r[b]], me[r[b]], [to[k] for k in b], pb[r[b]], mw[r[b]], walls, rows[r[b]])
        k = ~line[b] | (f + 1 < n[b]); b, v, f, s = b[k], v[k], f[k], s[k]
        k = np.isfinite(f)
        u[b[k]], slash[b[k]] = v[k], s[k]
        far[b] = np.where(k, np.maximum(low[b], f + np.where(rest[b] > 0, 1.0, 0.0)), np.inf)
    first = np.lexsort((np.arange(len(r)), far, r))  # of several enemies the nearest by walking
    first = first[np.unique(r[first], return_index=True)[1]]
    path[r[first], 1:3] = u[first]
    path[r[first], 3] = np.minimum(np.where(np.isfinite(far[first]), far[first], n[first]), DIST_CAP) / DIST_CAP
    path[r[first], 4] = slash[first]
    return path
