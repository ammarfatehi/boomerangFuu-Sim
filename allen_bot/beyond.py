"""D318, row 229 (Allen: "any feature that relates to the map should basically treat the portals as extras [...] It's like a virtual area"): an enemy or a disc that one sees through a portal is where one sees it.

Who looks into a mouth sees the place behind it (mapgrid.windows draws the picture so). If the enemy stands there, and nothing is between us and the mouth, and that is nearer than the straight line through the
walls, then everything the net hears about his place is about that one: where he is and was, how far, in which direction, whether we close in, where his dash ends. The same for every disc.
The menu's moves are angles from the line to the enemy (menu.decode), so that line turns with it: "throw straight at him" goes into the mouth, and the disc comes out at him. Therefore everything that is told or done as
such an angle has to use the same line: the moves themselves, where each dash would land (edges.py), the way to the places of the router (navigator.py).
Everybody who works with places in the world (routes, forecasts, dashes, who is thrown where) goes on with the true ones: this is the last step before the net.
"In reach of a slash" stays true to the world: a slash does not go through a portal.
A switch of the net (--portal-foe, in standard.py), so older nets play as they did. Not with --goals and --dash-ahead: older, they turn by the line too. ALLEN_PORTAL_MAP=0 takes it away as well."""
from __future__ import annotations

import numpy as np

from allen_bot import features as F
from allen_bot.mapgrid import through, windows

F32 = np.float32
E0, D0 = F.V2_ENEMY_OFF, F.V2_DISC_OFF
TRACK = F.OPP_BASE_W + F.OPP_ENG_W + F.OPP_TRACK_W
OPP_PHYS, DISC_PHYS = F.OPP_FEAT_DIM - F.OPP_PHYS_W, F.DISC_FEAT_DIM - F.DISC_PHYS_W


def mouths(infos: list[dict]) -> list[np.ndarray]:
    from allen_bot import maptruth
    return [windows(dict(mi, beyond=maptruth.BEYOND)) for mi in infos]


class Look:
    """Of R rows that look into a mouth: r (R,) which ones, foe (R, 5, 2) and disc (R, 12, 2) how far each is moved, in units; me, wh (R, 2); win: their mouths"""

    def __init__(self, r, foe, disc, me, wh, win, to) -> None:
        self.r, self.foe, self.disc, self.me, self.wh, self.win, self.to = r, foe, disc, me, wh, win, to  # to (R, 2): from me to the first enemy, really

    def raw(self, obs: np.ndarray) -> np.ndarray:
        """a copy of the observations (M, 269) with the enemies where they are seen: for whoever works with the line to the enemy"""
        o = np.array(obs)
        for k in range(F.N_ENEMY):
            at = E0 + k * F.V2_ENEMY_W
            o[self.r, at:at + 2] -= self.foe[:, k] / self.wh
        return o

    def line(self, to_enemy: np.ndarray) -> np.ndarray:
        """(M, 2) from me to the first enemy -> the same, as it is seen"""
        q = np.array(to_enemy, F32)
        q[self.r] -= self.foe[:, 0]
        return q

    def turn(self, places: np.ndarray) -> None:
        """What goals.Goals.refresh tells of every place, in place: (ok, ahead, to the left, how far) as seen from the line to the enemy"""
        from allen_bot import goals as G
        e = self.to; n = e - self.foe[:, 0]; k = np.nonzero(self.foe[:, 0].any(1))[0]
        if not k.size:
            return
        a, b = (x[k] / np.maximum(np.linalg.norm(x[k], axis=-1, keepdims=True), 1e-5) for x in (e, n))
        c, s = (a * b).sum(-1), a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]; r = self.r[k]
        p = places[r]; each = p[:, :4 * G.N_GOALS].reshape(len(r), G.N_GOALS, 4); at = G.CHOOSE + 2
        for q in (each[..., 1:3], p[:, None, at:at + 2]):
            x, y = q[..., 0].copy(), q[..., 1].copy(); q[..., 0], q[..., 1] = x * c[:, None] + y * s[:, None], y * c[:, None] - x * s[:, None]
        places[r] = p

    def _far(self, p: np.ndarray, size: np.ndarray, on: np.ndarray) -> np.ndarray:
        """p (R, K, 2) places from me in units of the map, e.g. where a dash ends: moved if that place itself is seen in a mouth"""
        q = p * size[:, None]
        for i, w in enumerate(self.win):
            e = self.me[i] + q[i]; v = e - w[:, None, 5:7]; best = np.linalg.norm(q[i], axis=-1); out = q[i].copy()
            for j in range(len(w)):
                d = np.linalg.norm(v[j] - self.me[i], axis=-1); k = on[i] & through(w[j], self.me[i, 0], self.me[i, 1], v[j][:, 0], v[j][:, 1]) & (d < best); out[k], best[k] = (v[j] - self.me[i])[k], d[k]
            q[i] = out
        return np.where(on[..., None], np.clip(q / size[:, None], -2.0, 2.0), p).astype(F32)

    def put(self, feat: np.ndarray, fight: bool = False) -> np.ndarray:
        """Into the finished inputs feat (M, ..), in place. fight: the looks three ago hold something else (FIGHT_AT)"""
        r, wh, R = self.r, self.wh, len(self.r); mine, size = feat[r][:, :F.SELF_RAW_W], np.maximum(wh, F32(1e-4))
        o = feat[r, F.OPP_SLICE_START:F.OPP_SLICE_END].reshape(R, F.N_ENEMY, F.OPP_FEAT_DIM); k = self.foe.any(-1) & (o[:, :, 4] > 0.5)
        if k.any():
            by = (self.foe / wh[:, None]).astype(F32); by[~k] = 0.0; b = F.OPP_BASE_W
            for at in [0] + [TRACK + 4 * h for h in range(F.FRAME_STACK - 1 - bool(fight))]:
                o[:, :, at:at + 2] -= by
            v = o[:, :, :2] * wh[:, None]; n = np.linalg.norm(v, axis=-1); u = v / np.maximum(n, 1e-5)[..., None]
            new = np.stack([np.clip(n * 0.05, 0.0, 2.0), u[..., 0], u[..., 1], np.clip(-((o[:, :, 2:4] - mine[:, None, 2:4]) * u).sum(-1), -2.0, 2.0), (mine[:, None, 4:6] * u).sum(-1), -(o[:, :, 5:7] * u).sum(-1)], -1)
            o[:, :, b:b + 6] = np.where(k[..., None], new, o[:, :, b:b + 6]); o[:, :, b + 7] = np.where(k, n < F.MELEE_LUNGE_RANGE, o[:, :, b + 7])
            o[:, :, OPP_PHYS:OPP_PHYS + 2] = self._far(o[:, :, OPP_PHYS:OPP_PHYS + 2], size, k & (o[:, :, 10] > 0.5) & o[:, :, OPP_PHYS:OPP_PHYS + 2].any(-1))
            feat[r, F.OPP_SLICE_START:F.OPP_SLICE_END] = o.reshape(R, -1)
        d = feat[r, F.DISC_SLICE_START:F.DISC_SLICE_END].reshape(R, F.N_DISC, F.DISC_FEAT_DIM); k = self.disc.any(-1) & (d[:, :, 6] > 0.5)
        if k.any():
            by = (self.disc / wh[:, None]).astype(F32); by[~k] = 0.0; b = F.DISC_BASE_W
            for at in [0] + [b + F.DISC_ENG_W + 4 * h for h in range(F.FRAME_STACK - 1)]:
                d[:, :, at:at + 2] -= by
            v = d[:, :, :2] * wh[:, None]; n = np.linalg.norm(v, axis=-1); u = v / np.maximum(n, 1e-5)[..., None]
            d[:, :, b:b + 3] = np.where(k[..., None], np.stack([np.clip(n * 0.05, 0.0, 2.0), u[..., 0], u[..., 1]], -1), d[:, :, b:b + 3]); d[:, :, b + 6] = np.where(k, (mine[:, None, 4:6] * u).sum(-1), d[:, :, b + 6])
            d[:, :, DISC_PHYS + 6:DISC_PHYS + 8] = self._far(d[:, :, DISC_PHYS + 6:DISC_PHYS + 8], size, k & d[:, :, DISC_PHYS + 6:DISC_PHYS + 8].any(-1))
            feat[r, F.DISC_SLICE_START:F.DISC_SLICE_END] = d.reshape(R, -1)
        return feat


def look(win: list[np.ndarray], obs: np.ndarray, ai: np.ndarray, wh: np.ndarray, mid: np.ndarray, walls, rows: np.ndarray, on: np.ndarray, way: bool | np.ndarray = False) -> Look | None:
    """Who of these M rows sees somebody through a mouth. obs (M, 269), ai (M,) their map, wh, mid (M, 2) or (1, 2) its size and middle; walls: LiveMap, synced, of which they are the rows `rows` (M,); on (M,): the rows that
    want to know. way: nets with --disc-way hear of their own disc the way to it, through the portals too (discway.py): that stays. None: nobody does, which is so on every map without portals"""
    ai = np.asarray(ai, np.int64); there = np.array([len(w) > 0 for w in win]); r = np.nonzero(np.asarray(on, bool) & there[ai])[0] if there.any() else ()
    if not len(r):
        return None
    M = len(obs); wh, mid = (np.broadcast_to(np.asarray(x, F32), (M, 2))[r] for x in (wh, mid)); me = mid + obs[r, :2] * wh * F32(0.5)
    e = obs[r, E0:E0 + F.N_ENEMY * F.V2_ENEMY_W].reshape(len(r), F.N_ENEMY, F.V2_ENEMY_W); d = obs[r, D0:D0 + F.N_DISC * F.V2_DISC_W].reshape(len(r), F.N_DISC, F.V2_DISC_W)
    rel = np.concatenate([e[:, :, :2], d[:, :, :2]], 1) * wh[:, None]; is_ = np.concatenate([e[:, :, 4] > 0.5, (d[:, :, 6] > 0.5) & ~((d[:, :, 7] > 0.5) & np.broadcast_to(way, M)[r][:, None])], 1)
    by, best = np.zeros(rel.shape, F32), np.linalg.norm(rel, axis=-1); a = ai[r]
    for m in np.unique(a):
        i = np.nonzero(a == m)[0]
        for w in win[m]:
            v = rel[i] - w[5:7]; n = np.linalg.norm(v, axis=-1); k = is_[i] & (n < best[i]) & through(w, me[i, None, 0], me[i, None, 1], me[i, None, 0] + v[..., 0], me[i, None, 1] + v[..., 1])
            j, q = np.nonzero(k)
            if not j.size:
                continue
            x, u = me[i[j]], v[j, q] / np.maximum(n[j, q], F32(1e-5))[:, None]; t = ((x - w[:2]) @ w[2:4]) / -(u @ w[2:4])  # as far as the mouth
            hit, *_ = walls.cast(np.asarray(rows)[r[i[j]]], x[:, 0], x[:, 1], u[:, 0], u[:, 1], np.maximum(t - F32(0.02), F32(1e-3)).astype(F32), 0.0)
            j, q = j[~hit], q[~hit]; by[i[j], q], best[i[j], q] = w[5:7], n[j, q]
    some = np.nonzero(by.any((1, 2)))[0]
    if not some.size:
        return None
    return Look(r[some], by[some, :F.N_ENEMY], by[some, F.N_ENEMY:], me[some], wh[some], [win[x] for x in a[some]], rel[some, 0].astype(F32))
