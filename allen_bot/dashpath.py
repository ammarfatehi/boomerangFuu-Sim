"""D148: where a dash ends (--true-inputs), played forward tick by tick as sim.rs does it, for everybody near it at once.

The old one took a table from a standing start: it ignored the walking speed a dash starts with, the players in its way (half of the
dashes in real matches hit one: a dash into a dash stuns and throws back both), the stop before water, gates, pots and portals.
"""
from __future__ import annotations

import numpy as np

from allen_bot.physics import (ACTOR_SPEED_LIMIT, DASH_COLLIDE_EPS, DASH_DUR_S, DASH_FORCE, DASH_HORIZON_TICKS, DT, PLAYER_R, WORLD_SCALE,
                               _batch_circle_cast)

DM = 1.0 - 11.0 * DT
PUSH = 500.0 / WORLD_SCALE  # Actor.pushSpeed
KICK = 2.5 / WORLD_SCALE
PART = 1.1  # the crash was up to two ticks ago
PATH = 30  # ticks, as far as the discs are followed
CATCH_R, CAST_CATCH_R = 2.1755 / WORLD_SCALE, 1.95 / WORLD_SCALE
SLIDE = 9.0  # nobody walks this fast
TOUCH = 2.0 * PLAYER_R - 0.01375 / WORLD_SCALE


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def _mirror(v, n):
    return v - 2.0 * (v * n).sum(-1, keepdims=True) * n


def _shove(s, i, j, d, dur):
    """Actor.StartPushback; d in units."""
    s["v"][i, j] += d * WORLD_SCALE * KICK * DT
    n = np.linalg.norm(d, axis=-1)
    s["push_dir"][i, j] = d / np.maximum(n, 1e-6)[:, None]
    s["push"][i, j], s["push_t"][i, j], s["push_dur"][i, j] = PUSH * WORLD_SCALE * n, dur, dur


def _touched(s, i, j, n, own, other, dash, odash):
    """Actor.CollisionEnter2D for player j[k] of rows i[k]; n: the surface they meet; own, other: the speeds stored at the end of their last step."""
    s["v"][i, j] = _mirror(own, n)
    rel = _mirror(own - other, n)
    k = np.nonzero(dash & odash)[0]
    if k.size:
        _shove(s, i[k], j[k], rel[k] * 0.75, 0.2)
        s["stun"][i[k], j[k]] = 0.66
    k = np.nonzero(~dash & odash)[0]
    if k.size:
        _shove(s, i[k], j[k], _unit(other[k]) * (330.0 / WORLD_SCALE), 0.19)
        s["stun"][i[k], j[k]] = 0.4
    k = np.nonzero(~dash & ~odash)[0]
    if k.size:
        s["v"][i[k], j[k]] += other[k]
        _shove(s, i[k], j[k], rel[k], 0.2)
    k = np.nonzero(dash & ~odash)[0]
    if k.size:
        s["timer"][i[k], j[k]] = np.maximum(s["timer"][i[k], j[k]], DASH_DUR_S * 0.66)
        s["v"][i[k], j[k]] = 0.0


def _catches(s, k, p, was, last, at, vel, hot, aim, on) -> None:
    """Player.OnPickupColliderTriggered: whoever catches their own disc is thrown back by it, and stunned too if it was knocked away
    less than .15 s ago. at (R, P, ticks, 2), vel the same: one disc per player; `on` is cleared once it is caught."""
    k = min(k, at.shape[2] - 1)
    hit = np.linalg.norm(p - at[:, :, k], axis=-1) <= CATCH_R
    if k:
        a, seg = at[:, :, k - 1], at[:, :, k] - at[:, :, k - 1]
        al = np.clip(((was - a) * seg).sum(-1) / np.maximum((seg * seg).sum(-1), 1e-10), 0.0, 1.0)
        hit |= np.linalg.norm(a + seg * al[..., None] - was, axis=-1) <= CAST_CATCH_R
    i, j = np.nonzero(hit & on)
    if i.size == 0:
        return
    on[i, j] = False
    rel = vel[i, j, k] - last[i, j]
    h = hot[i, j] > k
    q = np.nonzero(h)[0]
    if q.size:
        _shove(s, i[q], j[q], rel[q] * 1.2, 0.1)
        s["stun"][i[q], j[q]] = 0.15
    q = np.nonzero(~h & (aim[i, j] > 0.15))[0]
    if q.size:
        _shove(s, i[q], j[q], rel[q], 0.02)


def _run(pos, vel, face, dashing, timer, here, stunned, push, push_dir, push_t, push_dur, me, brake, walls, rows, keep=0, last_tick=DASH_HORIZON_TICKS, discs=None):
    """As the game does it: one player after the other, by player id, each with their whole step (push, dash, drag, walls, whom they meet)."""
    if getattr(walls, "fast", None) is not None:
        return walls.fast.run(pos, vel, face, dashing, timer, here, stunned, push, push_dir, push_t, push_dur, me, brake, rows, keep, last_tick, discs)
    R, P = here.shape
    s = dict(v=vel.copy(), timer=timer.copy(), push=push.copy(), push_t=push_t.copy(), push_dur=push_dur.copy(), push_dir=push_dir.copy(), stun=np.where(stunned, 0.3, 0.0).astype(np.float32))
    v = s["v"]
    p, dash, last = pos.copy(), dashing.copy(), vel.copy()
    left, met, lock = np.zeros((R, P), np.float32), np.zeros((R, P), bool), np.zeros((R, P), np.int64)
    end, done = p.copy(), ~dashing
    best, when = np.linalg.norm(p - me[:, None], axis=-1), np.zeros((R, P), np.float32)  # me: where I stand (R, 2)
    kept = None
    path, free_from = np.empty((R, P, PATH + 1, 2), np.float32), np.full(R, -1)  # where they are after each tick; the tick from which a row only slides on
    p_free, v_free = p.copy(), v.copy()
    path[:, :, 0], was = p, p.copy()
    if discs is not None:
        d_at, d_v, d_hot, d_aim, d_on = discs[0], discs[1], discs[2], discs[3], discs[4].copy()
    near = (np.linalg.norm(p[:, :, None] - p[:, None], axis=-1) < 30.0) & here[:, :, None] & here[:, None] & ~np.eye(P, dtype=bool)
    live = hasattr(walls, "through_portal")
    walk = vel.copy()  # whoever isn't dashing goes on as they go now
    slide = np.linalg.norm(vel, axis=-1) > SLIDE  # faster than anyone walks (out of a slash or a dash): that wears off
    for k in range(last_tick + 1):
        if k >= keep and done.all():
            break
        if discs is not None and d_on.any():
            _catches(s, k, p, was, last, d_at, d_v, d_hot, d_aim, d_on)
            was = p.copy()
        for j in range(P):
            on = dash[:, j] & (s["timer"][:, j] < DASH_DUR_S - 1e-6)
            fresh = dash[:, j] & ~on & ~done[:, j]
            dash[:, j] = on
            w = v[:, j].copy()
            psh = s["push_t"][:, j] > 0
            w += (s["push"][:, j] * (s["push_t"][:, j] / s["push_dur"][:, j]) * DT * DT * psh)[:, None] * s["push_dir"][:, j]
            s["push_t"][:, j] -= DT * psh
            f = DASH_FORCE * np.cos(0.5 * np.pi * np.clip(s["timer"][:, j] / DASH_DUR_S, 0, 1)) * on
            w += face[:, j] * (f * DT)[:, None]
            s["timer"][:, j] += DT * on
            if brake is not None:
                i = np.nonzero(on & brake[:, j] & (s["stun"][:, j] <= 0) & (s["timer"][:, j] > 0.5 * DASH_DUR_S))[0]
                if i.size:
                    i = i[walls.about_to_fall(rows[i], p[i, j], w[i], DT)]
                    n = np.linalg.norm(w[i], axis=-1)
                    w[i] *= (-0.5 * np.minimum(1.0, 0.5 * ACTOR_SPEED_LIMIT / np.maximum(n, 1e-6)))[:, None]
                    s["timer"][i, j] = DASH_DUR_S
            free = ~on & (s["stun"][:, j] <= 0) & ~psh & ~dashing[:, j]
            w = np.where((free & ~slide[:, j])[:, None], walk[:, j], w * DM)
            n = np.sqrt((w * w).sum(-1))
            w *= np.minimum(1.0, ACTOR_SPEED_LIMIT * (1.0 + on) / np.maximum(n, 1e-6))[:, None]
            s["stun"][:, j] -= DT

            # the walls: go up to them, then slide along
            at, mv = p[:, j].copy(), w * DT
            n = np.sqrt((mv * mv).sum(-1))
            i = np.nonzero(here[:, j] & (n > 1e-6))[0]
            if live and i.size:
                t, out = walls.through_portal(rows[i], at[i], at[i] + mv[i], PLAYER_R, PLAYER_R)
                t &= lock[i, j] == 0
                at[i[t]] = out[t]
                lock[:, j] = np.maximum(lock[:, j] - 1, 0)
                lock[i[t], j] = 3
            for again in range(2):
                if i.size == 0:
                    break
                n = np.sqrt((mv[i] * mv[i]).sum(-1))
                u = mv[i] / np.maximum(n, 1e-6)[:, None]
                h, _, nx, ny, _ = _batch_circle_cast(walls, rows[i], at[i, 0], at[i, 1], u[:, 0], u[:, 1], n, PLAYER_R)
                i, u, n1 = i[h], u[h], np.stack([nx[h], ny[h]], -1)
                m = mv[i]
                mv[i] = 0.0 if again else m - n1 * (m * n1).sum(-1, keepdims=True) - u * DASH_COLLIDE_EPS * DT
                met[i, j] |= on[i]
                w[i] = mv[i] / DT
            v[:, j] = w

            # whom they meet
            go = np.ones(R, np.float32)
            for o in range(P):
                q = np.nonzero(near[:, j, o])[0]
                if q.size == 0:
                    continue
                rel, m = at[q] - p[q, o], mv[q]
                a, b, c = (m * m).sum(-1), (rel * m).sum(-1), (rel * rel).sum(-1) - TOUCH * TOUCH
                disc = b * b - a * c
                t = np.maximum((-b - np.sqrt(np.maximum(disc, 0))) / np.maximum(a, 1e-9), 0.0)
                h = (b < 0) & (disc >= 0) & (t <= 1.0) & (a > 1e-9) & (c > -2e-4)  # two who overlap already don't meet
                if not h.any():
                    continue
                i, t = q[h], t[h]
                nrm = _unit(at[i] + mv[i] * t[:, None] - p[i, o])
                J, O = np.full(i.size, j), np.full(i.size, o)
                vj, vo, dj, do = last[i, j].copy(), last[i, o].copy(), dash[i, j].copy(), dash[i, o].copy()
                _touched(s, i, J, nrm, vj, vo, dj, do)
                _touched(s, i, O, _unit(at[i] - p[i, o]), vo, vj, do, dj)
                go[i] = np.minimum(go[i], np.maximum(t - 1e-3, 0.0))
            seg = mv * go[:, None]
            al = np.clip(((me - at) * seg).sum(-1) / np.maximum((seg * seg).sum(-1), 1e-10), 0.0, 1.0)
            m = np.linalg.norm(at + seg * al[:, None] - me, axis=-1)
            c = ~done[:, j] & (m < best[:, j])
            best[:, j], when[:, j] = np.where(c, m, best[:, j]), np.where(c, (k + al) * DT, when[:, j])
            p[:, j] = at + seg
            last[:, j] = v[:, j]
            end[fresh, j], left[fresh, j] = p[fresh, j], k * DT  # the flag goes off in this tick, which still moves them
            done[:, j] |= fresh
        if k < PATH:
            path[:, :, k + 1] = p
        i = np.nonzero((free_from < 0) & (k + 1 >= keep) & done.all(1))[0]  # by row: what a row gets must not depend on the others
        free_from[i], p_free[i], v_free[i] = min(k + 1, PATH), p[i], v[i]
        if k + 1 == keep:
            kept = (p.copy(), s["timer"].copy(), s["push"].copy(), s["push_dir"].copy(), s["push_t"].copy(), s["push_dur"].copy(), s["stun"] > 0, v.copy(), path)
            if last_tick < keep:
                break
    i = free_from < 0
    free_from[i], p_free[i], v_free[i] = min(k + 1, PATH), p[i], v[i]
    n = np.arange(PATH + 1) - free_from[:, None]
    slid = DT * np.concatenate([[0.0], np.cumsum(DM ** np.arange(1, PATH + 1))])[np.maximum(n, 0)]
    path[:] = np.where(n[:, None, :, None] > 0, p_free[:, :, None] + v_free[:, :, None] * slid[:, None, :, None], path)  # in place: `kept` holds it
    fresh = ~done
    end[fresh], left[fresh] = p[fresh], DASH_DUR_S
    return (end, left, when, best, met), kept


def predict(pos, vel, face, dashing, timer, here, stunned, push, push_dir, push_t, push_dur, me, walls, rows, keep=0, discs=None):
    """R rows, P players: where each dash ends (R, P, 2), seconds left, when and how near it comes to where I stand, whether it meets a wall;
    and the hidden state `keep` ticks from now."""
    args = (pos, vel, face, dashing, timer, here, stunned, push, push_dir, push_t, push_dur, me)
    out, kept = _run(*args, None, walls, rows, keep, discs=discs)
    if hasattr(walls, "over_hazard"):
        i, j = np.nonzero(walls.has_hazard[walls.ai[rows]][:, None] & dashing)
        if i.size:  # a dash that would end over water stops short of it; one that gets across does not
            e, a = out[0][i, j], pos[i, j]
            bad = walls.over_hazard(rows[i], e) | walls.over_hazard(rows[i], a + 0.85 * (e - a))
            if bad.any():
                brake = np.zeros(here.shape, bool)
                brake[i[bad], j[bad]] = True
                r = np.unique(i[bad])
                new, k2 = _run(*(z[r] for z in args), brake[r], walls, rows[r], keep, discs=None if discs is None else tuple(z[r] for z in discs))
                for x, y in zip(out + (kept or ()), new + (k2 or ())):
                    x[r] = y
    return out, kept


class Dashes:
    """What the observation leaves out of a dash, by player id: how long it has run and what pushes them. Once per decision."""

    def __init__(self, n: int, ticks: float) -> None:
        self.M, self.ticks = int(n), int(round(ticks))
        M = self.M
        self.timer, self.push, self.push_t = (np.zeros((M, 6), np.float32) for _ in range(3))
        self.push_dur, self.push_dir = np.full((M, 6), 0.2, np.float32), np.zeros((M, 6, 2), np.float32)
        self.vel, self.stun_n = np.zeros((M, 6, 2), np.float32), np.zeros((M, 6), np.float32)
        self.dash, self.seen, self.pos = np.zeros((M, 6), bool), np.zeros((M, 6), bool), np.zeros((M, 6, 2), np.float32)
        self.path, self.call = np.zeros((M, 6, PATH + 1, 2), np.float32), None
        # what the last prediction expects now, and for whom there is one
        self.g_has, self.g_stun, self.g_p, self.g_dir = np.zeros((M, 6), bool), np.zeros((M, 6), bool), np.zeros((M, 6, 2), np.float32), np.zeros((M, 6, 2), np.float32)
        self.g_timer, self.g_push, self.g_t, self.g_dur = (np.zeros((M, 6), np.float32) for _ in range(4))

    def reset(self, m) -> None:
        self.timer[m] = self.push[m] = self.push_t[m] = self.stun_n[m] = 0.0
        self.dash[m] = self.seen[m] = self.g_has[m] = False
        self.vel[m] = 0.0

    def _keep(self, at, cols, kept) -> None:
        """What predict() expects at the next look, for the rows `at` and the players `cols`."""
        ix = np.ix_(at, cols)
        self.g_has[ix] = True
        for x, y in zip((self.g_p, self.g_timer, self.g_push, self.g_dir, self.g_t, self.g_dur, self.g_stun), kept):
            x[ix] = y
        self.path[ix] = kept[8]

    def _began(self, start, unsure, first, pos, vel, face, here, stunned, walls, rows) -> None:
        """A dash that met something at once: play both beginnings from the last look and keep the one that ends where they are. Writes into start."""
        a = np.nonzero(unsure.any(1))[0]
        if a.size == 0:
            return
        off = []
        for ticks in (1, 2):
            begun = np.where(unsure[a], ticks, np.round(start[a] / DT))
            p, v, dash, timer = self.pos[a], self.vel[a], self.dash[a], self.timer[a].copy()
            push, way, left, dur, stun = self.push[a], self.push_dir[a], self.push_t[a], self.push_dur[a], self.stun_n[a] > 0
            on_field = here[a] & self.seen[a]
            for k in (2, 1):
                new = first[a] & (begun == k)
                dash, timer = dash | new, np.where(new, 0.0, timer).astype(np.float32)
                _, (p, timer, push, way, left, dur, stun, v, _) = _run(p, v, face[a], dash, timer, on_field, stun, push, way, left, dur, p[:, 0], None, walls, rows[a], 1, 0)
            off.append(np.linalg.norm(p - pos[a], axis=-1) + 0.01 * np.linalg.norm(v - vel[a], axis=-1) + 0.5 * (stun != stunned[a]))
        i, j = np.nonzero(unsure[a])
        start[a[i], j] = np.where(off[1][i, j] < off[0][i, j], 2.0, 1.0) * DT

    def update(self, pos, vel, face, dashing, here, stunned, me, walls, rows):
        """(M, 6, 2) x 3, (M, 6) x 3, me (M,) -> predict() for the rows with a dash: (which rows, which players, its outputs)."""
        M, T, r = self.M, self.ticks, np.arange(self.M)
        pos, vel, face = pos.astype(np.float32), vel.astype(np.float32), _unit(face.astype(np.float32))
        dashing = dashing & here
        first = dashing & ~self.dash
        start = np.full((M, 6), (T - 0.5 * (T > 1)) * DT, np.float32)
        if T == 2:  # begun one tick ago or two (mine too: the menu turns first)? the first tick of a dash goes .55 units further than a walk
            gone, was = ((pos - self.pos) * face).sum(-1), (self.vel * face).sum(-1)
            start = np.where(self.seen & (gone > 0.82 + was * 1.6 * DT), 2 * DT, np.where(self.seen, DT, start)).astype(np.float32)
            clear = np.abs(np.where(start > 1.5 * DT, 1.07, 0.585) - (gone - was * 1.6 * DT)) < 0.04
            self._began(start, first & self.seen & ~clear, first, pos, vel, face, here, stunned, walls, rows)
        old_timer = self.timer
        timer = np.where(first, start, np.where(dashing, self.timer + T * DT, 0.0)).astype(np.float32)
        stun_n = np.where(stunned & here, np.where(self.stun_n > 0, self.stun_n + T, 0.5 * T), 0.0).astype(np.float32)
        push_t = np.maximum(self.push_t - T * DT, 0.0)
        push, push_dir, push_dur = self.push.copy(), self.push_dir.copy(), self.push_dur.copy()

        # what the last prediction expected, where it came true
        sure = self.g_has & here & (np.linalg.norm(self.g_p - pos, axis=-1) < 0.25) & (self.g_stun == stunned) & ~first
        timer[sure] = np.where(dashing, self.g_timer, 0.0)[sure]
        push[sure], push_dir[sure], push_t[sure], push_dur[sure] = self.g_push[sure], self.g_dir[sure], self.g_t[sure], self.g_dur[sure]
        # where it did not: the push is what the speed change leaves over; a dash that hit somebody stops and has a third left
        a = (vel - self.vel * DM ** T) / sum(DM ** k for k in range(1, T + 1))
        mid = np.clip((old_timer + 0.5 * (T - 1) * DT) / DASH_DUR_S, 0.0, 1.0)
        a = a - face * (DASH_FORCE * DT * np.cos(0.5 * np.pi * mid) * (self.dash & dashing))[..., None]
        size = np.linalg.norm(a, axis=-1)
        odd = stunned & here & ~sure
        seen = odd & (stun_n >= 1.5 * T) & (size < 9.0)
        t = np.clip(0.2 - stun_n * DT, 0.0, 0.2)
        t_mid = np.clip(t + 0.5 * (T + 1) * DT, DT, 0.2)
        push = np.where(seen, size / (t_mid / 0.2 * DT * DT), np.where(odd & (stun_n < 1.5 * T), 0.0, push))
        push_dir = np.where(seen[..., None], _unit(a), push_dir)
        push_t, push_dur = np.where(seen, t, push_t), np.where(seen, 0.2, push_dur)
        # the first look after a crash of two dashes: both bounced, so how fast they part is how fast they met (mirrored)
        new = odd & (stun_n < 1.5 * T)
        gap = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1) + 1e3 * (~here[:, None] | np.eye(6, dtype=bool))
        foe = gap.argmin(-1)
        apart = (vel - vel[r[:, None], foe]) * PART
        n = np.linalg.norm(apart, axis=-1)
        both = stunned[r[:, None], foe] & (gap.min(-1) < 5.0)
        caught = new & ~both & (size > 1.0)  # not a crash: thrown back by their own disc, one or two ticks ago
        new &= both
        push, push_dir = np.where(caught, size / 0.24 * PUSH * WORLD_SCALE, push), np.where(caught[..., None], _unit(a), push_dir)
        push_t, push_dur = np.where(caught, 0.1 - (0.5 + 0.5 * T) * DT, push_t), np.where(caught, 0.1, push_dur)
        push, push_dir = np.where(new, PUSH * WORLD_SCALE * 0.75 * n, push), np.where(new[..., None], _unit(apart), push_dir)
        push_t, push_dur = np.where(new, 0.2 - 1.0 * DT, push_t), np.where(new, 0.2, push_dur)
        near = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1) + 1e3 * (~here[:, None] | np.eye(6, dtype=bool))
        ram = dashing & ~sure & ~stunned & (near.min(-1) < 2.8) & (np.linalg.norm(vel, axis=-1) < 0.5 * ACTOR_SPEED_LIMIT)
        timer = np.where(ram, np.maximum(timer, (0.66 * DASH_DUR_S) + 0.5 * T * DT), timer).astype(np.float32)

        self.timer, self.push, self.push_t = timer, push.astype(np.float32), push_t.astype(np.float32)
        self.push_dir, self.push_dur, self.stun_n = push_dir.astype(np.float32), push_dur.astype(np.float32), stun_n
        self.pos, self.seen = pos, here.copy()
        self.vel, self.dash = np.where(here[..., None], vel, 0.0).astype(np.float32), dashing

        at = np.nonzero(dashing.any(1))[0]
        self.g_has[:] = False
        if at.size == 0:
            return at, np.zeros(0, np.int64), None
        cols = np.nonzero(here[at].any(0))[0]
        ix = np.ix_(at, cols)
        args = (pos[ix], vel[ix], face[ix], dashing[ix], timer[ix], here[ix], stunned[ix] & here[ix], self.push[ix], self.push_dir[ix], self.push_t[ix],
                self.push_dur[ix], pos[at, me[at]])
        out, kept = predict(*args, walls, rows[at], keep=T)
        self.call = (at, cols, args, walls, rows)
        self._keep(at, cols, kept)
        return at, cols, out

    def catch(self, i, j, at_, vel_, hot, aim):
        """Discs that fly into the dash of their owner: K of them, of player j[k] in row i[k], where they are after each tick (K, ticks, 2), how fast,
        ticks for which they stay hot, how far charged. Those rows again, with the catch: (rows, players, outputs) or None."""
        near = np.linalg.norm(at_ - self.path[i, j], axis=-1).min(-1)
        k = np.nonzero((near < CATCH_R + 0.6) & self.dash[i, j])[0]
        if k.size == 0 or self.call is None:
            return None
        k = k[np.argsort(-near[k])]  # of two the nearer one is written last
        at, cols, args, walls, rows = self.call
        q, c = np.searchsorted(at, i[k]), np.searchsorted(cols, j[k])
        R, P = args[5].shape
        d = (np.full((R, P) + at_.shape[1:], 1e6, np.float32), np.zeros((R, P) + at_.shape[1:], np.float32), np.zeros((R, P), np.float32), np.zeros((R, P), np.float32), np.zeros((R, P), bool))
        for full, x in zip(d, (at_[k], vel_[k], hot[k], aim[k], True)):
            full[q, c] = x
        w = np.unique(q)
        out, kept = predict(*(z[w] for z in args), walls, rows[at[w]], keep=self.ticks, discs=tuple(z[w] for z in d))
        self._keep(at[w], cols, kept)
        return at[w], cols, out
