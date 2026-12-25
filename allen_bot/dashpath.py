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
    """Actor.CollisionEnter2D for player j of rows i: n points from the other one to them... own, other: speeds before."""
    s["v"][i, j] = _mirror(own, n)
    rel = _mirror(own - other, n)
    both = dash & odash
    if both.any():
        k = np.nonzero(both)[0]
        _shove(s, i[k], j[k], rel[k] * 0.75, 0.2)
        s["stun"][i[k], j[k]] = 0.66
    hit = ~dash & odash
    if hit.any():
        k = np.nonzero(hit)[0]
        _shove(s, i[k], j[k], _unit(other[k]) * (330.0 / WORLD_SCALE), 0.19)
        s["stun"][i[k], j[k]] = 0.4
    bump = ~dash & ~odash
    if bump.any():
        k = np.nonzero(bump)[0]
        s["v"][i[k], j[k]] += other[k]
        _shove(s, i[k], j[k], rel[k], 0.2)
    ram = dash & ~odash
    if ram.any():
        k = np.nonzero(ram)[0]
        s["timer"][i[k], j[k]] = np.maximum(s["timer"][i[k], j[k]], DASH_DUR_S * 0.66)
        s["v"][i[k], j[k]] = 0.0


def _run(pos, vel, face, dashing, timer, here, stunned, push, push_dir, push_t, push_dur, me, brake, walls, rows, keep=0):
    R, P = here.shape
    ri = np.repeat(rows, P)
    s = dict(v=vel.copy(), timer=timer.copy(), push=push.copy(), push_t=push_t.copy(), push_dur=push_dur.copy(), push_dir=push_dir.copy(), stun=np.where(stunned, 0.3, 0.0).astype(np.float32))
    p, dash = pos.copy(), dashing.copy()
    left = np.zeros((R, P), np.float32)
    met = np.zeros((R, P), bool)
    end, done = p.copy(), ~dashing
    me0 = me  # where I stand (R, 2)
    best, when = np.linalg.norm(p - me0[:, None], axis=-1), np.zeros((R, P), np.float32)
    kept = None
    near = (np.linalg.norm(p[:, :, None] - p[:, None], axis=-1) < 30.0) & here[:, :, None] & here[:, None] & ~np.eye(P, dtype=bool)
    live = hasattr(walls, "through_portal")
    lock = np.zeros((R, P), np.int64)
    walk = vel.copy()  # whoever isn't dashing goes on as they go now
    for k in range(DASH_HORIZON_TICKS + 1):
        v = s["v"]
        on = dash & (s["timer"] < DASH_DUR_S - 1e-6)
        ends = dash & ~on
        fresh = ends & ~done
        dash = on
        if done.all() and k >= keep:
            break
        psh = s["push_t"] > 0
        v += (s["push"] * (s["push_t"] / s["push_dur"]) * DT * DT * psh)[..., None] * s["push_dir"]
        s["push_t"] = s["push_t"] - DT * psh
        f = DASH_FORCE * np.cos(0.5 * np.pi * np.clip(s["timer"] / DASH_DUR_S, 0, 1)) * on
        v += face * (f * DT)[..., None]
        s["timer"] = np.where(on, s["timer"] + DT, s["timer"])
        if brake is not None:
            w = on & brake & (s["stun"] <= 0) & (s["timer"] > 0.5 * DASH_DUR_S)
            i, j = np.nonzero(w)
            if i.size:
                q = walls.about_to_fall(rows[i], p[i, j], v[i, j], DT)
                i, j = i[q], j[q]
                n = np.linalg.norm(v[i, j], axis=-1)
                v[i, j] *= (-0.5 * np.minimum(1.0, 0.5 * ACTOR_SPEED_LIMIT / np.maximum(n, 1e-6)))[:, None]
                s["timer"][i, j] = DASH_DUR_S
        free = ~dash & (s["stun"] <= 0) & ~psh & ~dashing
        v[:] = np.where(free[..., None], walk, v * DM)
        n = np.linalg.norm(v, axis=-1)
        cap = ACTOR_SPEED_LIMIT * (1.0 + dash)
        v *= np.minimum(1.0, cap / np.maximum(n, 1e-6))[..., None]
        s["stun"] = s["stun"] - DT
        before = v.copy()

        # the walls: go up to them, then slide along
        mv = (v * DT).reshape(-1, 2)
        p0 = p.reshape(-1, 2).copy()
        if live:
            t, out = walls.through_portal(ri, p0, p0 + mv, PLAYER_R, PLAYER_R)
            t &= here.ravel() & (lock.ravel() == 0)
            p0[t] = out[t]
            lock = np.where(t.reshape(R, P), 3, np.maximum(lock - 1, 0))
        n = np.linalg.norm(mv, axis=-1)
        go = here.ravel() & (n > 1e-6)
        moved = mv.copy()
        blocked = np.zeros(R * P, bool)
        for again in range(2):
            i = np.nonzero(go)[0]
            if i.size == 0:
                break
            n = np.linalg.norm(moved[i], axis=-1)
            u = moved[i] / np.maximum(n, 1e-6)[:, None]
            w, d, nx, ny, _ = _batch_circle_cast(walls, ri[i], p0[i, 0], p0[i, 1], u[:, 0], u[:, 1], n, PLAYER_R)
            go[:] = False
            i, u, n1 = i[w], u[w], np.stack([nx[w], ny[w]], -1)
            blocked[i] = go[i] = True
            if again:
                moved[i] = 0.0
            else:
                m = moved[i]
                moved[i] = m - n1 * (m * n1).sum(-1, keepdims=True) - u * DASH_COLLIDE_EPS * DT
        blocked = blocked.reshape(R, P)
        met |= blocked & dash
        mv = moved.reshape(R, P, 2)
        p = p0.reshape(R, P, 2)
        v[blocked] = mv[blocked] / DT

        # the players: one after the other, as the game moves them
        for j in range(P):
            gone = np.ones(R, np.float32)
            for o in range(P):
                q = np.nonzero(near[:, j, o])[0]
                if q.size == 0:
                    continue
                rel, m = p[q, j] - p[q, o], mv[q, j]
                a, b, c = (m * m).sum(-1), (rel * m).sum(-1), (rel * rel).sum(-1) - TOUCH * TOUCH
                disc = b * b - a * c
                t = np.where(c <= 0, 0.0, (-b - np.sqrt(np.maximum(disc, 0))) / np.maximum(a, 1e-9))
                h = (b < 0) & (disc >= 0) & (t <= 1.0) & (t >= 0) & (a > 1e-9)
                if not h.any():
                    continue
                i, t = q[h], t[h]
                nrm = _unit(p[i, j] + mv[i, j] * t[:, None] - p[i, o])
                J, O = np.full(i.size, j), np.full(i.size, o)
                vj, vo, dj, do = before[i, j].copy(), before[i, o].copy(), dash[i, j].copy(), dash[i, o].copy()
                _touched(s, i, J, nrm, vj, vo, dj, do)
                _touched(s, i, O, -nrm, vo, vj, do, dj)
                gone[i] = np.minimum(gone[i], np.maximum(t - 1e-3, 0.0))
            mv[:, j] *= gone[:, None]
            at = p[:, j]
            seg, tgt = mv[:, j], me0
            al = np.clip(((tgt - at) * seg).sum(-1) / np.maximum((seg * seg).sum(-1), 1e-10), 0.0, 1.0)
            m = np.linalg.norm(at + seg * al[:, None] - tgt, axis=-1)
            c = ~done[:, j] & (m < best[:, j])
            best[:, j], when[:, j] = np.where(c, m, best[:, j]), np.where(c, (k + al) * DT, when[:, j])
            p[:, j] = at + seg
        end[fresh], left[fresh] = p[fresh], k * DT  # the flag goes off in this tick, which still moves them
        done |= ends
        if k + 1 == keep:
            kept = (p.copy(), s["timer"].copy(), s["push"].copy(), s["push_dir"].copy(), s["push_t"].copy(), s["push_dur"].copy(), s["stun"] > 0)
    fresh = ~done
    end[fresh], left[fresh] = p[fresh], DASH_DUR_S
    return (end, left, when, best, met), kept


def predict(pos, vel, face, dashing, timer, here, stunned, push, push_dir, push_t, push_dur, me, walls, rows, keep=0):
    """R rows, P players: where each dash ends (R, P, 2), seconds left, when and how near it comes to where I stand, whether it meets a wall;
    and the hidden state `keep` ticks from now."""
    args = (pos, vel, face, dashing, timer, here, stunned, push, push_dir, push_t, push_dur, me)
    out, kept = _run(*args, None, walls, rows, keep)
    if hasattr(walls, "over_hazard"):
        i, j = np.nonzero(walls.has_hazard[walls.ai[rows]][:, None] & dashing)
        if i.size:  # a dash that would end over water stops short of it; one that gets across does not
            e, a = out[0][i, j], pos[i, j]
            bad = walls.over_hazard(rows[i], e) | walls.over_hazard(rows[i], a + 0.85 * (e - a))
            if bad.any():
                brake = np.zeros(here.shape, bool)
                brake[i[bad], j[bad]] = True
                r = np.unique(i[bad])
                new, k2 = _run(*(z[r] for z in args), brake[r], walls, rows[r], keep)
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
        self.dash = np.zeros((M, 6), bool)
        self.guess = None  # (rows, players, hidden state) the last prediction expects now

    def reset(self, m) -> None:
        self.timer[m] = self.push[m] = self.push_t[m] = self.stun_n[m] = 0.0
        self.dash[m] = False
        self.vel[m] = 0.0
        if self.guess is not None:
            self.guess[2][m] = False

    def update(self, pos, vel, face, dashing, here, stunned, me, walls, rows):
        """(M, 6, 2) x 3, (M, 6) x 3, me (M,) -> predict() for the rows with a dash: (which rows, which players, its outputs)."""
        M, T, r = self.M, self.ticks, np.arange(self.M)
        pos, vel, face = pos.astype(np.float32), vel.astype(np.float32), _unit(face.astype(np.float32))
        dashing = dashing & here
        first = dashing & ~self.dash
        start = np.full((M, 6), (T - 0.5) * DT, np.float32)
        start[r, me] = T * DT  # mine begins with my decision
        old_timer = self.timer
        timer = np.where(first, start, np.where(dashing, self.timer + T * DT, 0.0)).astype(np.float32)
        stun_n = np.where(stunned & here, np.where(self.stun_n > 0, self.stun_n + T, 0.5 * T), 0.0).astype(np.float32)
        push_t = np.maximum(self.push_t - T * DT, 0.0)
        push, push_dir, push_dur = self.push.copy(), self.push_dir.copy(), self.push_dur.copy()

        # what the last prediction expected, where it came true
        sure = np.zeros((M, 6), bool)
        if self.guess is not None:
            cols, at, ok, g = self.guess
            for c, j in enumerate(cols):
                w = at[ok[at]]
                q = np.nonzero(ok[at])[0]
                good = here[w, j] & (np.linalg.norm(g[0][q, c] - pos[w, j], axis=-1) < 0.25) & (g[6][q, c] == stunned[w, j]) & ~first[w, j]
                w, q = w[good], q[good]
                sure[w, j] = True
                timer[w, j] = np.where(dashing[w, j], g[1][q, c], 0.0)
                push[w, j], push_dir[w, j], push_t[w, j], push_dur[w, j] = g[2][q, c], g[3][q, c], g[4][q, c], g[5][q, c]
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
        new &= gap.min(-1) < 5.0
        push, push_dir = np.where(new, PUSH * WORLD_SCALE * 0.75 * n, push), np.where(new[..., None], _unit(apart), push_dir)
        push_t, push_dur = np.where(new, 0.2 - 1.0 * DT, push_t), np.where(new, 0.2, push_dur)
        near = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1) + 1e3 * (~here[:, None] | np.eye(6, dtype=bool))
        ram = dashing & ~sure & ~stunned & (near.min(-1) < 2.8) & (np.linalg.norm(vel, axis=-1) < 0.5 * ACTOR_SPEED_LIMIT)
        timer = np.where(ram, np.maximum(timer, (0.66 * DASH_DUR_S) + 0.5 * T * DT), timer).astype(np.float32)

        self.timer, self.push, self.push_t = timer, push.astype(np.float32), push_t.astype(np.float32)
        self.push_dir, self.push_dur, self.stun_n = push_dir.astype(np.float32), push_dur.astype(np.float32), stun_n
        self.vel, self.dash = np.where(here[..., None], vel, 0.0).astype(np.float32), dashing

        at = np.nonzero(dashing.any(1))[0]
        self.guess = None
        if at.size == 0:
            return at, np.zeros(0, np.int64), None
        cols = np.nonzero(here[at].any(0))[0]
        ix = np.ix_(at, cols)
        out, kept = predict(pos[ix], vel[ix], face[ix], dashing[ix], timer[ix], here[ix], stunned[ix] & here[ix], self.push[ix], self.push_dir[ix],
                            self.push_t[ix], self.push_dur[ix], pos[at, me[at]], walls, rows[at], keep=T)
        if kept is not None:
            self.guess = (cols, at, np.isin(r, at), kept)
        return at, cols, out
