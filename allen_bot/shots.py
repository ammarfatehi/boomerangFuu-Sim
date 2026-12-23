"""D108: where would my disc go? Tick-by-tick path of a throw or a recall, from what the bot can see (numpy).

Copies sim_core's disc: launch, thrust, homing, drag, one bounce after another off static walls, the turn back to the
owner after at most 0.45 s, the curve of a flicked aim, and the pull of a held recall. Left out: portals, gates, props.
`trace` follows K discs; the owner's and the enemy's positions per tick are inputs, so a test can feed the real ones.
"""
from __future__ import annotations

import math

import numpy as np

from allen_bot.physics import (
    ArenaWalls,
    DISC_BASE_SPEED_LIMIT,
    DISC_BASE_THROW_FORCE,
    DISC_CAST_R,
    DISC_DM,
    DISC_DROP_SPD,
    DISC_MASS,
    DISC_RESTITUTION,
    DT,
    FREE_LERP_T,
    INTERACTIVE_DAMP_SPD,
    WORLD_SCALE,
    _batch_circle_cast,
)

MIN_CHARGE_S, MAX_CHARGE_S = 0.1, 1.0
RECALL_RAMP_S = 4.0  # the pull of a held recall grows this slowly
SPAWN_DIST = 0.75 / WORLD_SCALE
HOMING_R = 7.0 / WORLD_SCALE
DZ = 0.5 / WORLD_SCALE
ACC = DISC_BASE_THROW_FORCE / DISC_MASS * DT  # speed gained per tick at full force
THROWN, RETURNING, FREE = 0, 1, 2


def aim_power(charge_s: np.ndarray) -> np.ndarray:
    t = np.clip((charge_s - MIN_CHARGE_S) / (MAX_CHARGE_S - MIN_CHARGE_S), 0.0, 1.0)
    return 1.0 - np.cos(0.5 * math.pi * t)


def launch(pos: np.ndarray, vel: np.ndarray, direction: np.ndarray, charge_s: np.ndarray, facing: np.ndarray | None = None,
           aim_from: np.ndarray | None = None) -> dict:
    """Disc state right after a throw by a player at `pos` moving with `vel` (K, 2), in a unit `direction` (K, 2).
    The direction is the stick of the tick BEFORE the release. `facing` (K, 2) is where the body points: the disc starts
    there. `aim_from` (K, 2) is the oldest remembered aim direction: a turn since then curves the throw."""
    if facing is None:
        facing = direction
    spin = np.zeros(len(pos))
    if aim_from is not None:
        dot = np.clip((direction * aim_from).sum(-1), -1.0, 1.0)
        cross = direction[:, 0] * aim_from[:, 1] - direction[:, 1] * aim_from[:, 0]
        spin = np.clip(np.degrees(np.arccos(dot)) * np.where(cross < 0.0, -1.0, 1.0), -90.0, 90.0)
    ap = aim_power(np.asarray(charge_s, dtype=np.float64))
    v = direction * (ACC * 9.0 * (1.0 + ap))[:, None] + vel
    return dict(p=pos + facing * SPAWN_DIST, v=v, state=np.zeros(len(pos), np.int64), t=np.zeros(len(pos)), ret_t=np.zeros(len(pos)),
                fs=np.zeros(len(pos)), ap=ap, dur=0.45 - 0.15 * ap, tdir=direction.astype(np.float64).copy(),
                lim=DISC_BASE_SPEED_LIMIT * (1.0 + 0.5 * ap) ** 2, home=np.ones(len(pos), bool), spin=spin)


def trace(d: dict, owner: np.ndarray, enemy: np.ndarray, walls: ArenaWalls | list[ArenaWalls], aid: np.ndarray | None = None,
          recall: np.ndarray | None = None, enemy_dashing: np.ndarray | None = None, recall_dur: float = RECALL_RAMP_S):
    """owner, enemy (T, K, 2): positions during tick 1..T. recall (T, K) bool: throw button held in that tick.
    Returns pos (T, K, 2), speed (T, K), bounces (T, K), state (T, K)."""
    T, K = owner.shape[:2]
    p, v = d["p"].astype(np.float64).copy(), d["v"].astype(np.float64).copy()
    st, t, rt, fs, tdir, home = (d[k].copy() for k in ("state", "t", "ret_t", "fs", "tdir", "home"))
    ap, dur, lim = d["ap"], d["dur"], d["lim"]
    spin, sgn, rdir = d["spin"].copy(), np.where(d["spin"] >= 0.0, 1.0, -1.0), np.zeros((K, 2))
    rch, nb = np.zeros(K), np.zeros(K, np.int64)
    P, V, B, S = np.zeros((T, K, 2)), np.zeros((T, K)), np.zeros((T, K), np.int64), np.zeros((T, K), np.int64)
    for k in range(T):
        sp = np.hypot(v[:, 0], v[:, 1])
        u = v / np.maximum(sp, 1e-9)[:, None]
        thr, ret, free = st == THROWN, st == RETURNING, st == FREE
        # homing towards the enemy
        e = enemy[k] - p
        ed = np.hypot(e[:, 0], e[:, 1])
        eu = e / np.maximum(ed, 1e-9)[:, None]
        h = thr & home & (ed < HOMING_R * (1.0 + ap)) & ((eu * u).sum(-1) > 0.75)
        if enemy_dashing is not None:
            h &= ~enemy_dashing[k]
        if h.any():
            i = np.nonzero(h)[0]
            seen = ~_batch_circle_cast(walls, None if aid is None else aid[i], p[i, 0], p[i, 1], eu[i, 0], eu[i, 1], ed[i], 1e-3)[0]
            i = i[seen]
            w = v[i] + eu[i] * (ACC * (1.25 + 3.0 * ap[i]))[:, None]
            wm = np.hypot(w[:, 0], w[:, 1])
            v[i] = w * np.minimum(1.0, sp[i] / np.maximum(wm, 1e-9))[:, None]
        # pull back to the owner
        o = owner[k] - p
        ou = o / np.sqrt((o * o).sum(-1) + DZ * DZ)[:, None]
        if ret.any():
            f = np.where(rt < dur, 1.0 - np.cos(0.5 * math.pi * np.minimum(rt / dur, 1.0)), 1.0)
            v += (ou * (ACC * f)[:, None]) * ret[:, None]
            rt += DT * ret
            rdir = np.where(ret[:, None], ou, rdir)
        if free.any():
            fs = np.where(free, fs * (1.0 - FREE_LERP_T), fs)
            v += u * (fs / DISC_MASS * DT * free)[:, None]
        if spin.any():  # sideways push: along the throw direction first, along the way back later
            st_t = (k + 1) * DT
            sw = dur * 1.2
            early = st_t <= sw
            b = np.where(early[:, None], tdir, rdir)
            side = np.where(early[:, None], np.stack([b[:, 1], -b[:, 0]], -1), np.stack([-b[:, 1], b[:, 0]], -1)) * sgn[:, None]
            ramp = np.where(st_t < sw, 1.0 + (st_t / sw - 1.0) ** 3, 1.0)
            s0 = np.hypot(v[:, 0], v[:, 1])
            w = v + side * (ACC * np.abs(spin) / 90.0 * ramp)[:, None]
            v = w * np.minimum(1.0, s0 / np.maximum(np.hypot(w[:, 0], w[:, 1]), 1e-9))[:, None]
        if recall is not None and recall[k].any():
            rec = recall[k]
            rch = np.where(rec, np.where(rch < 1.4, rch + DT / recall_dur, rch), 0.0)
            q = np.clip(1.0 - (rch - 1.0) ** 4 - 0.2, 0.0, 1.0)
            v += ou * (ACC * q * rec)[:, None]
        else:
            rch[:] = 0.0
        # thrust, then the turn back
        push = thr & (t < dur)
        t = np.where(push, t + DT, t)
        v += tdir * (ACC * (1.0 + ap) * np.clip(np.cos(0.5 * math.pi * t / dur), 0.0, 1.0) * push)[:, None]
        st = np.where(thr & ~push, RETURNING, st)
        if free.any():
            fs = np.where(free, fs * (1.0 - FREE_LERP_T), fs)
            v += u * (fs / DISC_MASS * DT * free)[:, None]
        v *= DISC_DM
        sp = np.hypot(v[:, 0], v[:, 1])
        v *= np.minimum(1.0, lim / np.maximum(sp, 1e-9))[:, None]
        sp = np.minimum(sp, lim)
        u = v / np.maximum(sp, 1e-9)[:, None]
        hit, dist, nx, ny, inter = _batch_circle_cast(walls, aid, p[:, 0], p[:, 1], u[:, 0], u[:, 1], sp * DT, DISC_CAST_R)
        p += u * np.where(hit, np.maximum(dist - 1e-3, 0.0), sp * DT)[:, None]
        if hit.any():
            i = np.nonzero(hit)[0]
            w = np.where((inter[i] & (sp[i] > INTERACTIVE_DAMP_SPD))[:, None], v[i] * 0.8, v[i])
            n = np.stack([nx[i], ny[i]], -1).astype(np.float64)
            v[i] = (w - 2.0 * (w * n).sum(-1, keepdims=True) * n) * DISC_RESTITUTION
            nb[i] += 1
            home[i] = False
            spin[i] = 0.0
            j = i[st[i] == THROWN]
            t[j] -= 0.01 * (t[j] > 0.1 * dur[j])
            tdir[j] = v[j] / np.maximum(np.hypot(v[j, 0], v[j, 1]), 1e-9)[:, None]
            r = i[(st[i] == RETURNING) & ((ou[i] * u[i]).sum(-1) > 0.01)]
            st[r] = FREE
            fs[r] = np.hypot(v[r, 0], v[r, 1]) * DISC_RESTITUTION
        P[k], V[k], B[k], S[k] = p, np.hypot(v[:, 0], v[:, 1]), nb, st
    return P, V, B, S


def lethal(speed: np.ndarray) -> np.ndarray:
    return speed > DISC_DROP_SPD
