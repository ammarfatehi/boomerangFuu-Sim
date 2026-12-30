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
        p += u * np.where(hit, np.maximum(dist - 1e-3, 0.0) * DT, sp * DT)[:, None]  # Projectile.cs scales the way to the wall by the time step too: it all but stands still in that tick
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


# --- the preview the net sees -------------------------------------------------------------------------------------------
SLICE_ENDS = (6, 12, 21, 33, 60)  # ticks after the release: 0.1, 0.2, 0.35, 0.55, 1 s
N_THROW, N_RECALL = 16, 2  # stick directions; leave the disc alone / hold recall
PREVIEW_DIM = (N_THROW + N_RECALL) * len(SLICE_ENDS)
NEAR = 1.5  # closeness = exp(-miss / NEAR); a hit is a miss distance under ~0.9
LEAD = 2  # ticks between this observation and the earliest release (one decision)
CATCH_R = 1.0
WALK_MAX, WALK_KEEP_S, DRAG = 8.0, 0.25, 11.0
_ANG = np.arange(N_THROW) * (2 * np.pi / N_THROW)
THROW_DIRS = np.stack([np.cos(_ANG), np.sin(_ANG)], -1)


def drift(vel: np.ndarray, ticks: np.ndarray) -> np.ndarray:
    """Best simple guess of how far a player moves (D108): walks on for 0.25 s, and dash speed fades with drag.
    vel (K, 2) -> (T, K, 2)."""
    s = np.hypot(vel[:, 0], vel[:, 1])
    w = np.minimum(s, WALK_MAX)
    t = np.asarray(ticks, np.float64)[:, None] * DT
    d = w * np.minimum(t, WALK_KEEP_S) + (s - w) * (1.0 - np.exp(-DRAG * t)) / DRAG
    return d[:, :, None] * (vel / np.maximum(s, 1e-6)[:, None])[None]


def closest(d: dict, owner: np.ndarray, enemy: np.ndarray, walls, aid=None, recall=None, enemy_dashing=None) -> np.ndarray:
    """(K, slices): smallest distance between the disc, while it can kill, and the enemy within each slice (inf if none)."""
    P, V, _, S = trace(d, owner, enemy, walls, aid, recall, enemy_dashing)
    rel = P - enemy
    prev = np.concatenate([(d["p"] - enemy[0])[None], rel[:-1]])
    seg = rel - prev
    a = np.clip(-(prev * seg).sum(-1) / np.maximum((seg * seg).sum(-1), 1e-9), 0.0, 1.0)
    miss = np.sqrt(((prev + a[..., None] * seg) ** 2).sum(-1))
    caught = np.cumsum((S != THROWN) & (((P - owner) ** 2).sum(-1) < CATCH_R ** 2), 0) > 0
    miss = np.where(lethal(V) & ~caught, miss, np.inf)
    return np.stack([miss[s:e].min(0) for s, e in zip((0,) + SLICE_ENDS[:-1], SLICE_ENDS)], -1)


def preview_miss(raw: np.ndarray, wh: np.ndarray, center: np.ndarray, walls, aid: np.ndarray | None = None, dirs: np.ndarray = THROW_DIRS,
                 aim: np.ndarray | None = None):
    """raw (M, 269) obs -> miss distances (M, len(dirs), slices) for a throw one decision from now with the current charge,
    and (M, 2, slices) for my flying disc left alone / recalled. inf where it does not apply.
    aim (M, 2): the oldest stick direction of the last 10 aiming ticks (zeros: not aiming); without it, the facing."""
    from allen_bot.aimbot import B_VEL, N_DISC, P_VEL, V2_DISC_OFF, V2_DISC_W, V2_ENEMY_OFF

    M, n, L = len(raw), len(dirs), len(SLICE_ENDS)
    raw = raw.astype(np.float64)
    thr, rec = np.full((M, n, L), np.inf), np.full((M, N_RECALL, L), np.inf)
    foe = raw[:, V2_ENEMY_OFF:V2_ENEMY_OFF + 15]
    disc = raw[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(M, N_DISC, V2_DISC_W)
    out = (disc[:, :, 6] > 0.5) & (disc[:, :, 7] > 0.5)
    here = foe[:, 4] > 0.5
    ticks = np.arange(1, SLICE_ENDS[-1] + 1)
    me, ev, mv = center + raw[:, :2] * wh / 2, foe[:, 2:4] * P_VEL, raw[:, 2:4] * P_VEL
    en = me + foe[:, :2] * wh
    for kind, rows in ((0, np.nonzero(here & (raw[:, 6] > 0.5))[0]), (1, np.nonzero(here & out.any(1))[0])):
        if not len(rows):
            continue
        k = n if kind == 0 else N_RECALL
        r = np.repeat(rows, k)
        off = LEAD if kind == 0 else 0
        own = me[r] + drift(mv[r], ticks + off)
        foe_p = en[r] + drift(ev[r], ticks + off)
        dash = np.repeat((foe[r, 10] > 0.5)[None], len(ticks), 0) & (ticks <= 6)[:, None]
        if kind == 0:
            f, dd, ch = raw[r, 4:6], np.tile(dirs, (len(rows), 1)), raw[r, 8]
            d = launch(me[r] + drift(mv[r], np.array([off]))[0], mv[r], dd, ch + LEAD * DT, facing=f,
                       aim_from=np.where((ch > 0.05)[:, None], f, dd) if aim is None else
                       np.where((np.abs(aim[r]).sum(-1) > 1e-6)[:, None], aim[r], dd))
            hold = None
        else:
            q = np.repeat(disc[rows, out[rows].argmax(1)], k, 0)
            K = len(r)
            v = q[:, 2:4] * B_VEL
            back = q[:, 9] > 0.5
            d = dict(p=me[r] + q[:, :2] * wh[r], v=v, state=np.where(back, RETURNING, np.where(q[:, 10] > 0.5, FREE, THROWN)),
                     t=np.full(K, 0.2), ret_t=np.full(K, 0.2), fs=np.zeros(K), ap=np.zeros(K), dur=np.full(K, 0.45),
                     tdir=v / np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-9)[:, None], lim=np.full(K, DISC_BASE_SPEED_LIMIT * 1.5),
                     home=np.ones(K, bool), spin=np.zeros(K))
            hold = np.repeat((np.arange(K) % N_RECALL == 1)[None], len(ticks), 0)
        c = closest(d, own, foe_p, walls, None if aid is None else aid[r], hold, dash)
        (thr if kind == 0 else rec)[rows] = c.reshape(len(rows), k, L)
    return thr, rec


def preview(raw: np.ndarray, wh: np.ndarray, center: np.ndarray, walls, aid: np.ndarray | None = None,
            aim: np.ndarray | None = None) -> np.ndarray:
    """(M, PREVIEW_DIM) closeness in 0..1, one group of slices per option."""
    thr, rec = preview_miss(raw, wh, center, walls, aid, aim=aim)
    return np.exp(-np.concatenate([thr, rec], 1) / NEAR).reshape(len(raw), -1).astype(np.float32)


def fast_preview(walls: list[ArenaWalls]):
    """Rust version of `preview` for training, or None if this build of the sim does not have it."""
    try:
        from bfu_sim._sim_core import AllenShots
    except ImportError:
        return None
    core = AllenShots()
    for w in walls:
        segs = np.concatenate([w.seg_a, w.seg_dir, w.seg_len[:, None], w.seg_inter[:, None]], 1).astype(np.float64)
        cirs = np.concatenate([w.cir_c, w.cir_r[:, None], w.cir_inter[:, None]], 1).astype(np.float64)
        pts = np.concatenate([w.cir_c - w.cir_r[:, None], w.cir_c + w.cir_r[:, None]]) if len(w.cir_c) else np.zeros((1, 2))
        core.add_arena(segs.reshape(-1, 6), cirs.reshape(-1, 4), [float(v) for v in (pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max())])

    def run(raw: np.ndarray, wh: np.ndarray, center: np.ndarray, aid: np.ndarray, aim: np.ndarray | None = None) -> np.ndarray:
        return core.preview(np.ascontiguousarray(raw, np.float32), np.ascontiguousarray(wh, np.float64),
                            np.ascontiguousarray(center, np.float64), np.ascontiguousarray(aid, np.int64),
                            None if aim is None else np.ascontiguousarray(aim, np.float64))
    return run
