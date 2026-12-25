"""D148 (--true-inputs): inputs that were wrong (D147), worked out from what the bot sees.

- A disc knocked out of a hand (disarm) belongs to nobody: it can't be recalled and can't kill. The game's observation goes on
  naming its old owner. Seen by: it appears while its owner is stunned (24 of 24 disarms; 2 of 518 throws).
  It becomes owner -1, "mine" 0.5 (nobody's), dropped, not returning, for every input that follows.
- The slash cooldown also starts at a parry or clash (.79 s) and is set to .10 s when a disc comes into the hand.
  A parry shows as a disc in flight that turns at full speed (39 of 40; a wall costs it a fifth of its speed).
- A thrown disc turns round when its throw time is over (.45 s, .30 s fully charged), then steers to its owner.
- Any disc that is not dropped can kill, however slow. The dash clock starts one tick later.

Kept per disc and decision; the same class runs in training (M rows) and in the match bot (1 row).
"""
from __future__ import annotations

import math

import numpy as np

from allen_bot.aimbot import B_VEL, N_DISC, N_ENEMY, V2_DISC_OFF, V2_DISC_W, V2_ENEMY_OFF, V2_ENEMY_W
from allen_bot.recall import pull
from allen_bot.physics import (DISC_BASE_SPEED_LIMIT, DISC_BASE_THROW_FORCE, DISC_CAST_R, DISC_DM, DISC_DROP_SPD, DISC_HIT_MARGIN,
                               DISC_HORIZON_TICKS, DISC_MASS, DISC_PHYS_W, DISC_RESTITUTION, DISC_WALL_STALL_EPS, DT, FREE_LERP_T,
                               INTERACTIVE_DAMP_SPD, _batch_circle_cast, _segment_closest_approach)

PARRY_CD_S, CATCH_CD_S = 0.77, 0.09  # .79 and .10, seen on average half a decision later
THROW_S, FULL_CHARGE_S = 0.45, 0.15
FAST = 0.96 * DISC_BASE_SPEED_LIMIT
TURN_COS = math.cos(math.radians(20))
PARRY_REACH = 5.0
FREE, THROWN, BACK = 0, 1, 2


class ObsFix:
    PARRY, CATCH = PARRY_CD_S / 0.66, CATCH_CD_S / 0.66  # as the cooldown inputs count: 1 = .66 s

    def __init__(self, n: int, dt: float) -> None:
        self.M, self.ticks = int(n), float(dt) * 60.0
        M = self.M
        self.tag = np.full((M, N_DISC), -9.0, np.float32)
        self.own = np.full((M, N_DISC), -9, np.int64)
        self.loose = np.zeros((M, N_DISC), bool)
        self.phase = np.zeros((M, N_DISC), np.int8)
        self.age = np.zeros((M, N_DISC), np.float32)  # ticks in this phase
        self.top = np.zeros((M, N_DISC), np.float32)  # highest speed since the throw: how far it was charged
        self.vel = np.zeros((M, N_DISC, 2), np.float32)
        self.was_dropped = np.zeros((M, N_DISC), bool)
        self.stun = np.zeros((M, 6), bool)
        self.recall = np.zeros((M, 6), np.float32)  # by player id: seconds of recalling, as of the last decision (note_recall)
        self.parried = np.zeros((M, 6), bool)  # by player id, this decision: a parry or a clash

    def reset(self, m: np.ndarray | slice) -> None:
        self.tag[m], self.own[m] = -9.0, -9
        self.loose[m] = self.was_dropped[m] = False
        self.stun[m] = self.parried[m] = False
        self.recall[m] = 0.0

    def update(self, raw: np.ndarray, wh: np.ndarray, alive: np.ndarray) -> np.ndarray:
        """Raw obs (M, 269) -> the same with the discs put right. Once per decision."""
        M, rows = self.M, np.arange(self.M)[:, None]
        out = raw.copy()
        d = out[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(M, N_DISC, V2_DISC_W)  # a view
        e = raw[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(M, N_ENEMY, V2_ENEMY_W)
        # players by id: where (from me, in units), stunned, slashing
        pos, stun, slash = np.full((M, 6, 2), 1e6, np.float32), np.zeros((M, 6), bool), np.zeros((M, 6), bool)
        me = np.clip(np.rint(raw[:, 13]).astype(np.int64), 0, 5)
        self.me, r = me, rows[:, 0]
        pos[r, me], stun[r, me], slash[r, me] = 0.0, raw[:, 11] > 0.5, raw[:, 10] > 0.5
        mi, si = np.nonzero(e[:, :, 4] > 0.5)
        pid = np.clip(np.rint(e[mi, si, 14]).astype(np.int64), 0, 5)
        pos[mi, pid], stun[mi, pid], slash[mi, pid] = e[mi, si, :2] * wh[mi], e[mi, si, 12] > 0.5, e[mi, si, 11] > 0.5

        here = d[:, :, 6] > 0.5
        tag, own = d[:, :, 11].copy(), np.rint(d[:, :, 8]).astype(np.int64)
        v = d[:, :, 2:4] * B_VEL
        spd = np.linalg.norm(v, axis=-1)
        dropped, back = d[:, :, 10] > 0.5, d[:, :, 9] > 0.5
        o = np.clip(own, 0, 5)
        hit = here[:, :, None] & (np.abs(tag[:, :, None] - self.tag[:, None, :]) < 1e-4) & (own[:, :, None] == self.own[:, None, :])
        known, j = hit.any(-1), hit.argmax(-1)
        new = here & ~known

        loose = np.where(known, self.loose[rows, j], new & stun[rows, o] & ~dropped & ~back) & ~back
        loose &= ~(known & self.was_dropped[rows, j] & ~dropped)  # picked up and thrown again between two looks
        phase = np.where(known, self.phase[rows, j], THROWN)
        age = np.where(known, self.age[rows, j] + self.ticks, 0.5 + 0.5 * self.ticks)
        top = np.maximum(np.where(known, self.top[rows, j], 0.0), np.minimum(spd, 2.25 * DISC_BASE_SPEED_LIMIT))

        v0 = self.vel[rows, j]
        s0 = np.linalg.norm(v0, axis=-1)
        turned = (v * v0).sum(-1) < TURN_COS * spd * s0
        parry = known & ~loose & ~dropped & ~back & turned & (spd > FAST) & (s0 > 1.0)
        self.parried[:] = False
        if parry.any():
            a, k = np.nonzero(parry)
            dist = np.where(slash[a], np.linalg.norm(pos[a] - d[a, k, None, :2] * wh[a, None], axis=-1), 1e9)
            who = dist.argmin(-1)
            ok = dist[np.arange(len(a)), who] < PARRY_REACH
            self.parried[a[ok], who[ok]] = True
            again = ok & (who == own[a, k])  # parried by its own thrower: a new, fully charged throw time of .45 s
            phase[a, k] = np.where(again, THROWN, FREE)
            age[a, k] = 1.0
            top[a, k] = DISC_BASE_SPEED_LIMIT
        clash = slash & stun & ~self.stun & (slash.sum(-1, keepdims=True) > 1)
        self.parried |= clash
        self.stun = np.where(alive[:, None], stun, self.stun)

        start = back & (phase != BACK)
        age = np.where(start, np.where(phase == THROWN, np.clip(age - self.turn_tick(top), 0.0, self.ticks), 99.0), age)
        phase = np.where(back, BACK, np.where(phase == BACK, FREE, phase))  # back and then not: it met a wall
        phase = np.where(loose | dropped | (own < 0), FREE, phase).astype(np.int8)

        L = alive & True
        for name, x in (("tag", np.where(here, tag, -9.0)), ("own", np.where(here, own, -9)), ("loose", loose & here), ("phase", phase),
                        ("age", age), ("top", top), ("vel", v), ("was_dropped", dropped)):
            getattr(self, name)[L] = x[L]

        lo = loose & here
        d[:, :, 7] = np.where(lo, 0.5, d[:, :, 7])
        d[:, :, 8] = np.where(lo, -1.0, d[:, :, 8])
        d[:, :, 9] = np.where(lo, 0.0, d[:, :, 9])
        d[:, :, 10] = np.where(lo, 1.0, d[:, :, 10])
        return out

    def note_recall(self, rec) -> None:
        """After RecallTracker.update: who is recalling, for the next decision's predictions."""
        self.recall = rec.opp_t.copy()
        self.recall[np.arange(self.M), self.me] = rec.t_rec

    @staticmethod
    def throw_s(top: np.ndarray) -> np.ndarray:
        """Highest speed -> length of the throw. The limit is 25.6 * (1 + charge / 2)^2."""
        return THROW_S - FULL_CHARGE_S * np.clip(2.0 * (np.sqrt(np.maximum(top / DISC_BASE_SPEED_LIMIT, 1.0)) - 1.0), 0.0, 1.0)

    @classmethod
    def turn_tick(cls, top: np.ndarray) -> np.ndarray:
        return np.rint(cls.throw_s(top) / DT) + 1.0


STEP, CHORD = 2, 2  # ticks: a wall check every step, or the way to the wall goes on behind it


def rollout_steered(pos, vel, thrown, age, top, owner_pos, target, walls, arena_ids=None, H: int = DISC_HORIZON_TICKS, return_traj=False, recall=None):
    """Discs that are thrown or on their way back: straight on under thrust until the throw time is over, then steering to the owner.
    Same outputs as physics.rollout_discs. pos, vel, owner_pos, target (K, 2) in units; thrown (K,) bool; age (K,) ticks in that phase."""
    K = len(pos)
    f = np.zeros((K, DISC_PHYS_W), np.float32)
    traj = np.zeros((K, H + 1, 2), np.float32) if return_traj else None
    if K == 0:
        return f, traj
    pull_t = np.zeros(K, np.float32) if recall is None else recall.astype(np.float32).copy()  # seconds its owner has been recalling it; 0 = isn't
    pulls = pull_t > 0
    p, v = pos.astype(np.float32).copy(), vel.astype(np.float32).copy()
    dur = ObsFix.throw_s(top) / DT  # ticks
    left = np.where(thrown, np.maximum(ObsFix.turn_tick(top) - age, 0.0), 0.0)  # ticks until it turns
    t_back = np.where(thrown, 0.0, age).astype(np.float32)
    charge = (THROW_S - dur * DT) / FULL_CHARGE_S
    kick = DISC_BASE_THROW_FORCE / DISC_MASS * DT
    cap = np.maximum(top, DISC_BASE_SPEED_LIMIT)
    s = np.linalg.norm(v, axis=-1)
    head = v / np.maximum(s, 1e-5)[:, None]
    free, fs = np.zeros(K, bool), np.zeros(K, np.float32)
    miss = np.linalg.norm(p - target, axis=-1)
    t_ca, at = np.zeros(K, np.float32), p.copy()
    met, t_wall, post = np.zeros(K, bool), np.full(K, H * DT, np.float32), np.zeros(K, bool)
    p0, dm = p.copy(), DISC_DM
    if traj is not None:
        traj[:, 0] = p
    for k in range(STEP, H + 1, STEP):
        before = p.copy()
        for q in range(STEP):
            n = k - STEP + q + 1  # this tick
            going = thrown & (n <= left)
            to = owner_pos - p
            to /= np.maximum(np.linalg.norm(to, axis=-1, keepdims=True), 1e-5)
            u = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-5)
            push_out = kick * (1.0 + charge) * np.cos(0.5 * np.pi * np.minimum((age + n) / dur, 1.0))
            push_back = kick * (1.0 - np.cos(0.5 * np.pi * np.minimum(t_back / dur, 1.0)))
            fs = fs * (1.0 - FREE_LERP_T) ** 2
            a = np.where(free[:, None], u * (fs / DISC_MASS * DT)[:, None], np.where(going[:, None], head * push_out[:, None], to * push_back[:, None]))
            if pulls.any():
                a = a + to * (kick * pull(pull_t) * pulls)[:, None]
                pull_t = pull_t + DT
            t_back = t_back + (~going)
            v = (v + a) * dm
            s = np.linalg.norm(v, axis=-1)
            v *= (np.minimum(s, cap) / np.maximum(s, 1e-5))[:, None]
            p = p + v * DT
        if k % CHORD == 0 or k >= H:
            c = p - p0
            n = np.linalg.norm(c, axis=-1)
            c = c / np.maximum(n, 1e-6)[:, None]
            w, dist, nx, ny, inter = _batch_circle_cast(walls, arena_ids, p0[:, 0], p0[:, 1], c[:, 0], c[:, 1], n, DISC_CAST_R)
            if w.any():
                vi = v[w]
                si = np.linalg.norm(vi, axis=-1)
                vi = np.where((inter[w] & (si > INTERACTIVE_DAMP_SPD))[:, None], vi * 0.8, vi)
                nb = np.stack([nx[w], ny[w]], -1)
                vr = (vi - 2.0 * (vi * nb).sum(-1, keepdims=True) * nb) * DISC_RESTITUTION
                sr = np.linalg.norm(vr, axis=-1)
                rest = np.maximum(n[w] - dist[w], 0.0) * sr / np.maximum(si, 1e-5)  # what is left of this stretch, after the wall
                p[w] = p0[w] + c[w] * np.maximum(dist[w] - DISC_WALL_STALL_EPS, 0.0)[:, None] + vr * (rest / np.maximum(sr, 1e-5))[:, None]
                v[w] = vr
                head[w] = vr / np.maximum(sr, 1e-5)[:, None]
                t_wall = np.where(w & ~met, k * DT, t_wall)
                met |= w
                lands = w & ~(thrown & (k <= left))  # one on its way back falls out of its turn; a thrown one flies on
                free |= lands
                fs = np.where(lands, np.linalg.norm(v, axis=-1) * DISC_RESTITUTION, fs)
            p0 = p.copy()
        if traj is not None:
            traj[:, k - 1], traj[:, k] = 0.5 * (before + p), p
        kills = ~free | (np.linalg.norm(v, axis=-1) > DISC_DROP_SPD)
        tc, m, where = _segment_closest_approach(before, p, np.full(K, (k - STEP) * DT, np.float32), np.full(K, k * DT, np.float32), target)
        near = kills & (m < miss)
        miss, t_ca, at = np.where(near, m, miss), np.where(near, tc, t_ca), np.where(near[:, None], where, at)
        post |= met & kills & (m < 2.0)
    f[:, 0] = np.clip(t_ca / (H * DT), 0.0, 1.0)
    f[:, 1] = np.clip(miss / 5.0, 0.0, 2.0)
    f[:, 2] = miss < DISC_HIT_MARGIN
    f[:, 3], f[:, 4], f[:, 5] = met, np.clip(t_wall / (H * DT), 0.0, 1.0), post
    f[:, 6:8] = at - target
    return f, traj
