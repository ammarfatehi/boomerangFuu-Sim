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

from allen_bot.aimbot import B_VEL, N_DISC, N_ENEMY, P_VEL, V2_DISC_OFF, V2_DISC_W, V2_ENEMY_OFF, V2_ENEMY_W
from allen_bot.dashpath import Dashes
from allen_bot.recall import pull
from allen_bot.physics import (DISC_BASE_SPEED_LIMIT, DISC_BASE_THROW_FORCE, DISC_CAST_R, DISC_DM, DISC_DROP_SPD, 
                               DISC_HORIZON_TICKS, DISC_LETHAL_R, DISC_MASS, DISC_PHYS_W, DISC_RESTITUTION, DISC_WALL_STALL_EPS, DT, FREE_LERP_T,
                               INTERACTIVE_DAMP_SPD, WORLD_SCALE, _batch_circle_cast, _segment_closest_approach)

PARRY_CD_S, CATCH_CD_S = 0.77, 0.09  # .79 and .10, seen on average half a decision later
THROW_S, FULL_CHARGE_S = 0.45, 0.15
FAST = 0.96 * DISC_BASE_SPEED_LIMIT
KEEPS = 0.93  # a parried disc has at least .95 of its speed, one that met a wall .8 (.92 at most)
TURN_COS = math.cos(math.radians(20))
PARRY_REACH = 5.0
CLASH_REACH = 5.0  # units between two players whose swings met (seen: up to 3.1)
KICK = DISC_BASE_THROW_FORCE / DISC_MASS * DT  # units/s a tick at full force
DZ = 0.5 / WORLD_SCALE  # a disc flies that much above its owner's middle
CATCH_R = 2.1755 / WORLD_SCALE
PORTAL_R = 0.7125 / WORLD_SCALE
RELIFT_SPD = 22.5 / WORLD_SCALE
FREE, THROWN, BACK = 0, 1, 2
# D153: how long a stun lasts, in ticks, by what began it (every stun in 288 real rounds; nothing in between)
STUN_DISARM, STUN_DASHES, STUN_SHOVE, STUN_DASHED, STUN_CLASH, STUN_CATCH = 48.0, 41.0, 30.0, 25.0, 25.0, 9.0


class ObsFix:
    PARRY, CATCH = PARRY_CD_S / 0.66, CATCH_CD_S / 0.66  # as the cooldown inputs count: 1 = .66 s

    def __init__(self, n: int, dt: float) -> None:
        self.M, self.ticks = int(n), float(dt) * 60.0
        self.traj = None  # the discs followed in this decision: (rows, slots, where after each tick)
        if self.ticks < 1.5:  # one look a tick: nothing is seen late
            self.PARRY, self.CATCH = 0.785 / 0.66, 0.10 / 0.66
        M = self.M
        self.tag = np.full((M, N_DISC), -9.0, np.float32)
        self.own = np.full((M, N_DISC), -9, np.int64)
        self.loose = np.zeros((M, N_DISC), bool)
        self.phase = np.zeros((M, N_DISC), np.int8)
        self.age = np.zeros((M, N_DISC), np.float32)  # ticks in this phase
        self.top = np.zeros((M, N_DISC), np.float32)  # highest speed since the throw: how far it was charged
        self.vel = np.zeros((M, N_DISC, 2), np.float32)
        self.hit = np.full((M, N_DISC), 99.0, np.float32)  # ticks since it was last knocked away
        self.aim = np.zeros((M, N_DISC), np.float32)  # how far it was charged (1 after a parry, until it drops)
        self.was_dropped = np.zeros((M, N_DISC), bool)
        self.stun = np.zeros((M, 6), bool)
        self.stun_left = np.zeros((M, 6), np.float32)  # D153: by player id, ticks until the stun is over
        self.was_dash, self.was_armed = np.zeros((M, 6), bool), np.zeros((M, 6), bool)  # at the last look
        self.recall = np.zeros((M, 6), np.float32)  # by player id: seconds of recalling (note_recall, once per decision)
        self.pull, self.pull_ok = np.zeros((M, 6), np.float32), np.zeros((M, 6), bool)
        self.dashes = Dashes(M, self.ticks)
        self.parried = np.zeros((M, 6), bool)  # by player id, this decision: a parry or a clash
        self.strict = np.zeros(M, bool)  # D243 (map_truth): rows in which a bounce off a wall is not taken for a parry, and only armed players parry
        self.since = np.full((M, 6), 99.0, np.float32)  # ticks since then

    def reset(self, m: np.ndarray | slice) -> None:
        self.tag[m], self.own[m] = -9.0, -9
        self.loose[m] = self.was_dropped[m] = False
        self.stun[m] = self.parried[m] = self.was_dash[m] = self.was_armed[m] = False
        self.stun_left[m] = 0.0
        self.since[m] = 99.0
        self.recall[m] = 0.0
        self.dashes.reset(m)

    def update(self, raw: np.ndarray, wh: np.ndarray, alive: np.ndarray) -> np.ndarray:
        """Raw obs (M, 269) -> the same with the discs put right. Once per decision."""
        M, rows = self.M, np.arange(self.M)[:, None]
        out = raw.copy()
        d = out[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(M, N_DISC, V2_DISC_W)  # a view
        e = raw[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(M, N_ENEMY, V2_ENEMY_W)
        # players by id: where (from me, in units), stunned, slashing
        pos, stun, slash, armed = np.full((M, 6, 2), 1e6, np.float32), np.zeros((M, 6), bool), np.zeros((M, 6), bool), np.zeros((M, 6), bool)
        me = np.clip(np.rint(raw[:, 13]).astype(np.int64), 0, 5)
        self.me, r = me, rows[:, 0]
        pos[r, me], stun[r, me], slash[r, me], armed[r, me] = 0.0, raw[:, 11] > 0.5, raw[:, 10] > 0.5, raw[:, 6] > 0.5
        mi, si = np.nonzero(e[:, :, 4] > 0.5)
        pid = np.clip(np.rint(e[mi, si, 14]).astype(np.int64), 0, 5)
        pos[mi, pid], stun[mi, pid], slash[mi, pid], armed[mi, pid] = e[mi, si, :2] * wh[mi], e[mi, si, 12] > 0.5, e[mi, si, 11] > 0.5, e[mi, si, 7] > 0.5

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
        back_again = known & loose & (age > 3.5) & (age < 12.0) & (spd > 0.985 * DISC_BASE_SPEED_LIMIT)
        loose &= ~back_again  # thrown in the very moment its owner was stunned: a disc that was knocked out slows down at once
        phase = np.where(back_again, THROWN, phase)
        parry = known & ~loose & ~dropped & ~back & turned & (spd > FAST) & (s0 > 1.0)
        parry &= ~self.strict[:, None] | (spd > KEEPS * s0)  # a charged disc is still that fast after a wall, which takes a fifth of its speed
        self.parried[:] = False
        if parry.any():
            a, k = np.nonzero(parry)
            dist = np.where(slash[a] & (armed[a] | ~self.strict[a, None]), np.linalg.norm(pos[a] - d[a, k, None, :2] * wh[a, None], axis=-1), 1e9)
            who = dist.argmin(-1)
            ok = dist[np.arange(len(a)), who] < PARRY_REACH
            self.parried[a[ok], who[ok]] = True
            again = ok & (who == own[a, k])  # parried by its own thrower: a new, fully charged throw time of .45 s
            phase[a, k] = np.where(again, THROWN, FREE)
            age[a, k] = 1.0
            top[a, k] = DISC_BASE_SPEED_LIMIT
        hit = np.where(parry, 1.0, np.where(known, self.hit[rows, j] + self.ticks, 99.0))
        aim = np.where(parry, 1.0, np.where(known & (self.aim[rows, j] == 1.0), 1.0, np.clip(2.0 * (np.sqrt(np.maximum(top / DISC_BASE_SPEED_LIMIT, 1.0)) - 1.0), 0.0, 0.999)))
        aim = np.where(dropped, 0.0, aim)
        clash = self._clash(raw, e, pos, slash & stun, r, me, mi, si, pid, alive)
        self.parried |= clash
        self._stuns(raw, e, stun, clash, r, me, mi, si, pid, alive)
        self.stun = np.where(alive[:, None], stun, self.stun)

        start = back & (phase != BACK)
        age = np.where(start, np.where(phase == THROWN, np.clip(age - self.turn_tick(top), 0.0, self.ticks), 99.0), age)
        met = ~back & (phase == BACK)  # back and then not: it met a wall
        phase, age = np.where(back, BACK, np.where(met, FREE, phase)), np.where(met, 1.0, age)
        phase = np.where(loose | dropped | (own < 0), FREE, phase).astype(np.int8)

        self._see_age(d, v, spd, phase, age, top, here & ~loose, own, pos, wh, known & ~parry & ~turned)
        L = alive & True
        for name, x in (("tag", np.where(here, tag, -9.0)), ("own", np.where(here, own, -9)), ("loose", loose & here), ("phase", phase),
                        ("age", age), ("top", top), ("vel", v), ("was_dropped", dropped), ("hit", hit), ("aim", aim)):
            getattr(self, name)[L] = x[L]

        self._see_pull(d, v, spd, phase, age, top, here & ~loose, own, pos, wh, dropped, known & ~parry & ~turned)

        lo = loose & here
        d[:, :, 7] = np.where(lo, 0.5, d[:, :, 7])
        d[:, :, 8] = np.where(lo, -1.0, d[:, :, 8])
        d[:, :, 9] = np.where(lo, 0.0, d[:, :, 9])
        d[:, :, 10] = np.where(lo, 1.0, d[:, :, 10])
        return out

    def _stuns(self, raw, e, stun, clash, r, me, mi, si, pid, alive) -> None:
        """D153: starts the clock of a stun by its cause, and runs it down."""
        dash, armed = np.zeros((self.M, 6), bool), np.zeros((self.M, 6), bool)
        dash[r, me], armed[r, me] = raw[:, 9] > 0.5, raw[:, 6] > 0.5
        dash[mi, pid], armed[mi, pid] = e[mi, si, 10] > 0.5, e[mi, si, 7] > 0.5
        new = stun & ~self.stun
        both = new & (new.sum(1, keepdims=True) > 1)
        lost, caught = self.was_armed & ~armed, armed & ~self.was_armed & self.was_dash
        slash = np.zeros((self.M, 6), bool)
        slash[r, me], slash[mi, pid] = raw[:, 10] > 0.5, e[mi, si, 11] > 0.5
        swung = (slash & ~dash & ~self.was_dash).any(1, keepdims=True) & ~slash  # somebody else swings and nobody ran into me
        n = np.where(clash, STUN_CLASH, np.where(both, STUN_DASHES, np.where(lost, STUN_DISARM, np.where(caught, STUN_CATCH, np.where(swung, STUN_SHOVE, STUN_DASHED)))))
        left = np.where(new, n - 0.5 * self.ticks, np.maximum(self.stun_left - self.ticks, 1.0)) * stun  # seen half a look late on average
        a = alive[:, None]
        self.stun_left = np.where(a, left, self.stun_left).astype(np.float32)
        self.was_dash, self.was_armed = np.where(a, dash, self.was_dash), np.where(a, armed, self.was_armed)

    def _clash(self, raw, e, pos, both, r, me, mi, si, pid, alive) -> np.ndarray:
        """Two swings that meet: both armed, both stunned, thrown straight apart at the same speed. (The slashing flag stays on after it, and a
        dash into a swinging player or an empty-handed swing stuns too, but only the one that is hit.)"""
        vel, armed = np.zeros((self.M, 6, 2), np.float32), np.zeros((self.M, 6), bool)
        vel[r, me], armed[r, me] = raw[:, 2:4] * P_VEL, raw[:, 6] > 0.5
        vel[mi, pid], armed[mi, pid] = e[mi, si, 2:4] * P_VEL, e[mi, si, 7] > 0.5
        self.since = self.since + self.ticks
        both = both & armed
        out = np.zeros((self.M, 6), bool)
        for a in np.nonzero(both.sum(-1) > 1)[0]:
            w = np.nonzero(both[a])[0]
            for x, i in enumerate(w):
                for j in w[x + 1:]:
                    u = pos[a, i] - pos[a, j]
                    n = float(np.linalg.norm(u))
                    if n > CLASH_REACH or self.since[a, i] < 30 or self.since[a, j] < 30:  # the next swing comes .79 s after a clash at the earliest
                        continue
                    vi, vj = vel[a, i], vel[a, j]
                    s = float(vi @ u) / max(n, 1e-6)
                    out[a, i] |= (hit := s > 1.0 and np.linalg.norm(vi + vj) < 0.15 * s + 0.1 and s > 0.97 * np.linalg.norm(vi))
                    out[a, j] |= hit
        self.since = np.where(out | self.parried, 0.0, self.since)
        self.since[~alive] = 99.0
        return out

    def _see_age(self, d, v, spd, phase, age, top, here, own, pos, wh, steady) -> None:
        """A disc whose way back began unseen: how hard it is drawn home tells how long it has been on it. Writes into age."""
        i, k = np.nonzero(here & (phase == BACK) & (age >= UNKNOWN) & steady & (own >= 0) & (spd < 0.97 * np.maximum(top, DISC_BASE_SPEED_LIMIT)))
        if i.size == 0:
            return
        o = np.clip(own[i, k], 0, 5)
        to = pos[i, o] - d[i, k, :2] * wh[i]
        n = np.linalg.norm(to, axis=-1)
        a = v[i, k] / DISC_DM - (v[i, k] - d[i, k, 4:6] * B_VEL)
        rec = self.recall[i, o]
        share = (a * to).sum(-1) / np.maximum(n, 1e-5) / KICK - np.where(rec > 0, pull(rec + self.ticks / 60.0), 0.0)
        ok = (n > 1.5) & (n < 1e3) & (share < 0.95) & ((rec > 0) <= (o == self.me[i]))  # an enemy's recall is a guess: not from that
        age[i[ok], k[ok]] = (self.throw_s(top[i, k]) / DT * 2.0 / np.pi * np.arccos(np.clip(1.0 - share, 0.0, 1.0)) + 1.0)[ok]

    def _see_pull(self, d, v, spd, phase, age, top, here, own, pos, wh, dropped, steady) -> None:
        """A recall pulls every disc of its owner. What is left of a disc's acceleration once drag, thrust and the way home are taken off
        shows it: pull_ok (M, 6) whether it can be told, pull (M, 6) its strength (0 .. .8), by player id."""
        M, r = self.M, np.arange(self.M)[:, None]
        o = np.clip(own, 0, 5)
        a = v / DISC_DM - (v - d[:, :, 4:6] * B_VEL)  # what pushed it in the last tick
        to = pos[r, o] - d[:, :, :2] * wh[:, None]
        n = np.linalg.norm(to, axis=-1)
        to = to / np.sqrt(n * n + DZ * DZ)[..., None]
        u = v / np.maximum(spd, 1e-5)[..., None]
        dur = self.throw_s(top) / DT
        home = np.where(phase == BACK, KICK * (1.0 - np.cos(0.5 * np.pi * np.clip((age - 1.0) / dur, 0.0, 1.0))), 0.0)
        along = (to * u).sum(-1)
        side = to - along[..., None] * u
        s = np.linalg.norm(side, axis=-1)
        slow = spd < 0.97 * np.maximum(top, DISC_BASE_SPEED_LIMIT)  # at the speed limit only sideways shows
        lat = np.clip((a * side).sum(-1) / np.maximum(s * s, 1e-3) - home, -5.0, 5.0)
        straight = np.where(dropped, (a * to).sum(-1), (a * to).sum(-1) - home)
        whole = dropped | ((phase == BACK) & slow) | ((phase == FREE) & (age > 10.0) & slow)
        ok = here & (own >= 0) & (n < 1e3) & (n > 1.5) & steady & ((phase != BACK) | (age < UNKNOWN)) & (whole | (s > 0.35))
        got = np.where(whole, straight, lat) / KICK
        weight = np.where(ok, np.where(whole, 2.0, s), 0.0)
        self.pull, self.pull_ok = np.zeros((M, 6), np.float32), np.zeros((M, 6), bool)
        for k in range(N_DISC):  # the disc that shows it best
            m = np.nonzero(ok[:, k])[0]
            if m.size:
                best = np.array([(weight[i] * (own[i] == own[i, k])).max() for i in m])
                m = m[weight[m, k] >= best]
                self.pull[m, own[m, k]], self.pull_ok[m, own[m, k]] = got[m, k], True

    def note_recall(self, rec) -> None:
        """After RecallTracker.update: who is recalling, for this decision's predictions."""
        self.recall = rec.opp_t.copy()
        self.recall[np.arange(self.M), self.me] = rec.t_rec

    @staticmethod
    def throw_s(top: np.ndarray) -> np.ndarray:
        """Highest speed -> length of the throw. The limit is 25.6 * (1 + charge / 2)^2."""
        return THROW_S - FULL_CHARGE_S * np.clip(2.0 * (np.sqrt(np.maximum(top / DISC_BASE_SPEED_LIMIT, 1.0)) - 1.0), 0.0, 1.0)

    @classmethod
    def turn_tick(cls, top: np.ndarray) -> np.ndarray:
        return np.rint(cls.throw_s(top) / DT) + 1.0


STEP = 2  # ticks: a wall check every step, or the way to the wall goes on behind it
DROPPED = 3
UNKNOWN = 90.0  # an age from here on: not seen when it began
FREE_K = 1.0 - FREE_LERP_T  # the push of a free disc fades by this, twice a tick


def rollout_steered(pos, vel, acc, phase, age, top, owner, target, walls, rows=None, recall=None, H: int = DISC_HORIZON_TICKS, return_traj=False):
    """Where discs go in the next half second, as sim.rs moves them: thrown (straight on under thrust until the throw time is over), on their
    way back (steering to the owner), free (after a parry or a wall on the way back); a recall pulls all of them.
    Same outputs as physics.rollout_discs. pos, vel, acc (per tick), target (K, 2) in units; age (K,) ticks in that phase;
    owner = (is there one (K,), where (K, 2), walking speed (K, 2), where a dash of theirs takes them after each tick (K, H + 1, 2), seconds until then (K,) or 0)."""
    K = len(pos)
    f = np.zeros((K, DISC_PHYS_W), np.float32)
    traj = np.zeros((K, H + 1, 2), np.float32) if return_traj else None
    if K == 0:
        return f, traj
    if getattr(walls, "fast", None) is not None:
        return walls.fast.steered(pos, vel, acc, phase, age, top, owner, target, rows, recall, H, return_traj)
    has, o_pos, o_vel, o_path, o_left = owner
    p, v = pos.astype(np.float32).copy(), vel.astype(np.float32).copy()
    st = np.where((phase != FREE) & ~has, FREE, phase).astype(np.int8)
    pull_t = np.zeros(K, np.float32) if recall is None else recall.astype(np.float32).copy()  # seconds its owner has been recalling; 0 = isn't
    pulls = (pull_t > 0) & has
    dur = ObsFix.throw_s(top) / DT  # ticks
    left = np.where(st == THROWN, np.maximum(ObsFix.turn_tick(top) - age, 0.0), 0.0)  # ticks until it turns
    t_back = np.where(st == BACK, age, 0.0).astype(np.float32)
    charge = (THROW_S - dur * DT) / FULL_CHARGE_S
    cap = np.maximum(top, DISC_BASE_SPEED_LIMIT)
    s = np.linalg.norm(v, axis=-1)
    head = v / np.maximum(s, 1e-5)[:, None]
    push = np.clip(((v / DISC_DM - (v - acc)) * head).sum(-1), 0.0, 2.0) * (st == FREE)  # a free disc's own push in the last tick
    miss = np.linalg.norm(p - target, axis=-1)
    t_ca, at = np.zeros(K, np.float32), p.copy()
    met, t_wall, post = np.zeros(K, bool), np.full(K, H * DT, np.float32), np.zeros(K, bool)
    caught, lock, portal = np.zeros(K, bool), np.zeros(K, np.int64), hasattr(walls, "through_portal")
    dash = o_left > 0
    exact = walls.exact[rows] if portal and walls.exact.any() else None
    if traj is not None:
        traj[:, 0] = p
    for k in range(STEP, H + 1, STEP):
        before = p.copy()
        for q in range(STEP):
            n = k - STEP + q + 1  # this tick
            o_now = np.where(dash[:, None], o_path[:, n],
                             o_pos + o_vel * (np.where(pulls, 4.5 * (1.0 - 0.817 ** n), n) * DT)[:, None])  # who recalls slides to a stop
            to = o_now - p
            to = to / np.sqrt((to * to).sum(-1) + DZ * DZ)[:, None]
            u = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-5)
            going, back = (st == THROWN) & (n <= left), st == BACK
            turns = (st == THROWN) & ~going
            push = np.where(st == FREE, push * FREE_K ** 2, 0.0)
            a = head * (KICK * (1.0 + charge) * np.cos(0.5 * np.pi * np.minimum((age + n) / dur, 1.0)) * going)[:, None]
            a += to * (KICK * (1.0 - np.cos(0.5 * np.pi * np.minimum(t_back / dur, 1.0))) * (back | turns))[:, None] + u * push[:, None]
            if pulls.any():
                a += to * (KICK * pull(pull_t) * pulls)[:, None]
                pull_t = pull_t + DT
            st = np.where(turns, BACK, st)
            t_back = t_back + (st == BACK)
            v = v + a
            st = np.where((st == FREE) & (np.linalg.norm(v, axis=-1) < DISC_DROP_SPD), DROPPED, st)
            v = v * DISC_DM
            s = np.linalg.norm(v, axis=-1)
            st = np.where((st == DROPPED) & pulls & (pull_t > 0.1) & (s > RELIFT_SPD), BACK, st)
            v *= (np.minimum(s, cap) / np.maximum(s, 1e-5))[:, None]
            p = np.where(caught[:, None], p, p + v * DT)
            first = p if q == 0 else first
        start, through = before, np.zeros(K, bool)
        if portal:
            t, out = walls.through_portal(rows, before, p, PORTAL_R, DISC_CAST_R)
            t &= (lock == 0) & ~caught & (st != DROPPED)
            j = np.nonzero(t & exact)[0] if exact is not None else []
            if len(j):  # D243: a wall on the way: it goes through only if it touches the portal in the first tick, or is thrown at it from where it then is
                a_, b_, e_, go = before[j], first[j], p[j], lambda x, y, r: walls.through_portal(rows[j], x, y, r, DISC_CAST_R)[0]
                n_ = np.linalg.norm(e_ - a_, axis=-1)
                u_ = (e_ - a_) / np.maximum(n_, 1e-6)[:, None]
                stops, far, *_ = _batch_circle_cast(walls, rows[j], a_[:, 0], a_[:, 1], u_[:, 0], u_[:, 1], n_, DISC_CAST_R)
                late = np.linalg.norm(b_ - a_, axis=-1) < far
                t[j] = ~stops | np.where(late, go(a_, b_, PORTAL_R) | go(b_, e_, DISC_CAST_R), go(a_, b_, DISC_CAST_R))
            lock = np.where(t, 2, np.maximum(lock - 1, 0))
            if t.any():
                start = np.where(t[:, None], out, before)
                p = np.where(t[:, None], out + v * DT, p)
            through = t  # of the two ticks one is left
        c = p - start
        n = np.linalg.norm(c, axis=-1)
        c = c / np.maximum(n, 1e-6)[:, None]
        w, dist, nx, ny, inter = _batch_circle_cast(walls, rows, start[:, 0], start[:, 1], c[:, 0], c[:, 1], n, DISC_CAST_R)
        if w.any():
            vi = v[w]
            si = np.linalg.norm(vi, axis=-1)
            to_w = to[w]
            hits_back = (st[w] == BACK) & ((to_w * vi).sum(-1) > 0.01 * si)  # one still turning, moving off its owner, stays on its way back
            vi = np.where((inter[w] & (si > INTERACTIVE_DAMP_SPD))[:, None], vi * 0.8, vi)
            nb = np.stack([nx[w], ny[w]], -1)
            vr = (vi - 2.0 * (vi * nb).sum(-1, keepdims=True) * nb) * DISC_RESTITUTION
            sr = np.linalg.norm(vr, axis=-1)
            rest = np.maximum(n[w] - dist[w], 0.0) * sr / np.maximum(si, 1e-5)  # what is left of this stretch, after the wall
            p[w] = start[w] + c[w] * np.maximum(dist[w] - DISC_WALL_STALL_EPS, 0.0)[:, None] + vr * (rest / np.maximum(sr, 1e-5))[:, None]
            if exact is not None:  # D243: in the tick in which it meets the wall the disc stays where it was (sim.rs moves it by a sixtieth of the way to the wall), then it flies off
                late = np.linalg.norm(first[w] - start[w], axis=-1) < dist[w]
                stay = np.where((late & ~through[w])[:, None], first[w], start[w] + vr * np.where(late | through[w], 0.0, DT).astype(np.float32)[:, None])
                p[w] = np.where(exact[w, None], stay, p[w])
            head[w] = vr / np.maximum(sr, 1e-5)[:, None]
            v[w] = vr - to_w * (KICK * 0.66 * (pull(pull_t[w]) + 0.2) * pulls[w])[:, None]
            t_wall = np.where(w & ~met, k * DT, t_wall)
            met |= w
            left = np.where(w, left + 0.01 / DT, left)
            i = np.nonzero(w)[0][hits_back]
            st[i] = FREE
            push[i] = sr[hits_back] * DISC_RESTITUTION / DISC_MASS * DT / FREE_K * (1.0 + FREE_K)  # fades at the start of the next tick
        kills = (st != DROPPED) & ~caught
        tc, m, where = _segment_closest_approach(start, p, np.full(K, (k - STEP) * DT, np.float32), np.full(K, k * DT, np.float32), target)
        near = kills & (m < miss)
        miss, t_ca, at = np.where(near, m, miss), np.where(near, tc, t_ca), np.where(near[:, None], where, at)
        post |= met & kills & (m < 2.0)
        caught |= has & (met | (st == BACK) | (st == FREE)) & (np.linalg.norm(p - o_now, axis=-1) < CATCH_R)
        if traj is not None:
            traj[:, k - 1], traj[:, k] = 0.5 * (before + p), p
    f[:, 0] = np.clip(t_ca / (H * DT), 0.0, 1.0)
    f[:, 1] = np.clip(miss / 5.0, 0.0, 2.0)
    f[:, 2] = miss < DISC_LETHAL_R
    f[:, 3], f[:, 4], f[:, 5] = met, np.clip(t_wall / (H * DT), 0.0, 1.0), post
    f[:, 6:8] = at - target
    return f, traj
