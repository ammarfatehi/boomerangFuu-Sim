"""D134: scripted opponents that each win in their own way (no ML). Training opponents only.

Written from the game's rules, not from any tournament bot. All share MickBot's eyes (cooldown tracking, disc prediction,
routing) and its emergency defence; what they do with a disc, the distance they keep and when they commit differ:

  sniper    keeps 8-11 away, leads its throws at uneven intervals, steps back while unarmed
  gunner    weaves in to 3-5 and throws from where nobody can react, then gets off the line and takes the disc back
  counter   waits outside dash reach like Juker, throws the moment the enemy cannot parry or dash (just swung, dashed, aims, unarmed)
  slammer   opens with a body-slam from 6 away at an enemy that is ready, slashes the stunned enemy, backs out, repeats
  yoyo      throws past the enemy and pulls the disc back through it, walking until the enemy is on the line
  rusher    throws, answers a dash with a dash: both stunned, and the disc comes back through the enemy (D194)
  ambusher  stays behind walls and strikes when the enemy comes round the corner

Rules they rely on (sim.rs): aiming longer than .1 s and holding a recall both pin the player to the spot; an aiming player
cannot parry; the disc leaves along the stick of the tick BEFORE the release; a dash into a body stuns it for 25 ticks.
"""
from __future__ import annotations

import numpy as np

from allen_bot.juker import Juker
from allen_bot.mickbot import B_VEL, DASH_LOCK, DISC_R, DT, PLAYER_R, RAY_DIRS, SLASH_LOS_R, SLAM_STUN, MickBot, _n

TAP_V, FULL_V = 25.6, 38.4


class Fighter(Juker):
    """MickBot's decision first (it advances the trackers); its emergency defence stands, the rest is `plan`."""

    keep = ("0", "1", "2")  # MickBot branches that stand: border, defence, sure slashes

    P: dict = {}      # the numbers of a style: name -> (value, lowest, highest) for the tuner (ftune.py)
    BASE = dict(pull_slack=(0.0, -0.4, 0.6), run_d=(9.0, 5.0, 12.0), esc_d=(3.5, 0.0, 8.0), escape_gain=(2.0, 0.5, 5.0),
                to_disc=(0.3, 0.0, 1.0))

    def __init__(self, seed: int = 0, params: dict | None = None, **kw) -> None:
        for k, v in {**self.BASE, **self.P}.items():
            setattr(self, k, v[0])
        for k, v in TUNED.get("f_" + type(self).__name__.lower(), {}).items():
            setattr(self, k, v)
        for k, v in (params or {}).items():
            assert k in self.BASE or k in self.P, k
            setattr(self, k, float(v))
        super().__init__(seed=seed, **kw)

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        if seed is not None or not hasattr(self, "rng"):  # the training env resets without a seed: go on with the same stream
            self.rng = np.random.default_rng(self.seed if seed is None else seed)
        self.aim_t = 0          # ticks the button has been held for the current throw, 0 = not throwing
        self.want_charge = 0.0
        self.thrown_t = -9.0
        self.next_throw = 0.0
        self.pulled = False     # button was held to recall in the last tick
        self.side_t, self.side = 0.0, 1.0

    # --- eyes
    def _my_disc(self, o):
        """(position relative to me, velocity, on the floor) of my disc that is out, or None."""
        D = o[95:239].reshape(12, 12)
        for k in range(12):
            if D[k, 6] > 0.5 and D[k, 7] > 0.5:
                return D[k, 0:2] * self.size, D[k, 2:4] * B_VEL, bool(D[k, 10] > 0.5)
        return None

    def _sees(self, me, e, r=DISC_R) -> bool:
        return self._clear(me, me + e["rel"], r)

    def _lead(self, e, charge: float) -> tuple[np.ndarray, float]:
        v = TAP_V + (FULL_V - TAP_V) * np.clip((charge - 0.1) / 0.9, 0, 1)
        fl = e["d"] / v + 0.03
        return _n(e["rel"] + e["vel"] * min(fl, 0.25)), fl

    @staticmethod
    def _helpless(e, fl: float) -> bool:
        """The enemy can neither parry nor dash for the time the disc needs."""
        no_parry = not e["armed"] or e["sl_left"] > fl or e["stunned"] or e.get("aiming", False)
        return no_parry and (e["da_left"] > fl - 0.05 or e["stunned"] or fl < 0.17)

    # --- hands
    def _go(self, o, stick, dash=False, slash=False, throw=False, soft=False) -> np.ndarray:
        stick = np.asarray(stick, np.float32)
        if not (dash or slash or throw):
            stick = self._in_zone(o, self._repel(o, stick, soft=soft))
        if float(np.linalg.norm(stick)) > 1e-6:
            self.last_stick = stick.copy()
        a = np.zeros(5, np.float32)
        a[0:2] = np.clip(stick, -1, 1)
        a[2:5] = float(throw), float(dash), float(slash)
        return a

    def _start_throw(self, o, e, charge: float) -> np.ndarray:
        self.aim_t, self.want_charge, self.aim_pid = 1, charge, e["pid"]
        self._aim_dir = self._lead(e, charge)[0]
        self.why = "F. THROW"
        return self._go(o, self._aim_dir, throw=True)

    def _finish_throw(self, o, ens) -> np.ndarray:
        """Button is down: keep aiming until charged and turned, then let go (the disc follows last tick's stick)."""
        for e in ens:
            if e["pid"] == self.aim_pid:
                self._aim_dir = self._lead(e, self.want_charge)[0]
        turned = float(np.dot(o[4:6], self._aim_dir)) > 0.97
        near = min((e["d"] for e in ens), default=99.0)
        if (o[8] >= self.want_charge and turned) or self.aim_t > 60 * self.want_charge + 12 or (near < 3.0 and self.aim_t > 1):
            self.aim_t, self.thrown_t = 0, self.t
            self.why = "F. RELEASE"
            self.on_thrown()
            return self._go(o, self._aim_dir)  # one tick with the button up; `unarmed` takes over from here
        self.aim_t += 1
        self.why = "F. AIM"
        return self._go(o, self._aim_dir, throw=True)

    def on_thrown(self) -> None:
        self.next_throw = self.t

    def _strafe(self, o, u, radial: float, side: float = 0.8, every: float = 0.7) -> np.ndarray:
        perp = np.array([-u[1], u[0]], np.float32)
        if self.t > self.side_t or not self._side_ok(o, perp * self.side):
            self.side = -self.side
            self.side_t = self.t + every * float(self.rng.uniform(0.5, 1.5))
        return _n(u * radial + perp * self.side * side)

    def _may_pull(self, o) -> bool:
        return self.t - self.thrown_t > 0.06 and o[7] < 0.5 and o[9] < 0.5 and o[11] < 0.5

    def _pull(self, o) -> np.ndarray:
        self.pulled = True
        self.why = "F. PULL"
        return self._go(o, np.zeros(2, np.float32), throw=True)

    def _dash_free(self, o) -> bool:
        return o[9] < 0.5 and o[11] < 0.5 and self.t - self.my_dash_t > 0.56 and self.t - self.my_slash_t > 0.5

    def _escape(self, o, e) -> np.ndarray | None:
        """Dash to wherever is farthest from this enemy and on solid ground, or None."""
        diag, best, bs = float(np.hypot(*self.size)), None, self.escape_gain
        lo, hi = self._bounds(o)
        me = self.center + o[0:2] * self.size * 0.5
        for k in range(16):
            go = min(5.4, float(o[239 + 2 * k]) * diag - 0.6)
            if float(o[240 + 2 * k]) * diag < 6.6 or go < 2.0:
                continue
            q = me + RAY_DIRS[k] * go
            if np.any(q < lo + 0.6) or np.any(q > hi - 0.6):
                continue
            gain = float(np.linalg.norm(e["rel"] - RAY_DIRS[k] * go)) - e["d"]
            if gain > bs:
                best, bs = RAY_DIRS[k], gain
        if best is None:
            return None
        self.why = "F. ESCAPE"
        return self._go(o, best, dash=True)

    def _in_time(self, me, e, dist: float) -> bool:
        """Pulling pins us down. Is the disc here before this enemy can be?"""
        if not e["armed"] or e["stunned"]:
            return True
        far = e["d"] + (0.0 if self._sees(me, e, PLAYER_R) else 5.0)
        reach = 9.4 if e["da_left"] <= 0.1 else 2.9  # dash and slash | slash
        come = max(e["sl_left"], max(0.0, far - reach) / 8.5 + (0.3 if reach > 5 else 0.0))
        return 0.25 + dist / 22.0 < come + self.pull_slack

    def unarmed(self, o, me, ens) -> np.ndarray:
        """Stay alive until the disc is back: dodge, run, fetch it, or stand and pull when nobody can reach us."""
        d = self._my_disc(o)
        e = min(ens, key=lambda x: x["d"])
        u = _n(e["rel"])
        danger = e["armed"] and not e["stunned"] and e["sl_left"] < 0.3
        self.why = "F. RUN"
        if danger and e["d"] < self.esc_d and self._dash_free(o) and self._sees(me, e, PLAYER_R):
            r = None if d is not None and float(np.linalg.norm(d[0])) < 4.0 and not d[2] else self._escape(o, e)  # nearly back: wait
            if r is not None:
                return r
        if d is None:  # round start, or respawning
            return self._go(o, self._strafe(o, u, -1.0 if e["d"] < self.run_d else 0.0))
        p, v, floor = d
        dist = float(np.linalg.norm(p))
        coming = float(np.dot(v, -_n(p))) > 6.0
        if not floor:  # a clean throw is back after 1 s by itself, if no wall comes between it and us
            self.why = "F. CATCH"
            return self._go(o, self._towards(o, me, e, p))
        safe = not danger or e["d"] > 7.5 or not self._sees(me, e, PLAYER_R)
        if floor and self._clear(me, me + p, PLAYER_R) and (dist < 3.0 or dist + 1.0 < float(np.linalg.norm(p - e["rel"]))) and (safe or dist < 4.0):
            self.why = "F. FETCH"
            return self._go(o, _n(p), soft=True)
        if self._in_time(me, e, dist) and not coming and self.t - self.thrown_t > 0.45 and self._may_pull(o):
            return self._pull(o)
        return self._go(o, self._towards(o, me, e, p))

    def _towards(self, o, me, e, p) -> np.ndarray:
        """Best of 16 steps: in clear sight of my disc at p, closer to it, away from the enemy."""
        diag = float(np.hypot(*self.size))
        rays = o[239:271].reshape(16, 2) * diag
        q = RAY_DIRS * 1.6
        to = p[None] - q
        L = np.linalg.norm(to, axis=1)
        w = to / np.maximum(L, 1e-6)[:, None]
        see = np.ones(16, bool)
        if self.walls is not None:
            hit, dist, *_ = self.walls.circle_cast((me[0] + q[:, 0]).astype(np.float32), (me[1] + q[:, 1]).astype(np.float32),
                                                   w[:, 0].astype(np.float32), w[:, 1].astype(np.float32), np.maximum(L - 0.9, 0.0).astype(np.float32), DISC_R)
            see = ~np.asarray(hit) | (np.asarray(dist) >= L - 0.95)
        de = np.linalg.norm(e["rel"][None] - q, axis=1)
        sc = 2.0 * see - self.to_disc * L + 0.5 * np.minimum(de, self.run_d) - 9.0 * (rays[:, 0] < 1.2) - 9.0 * (rays[:, 1] < 2.6)
        sc += 0.1 * (RAY_DIRS @ self.last_stick)  # do not twitch between equals
        return RAY_DIRS[int(np.argmax(sc))].copy()

    # --- every tick
    def act(self, obs):
        a = np.asarray(MickBot.act(self, obs), np.float32).copy()
        why = self.mwhy = getattr(self, "why", "")
        o = np.nan_to_num(np.asarray(obs, np.float32).reshape(-1))
        ens = self._enemies(o)
        armed, pulled, self.pulled = o[6] > 0.5, self.pulled, False
        if not ens:
            self.aim_t = 0
            a[2] = 0.0
            return a
        E = o[15:95].reshape(5, 16)
        aiming = {int(round(E[k, 15])): bool(E[k, 8] > 0.5 and E[k, 7] > 0.5) for k in range(5) if E[k, 4] > 0.5}
        for e in ens:
            e["aiming"] = aiming.get(e["pid"], False)
        me = self.center + o[0:2] * self.size * 0.5
        if self.aim_t > 0:
            if armed and o[11] < 0.5 and o[9] < 0.5:
                return self._finish_throw(o, ens)
            self.aim_t = 0
        if armed and pulled:  # caught it: the button is dead until it is let go
            a[2] = 0.0
            return a
        a[2] = 0.0  # MickBot's recall taps never pull
        dashers = [e for e in ens if e["dashing"] and -float(np.dot(e["vel"], _n(e["rel"]))) > 6.0 and e["d"] < 10.0]
        if dashers and (not armed or why.startswith("1c. ")):  # MickBot only steps aside here; simulate their dash instead
            r = self._evade(o, min(dashers, key=lambda x: x["d"]), self._dash_free(o))
            if r is not None:
                self.why = "F. EVADE"
                return self._go(o, r[0], dash=r[1])
        if why[:1] in self.keep and self.keeps(why):
            return a
        if not armed:
            return self.unarmed(o, me, ens)
        r = self.plan(o, me, ens)
        return a if r is None else r

    def keeps(self, why: str) -> bool:
        return True

    def plan(self, o, me, ens):
        return None


class Sniper(Fighter):
    P = dict(near=(8.0, 5.0, 12.0), far=(11.0, 8.0, 15.0), shot=(13.0, 7.0, 16.0), min_shot=(0.0, 0.0, 9.0), wait=(0.35, 0.0, 1.2), charge=(0.03, 0.0, 0.08))

    def on_thrown(self) -> None:
        self.next_throw = self.t + 2.0 * self.wait * float(self.rng.random())

    def plan(self, o, me, ens):
        e = min(ens, key=lambda x: x["d"])
        u, see = _n(e["rel"]), self._sees(me, e)
        if see and self.min_shot < e["d"] < self.shot and (self.t >= self.next_throw or self._helpless(e, e["d"] / TAP_V)) and not e["dashing"]:
            return self._start_throw(o, e, float(np.clip(self.charge * (e["d"] - 5.0), 0.0, 0.3)))
        if not see and e["d"] > 5.0:
            return None  # MickBot's route to them
        self.why = "F. RANGE"
        return self._go(o, self._strafe(o, u, -1.0 if e["d"] < self.near else 1.0 if e["d"] > self.far else 0.0))


class Gunner(Fighter):
    P = dict(near=(4.6, 2.5, 7.0), open_d=(7.0, 4.0, 11.0), weave=(0.7, 0.0, 1.5), beat=(0.35, 0.15, 0.9))

    def plan(self, o, me, ens):
        e = min(ens, key=lambda x: x["d"])
        see = self._sees(me, e)
        if see and e["d"] < (self.near if e["armed"] else self.open_d) and not e["dashing"]:
            return self._start_throw(o, e, 0.0)
        if not see:
            return None
        self.why = "F. WEAVE"
        return self._go(o, self._strafe(o, _n(e["rel"]), 1.0, self.weave, every=self.beat), soft=True)


class Counter(Fighter):
    keep = ("0", "1", "2", "3")  # MickBot's slam on a dash that is spent fits this one
    P = dict(max_shot=(11.0, 5.0, 14.0), min_shot=(3.0, 0.0, 6.0), hold=(8.4, 5.5, 11.0))

    def plan(self, o, me, ens):
        e = min(ens, key=lambda x: x["d"])
        self.band = self.hold
        if o[275] > 0.5 or min(o[273] - o[271], o[274] - o[272]) < 1.9:
            return None  # sudden death: no room to wait
        if self.min_shot < e["d"] < self.max_shot and not e["dashing"] and self._helpless(e, self._lead(e, 0.0)[1]) and self._sees(me, e):
            return self._start_throw(o, e, 0.0)
        stick = self._juke(o, me, ens)
        return None if stick is None else self._go(o, stick)


class Slammer(Fighter):
    P = dict(reach_in=(6.0, 3.5, 7.2), wait=(0.9, 0.0, 2.0), back=(7.5, 4.0, 11.0), weave=(0.5, 0.0, 1.5))

    def plan(self, o, me, ens):
        e = min(ens, key=lambda x: x["d"])
        u = _n(e["rel"])
        dash_ok = o[9] < 0.5 and self.t - self.my_dash_t > 0.76 and self.t - self.my_slash_t > 0.52
        slash_left = max(0.0, self.my_ready - self.t)
        if dash_ok and 1.5 < e["d"] < self.reach_in and not e["dashing"] and slash_left < 0.2 and self.t >= self.next_throw \
                and self._sees(me, e, PLAYER_R) and self._safe_dash(o, u, length=min(6.8, e["d"] + 1.5), wall_min=0.0):
            tc = max(e["d"] - 1.0, 0.0) / 33.0
            self.slam_until, self.slam_pid = self.t + tc + SLAM_STUN, e["pid"]
            self.next_throw = self.t + self.wait * float(self.rng.uniform(0.7, 1.5))
            self.why = "F. SLAM"
            return self._go(o, _n(e["rel"] + e["vel"] * tc), dash=True)
        if not self._sees(me, e, PLAYER_R):
            return None
        self.why = "F. CLOSE IN"
        ready = dash_ok and slash_left < 0.2 and self.t >= self.next_throw
        want = 1.0 if ready else -1.0 if e["d"] < self.back else 0.0
        return self._go(o, self._strafe(o, u, want, self.weave), soft=ready)


class Yoyo(Fighter):
    P = dict(near=(3.0, 0.0, 7.0), far=(10.0, 6.0, 14.0), charge=(0.12, 0.0, 0.4), gap=(1.6, 0.8, 3.0), patience=(4.0, 0.5, 6.0), flee=(3.5, 0.0, 9.0))

    def plan(self, o, me, ens):
        e = min(ens, key=lambda x: x["d"])
        if self._sees(me, e) and self.near < e["d"] < self.far and not e["dashing"]:
            return self._start_throw(o, e, self.charge)
        if not self._sees(me, e):
            return None
        self.why = "F. RANGE"
        return self._go(o, self._strafe(o, _n(e["rel"]), 1.0 if e["d"] >= self.far else -1.0))

    def unarmed(self, o, me, ens):
        d = self._my_disc(o)
        e = min(ens, key=lambda x: x["d"])
        if d is None or self.t - self.thrown_t > self.patience:
            return super().unarmed(o, me, ens)
        p, v, floor = d
        L = float(np.linalg.norm(p))
        w = _n(p)
        s = float(np.dot(e["rel"], w))        # how far along my line to the disc the enemy stands
        off = e["rel"] - w * s                # and how far beside it
        gap = float(np.linalg.norm(off))
        if 0.5 < s < L and gap < self.gap and self._may_pull(o):
            return self._pull(o)
        if e["d"] < self.flee and e["armed"]:
            return super().unarmed(o, me, ens)
        if L < 2.0 or not (0.0 < s < L + 2.0):
            return super().unarmed(o, me, ens)
        self.why = "F. LINE UP"
        if not floor and not (0.5 < s < L):
            return super().unarmed(o, me, ens)
        # step to the side the enemy is on: my line to the disc swings onto it
        return self._go(o, _n(_n(off) + (-0.4 if e["d"] < 6.0 else 0.0) * _n(e["rel"])))


class Rusher(Yoyo):
    """D194: throws, and answers a dash at it with a dash of its own while its disc is out. Both are stunned, and the disc comes back through the
    enemy. meet: how near the dasher has to be; rush: it dashes in by itself up to that distance (0: never); save: no throw before the dash is ready."""
    P = dict(near=(1.5, 0.0, 7.0), far=(8.0, 6.0, 14.0), charge=(0.1, 0.0, 0.4), gap=(1.6, 0.8, 3.0), patience=(3.0, 0.5, 6.0), flee=(0.0, 0.0, 9.0),
             meet=(6.0, 2.0, 9.0), rush=(0.0, 0.0, 9.0), save=(1.0, 0.0, 1.0), hold_d=(6.0, 3.0, 9.0))

    def act(self, obs):
        o = np.nan_to_num(np.asarray(obs, np.float32).reshape(-1)); d = self._my_disc(o) if o[6] < 0.5 else None
        self.flying = d is not None and not d[2]
        return super().act(obs)

    def _evade(self, o, e, free):
        if self.flying and free and e["d"] < self.meet and self._safe_dash(o, _n(e["rel"]), length=min(6.8, e["d"] + 1.0), wall_min=0.0):
            return _n(e["rel"]), True
        return super()._evade(o, e, free)

    def keeps(self, why):
        return not self.flying or why[:1] == "0"

    def plan(self, o, me, ens):
        e = min(ens, key=lambda x: x["d"])
        if self.save > 0.5 and self._sees(me, e) and e["d"] < self.far and not self._dash_free(o) and not self._helpless(e, e["d"] / TAP_V):
            self.why = "F. SAVE"
            return self._go(o, self._strafe(o, _n(e["rel"]), -1.0 if e["d"] < self.hold_d else 0.3))
        return super().plan(o, me, ens)

    def unarmed(self, o, me, ens):
        d, e = self._my_disc(o), min(ens, key=lambda x: x["d"]); u = _n(e["rel"])
        if d is not None and not d[2] and 1.3 < e["d"] < self.rush and self._dash_free(o) and not e["stunned"] \
                and self._sees(me, e, PLAYER_R) and self._safe_dash(o, u, length=min(6.8, e["d"] + 1.0), wall_min=0.0):
            self.why = "F. RUSH"
            return self._go(o, _n(e["rel"] + e["vel"] * max(e["d"] - 1.0, 0.0) / 33.0), dash=True)
        return super().unarmed(o, me, ens)


class Ambusher(Fighter):
    P = dict(strike=(5.5, 3.0, 7.0), shot=(10.0, 4.0, 14.0), come=(12.0, 6.0, 20.0))

    def plan(self, o, me, ens):
        e = min(ens, key=lambda x: x["d"])
        u, see = _n(e["rel"]), self._sees(me, e)
        dash_ok = o[9] < 0.5 and self.t - self.my_dash_t > 0.76 and self.t - self.my_slash_t > 0.52
        if see and e["d"] < self.strike:
            if dash_ok and self.my_ready <= self.t + 0.1 and not e["dashing"] and self._safe_dash(o, u, length=min(6.8, e["d"] + 1.5), wall_min=0.0):
                tc = max(e["d"] - 1.0, 0.0) / 33.0
                self.slam_until, self.slam_pid = self.t + tc + SLAM_STUN, e["pid"]
                self.why = "F. SLAM"
                return self._go(o, _n(e["rel"] + e["vel"] * tc), dash=True)
            return self._start_throw(o, e, 0.0)
        if see and e["aiming"] is False and self._helpless(e, e["d"] / TAP_V) and e["d"] < self.shot:
            return self._start_throw(o, e, 0.0)
        if o[275] > 0.5 or min(o[273] - o[271], o[274] - o[272]) < 1.9 or self.t > 25.0:
            return None  # sudden death: nowhere to hide
        if not see:
            self.why = "F. LURK"
            return self._go(o, np.zeros(2, np.float32)) if e["d"] < self.come else None
        # in the open: walk to where a wall comes between us
        best, bs = None, -9.0
        for k in range(16):
            for r in (1.5, 3.0):
                q = RAY_DIRS[k] * r
                if o[239 + 2 * k] * float(np.hypot(*self.size)) < r + 0.6 or o[240 + 2 * k] * float(np.hypot(*self.size)) < r + 1.0:
                    continue
                hid = not self._clear(me + q, me + e["rel"], DISC_R)
                sc = 3.0 * hid - 0.3 * r + 0.1 * float(np.linalg.norm(e["rel"] - q))
                if sc > bs:
                    best, bs = q, sc
        self.why = "F. HIDE"
        if best is None or bs < 2.0:
            return self._go(o, self._strafe(o, u, -1.0 if e["d"] < 8.0 else 0.3))
        return self._go(o, _n(best))


# Tuned against Mick, d73 and TK_s0 only (ftune.py). ambusher: the hand-set numbers were better on fresh rounds.
# gunner: tuning turned it into a slasher that never throws (near=3.45), so it keeps the hand-set ones too.
TUNED = {
    "f_counter": dict(pull_slack=0.00311, run_d=6.84, esc_d=2.24, escape_gain=4.91, to_disc=0.725, max_shot=7.49, min_shot=5.82, hold=6.14),
    "f_slammer": dict(pull_slack=0.0227, run_d=5, esc_d=7.35, escape_gain=5, to_disc=0.246, reach_in=4.28, wait=0.125, back=5.15, weave=0.333),
    "f_sniper": dict(pull_slack=-0.327, run_d=10.6, esc_d=0, escape_gain=2.39, to_disc=0.456, near=11.1, far=10.7, shot=8.9, min_shot=1.83, wait=0.377, charge=0.0461),
    "f_yoyo": dict(pull_slack=0.488, run_d=11.3, esc_d=3.01, escape_gain=4.51, to_disc=0.265, near=2.02, far=6.16, charge=0.124, gap=1.6, patience=1.64, flee=7),
}
KINDS = {"f_sniper": Sniper, "f_gunner": Gunner, "f_counter": Counter, "f_slammer": Slammer, "f_yoyo": Yoyo, "f_ambusher": Ambusher, "f_rusher": Rusher}
NAMES = tuple(k[2:] for k in KINDS)  # pool member "fighter:<name>"


def make(spec: str, seed: int = 0) -> Fighter:
    """'sniper' or 'sniper?near=9;far=12'"""
    name, _, q = spec.partition("?")
    return KINDS["f_" + name](seed=seed, params={k: float(v) for k, v in (x.split("=") for x in q.split(";") if x)})
