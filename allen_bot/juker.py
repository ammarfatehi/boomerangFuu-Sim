"""Juker: scripted (no ML) bait-and-punish bot. Obs v2 (277) + map_info / map_state only. Never throws.

Built on MickBot (disc parry, hidden-cooldown tracking, slam / kill-slash, routing, zone following). Each tick
Juker runs MickBot's decision first (that also advances the cooldown trackers), then replaces it where the
bait plan differs:

  EVADE    an enemy dash is coming: simulate its remaining dash against 16 walking directions (and our own
           dash as a fallback) and take the one that ends out of its slash reach, preferring its blind side.
  RETREAT  an enemy slash is live near us: back straight out of reach instead of swinging back
           (MickBot's swing-back only kept at point blank).
  PUNISH   MickBot's kill-slash / slam / slam-slash fire unchanged when the enemy is open; otherwise Juker
           walks in while the enemy's dash or slash is spent.
  BAIT     the nearest armed enemy's dash is ready: hold a band just outside its dash-slam reach, strafing
           sideways, so it commits from too far and whiffs.
  MULTI    with several enemies: bait the nearest; step off the line between two.
  ZONE     sudden death: stay inside the shrinking rectangle (MickBot's zone route when outside it).
"""

from __future__ import annotations

import numpy as np

from allen_bot.mickbot import DASH_LOCK, DT, P_VEL, RAY_DIRS, MickBot, _n

DASH_CD_FULL = 0.55  # dash press -> ready again (sim snapshot: dash_cd reads 0.53 one tick after the press)
DASH_T = 0.2
DASH_V = 33.0
WALK_V = 8.46
CONTACT = 1.0 + 0.12  # body-slam when centres get this close
SLASH_HIT = 1.916 + 0.5 + 0.45  # their slash range + our radius + a small lunge
ACCEL = 93.0
LUNGE_LOCK = 0.5  # slash active + recovery: no walk / turn / dash
DASH_CURVE = np.array([1.0, 0.942, 0.8794, 0.7964, 0.6857, 0.5458, 0.3806], np.float32)

# MickBot branches Juker keeps as they are (attack / parry / recovery)
KEEP_WHY = {"1. PARRY / DODGE", "1. DISC DODGE", "2s. SLAM SLASH", "2a. COMBO SLASH", "2. KILL SLASH", "3. SLAM",
            "finish a throw", "unarmed"}


class Juker(MickBot):
    def __init__(self, band: float = 8.4, band_w: float = 0.6, seed: int = 0, **kw) -> None:
        self.band = float(band)
        self.band_w = float(band_w)
        super().__init__(seed=seed, throw=False, **kw)

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self.strafe_sign = 1.0
        self.strafe_t = 0.0
        self.why = ""
        self.stats.update({"bait": 0, "evade": 0, "evade_dash": 0, "retreat": 0, "punish_walk": 0, "split": 0})

    # ------------------------------------------------------------------ enemies (after MickBot updated trackers)
    def _enemies(self, o: np.ndarray) -> list[dict]:
        t = self.t
        E = o[15:95].reshape(5, 16)
        out = []
        for k in range(5):
            if E[k, 4] < 0.5:
                continue
            pid = int(round(E[k, 15]))
            rel = E[k, 0:2] * self.size
            dash_since = t - self.e_dash_t.get(pid, -9.0)
            out.append(dict(pid=pid, rel=rel, d=float(np.linalg.norm(rel)), vel=E[k, 2:4] * P_VEL, face=E[k, 5:7].copy(),
                            armed=E[k, 7] > 0.5, dashing=E[k, 10] > 0.5, slashing=E[k, 11] > 0.5, stunned=E[k, 12] > 0.5,
                            dash_since=dash_since, da_left=max(0.0, DASH_CD_FULL - dash_since), locked=dash_since < DASH_LOCK,
                            sl_left=max(0.0, self.e_ready.get(pid, -9.0) - t),
                            sl_since=t - self.e_slash_t.get(pid, -9.0)))
        return out

    def act(self, obs: np.ndarray) -> np.ndarray:
        a = np.asarray(super().act(obs), np.float32).copy()
        why = self.mwhy = getattr(self, "why", "")
        o = np.nan_to_num(np.asarray(obs, np.float32).reshape(-1))
        if why in ("1. PARRY / DODGE", "1. DISC DODGE", "finish a throw"):
            return a
        ens = self._enemies(o)
        if not ens:
            return a
        me = self.center + o[0:2] * self.size * 0.5
        # my_dash_t / my_slash_t = first tick we saw the flag. Sim: a slash locks walking, turning and dashing for
        # active + recovery (0.5 s); a dash locks walking and turning until its cooldown (0.55 s) ends.
        dash_ok = (o[9] < 0.5 and o[11] < 0.5 and (self.t - self.my_dash_t) >= DASH_CD_FULL - DT
                   and (self.t - self.my_slash_t) >= LUNGE_LOCK - DT)

        # J1. EVADE an incoming dash
        dashers = [e for e in ens if e["dashing"] and -float(np.dot(e["vel"], _n(e["rel"]))) > 6.0 and e["d"] < 10.0]
        if dashers:
            e = min(dashers, key=lambda x: x["d"])
            r = self._evade(o, e, dash_ok)
            if r is not None:
                stick, dash = r
                return self._set(a, stick, dash=dash)

        if why == "unarmed":  # round start (discs not handed out yet) or disc on the floor
            fetch = any(o[95 + 12 * k + 6] > 0.5 and o[95 + 12 * k + 7] > 0.5 and o[95 + 12 * k + 10] > 0.5 for k in range(12))
            stick = None if fetch else self._juke(o, me, ens)
            return a if stick is None else self._set(a, stick, keep_throw=True)
        if why in KEEP_WHY:
            return a
        if why == "1d. HOLD SLASH" and min(e["d"] for e in ens) < 2.8:
            return a  # point blank with our slash (nearly) back: swing first

        # J2. RETREAT from a live slash (no swing back unless point blank with ours ready)
        swingers = [e for e in ens if e["slashing"] and e["sl_since"] < 0.3 and e["d"] < 4.0]
        if swingers:
            e = min(swingers, key=lambda x: x["d"])
            if a[4] > 0.5 and e["d"] < 1.7:
                return a
            self.stats["retreat"] += 1
            self.why = "J. RETREAT"
            return self._set(a, self._repel(o, -_n(e["rel"])))

        stick = self._juke(o, me, ens)
        if stick is None:
            return a
        return self._set(a, stick)

    def _set(self, a: np.ndarray, stick: np.ndarray, dash: bool = False, keep_throw: bool = False) -> np.ndarray:
        a[0:2] = np.clip(stick, -1, 1)
        a[2], a[3], a[4] = (a[2] if keep_throw else 0.0), float(dash), 0.0
        if float(np.linalg.norm(stick)) > 1e-6:
            self.last_stick = np.asarray(stick, np.float32).copy()
        return a

    # ------------------------------------------------------------------ evade
    def _evade(self, o: np.ndarray, e: dict, dash_ok: bool):
        """Pick the walking direction (or, failing that, our own dash) that survives their dash and a slash they
        may cancel into on any tick of it. Tick model: their speed follows the dash velocity curve; we accelerate
        from our current velocity; walls / hazards from the 16 rays."""
        n_t = max(1, int(round((DASH_T - e["dash_since"]) / DT)) + 1)
        k0 = int(round(e["dash_since"] / DT)) + 1  # ticks of their dash already done
        u = _n(e["vel"])
        diag = float(np.hypot(*self.size))
        rays = o[239:271].reshape(16, 2) * diag
        v0 = (o[2:4] * P_VEL).astype(np.float32)
        frac = (k0 + np.arange(n_t, dtype=np.float32)) * DT / DASH_T
        spd = DASH_V * 1.04 * np.interp(np.clip(frac, 0, 1), np.linspace(0, 1, 7), DASH_CURVE)
        them = e["rel"].astype(np.float32)[None] + u[None] * (np.cumsum(spd) * DT)[:, None]
        me = self.center + o[0:2] * self.size * 0.5
        lo_r, hi_r = self._bounds(o)
        nrm = np.array([-u[1], u[0]], np.float32)
        dirs = [RAY_DIRS[k] for k in range(16)] + [nrm, -nrm, _n(nrm - u), _n(-nrm - u), _n(nrm + u), _n(-nrm + u)]
        best, best_s = None, -1e9
        for is_dash in ((False, True) if dash_ok else (False,)):
            for d in dirs:
                k = int(np.argmax(RAY_DIRS @ d))
                wall = float(min(rays[(k - 1) % 16, 0], rays[k, 0], rays[(k + 1) % 16, 0])) - 0.55
                haz = float(min(rays[(k - 1) % 16, 1], rays[k, 1], rays[(k + 1) % 16, 1]))
                if is_dash:
                    if haz < 6.0:
                        continue
                    trav = np.minimum(np.arange(n_t, dtype=np.float32) * DASH_V * DT, min(max(wall, 0.0), 5.2))
                    mine = d[None] * trav[:, None]
                else:
                    lim = max(0.0, min(wall, haz - 0.9))
                    p, v, out = np.zeros(2, np.float32), v0.copy(), []
                    for _ in range(n_t):
                        dv = d * WALK_V - v
                        nv = float(np.linalg.norm(dv))
                        if nv > ACCEL * DT:
                            dv *= ACCEL * DT / nv
                        v = v + dv
                        p = p + v * DT
                        if float(np.dot(p, d)) > lim:
                            p = p - d * (float(np.dot(p, d)) - lim)
                        out.append(p.copy())
                    mine = np.asarray(out, np.float32)
                rel = mine - them  # us relative to them, per tick
                dist = np.linalg.norm(rel, axis=1)
                front = (rel @ u) > -0.15 * dist
                s = 0.0
                if bool((dist < CONTACT).any()):  # bodies collide even while dashing
                    s -= 100.0 - 20.0 * float(dist.min())
                if not is_dash:
                    danger = front & (dist < SLASH_HIT)
                    if danger.any():
                        s -= 40.0 - 8.0 * float(dist[danger].min())
                else:
                    s -= 12.0  # keep our dash unless walking can't make it
                    if front[-1] and dist[-1] < SLASH_HIT + 0.5:
                        s -= 30.0
                    # our dash locks us ~3 ticks longer than theirs: end beyond their next dash or we get slammed
                    s -= 4.0 * max(0.0, 7.0 - float(dist[-1]))
                end = me + mine[-1]
                out = float(np.max(np.concatenate([lo_r + 0.6 - end, end - hi_r + 0.6])))
                if out > 0:
                    s -= 60.0 + 10.0 * out
                s += min(float(dist[-1]), 6.0)
                if not front[-1]:
                    s += 3.0  # their blind side: a free punish while they are locked
                if s > best_s:
                    best, best_s = (d, is_dash), s
        if best is None:
            return None
        self.why = "J. EVADE DASH" if best[1] else "J. EVADE"
        self.stats["evade_dash" if best[1] else "evade"] += 1
        return best[0].copy(), best[1]

    # ------------------------------------------------------------------ movement
    def _juke(self, o: np.ndarray, me: np.ndarray, ens: list[dict]) -> np.ndarray | None:
        t = self.t
        armed_ens = [e for e in ens if e["armed"] or t < 1.5]  # round start: discs are handed out at 1.2 s
        if not armed_ens:
            return None
        e = min(armed_ens, key=lambda x: x["d"])
        u = _n(e["rel"])
        perp = np.array([-u[1], u[0]], np.float32)
        los = self._clear(me, me + e["rel"], 0.5)

        # sudden death: keep well inside the live rectangle
        # live bounds: never leave them (out of bounds kills; the maze has floor outside them), and keep well
        # inside while they shrink in sudden death
        lo_r, hi_r = self._bounds(o)
        margin = float(min(me[0] - lo_r[0], me[1] - lo_r[1], hi_r[0] - me[0], hi_r[1] - me[1]))
        inner = _n(np.clip(me, lo_r + 3.0, hi_r - 3.0) - me)
        shrinking = o[275] > 0.5 or (o[273] - o[271]) < 1.9 or (o[274] - o[272]) < 1.9
        want = 4.0 if shrinking else 1.5
        if o[13] > 0.5 or margin < 0.6:
            self.why = "J. INBOUNDS"
            return inner if float(np.linalg.norm(inner)) > 0 else None
        center_pull = inner * (want - margin) * 0.6 if margin < want else np.zeros(2, np.float32)

        # PUNISH: their dash is spent long enough for us to close, or their slash is in recovery
        slash_open = e["sl_left"] > 0.2 and e["sl_since"] > 0.22
        dash_open = e["da_left"] > 0.25 and not e["dashing"]
        open_ = e["stunned"] or slash_open or (dash_open and self._blind(e))
        my_slash_left = max(0.0, self.my_ready - t)
        if open_ and e["d"] < 7.0 and los and my_slash_left <= max(0.0, (e["d"] - 2.6) / WALK_V):
            self.stats["punish_walk"] += 1
            self.why = "J. PUNISH"
            return self._repel(o, _n(e["rel"] + e["vel"] * 0.1), soft=True)

        # MULTI: don't stand between two enemies
        if len(armed_ens) > 1:
            f = sorted(armed_ens, key=lambda x: x["d"])[1]
            if f["d"] < 12.0 and float(np.dot(_n(f["rel"]), u)) < -0.3:
                self.stats["split"] += 1
                self.why = "J. SPLIT"
                side = perp if float(np.dot(perp, f["rel"])) < 0 else -perp
                return self._repel(o, _n(side - u * 0.3 + center_pull))

        if not los and e["d"] > 4.0:
            # wall between us: MickBot's route, but don't walk around a corner into their dash range
            if e["d"] > self.band + self.band_w or e["da_left"] > 0.3:
                return None
            self.why = "J. HOLD"
            return self._repel(o, _n(-u + center_pull)) if e["d"] < self.band - self.band_w else center_pull

        # BAIT: hold the band, strafing. Closer only while their dash stays spent until we could walk back out.
        lo, hi = self.band - self.band_w, self.band + self.band_w
        if t - self.strafe_t > 1.2 or not self._side_ok(o, perp * self.strafe_sign):
            self.strafe_sign = -self.strafe_sign
            self.strafe_t = t
        side = perp * self.strafe_sign
        radial = -1.0 if e["d"] < lo else (1.0 if e["d"] > hi else 0.0)
        self.stats["bait"] += 1
        self.why = "J. BAIT"
        return self._repel(o, _n(u * radial + side * 0.8 + center_pull))

    def _bounds(self, o: np.ndarray):
        half = self.size * 0.5
        return self.center + o[271:273] * half, self.center + o[273:275] * half

    def _blind(self, e: dict) -> bool:
        return e["locked"] and float(np.dot(e["face"], -_n(e["rel"]))) < -0.15

    def _side_ok(self, o: np.ndarray, d: np.ndarray) -> bool:
        diag = float(np.hypot(*self.size))
        k = int(np.argmax(RAY_DIRS @ d))
        return bool(o[239 + 2 * k] * diag > 2.0 and o[240 + 2 * k] * diag > 2.5)
