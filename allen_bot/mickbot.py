"""mickbot: purely scripted Boomerang Fu bot (no ML). Obs v2 (277) + map_info/map_state only.

Priority every tick:
  1. PARRY   enemy lethal disc will reach us soon -> slash toward it (lunge dir = stick on the slash tick).
             Slash not ready -> emergency dash out of its line (dash is invulnerable), if enabled.
  2. KILL    enemy surely inside lunge+slash reach after the wind-up -> slash at its predicted position.
             Held back while an enemy disc will reach us within our slash cooldown (keep the parry).
  3. DASH    only when a dash then slash is a sure kill (enemy just out of reach, slash+dash ready, enemy can't dodge).
  4. THROW   never, unless the target is vulnerable (unarmed, or slash and dash both cooling) and the
             throw surely lands (clear line, flight shorter than their cooldowns).
  5. MOVE    zonenav biased route (nearest enemy by walking path / zone in sudden death); slash crates and
             switches on the route; keep out of enemy reach while our slash cools; hazard/wall repulsion.

Hidden cooldowns are tracked from the visible `slashing` / `dashing` flags (rising edge -> cooldown starts).
"""

from __future__ import annotations

import numpy as np

SLASH_CD = 0.66
SLASH_FULL = 0.47  # slashing flag stays up ~31 ticks on a clean swing
WALL_DASH = 4.5  # a dodge dash must not end pinned against a wall (corner = dead)
MEET_DASH = 4.0  # swing back at a dasher once it's this close (sim sweep: 3.5-4.5 never died)
SLAM_RANGE = 6.5   # dash covers ~6.6 in 0.2 s
SLAM_STUN = 0.42   # sim: a dash hit stuns the target 25 ticks
DASH_SPEED = 33.0
NEAR_READY = 0.06  # slash this close to ready counts as ready vs a dash (held press fires on the ready tick)
WALK_DODGE = 5.3  # seen 1 tick into their dash: started ~6 away -> sidestep on foot works (sim)
KEEP_OUT = 6.5    # sim: a dash started 6+ away can be walked out of; closer can't
DASH_RANGE = 8.5  # an enemy dash (6.6) plus a little: farther than this it can't body-slam us
DODGE_WALL = 3.5  # enough room to get off the dasher's line; 6.8 made dodging impossible in the maze (replay 020434)
HOLD_WIN = 0.25  # start holding slash this long before we think it's back
STUN_S = 0.35  # clash stun seen in replay: 21 ticks
# frozen sim: distance covered n ticks after a dash press while the dash flag is up (13 ticks, then a 0.9 wu slide)
DASH_CUM = (0.0, 0.55, 1.08, 1.6, 2.11, 2.59, 3.05, 3.49, 3.9, 4.28, 4.62, 4.92, 5.18, 5.39)
SLAM_R = 1.4  # frozen sim: a dash passing within 1.3 wu (centre line to centre) body-slams, 1.5 misses
AIM_COS = 0.94  # default aim tolerance for a slash (20 deg); out() widens it by distance
DASH_LOCK_TICKS = 35  # frozen sim: first tick after a dash press on which a slash follows the stick again
DASH_LOCK = 0.55  # sim CooldownDash: no turning / walking until the dash cooldown ends (measured 34 ticks)
KILL_P = 0.6  # D151: slash at this chance of a kill (sense.kill_now)
SLASH_LOS_R = 0.1  # thin line check for slashes: the arc passes gaps a body-wide cast would clip
STANDOFF = 4.0  # hold this far from an armed enemy that has no opening (their slash reach is ~2.9)
CLASH_CD = 0.792  # slash.cooldown_s * 1.2 after a parry / clash
DASH_CD = 0.55 + 0.2  # cooldown counted from dash end; flag is up for 0.2 s
SLASH_RANGE = 1.916
PLAYER_R = 0.5
DISC_R = 0.4058
LETHAL = 5.6961
B_VEL = 38.4484
P_VEL = 33.0277
TAP_SPEED = 25.6323
DT = 1.0 / 60.0
WORLD_SCALE = 1.7556  # world units per arena unit (player diameter)
CATCH_CD = 0.1 + 2 * DT  # slash cooldown after catching a disc (sim: slash_cd = 0.1, usable the tick after it clears)
RAY_ANG = np.arange(16) * (2 * np.pi / 16)
RAY_DIRS = np.stack([np.cos(RAY_ANG), np.sin(RAY_ANG)], axis=1).astype(np.float32)
_PT = np.arange(1, 37, dtype=np.float32) * DT  # 0.6 s disc prediction horizon


def _n(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.zeros(2, np.float32)


class MickBot:
    obs_version = 2

    def __init__(self, reach: float = 3.6, close_reach: float = 2.6, parry_t: float = 0.13, emergency_dash: bool = False,
                 throw: bool = False, seed: int = 0, dodge: str = "through", reach_test: bool = True, walk_first: bool = False, meet: int = 0, meet_d: float = 3.2, meet_age: int = 4, meet_dash: float = MEET_DASH, catch_cd: bool = True, edge: float = 3.0, disc_dodge: int = 2, edge_cone: int = 1, edge_d: float = 8.0, portal: int = 2, zone_m: float = 2.0, evade: str = "back", evade_d: float = 4.2, evade_dash: float = 1.5, swing_reach: float = 0.5, zone_slam: int = 0, bound_m: float = 1.0, shared: str = "") -> None:
        # D149: take these from sense.py, which the nets use too, instead of working them out here:
        # cd = slash cooldowns, disc = where discs fly, own = whose a disc is, dash = where a dash goes
        # kill = D151: slash whenever that is (nearly) a sure kill, before anything else
        # calm = D150: do not swing back at the dash of an enemy without a disc
        # now = D150: press slash only when it goes off at once. The game remembers a press that fails for .35 s and swings by itself
        # later: 47 of 48 such swings hit nothing
        self.shared = {x for x in shared.split(",") if x}
        self.sense = None
        self._held = False
        self.reach = float(reach)
        self.close_reach = float(close_reach)  # centre-to-centre distance a slash surely hits (lunge + range)
        self.parry_t = float(parry_t)
        self.emergency_dash = bool(emergency_dash)
        self.reach_test, self.walk_first = bool(reach_test), bool(walk_first)
        self.meet, self.meet_d, self.meet_age = int(meet), float(meet_d), int(meet_age)
        self.meet_dash = float(meet_dash)
        self.catch_cd = bool(catch_cd)
        self.prev_armed = True
        self.edge = float(edge)  # keep this much clear floor behind us when an enemy is near (0 = off)
        self.disc_dodge = int(disc_dodge)  # slash can't be back before a disc lands: 1 = walk off its line, 2 = + dash when late
        self.edge_cone, self.edge_d = int(edge_cone), float(edge_d)
        # teleportals (Maze): 1 = see a dash / disc that is about to come out of a portal as coming from that portal,
        # 2 = + walk through a portal when that is the short way to the target, 0 = off
        self.portal = int(portal)
        self.zone_slam = int(zone_slam)
        # the arena boundary kills after 3 s outside it even before sudden death, and Rooms / Maze have floor beyond it
        # (mick_loop 50m/600019: a clash knocked us over the line and we wandered outside until the timer, 22 of 83
        # losses to 50m / ft7 / ft5): stay this far inside it at all times (0 = only in sudden death)
        self.bound_m = float(bound_m)
        self.swing_reach = float(swing_reach)  # sudden death, >= 0: only swing back at a dash whose line passes within SLAM_R + this
        self.evade, self.evade_d = str(evade), float(evade_d)
        self.evade_dash = float(evade_dash)  # not a swing within this long after their dash: a dash-slash reaches us (nets)
        self.zone_m = float(zone_m)  # sudden death: stay this far inside the shrinking boundary (0 = off)
        self.portals: list = []
        self._ghosts: list = []
        self.dodge = dodge  # answer to a dash we can't out-swing: 'away' (dash clear), 'hold' (hold a slash at it), 'through' (dash at it)
        self.allow_throw = bool(throw)
        self.seed = seed
        self._nav_cache: dict = {}
        self._grid_cache: dict = {}
        self._walls_cache: dict = {}
        self.nav = self.grid = self.walls = None
        self.size = np.array([32.0, 32.0], np.float32)
        self.center = np.zeros(2, np.float32)
        self.map_state = None
        self.reset()

    # ------------------------------------------------------------------ hooks
    def reset(self, seed: int | None = None) -> None:
        self.t = 0.0
        self.my_slash_t = -9.0
        self.my_ready = -9.0
        self.near_armed = False
        self.combo_until = 0.0
        self.slam_until, self.slam_pid = 0.0, -1
        self.last_stick = np.zeros(2, np.float32)
        self.e_ready: dict[int, float] = {}
        self.my_dash_t = -9.0
        self.e_stun_t, self.e_stun_prev = {}, {}
        self.prev_slashing = False
        self.prev_armed = True
        self.prev_dashing = False
        self.e_slash_t: dict[int, float] = {}
        self.e_slash_d: dict[int, float] = {}  # distance at which their current swing started
        self.e_dash_t: dict[int, float] = {}
        self.e_prev: dict[int, tuple[bool, bool]] = {}
        self.throw_phase = 0  # 0 idle, 1 holding (release next tick)
        self.recall_toggle = False
        self.stats = {"slash_kill": 0, "slash_parry": 0, "slash_route": 0, "dash_kill": 0, "dash_dodge": 0, "throws": 0}

    def on_round_start(self, map_info: dict) -> None:
        from allen_bot.mapgrid import MapGrid
        from allen_bot.physics import ArenaWalls
        from allen_bot.zonenav import ZoneNav

        self.size = np.asarray(map_info.get("size", (32, 32)), np.float32)
        self.center = np.asarray(map_info.get("center", (0, 0)), np.float32)
        aid = map_info.get("arena_id")
        if aid not in self._nav_cache:
            nav = ZoneNav([map_info], cache_size=4096)
            nav.warm(0)
            self._nav_cache[aid] = nav
            self._grid_cache[aid] = MapGrid([map_info])
            self._walls_cache[aid] = ArenaWalls.from_map_info(map_info)
        self.nav, self.grid, self.walls = self._nav_cache[aid], self._grid_cache[aid], self._walls_cache[aid]
        self.portals = []
        for tp in (map_info.get("teleportals") or []) if self.portal else []:
            sh = tp.get("shape") or {}
            if sh.get("type") != "obb":
                continue
            # frozen sim: a body / disc that moves into the portal face jumps to exit + up * (r + thickness) and keeps
            # its velocity; the way in is along the exit's `up` (Maze: in at the right moving +x, out at the left moving +x)
            n = _n(np.array([tp["exit_up_x"], tp["exit_up_y"]], np.float32))
            ang = float(sh.get("angle_rad", 0.0))
            ax = np.array([np.cos(ang), np.sin(ang)], np.float32)
            hw, hh = float(sh["half_w"]), float(sh["half_h"])
            if abs(float(np.dot(ax, n))) > 0.7:  # the long side must lie across the way in
                ax, hw, hh = np.array([-ax[1], ax[0]], np.float32), hh, hw
            c = np.array([sh["cx"], sh["cy"]], np.float32)
            ex = np.array([tp["exit_x"], tp["exit_y"]], np.float32)
            self.portals.append(dict(c=c, n=n, ax=ax, hw=hw, hh=hh,
                                     X=ex + n * (PLAYER_R + float(tp.get("exit_thickness", 0.55)) / WORLD_SCALE)))
        self.map_state = None
        self.reset()
        if self.shared:
            if self.sense is None:
                from allen_bot.sense import Sense
                self.sense = Sense()
            self.sense.on_round_start(map_info)
            self._held = False

    def observe_map(self, map_state: dict) -> None:
        self.map_state = map_state

    # ------------------------------------------------------------------ helpers
    def bind_env(self, nav, arena_index: int, walls, size, center, dyn_fn) -> None:
        """Training-env mode (mick_pool): share the env's ZoneNav over all arenas; dyn_fn() -> (mw, pb) rows."""
        if self.shared:
            raise NotImplementedError("shared parts need whole rounds (on_round_start), not the training env")
        self.nav, self.walls, self.grid = nav, walls, None
        self._ai = np.array([arena_index], np.int64)
        self._dyn_fn = dyn_fn
        self.size = np.asarray(size, np.float32)
        self.center = np.asarray(center, np.float32)
        self.reset()

    def _route(self, raw: np.ndarray) -> np.ndarray:
        if self.nav is None:
            return np.zeros(5, np.float32)
        if self.grid is None:  # env mode
            mw, pb = self._dyn_fn()
            f, _, _ = self.nav.biased_feats(self._ai, raw[None], pb=pb[None], mw=mw[None])
            return f[0]
        mw, _, pb = self.grid.dyn_from_map_state(0, self.map_state)
        f, _, _ = self.nav.biased_feats(np.zeros(1, np.int64), raw[None], pb=pb[None], mw=mw[None])
        return f[0]

    def _portal_hit(self, q: np.ndarray, u: np.ndarray, r: float, reach: float):
        """A circle of radius r at q moving along unit u: the first portal it enters within `reach` ->
        (travel to the portal, portal), else None."""
        best = None
        for tp in self.portals:
            un = float(np.dot(u, tp["n"]))
            if un < 0.2:
                continue
            e0 = tp["c"] - tp["n"] * (tp["hh"] + r)
            s_ = float(np.dot(e0 - q, tp["n"])) / un
            if s_ < -0.05 or s_ > reach:
                continue
            if abs(float(np.dot(q + u * s_ - e0, tp["ax"]))) > tp["hw"] + 0.5 * r:
                continue
            if best is None or s_ < best[0]:
                best = (max(s_, 0.0), tp)
        return best

    def _portal_route(self, me: np.ndarray, q: np.ndarray, d: float, margin: float = 3.0):
        """Walking direction into a portal when me -> portal + exit -> q (both in clear sight) is shorter than the
        straight line to q by `margin`; else None."""
        best, best_len = None, d - margin
        for tp in self.portals:
            e0 = tp["c"] - tp["n"] * (tp["hh"] + PLAYER_R)
            if float(np.dot(e0 - me, tp["n"])) < 0.0:
                continue  # behind its face
            # line up in front of the face first (the opening is only ~0.6 wider than a body), then walk in
            off = float(np.dot(me - e0, tp["ax"]))
            front = e0 - tp["n"] * 1.2
            lined = abs(off) < 0.35
            total = float(np.linalg.norm(e0 - me) + np.linalg.norm(q - tp["X"]))
            if total < best_len and (lined or self._clear(me, front, PLAYER_R)) and self._clear(tp["X"], q, PLAYER_R):
                best, best_len = (tp["n"] - tp["ax"] * off if lined else _n(front - me)), total
        return best

    def _clear(self, a: np.ndarray, b: np.ndarray, radius: float) -> bool:
        if self.walls is None:
            return True
        for g, X in self._ghosts:  # b is the image of something coming out of a portal: the sight line is exit -> us
            if float(np.linalg.norm(b - g)) < 1.0:
                a, b = X, a
                break
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 1e-4:
            return True
        u = d / L
        # stop at the target's body edge: a wall right behind them must not count as "in the way"
        reach = max(L - PLAYER_R - radius - 0.05, 0.0)
        if reach <= 0.0:
            return True
        hit, dist, *_ = self.walls.circle_cast(np.array([a[0]], np.float32), np.array([a[1]], np.float32),
                                               np.array([u[0]], np.float32), np.array([u[1]], np.float32),
                                               np.array([reach], np.float32), radius)
        return not bool(hit[0]) or float(dist[0]) >= reach - 0.02

    # ------------------------------------------------------------------ act
    def act(self, obs: np.ndarray) -> np.ndarray:
        o = np.nan_to_num(np.asarray(obs, np.float32).reshape(-1))
        self.t += DT
        t = self.t
        sn = self.sense.update(o, self.map_state, self._held) if self.sense is not None else None
        half = self.size * 0.5
        me = self.center + o[0:2] * half
        armed = o[6] > 0.5
        charging = o[7] > 0.5 or o[8] > 0.0
        dashing, slashing = o[9] > 0.5, o[10] > 0.5
        if slashing and not self.prev_slashing:
            self.my_slash_t = t
            # a swing near an armed enemy may clash (cooldown 0.79 s, flag stays up): assume it did
            self.my_ready = t + (CLASH_CD + 2 * DT if self.near_armed else SLASH_CD)
        if self.prev_slashing and not slashing and t - self.my_slash_t < SLASH_FULL:
            self.my_ready = t + CLASH_CD  # parried / clashed: cooldown restarts at 0.79 s
        if dashing and not self.prev_dashing:
            self.my_dash_t = t
        self.prev_slashing, self.prev_dashing = slashing, dashing
        if armed and not self.prev_armed and self.catch_cd:
            # frozen sim: catching / picking up a disc puts the slash on a 0.1 s cooldown (mick_loop d71/100005:
            # pressed slash into it for 6 ticks, let go on the ready tick and died)
            self.my_ready = max(self.my_ready, t + CATCH_CD)
        self.prev_armed = armed
        if sn is not None and "cd" in self.shared:
            self.my_ready = t + sn.my_slash
        slash_left = max(0.0, self.my_ready - t)
        dash_left = max(0.0, DASH_CD - (t - self.my_dash_t))
        slash_ok = armed and slash_left <= 0.0 and not slashing and not charging and o[11] < 0.5
        dash_ok = dash_left <= 0.0 and not dashing

        # enemies
        E = o[15:95].reshape(5, 16)
        ens = []
        self._ghosts = []
        for k in range(5):
            if E[k, 4] < 0.5:
                continue
            pid = int(round(E[k, 15]))
            sl, da = E[k, 11] > 0.5, E[k, 10] > 0.5
            ps, pd = self.e_prev.get(pid, (False, False))
            if sl and not ps:
                self.e_slash_t[pid] = t
                self.e_slash_d[pid] = float(np.linalg.norm(E[k, 0:2] * self.size))
                near_me = float(np.linalg.norm(E[k, 0:2] * self.size)) < self.reach + 2.5 and armed
                self.e_ready[pid] = t + (CLASH_CD if near_me else SLASH_CD)
            if ps and not sl and t - self.e_slash_t.get(pid, -9.0) < SLASH_FULL:
                self.e_ready[pid] = t + CLASH_CD  # they got parried / clashed: open for 0.79 s
            if sn is not None and "cd" in self.shared:
                self.e_ready[pid] = t + float(sn.slash[pid])
            if da and not pd:
                self.e_dash_t[pid] = t
            st = E[k, 12] > 0.5
            if st and not self.e_stun_prev.get(pid, False):
                self.e_stun_t[pid] = t
            self.e_stun_prev[pid] = st
            self.e_prev[pid] = (sl, da)
            rel = E[k, 0:2] * self.size
            vel = E[k, 2:4] * P_VEL
            e_slash_left = max(0.0, self.e_ready.get(pid, -9.0) - t)
            e_dash_left = max(0.0, DASH_CD - (t - self.e_dash_t.get(pid, -9.0)))
            e_armed = E[k, 7] > 0.5
            if da and self.portals and float(np.linalg.norm(vel)) > 8.0:
                # its dash runs into a portal: it comes out of the exit with the same velocity. Stand it where the
                # same straight run would start from, behind the exit, so every dash rule below sees the real threat
                n_ = int(round((t - self.e_dash_t.get(pid, t)) / DT)) + 1
                rem = float(DASH_CUM[-1] - DASH_CUM[min(n_, len(DASH_CUM) - 1)])
                u_ = _n(vel)
                ph = self._portal_hit(me + rel, u_, PLAYER_R, rem)
                if ph is not None:
                    g = ph[1]["X"] - u_ * ph[0]
                    self._ghosts.append((g, ph[1]["X"]))
                    rel = (g - me).astype(np.float32)
                    self.stats["portal_dash"] = self.stats.get("portal_dash", 0) + 1
            ens.append(dict(face=E[k, 5:7].copy(), rel=rel, vel=vel, d=float(np.linalg.norm(rel)), armed=e_armed,
                            charging=E[k, 8] > 0.5, slashing=sl, dashing=da, stunned=E[k, 12] > 0.5,
                            sl_left=e_slash_left, da_left=e_dash_left, pid=pid,
                            vuln=(not e_armed) or (e_slash_left > 0.25 and e_dash_left > 0.25) or E[k, 12] > 0.5))

        for e in ens:
            # sim: for the whole dash cooldown (0.55 s) a player can't turn; its slash only covers the half-plane
            # in front of its facing (= dash direction). Behind it we are safe -> free punish window.
            locked = t - self.e_dash_t.get(e["pid"], -9.0) < DASH_LOCK
            e["locked_blind"] = locked and float(np.dot(e["face"], -_n(e["rel"]))) < -0.15
        self.near_armed = any(e["armed"] and e["d"] < self.reach + 2.5 for e in ens)

        # incoming enemy discs (quadratic prediction with the observed per-tick velocity change)
        D = o[95:239].reshape(12, 12)
        if sn is not None and "own" in self.shared:
            D = D.copy()
            D[:, 7] = np.where(sn.owner < 0, 0.0, D[:, 7])
            D[:, 8] = np.where(sn.owner < 0, -1.0, D[:, 8])
            D[:, 10] = np.where((sn.owner < 0) & (D[:, 6] > 0.5), 1.0, D[:, 10])
        t_hit, hit_dir, t_soon = np.inf, None, np.inf
        hit_p = hit_v = None
        recall = None  # (disc pos, unit dir of its path) of an enemy disc being recalled through us
        epos = {e["pid"]: e["rel"] for e in ens}
        for k in range(12):
            if D[k, 6] < 0.5 or D[k, 7] > 0.5:
                continue
            if D[k, 10] > 0.5:
                # A floor disc its owner is recalling still reads 'dropped' while it speeds up toward them,
                # then turns lethal (replay 20261219_231808: walked into the recall line and died). Its path is
                # the line disc -> owner: stay off it.
                own = epos.get(int(round(D[k, 8])))
                p = D[k, 0:2] * self.size
                v = D[k, 2:4] * B_VEL
                if own is not None and float(np.linalg.norm(v)) > 1.0 and float(np.dot(v, own - p)) > 0.0:
                    seg = own - p
                    L = float(np.linalg.norm(seg))
                    u = seg / max(L, 1e-6)
                    s_ = float(np.clip(np.dot(-p, u), 0.0, L))
                    if s_ > 0.0 and float(np.linalg.norm(p + u * s_)) < PLAYER_R + DISC_R + 0.8:
                        if recall is None or np.linalg.norm(p) < np.linalg.norm(recall[0]):
                            recall = (p, u)
                continue
            p = D[k, 0:2] * self.size
            v = D[k, 2:4] * B_VEL
            known = sn is not None and "disc" in self.shared
            if known and k not in sn.discs:
                continue
            if not known and float(np.linalg.norm(v)) < LETHAL:
                continue
            a = D[k, 4:6] * B_VEL * 60.0
            if known:
                q = sn.discs[k]
                traj = np.concatenate([q[1:], q[-1] + (q[-1] - q[-2]) * np.arange(1, len(_PT) - len(q) + 2)[:, None]])
            else:
                traj = p[None] + v[None] * _PT[:, None] + 0.5 * a[None] * (_PT[:, None] ** 2)
            if self.portals and not known:
                # a disc keeps its velocity through a portal: past the face its path continues from the exit
                sp = float(np.linalg.norm(v))
                ph = self._portal_hit(me + p, v / sp, DISC_R, sp * float(_PT[-1]))
                if ph is not None:
                    after = _PT > ph[0] / sp
                    traj = np.where(after[:, None], traj + (ph[1]["X"] - (me + p + v / sp * ph[0]))[None], traj)
                    self.stats["portal_disc"] = self.stats.get("portal_disc", 0) + 1
            dist = np.linalg.norm(traj, axis=1)
            near = np.nonzero(dist < PLAYER_R + DISC_R + 0.45)[0]
            if near.size:
                tt = float(_PT[near[0]])
                if tt < t_hit:
                    t_hit, hit_dir = tt, traj[max(near[0] - 3, 0)]
                    hit_p, hit_v = p, v
            if float(dist.min()) < 6.0:
                t_soon = min(t_soon, float(_PT[int(np.argmin(dist))]))

        act = np.zeros(5, np.float32)

        def out(stick, throw=False, dash=False, slash=False, d=None):
            """d: distance to the enemy this slash is for. The swing is wide up close (frozen sim, idle or
            strafing target: hits up to 65 deg off-aim at d <= 2.0, 35 deg at 2.5, 25 deg at 3.0), so a
            point-blank swing must not wait a tick for a perfect aim (mick_loop d72/100001: died waiting)."""
            stick = np.asarray(stick, np.float32)
            self.intent_slash = bool(slash)  # before the aim/lock checks may drop it (hybrid wrappers read this)
            if slash and float(np.linalg.norm(stick)) > 1e-6:
                tol = AIM_COS if d is None else (0.50 if d <= 2.0 else 0.82 if d <= 2.5 else 0.906 if d <= 3.0 else AIM_COS)
                # ticks since our dash press, counting this one (my_dash_t is the tick after the press)
                since_dash = int(round((t - self.my_dash_t) / DT)) + 1
                # right after our dash the game locks turning and the slash goes where we FACE (frozen sim: a slash
                # pressed up to 34 ticks after the dash press lunges along the dash; from tick 35 it follows the
                # stick of the tick before, and that aim tick may be the last locked one).
                if since_dash < DASH_LOCK_TICKS:
                    if float(np.dot(o[4:6], _n(stick))) < tol:
                        slash = False
                        self.stats["face_wait"] = self.stats.get("face_wait", 0) + 1
                # the lunge goes along LAST tick's stick: aim one tick first, swing on the next
                elif float(np.dot(_n(self.last_stick), _n(stick))) < tol:
                    slash = False
                    self.stats["aim_wait"] = self.stats.get("aim_wait", 0) + 1
            if slash and sn is not None and "now" in self.shared and not sn.can_slash:
                slash = False
                self.stats["not_yet"] = self.stats.get("not_yet", 0) + 1
            if not self.intent_slash and self.zone_m > 0.0:  # not on the aim tick of a swing either
                stick = self._in_zone(o, stick)
            if float(np.linalg.norm(stick)) > 1e-6:
                self.last_stick = stick.copy()
            act[0:2] = np.clip(stick, -1, 1)
            act[2], act[3], act[4] = float(throw), float(dash), float(slash)
            self._held = bool(throw)
            if throw:
                pass
            return act

        # finish a throw: release this tick
        if self.throw_phase == 1:
            self.throw_phase = 0
            return self._why('finish a throw') or out(self._aim, throw=False)

        # 1. PARRY / DODGE
        can_press = armed and not charging and o[11] < 0.5
        if sn is not None and "kill" in self.shared and sn.kill_now > KILL_P:
            self.stats["sure_kill"] = self.stats.get("sure_kill", 0) + 1
            return self._why('0. SURE KILL') or out(sn.kill_dir.copy(), slash=True)
        if hit_dir is not None and t_hit < 0.6 and self.disc_dodge and not slashing and (not armed or slash_left > t_hit - DT):
            # our slash can't be back before the disc lands (mick_loop aimbot/200010: stood still pre-aiming a parry
            # that could not happen). Get off its line, toward the side we are already on.
            uv = _n(hit_v)
            perp = np.array([-uv[1], uv[0]], np.float32)
            side = perp if float(np.dot(-hit_p, perp)) >= 0.0 else -perp
            if self.disc_dodge >= 2 and dash_ok and not dashing and o[11] < 0.5 and t_hit < 0.2:
                for sd in (side, -side):
                    if self._safe_dash(o, sd):
                        self.stats["dash_dodge"] += 1
                        return self._why('1. DISC DASH') or out(sd, dash=True)
            self.stats["disc_walk"] = self.stats.get("disc_walk", 0) + 1
            return self._why('1. DISC SIDESTEP') or out(self._repel(o, side))
        if hit_dir is not None and t_hit < 0.45:
            if slash_ok or (can_press and t_hit <= self.parry_t):
                if t_hit <= self.parry_t:
                    self.stats["slash_parry"] += 1
                    return self._why('1. PARRY / DODGE') or out(_n(hit_dir), slash=True)
                return self._why('1. PARRY / DODGE') or out(_n(hit_dir) * 0.15)  # creep toward it, pre-aimed for the parry
            if self.emergency_dash and dash_ok and t_hit < 0.2:
                perp = _n(np.array([-hit_dir[1], hit_dir[0]], np.float32))
                for side in (perp, -perp):
                    if self._safe_dash(o, side):
                        self.stats["dash_dodge"] += 1
                        return self._why('1. DISC DODGE') or out(side, dash=True)

        # 1a. RECALL LINE: an enemy is pulling its disc back through us -> parry it when close, else step off the line
        if recall is not None:
            p, u = recall
            if slash_ok and can_press and float(np.linalg.norm(p)) < 1.6:
                self.stats["recall_parry"] = self.stats.get("recall_parry", 0) + 1
                return self._why('1a. RECALL PARRY') or out(_n(p), slash=True)
            perp = np.array([-u[1], u[0]], np.float32)
            side = perp if float(np.dot(-p, perp)) >= 0.0 else -perp  # the side of the line we already are on
            self.stats["recall_dodge"] = self.stats.get("recall_dodge", 0) + 1
            return self._why('1a. RECALL DODGE') or out(side)

        # 0z. DASH INTO THE BOX: sudden death, we are outside the boundary and an armed enemy holds it. Walking in
        # runs into their swing; the clash knocks us ~2.6 back out, again and again, until the out-of-bounds
        # timer kills us (mick_loop commit:reach/600001, 43 of 53 losses). A dash can't be slashed: land inside.
        if self.zone_m > 0.0 and dash_ok and not dashing and o[11] < 0.5 and not slashing:
            lo_, hi_ = o[271:273] * half, o[273:275] * half
            pos_ = o[0:2] * half
            shrunk = o[275] > 0.5 or float(np.min((hi_ - lo_) / self.size)) < 0.97
            outside = bool(np.any(pos_ < lo_) or np.any(pos_ > hi_))
            if shrunk and outside and any(e["armed"] and e["d"] < 8.0 for e in ens):
                diag_ = float(np.hypot(*self.size))
                best, best_s, best_pid = None, -1e9, -1
                cands = [(RAY_DIRS[k], k, -1) for k in range(16)]
                if self.zone_slam:  # through the gatekeeper: a body-slam stuns it for longer than our own lock
                    cands += [(_n(e["rel"]), int(np.argmax(RAY_DIRS @ _n(e["rel"]))), e["pid"]) for e in ens if e["armed"] and 1.2 < e["d"] < 5.0]
                for dr, k, spid in cands:
                    travel = min(float(DASH_CUM[-1]), float(o[239 + 2 * k]) * diag_ - PLAYER_R - 0.05)
                    if float(o[240 + 2 * k]) * diag_ < travel + 1.0:
                        continue  # water / pit on the way
                    land = pos_ + dr * travel
                    inm = float(np.min(np.minimum(land - lo_, hi_ - land)))  # how far inside the box we land
                    if inm < 0.4:
                        continue
                    sep = min(float(np.linalg.norm(e["rel"] - dr * travel)) for e in ens)
                    sc = min(inm, 1.5) + 0.3 * min(sep, 4.0) + (10.0 if spid >= 0 else 0.0)
                    if self.zone_slam >= 2 and spid < 0:
                        continue  # slam or nothing: walk on
                    if sc > best_s:
                        best, best_s, best_pid = dr.copy(), sc, spid
                if best is not None:
                    self.stats["zone_dash"] = self.stats.get("zone_dash", 0) + 1
                    if best_pid >= 0:
                        self.slam_until, self.slam_pid = t + 0.3 + SLAM_STUN, best_pid
                    return self._why('0z. DASH INTO THE BOX') or out(best, dash=True)

        # 1b0. EVADE: a swing STARTED from beyond evade_d falls short if we back off (one started inside ~3.6 can't
        # be walked out of: evading those lost 99 of 100 to commit:early). Step out
        # of it and punish the recovery (0.66 s) instead of clashing with it (clash -> both back off -> repeat
        # until sudden death: mick_loop commit:early/600001)
        if self.evade:
            for e in ens:
                age = t - self.e_slash_t.get(e["pid"], -9.0)
                if e["slashing"] and not e["dashing"] and age < 0.24 and e["d"] < 5.5 \
                        and self.e_slash_d.get(e["pid"], 0.0) > self.evade_d \
                        and self.e_slash_t.get(e["pid"], 0.0) - self.e_dash_t.get(e["pid"], -9.0) > self.evade_dash \
                        and float(np.dot(e["face"], -_n(e["rel"]))) > 0.5:
                    back = -_n(e["rel"])
                    perp = np.array([-back[1], back[0]], np.float32)
                    if float(np.dot(perp, self.last_stick)) < 0:
                        perp = -perp
                    dirn = back if self.evade == "back" else perp if self.evade == "side" else _n(back + perp)
                    self.stats["evade"] = self.stats.get("evade", 0) + 1
                    return self._why('1b0. EVADE') or out(self._repel(o, dirn))

        # 1b. COUNTER: an enemy dashing / lunging at us will reach us -> slash at it (parries their slash, or hits them)
        if can_press:
            for e in ens:
                if not e["slashing"] or e["dashing"]:  # a dasher is invulnerable: dodge it instead (1c)
                    continue
                closing = -float(np.dot(e["vel"], _n(e["rel"])))
                if closing > 4.0 and e["d"] - closing * 0.1 < self.reach and self._clear(me, me + e["rel"], SLASH_LOS_R):
                    self.stats["slash_counter"] = self.stats.get("slash_counter", 0) + 1
                    return self._why('1b. COUNTER') or out(_n(e["rel"] + e["vel"] * 0.03), slash=True, d=e["d"])

        # 1c0. DASH BEATS OUR SLASH: their dash will body-slam (stun) us before our slash is back -> swinging
        # back can't work, dash out of its line (replays 012939 / 013652). Only where no wall is within a dash.
        if dash_ok and not dashing and o[11] < 0.5:
            for e in ens:
                if not e["dashing"]:
                    continue
                closing = -float(np.dot(e["vel"], _n(e["rel"])))
                t_contact = (e["d"] - 1.0) / max(closing, 1e-3)
                if closing > 8.0 and t_contact < 0.3:
                    if self.reach_test and not self._dash_reaches(e, t):
                        continue
                    perp = _n(np.array([-e["vel"][1], e["vel"][0]], np.float32))
                    away = -_n(e["rel"])
                    if e["d"] > WALK_DODGE and self.walk_first:  # still far: walking sideways escapes it and keeps our dash for the slam
                        side = perp if float(np.dot(perp, -e["rel"])) >= 0 else -perp
                        return self._why('1c0. SIDESTEP DASH') or out(self._repel(o, side))
                    if slash_ok or slash_left < NEAR_READY:
                        continue  # close + slash (nearly) ready: swing back (1c1), held, instead of burning our dash
                    # dodge to where we end up FARTHEST from their dash's end point: they recover first (they dashed
                    # first), so we must be out of their next dash's reach by then (replays 015312, 020221)
                    if self.dodge == "hold" and armed and not charging and not slashing:
                        self.stats["hold_vs_dash"] = self.stats.get("hold_vs_dash", 0) + 1
                        return self._why('1c0. HOLD VS DASH') or out(_n(e["rel"] + e["vel"] * 0.03), slash=True, d=e["d"])
                    if (self.dodge == "through" or (self.dodge == "hold" and not armed)) and self._safe_dash(o, _n(e["rel"]), wall_min=0.0):
                        self.stats["dash_dodge"] += 1
                        return self._why('1c0. DASH THROUGH') or out(_n(e["rel"]), dash=True)
                    their_end = e["rel"] + _n(e["vel"]) * max(0.0, (0.2 - (t - self.e_dash_t.get(e["pid"], t))) * DASH_SPEED)
                    if sn is not None and "dash" in self.shared:
                        their_end = sn.dash_path(e["pid"])[15]
                    best, best_sep = None, -1.0
                    for side in (perp, -perp, _n(perp + away), _n(-perp + away), _n(perp + 2 * away), _n(-perp + 2 * away)):
                        sep = float(np.linalg.norm(side * 6.6 - their_end))
                        if sep > best_sep and self._dodge_clears(o, side, e, their_end):
                            best, best_sep = side, sep
                    if best is not None:
                        self.stats["dash_dodge"] += 1
                        return self._why('1c0. DASH DODGE') or out(best, dash=True)

        # 1c1. SWING BACK: a dash is on us and there's no safe dodge (walls everywhere, replay 015822): meet it with
        # a slash -> clash or kill (sim: swinging inside ~4 never died to the dash). Aim a tick first.
        near_ready = armed and not slashing and not charging and o[11] < 0.5 and slash_left < NEAR_READY
        for e in ens:
            if not e["dashing"] or not (slash_ok or near_ready):
                continue
            if "calm" in self.shared and not e["armed"]:
                continue  # D150: no disc, so no dash-slash follows; the swing only leaves us open
            closing = -float(np.dot(e["vel"], _n(e["rel"])))
            if self.meet:
                # a dash that ends next to us is followed by their slash (the nets dash in at an angle or along a
                # wall, mick_loop d72/100002, 100015): have our swing out as they come out of it
                age = int(round((t - self.e_dash_t.get(e["pid"], t)) / DT)) + 1
                los = self._clear(me, me + e["rel"], SLASH_LOS_R) or (self.meet >= 2 and e["d"] < 2.3)
                if e["d"] < self.meet_d and age >= self.meet_age and los and closing <= 8.0:
                    self.stats["meet_dash_end"] = self.stats.get("meet_dash_end", 0) + 1
                    return self._why('1c1. MEET DASH END') or out(_n(e["rel"] + e["vel"] * 0.03), slash=True, d=e["d"])
            # a dash that passes us by (e.g. into the sudden-death box) can't be hit and leaves us on cooldown for
            # their follow-up (box.py: 13 of 41 box losses to commit:early, 17 of 43 to commit:reach)
            # Only in sudden death: everywhere else a near-miss dash is a net's dash-slash and must be met
            # (gating it always: 417 -> 360 of 500 vs the nets).
            if self.swing_reach >= 0.0 and (o[275] > 0.5 or float(np.min((o[273:275] - o[271:273]) * 0.5)) < 0.97) \
                    and not self._dash_reaches(e, t, margin=self.swing_reach):
                continue
            if closing > 8.0 and (self._clear(me, me + e["rel"], SLASH_LOS_R) or (self.meet >= 2 and e["d"] < 2.3)):
                aim = _n(e["rel"] + e["vel"] * 0.03)
                if e["d"] - closing * 0.02 < self.meet_dash:
                    self.stats["slash_vs_dash"] = self.stats.get("slash_vs_dash", 0) + 1
                    return self._why('1c1. SWING BACK') or out(aim, slash=True, d=e["d"])
                if e["d"] < self.meet_dash + 3.0:
                    return self._why('1c1. PRE-AIM') or out(aim)

        # 1d. HOLD SLASH: our slash is nearly back and an enemy is (about to be) on us. The game fires a held
        # slash on the first ready tick (sim-checked), so our late cooldown estimate can't make us lose the race.
        # keep holding THROUGH the ready tick (repro of replay 012939: we let go on the ready tick and lost)
        if armed and not slashing and not charging and o[11] < 0.5 and slash_left < HOLD_WIN:
            for e in ens:
                threat = (not e["dashing"]) and e["d"] < self.reach  # a dasher is invulnerable: a held swing whiffs
                if threat and self._clear(me, me + e["rel"], SLASH_LOS_R):
                    self.stats["hold_slash"] = self.stats.get("hold_slash", 0) + 1
                    return self._why('1d. HOLD SLASH') or out(_n(e["rel"] + e["vel"] * 0.03), slash=True, d=e["d"])

        # 1c. DASH DODGE: an enemy dash will stun us before our slash is back -> dash out of its line (invulnerable)
        for e in ens:
            if not e["dashing"]:
                continue
            closing = -float(np.dot(e["vel"], _n(e["rel"])))
            t_contact = (e["d"] - 1.0) / max(closing, 1e-3)
            # they dash-slash (their slash cancels the invulnerable dash): have our swing out first -> clash or kill
            if closing > 8.0 and t_contact < 0.3:
                if self.reach_test and not self._dash_reaches(e, t):
                    continue
                perp = _n(np.array([-e["vel"][1], e["vel"][0]], np.float32))
                if float(np.dot(perp, -e["rel"])) < 0:
                    perp = -perp
                for side in (perp, -perp):
                    if self.emergency_dash and dash_ok and self._safe_dash(o, side):
                        self.stats["dash_dodge"] += 1
                        return self._why('1c. DASH DODGE') or out(side, dash=True)
                return self._why('1c. SIDESTEP') or out(self._repel(o, perp))  # no safe dash: sidestep on foot

        # target: nearest, but prefer a vulnerable one that is nearly as close
        tgt = None
        if ens:
            ens.sort(key=lambda e: e["d"] - (1.5 if e["vuln"] else 0.0))
            tgt = ens[0]
        keep_parry = t_soon < SLASH_CD  # an enemy disc lands within our cooldown: don't spend the slash

        # 2s. SLAM FOLLOW-UP: our dash body-slammed them (25-tick stun, sim-measured) -> slash. Held through our
        # cooldown so it fires on the first ready tick; the stick = our facing (the post-dash lock swings along it).
        if self.slam_until > t and armed and not slashing and not charging:
            for e in ens:
                if e["pid"] == self.slam_pid and (e["stunned"] or e["d"] < self.close_reach) and not e["dashing"]:
                    self.stats["slam_slash"] = self.stats.get("slam_slash", 0) + 1
                    face = o[4:6] if t - self.my_dash_t < DASH_LOCK + 2 * DT else _n(e["rel"])
                    return self._why('2s. SLAM SLASH') or out(face, slash=True)
        # 2a. COMBO: we dashed in for a kill -> slash as soon as they are in reach
        if self.combo_until > t and slash_ok:
            for e in ens:
                pred = e["rel"] + e["vel"] * 0.04
                if float(np.linalg.norm(pred)) < self.reach and self._clear(me, me + pred, SLASH_LOS_R):
                    self.combo_until = 0.0
                    return self._why('2a. COMBO SLASH') or out(_n(pred), slash=True)

        # 2. KILL SLASH: predicted distance after wind-up + lunge start
        if tgt is not None and slash_ok:
            for e in ens:
                pred = e["rel"] + e["vel"] * 0.06
                dp = float(np.linalg.norm(pred))
                cant_escape = e["stunned"] or e["da_left"] > 0.2  # no dash to get out of the lunge
                sure = dp < self.close_reach or (dp < self.reach and cant_escape)
                # measured: opening on an armed, ready enemy hits 26% and dies 53% -> only punish openings
                recovering = e["sl_left"] > 0.12 and t - self.e_slash_t.get(e["pid"], -9.0) > 0.24  # hitbox over
                punishable = (not e["armed"]) or e["stunned"] or recovering or e["locked_blind"]
                # point-blank: measured 92% hit, 0% died -> swing even at a ready enemy
                # in sure reach a trade is a kill or a clash (both fine); farther out only when they can't dodge
                sure = dp < self.close_reach or (dp < self.reach and (cant_escape or punishable))
                if sure and not e["dashing"] and (not keep_parry or e["d"] < 2.5):
                    if self._clear(me, me + pred, SLASH_LOS_R):
                        self.stats["slash_kill"] += 1
                        return self._why('2. KILL SLASH') or out(_n(pred), slash=True)

        # 3. DASH-SLASH: ends in a kill or a parry (we survive either way); dash is invulnerable, the slash
        #    follows on the next ticks via the kill check above.
        # 3. SLAM: a dash that runs into a player stuns them for 25 ticks (dasher not stunned): dash in, then slash.
        #    Our slash only has to be back before their stun ends, so after a clash we can go early, like r3 does.
        if tgt is not None and dash_ok and armed and not keep_parry and not charging:
            e = tgt
            t_contact = max(e["d"] - 1.0, 0.0) / DASH_SPEED
            # only when they can't answer with a dash of their own (replay 015058: they counter-dashed our slam):
            # their dash is spent for the whole approach (real cooldown 0.55 s from its start), or they're stunned
            their_dash_left = DASH_LOCK - (t - self.e_dash_t.get(e["pid"], -9.0))
            committed = e["stunned"] or their_dash_left > t_contact + 0.05
            if 1.2 <= e["d"] < SLAM_RANGE and not e["dashing"] and committed and slash_left < t_contact + SLAM_STUN - 0.12 \
                    and self._clear(me, me + e["rel"], PLAYER_R) \
                    and self._safe_dash(o, _n(e["rel"]), length=min(6.8, e["d"] + 1.5), wall_min=0.0):
                self.stats["dash_kill"] += 1
                self.slam_until, self.slam_pid = t + t_contact + SLAM_STUN, e["pid"]
                return self._why('3. SLAM') or out(_n(e["rel"] + e["vel"] * t_contact), dash=True)

        # 4. THROW: vulnerable target, clear line, flight shorter than their recovery
        # 4a. a stunned enemy can't parry or dodge: throw if it lands before the stun ends (replay: 21-tick stun)
        if self.allow_throw and armed and not keep_parry and not charging:
            for e in ens:
                if not e["stunned"] or e["d"] > 9.0 or e["d"] < 1.0:
                    continue
                stun_left = STUN_S - (t - self.e_stun_t.get(e["pid"], t))
                if e["d"] / TAP_SPEED + 0.08 < stun_left and self._clear(me, me + e["rel"], DISC_R):
                    aim = _n(e["rel"])
                    if float(np.dot(o[4:6], aim)) > 0.97:
                        self._aim = aim
                        self.throw_phase = 1
                        self.stats["throw_stun"] = self.stats.get("throw_stun", 0) + 1
                        return self._why('4a. THROW STUNNED') or out(aim, throw=True)
                    return self._why('4a. THROW STUNNED') or out(aim)  # turn first
        if self.allow_throw and tgt is not None and armed and not keep_parry and slash_left <= 0.0:
            for e in ens:
                if e["armed"] or e["d"] > 7.0 or e["d"] < 2.5 or len([x for x in ens if x["d"] < 12.0]) > 1:
                    continue
                flight = e["d"] / TAP_SPEED + 0.05
                guard = e["da_left"]  # unarmed can't parry; it can only dash out of the way
                if flight < guard and self._clear(me, me + e["rel"], DISC_R):
                    aim = _n(e["rel"] + e["vel"] * flight)
                    if float(np.dot(o[4:6], aim)) > 0.99:
                        self._aim = aim
                        self.throw_phase = 1
                        self.stats["throws"] += 1
                        return self._why('4. THROW') or out(aim, throw=True)
                    return self._why('4. THROW') or out(aim)  # turn to face first (no throw held, so we can still move/parry)

        # unarmed: fetch own floor disc, else recall
        if not armed:
            best, bd = None, 1e9
            for k in range(12):
                # D149: a disc knocked out of a hand is nobody's once it slows down: whoever is there first takes it
                mine = D[k, 7] > 0.5 or (sn is not None and "own" in self.shared and sn.owner[k] < 0)
                if D[k, 6] > 0.5 and mine and D[k, 10] > 0.5:
                    p = D[k, 0:2] * self.size
                    dd = float(np.linalg.norm(p))
                    if dd < bd:
                        best, bd = p, dd
            if best is not None and (tgt is None or bd < 12.0):
                return self._why('unarmed') or out(self._repel(o, _n(best)))
            # Recall only when a disc of ours is out. With none out (waiting for the round-start grant
            # or a respawn), the game buffers the press for 0.35 s and throws the new disc away
            # (PlayerInput.cs:242: buffered throw fires once thrownDiscs.Count == 0).
            disc_out = any(D[k, 6] > 0.5 and D[k, 7] > 0.5 for k in range(12))
            self.recall_toggle = (not self.recall_toggle) and disc_out
            if tgt is not None and tgt["d"] < 6.0:
                return self._why('unarmed') or out(self._repel(o, -_n(tgt["rel"])), throw=self.recall_toggle)
            return self._why('unarmed') or out(self._repel(o, self._route_dir(o, tgt)), throw=self.recall_toggle)

        # 5. MOVE
        def facing_me(e):
            return float(np.dot(e["face"], -_n(e["rel"]))) > 0.2
        live_slash = [e for e in ens if e["slashing"] and t - self.e_slash_t.get(e["pid"], -9.0) < 0.24
                      and e["d"] < 3.0 and facing_me(e)]
        if live_slash:  # their hitbox is live and pointed at us
            e = min(live_slash, key=lambda x: x["d"])
            if slash_ok and self._clear(me, me + e["rel"], SLASH_LOS_R):
                # meet it: our swing clashes theirs (both survive) or hits them; never worse than running
                self.stats["slash_meet"] = self.stats.get("slash_meet", 0) + 1
                return self._why('5. MEET SWING') or out(_n(e["rel"]), slash=True, d=e["d"])
            away = sum(-_n(e["rel"]) for e in live_slash)
            return self._why('5. DODGE SWING') or out(self._repel(o, _n(away)))
        if slash_ok and not keep_parry:  # punish: an enemy in slash recovery (or unarmed) -> close in for the kill
            prey = [e for e in ens if e["d"] < 7.0 and not e["dashing"] and self._clear(me, me + e["rel"], PLAYER_R)
                    and ((not e["armed"]) or e["stunned"] or e["locked_blind"] or (e["sl_left"] > 0.2 and t - self.e_slash_t.get(e["pid"], -9.0) > 0.22))]
            if prey:
                e = min(prey, key=lambda x: x["d"])
                return self._why('5. PUNISH') or out(self._repel(o, _n(e["rel"] + e["vel"] * 0.1)))
        if tgt is not None and (not slash_ok or keep_parry):
            danger = [e for e in ens if e["armed"] and e["d"] < (9.0 if e["da_left"] <= 0.15 else self.reach + 2.0)]
            if danger:  # back off to just outside their reach while we cool down
                away = sum(-_n(e["rel"]) for e in danger)
                return self._why('5. MOVE') or out(self._repel(o, _n(away)))
        r = self._route(o)
        if r[4] > 0.5 and slash_ok and (tgt is None or tgt["d"] > 12.0) and not keep_parry:
            self.stats["slash_route"] += 1
            return self._why('5. MOVE') or out(_n(r[1:3]), slash=True)
        zone_run = (o[275] > 0.5) and r[0] > 0.5 and o[13] > 0.5  # outside the shrinking zone: the route wins
        if tgt is not None and tgt["d"] < DASH_RANGE + 1.0 and not zone_run:
            want = _n(tgt["rel"] + tgt["vel"] * 0.1)
            if not self._clear(me, me + tgt["rel"], PLAYER_R):  # wall between us: follow the walking route
                want = _n(r[1:3]) if float(np.linalg.norm(r[1:3])) > 0 else want
            # their dash is ready: inside ~6 a body-slam can't be walked out of (sim) and dodging costs our dash +
            # a 0.55 s lock they punish (replays 014353, 015312). Stay out; slam them once their dash is spent.
            # a clash stuns us and knocks us ~2 wu straight back: with water / a pit right behind that is a death
            # (mick_loop d72/100086, 100095, d71/100014 ...). Slide along the edge to the side with more floor.
            if self.edge > 0.0 and tgt["d"] < self.edge_d:
                side = self._off_edge(o, -_n(tgt["rel"]))
                if side is not None:
                    return self._why('5. OFF THE EDGE') or out(side)
            their_dash_ready = DASH_LOCK - (t - self.e_dash_t.get(tgt["pid"], -9.0)) <= 0.05
            # only while our slash is cooling (always-on made it run all game: replay 015650)
            if their_dash_ready and not tgt["stunned"] and tgt["d"] < KEEP_OUT and slash_left > 0.15:
                return self._why('5. OUT OF DASH RANGE') or out(self._repel(o, -want))
            if not slash_ok or keep_parry:  # can't trade right now: hold just outside their reach
                if tgt["armed"] and tgt["d"] < STANDOFF:
                    return self._why('5. STANDOFF') or out(self._repel(o, -want))
            # slash ready: step in; the kill-slash rule swings as soon as they are in sure reach
            return self._why('5. ENGAGE') or out(self._repel(o, want, soft=True))
        if self.portal >= 2 and tgt is not None and self.portals and not zone_run:
            via = self._portal_route(me, me + tgt["rel"], tgt["d"])
            if via is not None:
                self.stats["portal_route"] = self.stats.get("portal_route", 0) + 1
                return self._why('5. PORTAL') or out(self._repel(o, via, soft=True))
        d = _n(r[1:3]) if float(np.linalg.norm(r[1:3])) > 1e-6 else (self._route_dir(o, tgt))
        return self._why('5. MOVE') or out(self._repel(o, d, soft=True))

    def _in_zone(self, o: np.ndarray, stick: np.ndarray) -> np.ndarray:
        """Sudden death: the boundary box shrinks to ~5.7 wide and kills whoever is outside. Backing off from a
        fight ignored it (mick_loop commit:early/600001: retreated out of the box after every clash and died
        there, 53 of 60 losses). Once the shrink has started the nav knows the final box: while our body is not
        inside it, every move that is not a swing follows the walking route into it. Inside, a move within
        zone_m of the live edge gets its component across that edge turned inward."""
        half = self.size * 0.5
        lo, hi = o[271:273] * half, o[273:275] * half
        shrunk = o[275] > 0.5 or float(np.min((hi - lo) / self.size)) < 0.97
        if not shrunk and self.bound_m <= 0.0:
            return stick
        if shrunk:
            r = self._route(o)
            if r[0] > 0.5 and r[3] > 1e-4 and float(np.linalg.norm(r[1:3])) > 1e-6:
                self.stats["zone_route"] = self.stats.get("zone_route", 0) + 1
                return _n(r[1:3])
        pos = o[0:2] * half
        m = np.minimum((self.zone_m if o[275] > 0.5 else 0.6 * self.zone_m) if shrunk else self.bound_m, 0.3 * (hi - lo))
        s = np.array(stick, np.float32)
        hit = False
        for k in (0, 1):
            if pos[k] < lo[k] + m[k]:
                s[k], hit = 1.0, True
            elif pos[k] > hi[k] - m[k]:
                s[k], hit = -1.0, True
        return _n(s) if hit else stick

    def _why(self, w):
        self.why = w
        return None

    def _route_dir(self, o, tgt):
        r = self._route(o)
        if float(np.linalg.norm(r[1:3])) > 1e-6:
            return _n(r[1:3])
        return _n(tgt["rel"]) if tgt is not None else np.zeros(2, np.float32)

    def _dodge_clears(self, o: np.ndarray, side: np.ndarray, e: dict, their_end: np.ndarray) -> bool:
        """Deterministic check: dash along `side` (stopping at the wall) starting next tick; step both bodies
        tick by tick until their dash ends; True if we never touch. Any wall clearance that gets us off their
        line is enough. No water/pit within the distance we actually travel."""
        diag = float(np.hypot(*self.size))
        k = int(np.argmax(RAY_DIRS @ side))
        nb = [(k - 1) % 16, k, (k + 1) % 16]
        wall = float(min(o[239 + 2 * j] for j in nb)) * diag
        haz = float(min(o[240 + 2 * j] for j in nb)) * diag
        travel = max(0.0, min(6.6, wall - PLAYER_R - 0.05))
        if haz <= travel + 0.3:
            return False
        start = e["rel"].astype(np.float32)
        span = their_end - start
        span_len = float(np.linalg.norm(span))
        steps = int(np.ceil(span_len / (DASH_SPEED * DT))) + 2
        for i in range(1, steps + 1):
            them = start + (span * min(1.0, i * DASH_SPEED * DT / span_len) if span_len > 1e-6 else 0.0)
            me = side * min(travel, max(0, i - 1) * DASH_SPEED * DT)
            if float(np.linalg.norm(them - me)) < 2 * PLAYER_R + 0.15:
                return False
        return True

    def _dash_reaches(self, e: dict, t: float, margin: float = 0.5) -> bool:
        """Can this enemy's running dash still body-slam us where we stand? Its remaining travel is known from
        how long the dash flag has been up (mick_loop d72/100013: dodged a dash that ended 1.4 wu short)."""
        if self.sense is not None and "dash" in self.shared:
            return float(np.linalg.norm(self.sense.dash_path(e["pid"])[:15], axis=-1).min()) < SLAM_R + margin
        n = int(round((t - self.e_dash_t.get(e["pid"], t)) / DT)) + 1
        rem = DASH_CUM[-1] - DASH_CUM[min(n, len(DASH_CUM) - 1)]
        u = _n(e["vel"])
        s_ = float(np.clip(np.dot(-e["rel"], u), 0.0, rem))
        return float(np.linalg.norm(e["rel"] + u * s_)) < SLAM_R + margin

    def _off_edge(self, o: np.ndarray, back: np.ndarray):
        """If a hazard is within self.edge behind us (rays around `back`), the walking direction that gets us
        floor behind again: the side (perpendicular, leaning forward) whose rays have the most clearance."""
        diag = float(np.hypot(*self.size))
        haz = o[240:271:2] * diag
        kb = int(np.argmax(RAY_DIRS @ back))
        if min(haz[(kb + i) % 16] for i in range(-self.edge_cone, self.edge_cone + 1)) > self.edge:
            return None
        best, best_c = None, -1.0
        for sgn in (1.0, -1.0):
            d = _n(np.array([-back[1], back[0]], np.float32) * sgn - 0.5 * back)
            k = int(np.argmax(RAY_DIRS @ d))
            c = float(min(haz[(k - 1) % 16], haz[k], haz[(k + 1) % 16]))
            if c > best_c:
                best, best_c = d, c
        return best if best_c > 1.5 else None

    def _safe_dash(self, o: np.ndarray, d: np.ndarray, length: float = 6.8, wall_min: float = WALL_DASH) -> bool:
        """No water/pit within a dash length along d (nearest of the 16 rays and its neighbours)."""
        diag = float(np.hypot(*self.size))
        haz = o[240:271:2] * diag
        wall = o[239:271:2] * diag
        k = int(np.argmax(RAY_DIRS @ d))
        return bool(haz[k] > length and wall[k] > wall_min)

    def _repel(self, o: np.ndarray, want: np.ndarray, soft: bool = False) -> np.ndarray:
        """Keep `want` unless water/pit (or, when not soft, a wall) is right ahead; then slide to the safe
        ray direction closest to it."""
        want = _n(want)
        if float(np.linalg.norm(want)) < 1e-6:
            return want
        diag = float(np.hypot(*self.size))
        rays = o[239:271].reshape(16, 2) * diag
        haz, wall = rays[:, 1], rays[:, 0]
        cos = RAY_DIRS @ want
        near = cos > 0.85  # rays within ~30 deg of where we want to go
        haz_lim = 1.6
        wall_lim = 0.45 if soft else 0.6
        if float(haz[near].min(initial=99.0)) > haz_lim and float(wall[near].min(initial=99.0)) > wall_lim:
            return want
        score = cos - 3.0 * (haz < haz_lim) - 1.0 * (wall < wall_lim)
        k = int(np.argmax(score))
        return RAY_DIRS[k].copy() if score[k] > -1.0 else want
