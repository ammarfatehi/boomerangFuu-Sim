"""Row 237 (D320, Allen: "can we make sure that for maps that are moving, the autorouter and navigator work perfectly? There's stuff like squishing, there's moving objects, moving platforms"). On maps where something
moves by itself a table of ways is wrong: the raft is not there, the roller is. Here the next seconds are played ahead (sim_core/src/allen_ahead.rs), and the way is the quickest one that is open when he gets there:
he waits for a raft, rides it, steps off in time, and is never where a wall will be.

What will move where: rafts, rollers, turnstiles, cars and turntables run the same lap every round. One round is watched once per map, with nobody doing anything; in play the place and the speed of each thing
say where in its lap it is. Only what a bot is told (get_map_info, get_map_state) is used, never the simulator's state. The bull (city_bullring) walks at random: he is taken to go on as he does.
Gates, rooms, enclosed and maze: nothing here (`moves` says no), their tables stay as they are."""
from __future__ import annotations

import functools
import json
import math
import os
from pathlib import Path

import numpy as np

DT, LAYER = 1 / 60, 4  # a tick; ticks a layer (allen_ahead.rs)
AHEAD = 150  # layers he looks ahead: 10 s
WATCH = 90 * 60  # ticks watched
GRID = 0.7  # between two points on a raft
WALK = 7.5  # how fast he walks: ways are told as if they were walked
SLIDE = 0.0035  # a dash that is this fast goes on for SLIDE * speed^2 (measured: 5.6 at 40, 2.5 at 27, .5 at 13)
HIT = 1.1  # so near to a switch he can slash it
ON = os.environ.get("ALLEN_AHEAD", "1") != "0"
TRAP_WARN, TRAP_BACK, TILE_WARN = 2.5, 5.2, 2.0  # city.rs, movers.rs: how long a tile holds once it has been stepped on, how long it is gone, how long a tile shakes before it drops
SPIN = {"turn_teleportals": ((7.974481748559596, 2.8480292392742097, [23, 24, 25], [0, 1, 2]), (-7.974481748559596, -2.8480292392742097, [26, 27, 28, 29, 30, 31], [3, 4, 5]))}  # its turntables are in no map info: middle, walls, portals
SPIN_SPEED = math.radians(12)


def moves(mi: dict) -> bool:
    """Does anything on this map move by itself?"""
    return ON and bool(mi.get("moving_floors") or mi.get("rotators") or mi.get("path_movers") or mi.get("trap_floors") or mi.get("falling") or mi.get("arena_id") in SPIN)


def poses(mi: dict, ms: dict) -> np.ndarray:
    """Where everything is now: (movers, 3), x, y and how far it is turned. In the order of `_things`"""
    out = [(f["x"], f["y"], f["angle"]) for f in ms.get("moving_floors") or []]
    out += [(r["x"], r["y"], r["angle"]) for r in ms.get("rotators") or []]
    out += [(r["x"], r["y"], r["angle"]) for r in ms.get("path_movers") or []]
    out += [(m["x"], m["y"], 0.0) for m in ms.get("moving_walls") or []]
    return np.array(out, np.float32).reshape(-1, 3)


@functools.lru_cache(None)
def laps(arena: str) -> np.ndarray:
    """One round of the map, nobody doing anything: (ticks, movers, 3)"""
    from bfu_sim.env import BoomerangFuEnv
    e = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False); e.reset(seed=0); s, mi = e._sim, e.get_map_info(); still = np.zeros((6, 5), np.float32); out = []
    at = [s.get_player_state(k) for k in range(2)]
    for _ in range(WATCH):
        out.append(poses(mi, s.get_snapshot()))
        for k, p in enumerate(at): s.debug_set_player_kinematics(k, p["x"], p["y"], 0., 0., 0., 1)
        s.step(still)
    a = np.stack(out); a[:, :, 2] = np.unwrap(a[:, :, 2], axis=0); return a


def kept_laps(mi: dict) -> np.ndarray:
    import hashlib
    h = hashlib.sha1(json.dumps({k: mi.get(k) for k in ("arena_id", "moving_floors", "rotators", "path_movers", "moving_walls")}, sort_keys=True, default=str).encode() + str(WATCH).encode()).hexdigest()
    f = Path(os.environ.get("ALLEN_CACHE") or Path.home() / ".cache/allen_bot") / f"laps_{h}.npy"
    try:
        return np.load(f, mmap_mode="r")
    except (OSError, ValueError):
        a = laps(mi["arena_id"])
    try:
        f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(f".{os.getpid()}.npy"); np.save(tmp, a); os.replace(tmp, f)
    except OSError:
        pass
    return a


class Ahead:
    """One map. `see` once a decision, `ways` for each player"""

    def __init__(self, mi: dict):
        from allen_bot import portals
        from allen_bot.nav import CELL, _inside_shape, walkable_grid
        from allen_bot.rustcore import core
        self.mi = mi; F, W, P = mi.get("floor_shapes") or [], mi.get("solid_walls") or [], mi.get("breakable_props") or []
        floors, rot, cars, gates = mi.get("moving_floors") or [], mi.get("rotators") or [], mi.get("path_movers") or [], mi.get("moving_walls") or []; spin = SPIN.get(mi.get("arena_id"), ())
        tiles = [dict(floors=[t["floor"]], walls=[]) for t in mi.get("trap_floors") or []] or [dict(floors=t["floors"], walls=t.get("walls") or []) for t in (mi.get("falling") or {}).get("tiles") or []]
        D = portals.doors(mi) if mi.get("teleportals") else []; M = []; on = np.full(len(D), -1)
        for k, f in enumerate(floors):
            M.append(dict(home=[f["x"], f["y"]], floors=[F[i] for i in f["floors"]], walls=[W[i] for i in f.get("walls") or [] if not W[i].get("is_oob")], props=[(i, P[i]["shape"]) for i in f.get("props") or [] if P[i].get("blocks_movement", True)]))
            on[[i for i in f.get("portals") or []]] = k
        def middle(w): return [w["cx"], w["cy"]] if "cx" in w else [float(np.mean([v[c] for v in w["vertices"]])) for c in "xy"]
        for r in rot: M.append(dict(home=[r["cx"], r["cy"]], walls=[W[r["wall_index"]]]))
        for c in cars: M.append(dict(home=[c["x"], c["y"]] if "x" in c else middle(W[c["wall_index"]]), walls=[W[c["wall_index"]]]))
        for g in gates: M.append(dict(home=middle(W[g["wall_index"]]), walls=[W[g["wall_index"]]]))
        self.n_told = len(M); self.gates = slice(len(M) - len(gates), len(M)); self.n_floors, self.n_rot = len(floors), len(rot)
        for x, y, w, p in spin: on[p] = len(M); M.append(dict(home=[x, y], walls=[W[i] for i in w]))
        taken_f = {i for f in floors for i in f["floors"]} | {i for t in tiles for i in t["floors"]}
        taken_w = {i for f in floors for i in f.get("walls") or []} | {m["wall_index"] for m in [*rot, *cars, *gates]} | {i for _, _, w, _ in spin for i in w}
        taken_p = {i for f in floors for i in f.get("props") or []}
        for m in M:
            pts = []
            for s in m.get("floors") or []:
                v = np.array([[s["cx"] - s["radius"], s["cy"] - s["radius"]], [s["cx"] + s["radius"], s["cy"] + s["radius"]]]) if s["type"] == "circle" else np.array([[p["x"], p["y"]] for p in s["vertices"]]) if s["type"] == "polygon" else np.array([[s["cx"] + a * s["half_w"] * math.cos(s["angle_rad"]) - b * s["half_h"] * math.sin(s["angle_rad"]), s["cy"] + a * s["half_w"] * math.sin(s["angle_rad"]) + b * s["half_h"] * math.cos(s["angle_rad"])] for a in (-1, 1) for b in (-1, 1)])
                lo, hi = v.min(0), v.max(0); n = np.maximum(np.ceil((hi - lo) / GRID), 1).astype(int); g = np.stack(np.meshgrid(*[lo[c] + (np.arange(n[c]) + .5) * (hi[c] - lo[c]) / n[c] for c in (0, 1)], indexing="ij"), -1).reshape(-1, 2)
                g = g[_inside_shape(g[:, 0], g[:, 1], s)]; pts += [q for q in g if all(math.hypot(*(q - o)) > .45 for o in pts[-400:])]
            m["points"] = [[float(q[0]), float(q[1])] for q in pts]
        ok, x0, y0 = walkable_grid(dict(mi, floor_shapes=[F[i] for i in range(len(F)) if i not in taken_f] + [F[i] for t in tiles for i in t["floors"]], solid_walls=[w for i, w in enumerate(W) if i not in taken_w]))
        cells = np.array([x0, y0]) + (np.argwhere(ok) + .5) * CELL; self.points = [cells] + [np.array(m["points"], np.float32).reshape(-1, 2) for m in M]; self.home = [m["home"] for m in M]
        spec = dict(bounds=mi["bounds"], outside=bool(mi.get("allow_oob")), floors=[F[i] for i in range(len(F)) if i not in taken_f], walls=[w for i, w in enumerate(W) if i not in taken_w and not w.get("is_oob")], props=[(i, p["shape"]) for i, p in enumerate(P) if i not in taken_p and p.get("blocks_movement", True)],
                    tiles=[[F[i] for i in t["floors"]] for t in tiles], movers=M, points=[[float(x), float(y)] for x, y in cells], doors=[dict(shape=mi["teleportals"][k]["shape"], mover=int(on[k]), front=[float(x) for x in d.front], to=int(d.to)) for k, d in enumerate(D)])
        self.doors = [(int(on[k]) + 1, np.array(d.front, np.float32), d.to) for k, d in enumerate(D)]  # what carries each mouth, where he walks into it, where it leads
        self.core = core().AllenAhead(json.dumps(spec, default=lambda x: np.asarray(x).tolist()))
        self.lap = kept_laps(mi) if len(floors) + len(rot) + len(cars) else None; self.trap = bool(mi.get("trap_floors")); self.n_tiles, self.props = len(tiles), {str(p["id"]): i for i, p in enumerate(P)}
        self.levers = np.array([[s["x"], s["y"]] for s in mi.get("switches") or []], np.float32).reshape(-1, 2); c = np.asarray(mi["center"], np.float32)
        self.middle = cells[np.linalg.norm(cells - c, axis=1).argmin()].astype(np.float32) if len(cells) else c; self.forget()

    def forget(self):
        """A new round"""
        self.tick = self.was = None; self.last, self.since, self.phase = None, np.zeros(self.n_tiles), np.zeros(self.n_tiles, np.int64)

    def see(self, ms: dict):
        """ms: get_map_state, once a decision"""
        t = int(ms.get("tick") or 0); ticks = t - self.tick if self.tick is not None else 0; self.tick = t
        if not 0 < ticks < 30: self.last, ticks = None, 0
        now = poses(self.mi, ms); last = self.last if self.last is not None and ticks else now; L = np.arange(AHEAD) * LAYER; n = len(now); pose = np.zeros((AHEAD, n + len(SPIN.get(self.mi.get("arena_id"), ())), 3), np.float32)
        t = ms.get("trap_floors") or ms.get("falling_tiles") or []; t = np.array(t if len(t) else [0] * self.n_tiles, np.int64)
        for k in range(n):
            g = self.gates.start <= k < self.gates.stop
            pose[:, k] = self._gate(k, now[k], last[k], ticks, L, ms) if g or self.lap is None else self._on(k, now[k], last[k], ticks, L)
        for k in range(n, pose.shape[1]):
            x, y = SPIN[self.mi["arena_id"]][k - n][:2]; pose[:, k] = np.stack([np.full(AHEAD, x), np.full(AHEAD, y), (int(ms["tick"]) + L) * DT * SPIN_SPEED], 1)
        self.since = np.where(t == self.phase, self.since + ticks * DT, 0.0); self.phase = t; T = L[:, None] * DT
        if self.trap:  # 0 whole, 1 shakes, 2 falls, 3 gone, 4 rises
            left = np.select([t == 1, t == 2, t == 3, t == 4], [TRAP_WARN - self.since, TRAP_BACK - self.since, 4.2 - self.since, .2 - self.since], 0.0); self.gone = np.where(t == 1, (T > left - .1) & (T < left + TRAP_BACK), (t > 1) & (T < left + .1))
        else:
            self.gone = np.where(t == 1, T > TILE_WARN - self.since - .1, np.broadcast_to(t > 1, (AHEAD, len(t))))
        self.pose, self.last, self.look = np.ascontiguousarray(pose), now, None; self.broken = [False] * len(self.props)
        for b in ms.get("broken_prop_ids") or []:
            if str(b) in self.props: self.broken[self.props[str(b)]] = True

    def place(self, f: int, q, layer: int = 0):
        """Where the point q of frame f (0: the map, 1 + k: what k carries) is now"""
        if f == 0: return np.asarray(q, np.float32)
        x, y, a = self.pose[layer, f - 1]; h = self.home[f - 1]; c, s = math.cos(a), math.sin(a); dx, dy = q[0] - h[0], q[1] - h[1]; return np.array([x + dx * c - dy * s, y + dx * s + dy * c], np.float32)

    def _on(self, k, now, last, ticks, L):
        """Where it is in its lap: the moment of the watched round in which it was where it is, and came from where it was"""
        lap = self.lap[:, k]; turn = lambda a: (a + np.pi) % (2 * np.pi) - np.pi; end = len(lap) - AHEAD * LAYER
        size = 3.0  # a radian counts like 3 of way
        d = np.abs(lap[2:end, :2] - now[:2]).sum(1) + size * np.abs(turn(lap[2:end, 2] - now[2]))
        if ticks: d = d + 2 * (np.abs(lap[2:end, :2] - lap[2 - ticks:end - ticks, :2] - (now - last)[:2]).sum(1) + size * np.abs(turn(lap[2:end, 2] - lap[2 - ticks:end - ticks, 2]) - turn(now[2] - last[2])))
        i = int(d.argmin())
        if d[i] > 1.0:  # not on any lap (the bull; a raft a switch sends): on as it goes
            v = (now - last) / max(ticks, 1); v[2] = turn(now[2] - last[2]) / max(ticks, 1); go = np.minimum(L, 90)[:, None]
            return now + v * go
        out = lap[i + 2 + L] + (now - lap[i + 2]); return out

    def _gate(self, k, now, last, ticks, L, ms):
        """A gate goes on to the stop it is on its way to"""
        v = (now - last)[:2] / max(ticks, 1); out = np.repeat(now[None], len(L), 0).astype(np.float32); speed = float(np.hypot(*v))
        if speed < 1e-4 or speed > 1: return out
        stops = np.array([[p["x"], p["y"]] for p in self.mi["moving_walls"][k - self.gates.start]["positions"]], np.float32); ahead = (stops - now[:2]) @ v / speed
        far = ahead[ahead > 1e-3]; far = float(far.min()) if len(far) else 0.0
        out[:, :2] += v[None] / speed * np.minimum(speed * 1.5 * L, far)[:, None]; return out

    def ways(self, me, goals, dash_in: float = 0.0, near: float = 0.8, foot: bool = False):
        """me (2), goals (k, 2): where they are now -> for each (seconds, or inf: not in the next 10, and then the way to as near as he can get; where to go now (2); dash; break what is in the way).
        While he dashes: straight on, and then from where he comes down. One search a decision, however many ask; another one for who wants ways on foot only"""
        me = (float(me[0]), float(me[1])); key = (*me, max(0, math.ceil(dash_in / DT / LAYER)))
        if self.look is None or self.look[0] != key:
            ticks = self.tick - self.was[0] if self.tick is not None and self.was is not None else 0; v = [(a - b) / ticks / DT for a, b in zip(me, self.was[1])] if 0 < ticks <= 4 else [0., 0.]; fast = math.hypot(*v); self.was = (self.tick, me) if self.tick is not None else None
            down = (me[0] + v[0] * fast * SLIDE, me[1] + v[1] * fast * SLIDE) if 12 < fast < 60 else None  # faster than that: through a portal
            self.look = key, self.core.look(down or me, self.pose, self.gone, self.broken, max(key[2], 8 if down else 0)), down; self.walk = None
        if foot and self.walk is None: self.walk = self.core.look(self.look[2] or me, self.pose, self.gone, self.broken, len(self.pose))
        r = (self.walk if foot else self.look[1]).ways([(float(x), float(y)) for x, y in goals], near); down = self.look[2]
        return [(t, *down, False, False) for t, *_ in r] if down else r  # a slash would end the dash

    # ---- for a bot
    def to(self, me, goals, sw=None, dash_in: float = 0.0):
        """The way to each of `goals` (k, 2) -> how far as if walked (inf: none), where to go now (k, 2), dash, slash, the switch to hit first (-1: none). sw: seconds until each switch can be hit again.
        Where there is no way in the next 10 s, the nearest switch that works is the way: it may send a raft or open a gate"""
        k = len(goals); r = self.ways(me, goals, dash_in) if k else []; far, go, jump, slash, lever = np.full(k, np.inf, np.float32), np.repeat(np.asarray(me, np.float32)[None], k, 0), np.zeros(k, bool), np.zeros(k, bool), np.full(k, -1)
        for i, (t, x, y, j, s) in enumerate(r):
            far[i], go[i], jump[i], slash[i] = t * WALK, (x, y), j, s
        if len(self.levers) and not np.isfinite(far).all():
            L = self.ways(me, self.levers, dash_in, HIT); cost = np.array([t for t, *_ in L]) + (np.asarray(sw, np.float32)[:len(L)] if sw is not None else 0.0); b = int(cost.argmin())
            if np.isfinite(cost[b]):
                at = np.hypot(*(self.levers[b] - me)) < HIT + .1; i = ~np.isfinite(far); far[i] = cost[b] * WALK + 20.0; go[i] = self.levers[b] if at else L[b][1:3]; jump[i] = L[b][3] and not at; slash[i] = L[b][4] or at; lever[i] = b if at else -1
        return far, go, jump, slash, lever

    def on_foot(self, me, goals):
        """For the two inputs that say only which way to walk, and never that he would have to dash there (the arrow and the way to his disc; bodyroute.py and discway.py know no dashes either): who walks
        along a dash falls. -> how far (by the quickest way, dashes too), where to go now (2), break what is in the way. No way on foot: as near as he gets on foot"""
        r = self.ways(me, goals, foot=True); far = np.array([t * WALK for t, *_ in r], np.float32); bad = ~np.isfinite(far)
        if bad.any(): far[bad] = self.to(me, np.asarray(goals, np.float32)[bad])[0]
        return far, np.array([(x, y) for _, x, y, _, _ in r], np.float32).reshape(-1, 2), np.array([b for *_, b in r], bool)

    def lead(self, g, me, there, mine, at, ok, dist, nxt, sw) -> None:
        """Into what goals.Goals (one player) worked out from its tables: the ways as they are here. at (1, places, 2): where each place is"""
        from allen_bot.goals import CENTER, DISC, ENEMY, LEVER
        at[0, CENTER] = self.middle; ok[0, [ENEMY, DISC]] = bool(there[0]), bool(mine[0]); k = np.nonzero(ok[0])[0]; far, go, jump, slash, lever = self.to(me[0], at[0, k], sw[0]); had = int(g.lever[0, LEVER])
        good = np.isfinite(far); ok[0, k], dist[0, k], nxt[0, k] = good, np.where(good, far, 40.0), go; ok[0, CENTER] = True
        g.jump[0], g.crate[0], g.lever[0] = False, False, -1; g.jump[0, k], g.crate[0, k], g.lever[0, k] = jump, slash, lever
        if had >= 0: g.lever[0, LEVER] = had

    def put_route(self, path, obs277, half, center) -> np.ndarray:
        """bodyroute.put_route here: the arrow to the enemy who is nearest to walk to (the area that stays in sudden death: as it was). path (1, 5), obs277 (1, 277)"""
        from allen_bot.zonenav import DIST_CAP, ENEMY_K
        o = np.asarray(obs277, np.float32)[0]
        if path[0, 0] < .5 or 0.5 * (o[273] - o[271]) < 0.995 or 0.5 * (o[274] - o[272]) < 0.995 or o[275] > .5: return path
        h, c = np.asarray(half, np.float32).reshape(2), np.asarray(center, np.float32).reshape(2); me = c + o[:2] * h; v = o[15:95].reshape(5, 16); q = v[v[:, 4] > .5][:, :2] * 2 * h; q = q[np.argsort(np.hypot(q[:, 0], q[:, 1]))[:ENEMY_K]] + me
        if not len(q): return path
        far, go, slash = self.on_foot(me, q); b = int(far.argmin()); d = go[b] - me; n = float(np.hypot(*d)); path[0, 1:3] = d / max(n, .25); path[0, 3] = min(far[b], DIST_CAP) / DIST_CAP; path[0, 4] = slash[b]
        return path

    def put_way(self, feat, obs, wh, center) -> np.ndarray:
        """discway.put_way here: where his own disc is, as the way there. feat (1, ..)"""
        from allen_bot.discway import DIR, FACE, FAR, PLACES
        from allen_bot.features import DISC_FEAT_DIM, DISC_SLICE_END, DISC_SLICE_START, N_DISC
        D = feat[0, DISC_SLICE_START:DISC_SLICE_END].reshape(N_DISC, DISC_FEAT_DIM); k = np.nonzero((D[:, 6] > .5) & (D[:, 7] > .5))[0]
        if not len(k): return feat
        wh, center = np.asarray(wh, np.float32).reshape(2), np.asarray(center, np.float32).reshape(2); me = center + obs[0, :2] * wh * .5; far, go, _ = self.on_foot(me, me + D[k, :2] * wh)
        for i, f, p in zip(k, far, go):
            if not np.isfinite(f) or np.hypot(*(p - me)) < .3: continue  # no way, or as near as he gets on foot: the straight line stays
            at = DISC_SLICE_START + i * DISC_FEAT_DIM; u = (p - me) / max(float(np.hypot(*(p - me))), .25); v = u * f / wh
            for c in PLACES: feat[0, at + c:at + c + 2] = v
            feat[0, at + FAR] = np.clip(f * .05, 0, 2); feat[0, at + DIR:at + DIR + 2] = u; feat[0, at + FACE] = feat[0, 4:6] @ u
        return feat
