#!/usr/bin/env python3
"""Rebuild an arena's collision and moving geometry from the game's own full-precision dump.

Source: maps/<Scene>.full.json (recorder/mod/MapDumperFull.cs: every collider, script field and the
transform tree of the loaded level). Target: data/arenas/<id>.json. What changes:

- solid_walls / breakable_props: exact shapes. Entries already in the arena keep their index, tag and
  prop id; colliders the arena lacked are appended; entries the game doesn't have are dropped.
- floor_shapes, wet_floor_shapes: exact, one entry per collider.
- moving_walls (sliding, springs included), rotators, moving_floors, falling, switches, teleportals.
- path_movers: trams on rails or a straight line, the bull. trap_floors, manholes, sink_floors (looks only).
- allow_oob (players may leave the level box until sudden death), is_cloud (falls are cliff falls).

Positions become arena units (pd) with the transform the parity harness uses (training.bridge_obs).

usage: python recorder/sim/import_map.py [--maps DIR] [--write] [scene or arena id ...]   (default: all dumps)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from training.bridge_obs import unity_pos_to_arena_pd, unity_vec_to_arena  # noqa: E402

D = 1.7556
# Position growth per tick of a player parented to a tilted floor (config.rs parent_creep), from the full-state recordings.
PARENT_CREEP = {"wheel": 6.45e-07}
MATCH = 0.02  # pd: an arena entry and a dump collider this close are the same thing


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def trs(p, q, s):
    x, y, z, w = q
    r = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    return [[r[i][j] * s[j] for j in range(3)] + [p[i]] for i in range(3)] + [[0, 0, 0, 1]]


class Dump:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.d = json.loads(path.read_text(encoding="utf-8"))
        self.t = {int(k): v for k, v in self.d["transforms"].items()}
        self._m: dict[int, list] = {}
        self.scripts: dict[int, list[dict]] = {}
        for s in self.d["scripts"]:
            self.scripts.setdefault(s["tr"], []).append(s)
        self.by_id = {s["id"]: s for s in self.d["scripts"]}
        # Moving floors were already under way when the level was dumped. Put them back where the level
        # loads them (MovingFloor.originalPosition / originalRotation, taken in Start), children and all.
        self.live: dict[int, tuple] = {}
        for s in self.d["scripts"]:
            if not s["cls"].startswith("MovingFloor") or "originalPosition" not in s["f"]:
                continue
            t = self.t[s["tr"]]
            self.live[s["tr"]] = (t["p"], t["q"])
            par = self.mat(t["parent"]) if t["parent"] else trs([0, 0, 0], [0, 0, 0, 1], [1, 1, 1])
            pr = math.atan2(par[1][0], par[0][0])
            det = par[0][0] * par[1][1] - par[0][1] * par[1][0]
            dx, dy = s["f"]["originalPosition"][0] - par[0][3], s["f"]["originalPosition"][1] - par[1][3]
            t["lp"] = [(par[1][1] * dx - par[0][1] * dy) / det, (par[0][0] * dy - par[1][0] * dx) / det, t["lp"][2]]
            q0 = s["f"]["originalRotation"]
            h = math.atan2(q0[2], q0[3]) - pr / 2
            t["lq"] = [0.0, 0.0, math.sin(h), math.cos(h)]

    def mat(self, tid: int) -> list:
        if tid not in self._m:
            t = self.t[tid]
            m = trs(t["lp"], t["lq"], t["ls"])
            self._m[tid] = mat_mul(self.mat(t["parent"]), m) if t["parent"] else m
        return self._m[tid]

    def world(self, tid: int, x: float, y: float) -> tuple[float, float]:
        m = self.mat(tid)
        return m[0][0] * x + m[0][1] * y + m[0][3], m[1][0] * x + m[1][1] * y + m[1][3]

    def up(self, tid: int) -> tuple[float, float]:
        x, y, z, w = self.t[tid]["q"]
        return 2 * (x * y - z * w), 1 - 2 * (x * x + z * z)

    def above(self, tid: int) -> list[int]:
        out = []
        while tid:
            out.append(tid)
            tid = self.t[tid]["parent"]
        return out

    def ancestor(self, tid: int, classes: tuple[str, ...]):
        while tid:
            for s in self.scripts.get(tid, []):
                if s["cls"].startswith(classes):
                    return s
            tid = self.t[tid]["parent"]
        return None


class Importer:
    def __init__(self, dump: Dump, arena: dict) -> None:
        self.dump, self.arena = dump, arena
        self.rot0 = math.radians(arena.get("box_rot_deg", 0.0))

    def pd(self, x: float, y: float) -> tuple[float, float]:
        return unity_pos_to_arena_pd(x, y, self.arena, wu_per_pd=D)

    def vec(self, x: float, y: float) -> tuple[float, float]:
        return unity_vec_to_arena(x, y, self.arena, scale=1.0)

    def shapes(self, c: dict) -> list[dict]:
        """A collider's world shape(s) in arena units."""
        w = lambda x, y: self.pd(*self.dump.world(c["tr"], x + c["offset"][0], y + c["offset"][1]))  # noqa: E731
        if c["type"] == "BoxCollider2D":
            hw, hh = c["size"][0] / 2, c["size"][1] / 2
            q = [w(-hw, -hh), w(hw, -hh), w(hw, hh), w(-hw, hh)]
            e1 = (q[1][0] - q[0][0], q[1][1] - q[0][1])
            e2 = (q[3][0] - q[0][0], q[3][1] - q[0][1])
            l1, l2 = math.hypot(*e1), math.hypot(*e2)
            if l1 < 1e-4 or l2 < 1e-4 or abs(e1[0] * e2[1] - e1[1] * e2[0]) < 1e-6:
                return []
            if abs(e1[0] * e2[0] + e1[1] * e2[1]) / (l1 * l2) > 1e-3:
                return [{"type": "polygon", "vertices": [{"x": x, "y": y} for x, y in q]}]
            return [{"type": "obb", "cx": sum(p[0] for p in q) / 4, "cy": sum(p[1] for p in q) / 4,
                     "half_w": l1 / 2, "half_h": l2 / 2, "angle_rad": math.atan2(e1[1], e1[0])}]
        if c["type"] == "CircleCollider2D":
            m = self.dump.mat(c["tr"])
            r = c["radius"] * max(math.hypot(m[0][0], m[1][0]), math.hypot(m[0][1], m[1][1])) / D
            if c.get("shapes") and abs(c["shapes"]["list"][0]["radius"] / D - r) > 1e-4:
                r = c["shapes"]["list"][0]["radius"] / D  # a tree tilted in 3D keeps its full radius
            x, y = w(0, 0)
            return [{"type": "circle", "cx": x, "cy": y, "radius": r}] if r > 1e-4 else []
        if c["type"] == "PolygonCollider2D":
            out = []
            for path in c["paths"]:
                vs = [w(x, y) for x, y in path]
                if abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(vs, vs[1:] + vs[:1]))) > 1e-6:
                    out.append({"type": "polygon", "vertices": [{"x": x, "y": y} for x, y in vs]})
            pieces = self.pieces(c)
            if pieces and len(out) > 1:
                raise SystemExit(f"collider {c['id']} has {len(out)} outlines: assign its pieces")
            if pieces and out:
                out[0]["parts"] = pieces
            return out
        raise SystemExit(f"unhandled collider type {c['type']}")

    def pieces(self, c: dict) -> list[list[dict]]:
        """The convex pieces Box2D collides with (Collider2D.GetShapes), at the collider's stored pose."""
        if not c.get("shapes"):
            return []
        a, b, tx, d, e, ty = c["shapes"]["m"]
        live, m = self.dump.t[c["tr"]], self.dump.mat(c["tr"])
        flip = math.pi if m[0][0] * m[1][1] - m[0][1] * m[1][0] < 0 and live["ls"][0] < 0 else 0.0
        turn = math.atan2(m[1][0], m[0][0]) - flip - 2 * math.atan2(live["q"][2], live["q"][3])
        turn = (turn + math.pi) % (2 * math.pi) - math.pi
        moved = self.dump.ancestor(c["tr"], ("MovingFloor",)) is not None  # the only ones Dump puts back
        co, si = math.cos(turn), math.sin(turn)
        out = []
        for s in c["shapes"]["list"]:
            if s["type"] != "Polygon":
                raise SystemExit(f"collider {c['id']}: unexpected piece {s['type']}")
            vs = []
            for x, y in s["v"]:
                x, y = a * x + b * y + tx, d * x + e * y + ty
                if moved:
                    dx, dy = x - live["p"][0], y - live["p"][1]
                    x, y = m[0][3] + dx * co - dy * si, m[1][3] + dx * si + dy * co
                px, py = self.pd(x, y)
                vs.append({"x": px, "y": py})
            out.append(vs)
        return out

    @staticmethod
    def dist(a: dict, b: dict) -> float:
        """How differently two shapes are placed and sized (inf when they can't be the same)."""
        if a["type"] != b["type"]:
            return math.inf
        if a["type"] == "circle":
            return math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"]) + abs(a["radius"] - b["radius"])
        if a["type"] == "obb":
            ds = min(abs(a["half_w"] - b["half_w"]) + abs(a["half_h"] - b["half_h"]),
                     abs(a["half_w"] - b["half_h"]) + abs(a["half_h"] - b["half_w"]))
            return math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"]) + ds
        if len(a["vertices"]) != len(b["vertices"]):
            return math.inf
        return max(min(math.hypot(p["x"] - q["x"], p["y"] - q["y"]) for q in b["vertices"]) for p in a["vertices"])

    @staticmethod
    def adopt(old: dict, new: dict) -> None:
        """Put the exact numbers of `new` into `old`, keeping old's side pairing / vertex order (they
        decide float rounding, and the validated maps were validated with them)."""
        if old["type"] == "obb":
            hw, hh, ang = new["half_w"], new["half_h"], new["angle_rad"]
            if abs(hw - old["half_w"]) + abs(hh - old["half_h"]) > abs(hh - old["half_w"]) + abs(hw - old["half_h"]):
                hw, hh, ang = hh, hw, ang + math.pi / 2
            ang += round((old["angle_rad"] - ang) / (math.pi / 2)) * math.pi / 2
            if abs(ang - old["angle_rad"]) > 0.02:  # a square: any quarter turn; otherwise a real mismatch
                ang = new["angle_rad"]
            old.update(cx=new["cx"], cy=new["cy"], half_w=hw, half_h=hh, angle_rad=ang)
        elif old["type"] == "circle":
            old.update(cx=new["cx"], cy=new["cy"], radius=new["radius"])
        else:
            old.pop("parts", None)
            if "parts" in new:
                old["parts"] = new["parts"]
            for p in old["vertices"]:
                p.update(min(new["vertices"], key=lambda q: math.hypot(q["x"] - p["x"], q["y"] - p["y"])))

    def set_pivot(self, e: dict, c: dict, is_prop: bool) -> bool:
        """Note the object's own position where it is not the middle of its collider: hitting an interactive
        obstacle or a prop pushes the player away from that point (Actor.cs:1786-1825)."""
        e.pop("pivot", None)
        if not (is_prop or e.get("is_interactive")):
            return False
        m = self.dump.mat(c["tr"])
        at = self.pd(m[0][3], m[1][3])
        vs = e.get("vertices")
        mid = (sum(v["x"] for v in vs) / len(vs), sum(v["y"] for v in vs) / len(vs)) if vs else (e["cx"], e["cy"])
        if math.dist(at, mid) < 1e-4:
            return False
        e["pivot"] = list(at)
        return True

    def pivots(self) -> tuple[int, int, float]:
        """Only refresh the pivots of an arena whose shapes are already right."""
        a, dump, n, miss, far = self.arena, self.dump, 0, 0, 0.0
        on = [c for c in dump.d["colliders"] if c["enabled"] and dump.t[c["tr"]]["on"]
              and dump.t[c["tr"]]["layer"] in ("Obstacle", "Destructables")]
        items = [(sh, c) for c in on for sh in self.shapes(c)]
        todo = [(w, False) for w in a["solid_walls"]] + [(p["shape"], True) for p in a["breakable_props"]]
        for e, is_prop in todo:
            if not (is_prop or e.get("is_interactive")):
                continue
            d, i = min(((self.dist(e, sh), i) for i, (sh, _) in enumerate(items)), default=(math.inf, -1))
            if d >= MATCH:
                miss += 1
                continue
            if self.set_pivot(e, items[i][1], is_prop):
                n += 1
                vs = e.get("vertices")
                mid = (sum(v["x"] for v in vs) / len(vs), sum(v["y"] for v in vs) / len(vs)) if vs else (e["cx"], e["cy"])
                far = max(far, math.dist(mid, e["pivot"]) * D)
        return n, miss, far

    def baked_path(self, f: dict) -> list[tuple[float, float, float]]:
        """MovingObstacleBezier.BakePath. The dump stops every list at 512 entries and long routes have more, so the
        route's cubic pieces are worked out from the points it does hold, and checked against its table of distances."""
        curve = next(s["f"] for s in self.dump.d["scripts"] if s["id"] == f["spline"]["ref"])
        dist, ts, total, n = curve["arcDistances"], curve["arcTValues"], curve["TotalLength"], f["bakedSampleCount"]
        pieces = (len(curve["controlPoints"]) - 1) // 3
        weights = lambda u: np.stack([(1 - u) ** 3, 3 * (1 - u) ** 2 * u, 3 * (1 - u) * u * u, u**3], -1)  # noqa: E731
        t = np.interp(np.arange(n + 1) / n * total, dist, ts) * pieces
        at = np.minimum(t.astype(int), pieces - 1)
        known = np.array(f["bakedPositions"])[:, :2]
        ctrl = []
        for c in range(pieces):
            i = np.nonzero(at[: len(known)] == c)[0]
            assert len(i) >= 8, "too little of this piece of the route in the dump"
            ctrl.append(np.linalg.lstsq(weights(t[i] - c), known[i], rcond=None)[0])
        ctrl = np.array(ctrl)
        point = lambda t, c: np.einsum("ni,nij->nj", weights(t - c), ctrl[c])  # noqa: E731
        out = point(t, at)
        s = np.array(ts) * pieces
        table = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(point(s, np.minimum(s.astype(int), pieces - 1)), axis=0), axis=1))])
        assert np.abs(table - dist).max() < 5e-3 and np.abs(out[: len(known)] - known).max() < 1e-3, "route differs from the dump"
        u, leg = (t - at)[:, None], np.diff(ctrl, axis=1)[at]
        tan = (1 - u) ** 2 * leg[:, 0] + 2 * (1 - u) * u * leg[:, 1] + u * u * leg[:, 2]
        return [(float(x), float(y), math.degrees(math.atan2(ty, tx))) for (x, y), (tx, ty) in zip(out, tan)]

    def path_mover(self, s: dict, wall: int, mo: int) -> dict:
        """What moves by itself from the moment the level loads. The wall's shape is stored where the dump caught it:
        x, y, rot_deg is that pose."""
        dump, f = self.dump, s["f"]
        turn = lambda q: math.degrees(2 * math.atan2(q[2], q[3])) - self.arena.get("box_rot_deg", 0.0)  # noqa: E731
        x, y = self.pd(*dump.world(s["tr"], 0, 0))
        m = {"wall_index": wall, "mo": mo, "x": x, "y": y, "rot_deg": turn(dump.t[s["tr"]]["q"]), "bounce": f["bouncePlayer"]}
        if s["cls"] == "MovingObstacleBull":
            sx, sy = self.pd(*f["startPosition"][:2])
            m["bull"] = {"x": sx, "y": sy, "radius": f["maximumRadius"] / D, "speed": f["speed"] / D, "turning_speed": f["turningSpeed"],
                         "speed_up_rate": f["speedUpRate"], "look_ahead": f["lookAheadTime"], "interval": f["directionChangeInterval"],
                         "smooth": f["turnSmoothTime"], "curve": [k[:4] for k in f["turningSpeedCurve"]["curve"]]}
        elif s["cls"] == "MovingObstacleBezier":
            m["path"] = [[*self.pd(x, y), deg - self.arena.get("box_rot_deg", 0.0)] for x, y, deg in self.baked_path(f)]
            m["lap_s"], m["start"] = f["splineLength"] / f["speed"], f["movePercent"]
            m["at_dump"] = f["t"]
        else:
            par = dump.t[s["tr"]]["parent"]
            m["path"] = [[*self.pd(*dump.world(par, *p)), m["rot_deg"]] for p in f["positions"][:2]]
            m["lap_s"], m["at_dump"] = f["moveDur"], f["movePercent"]
        for c in dump.d["colliders"]:
            if any(q["cls"] == "TramBellDetector" for q in dump.scripts.get(c["tr"], [])) and s["tr"] in dump.above(c["tr"]):
                m["bell"] = self.shapes(c)[0]  # it rings when somebody gets in there; in the stored pose, like the wall
        return m

    def run(self) -> dict:
        a, dump, level = self.arena, self.dump, self.dump.d["level"]
        rep = {"walls_new": 0, "walls_dropped": 0, "props_new": 0, "props_dropped": 0, "max_shift": 0.0}
        on = [c for c in dump.d["colliders"] if c["enabled"] and dump.t[c["tr"]]["on"]]
        lay = lambda c: dump.t[c["tr"]]["layer"]  # noqa: E731
        floor_of: dict[int, int] = {}  # collider id -> index in floor_shapes
        movers: dict[int, list] = {}  # script id -> [("wall"|"floor"|"prop"|"wet", index)]
        moving = ("MovingObstacle", "MovingFloor", "FallingFloor")

        # --- obstacles -------------------------------------------------------------------------
        items = []  # (shape, collider, is_prop)
        for c in on:
            # The game's casts hit triggers too, so one on the Obstacle layer is a wall (LevelPinball has one).
            if lay(c) not in ("Obstacle", "Destructables") or (c["trigger"] and lay(c) != "Obstacle"):
                continue
            is_prop = any(s["cls"] == "DestructableObstacle" for s in dump.scripts.get(c["tr"], []))
            items += [(sh, c, is_prop) for sh in self.shapes(c)]
        old_walls, old_props = a["solid_walls"], a["breakable_props"]
        used: set[int] = set()

        def best(old_shape: dict, prop: bool):
            cand = [(self.dist(old_shape, sh), i) for i, (sh, _, p) in enumerate(items) if i not in used and p == prop]
            d, i = min(cand, default=(math.inf, -1))
            return (i, d) if d < MATCH else (None, d)

        walls, props = [], []
        for w in old_walls:
            i, d = best(w, False)
            if i is None:
                rep["walls_dropped"] += 1
                continue
            used.add(i)
            rep["max_shift"] = max(rep["max_shift"], d)
            self.adopt(w, items[i][0])
            walls.append((w, items[i][1]))
        for p in old_props:
            i, d = best(p["shape"], True)
            if i is None:
                rep["props_dropped"] += 1
                continue
            used.add(i)
            rep["max_shift"] = max(rep["max_shift"], d)
            self.adopt(p["shape"], items[i][0])
            props.append((p, items[i][1]))
        n_ids = len(old_props)
        for i, (sh, c, is_prop) in enumerate(items):
            if i in used:
                continue
            tag = dump.t[c["tr"]]["tag"]
            meta = {"is_interactive": tag == "InteractiveObstacle", "is_oob": tag == "OOB", "name": dump.t[c["tr"]]["name"]}
            if is_prop:
                n_ids += 1
                rep["props_new"] += 1
                sh.update(tag="crate", **meta)
                props.append(({"id": f"{a['id']}_prop_{n_ids:02d}", "kind": "crate", "shape": sh, "blocks_movement": True,
                               "blocks_boomerang": True, "breaks_on": ["slash", "boomerang"]}, c))
            else:
                rep["walls_new"] += 1
                kind = "moving_wall" if tag == "MovingObstacle" else "oob_obstacle" if tag == "OOB" else "stone_wall"
                sh.update(tag=kind, **meta)
                walls.append((sh, c))
        for out, kind in ((walls, "wall"), (props, "prop")):
            for i, (e, c) in enumerate(out):
                e = e if kind == "wall" else e["shape"]
                e["pos_z"] = dump.mat(c["tr"])[2][3]
                self.set_pivot(e, c, kind == "prop")
                m = dump.ancestor(c["tr"], moving)
                if m:
                    movers.setdefault(m["id"], []).append((kind, i))
        for p, c in props:
            f = next(s for s in dump.scripts[c["tr"]] if s["cls"] == "DestructableObstacle")["f"]
            if f.get("hitsLeft", 1) != 1:
                p["hits"] = f["hitsLeft"]
        a["solid_walls"], a["breakable_props"] = [w for w, _ in walls], [p for p, _ in props]

        # --- floors ----------------------------------------------------------------------------
        def layer_shapes(names: tuple[str, ...], kind: str) -> list[dict]:
            out = []
            for c in on:
                if lay(c) not in names:
                    continue
                m = dump.ancestor(c["tr"], moving)
                for sh in self.shapes(c):
                    if m:
                        movers.setdefault(m["id"], []).append((kind, len(out)))
                    sh["pos_z"] = dump.mat(c["tr"])[2][3]
                    if kind == "floor":
                        floor_of[c["id"]] = len(out)
                    out.append(sh)
            return out

        a["floor_shapes"] = layer_shapes(("Floor", "MovingFloor"), "floor")
        a["wet_floor_shapes"] = layer_shapes(("WetFloor",), "wet")

        # --- moving parts ----------------------------------------------------------------------
        def of(sid: int, kind: str) -> list[int]:
            return [i for k, i in movers.get(sid, []) if k == kind]

        ob_ids = [r["ref"] for r in level.get("allMovingObstacles") or [] if r]
        slide, rot = {}, {}
        a["moving_walls"], a["rotators"], a["path_movers"] = [], [], []
        for mo, sid in enumerate(ob_ids):
            s, f = dump.by_id[sid], dump.by_id[sid]["f"]
            wall = of(sid, "wall")
            if not wall:
                continue
            if len(wall) != 1:
                raise SystemExit(f"{a['id']}: mover {dump.t[s['tr']]['name']} has {len(wall)} colliders")
            if s["cls"] in ("MovingObstacleBezier", "MovingObstacleCycling", "MovingObstacleBull"):
                a["path_movers"].append(self.path_mover(s, wall[0], mo))
                continue
            if f["isRotatingObstacle"]:
                x, y = self.pd(*dump.world(s["tr"], 0, 0))
                r = {"wall_index": wall[0], "mo": mo, "cx": x, "cy": y, "dur": f["rotatingDur"], "durations": f.get("rotatingDurations") or [],
                     "clockwise": f["isRotatingClockwise"], "rot_deg": math.degrees(2 * math.atan2(*dump.t[s["tr"]]["q"][2:]))}
                # LevelWhisk's RotatingObstacleController (a sine on rotatingDur) does nothing in the game:
                # rotatingDur stays 2.5 through 5,900 recorded ticks.
                if s["cls"] == "MovingObstacleRollingPin":
                    r["late"] = True
                rot[sid] = len(a["rotators"])
                a["rotators"].append(r)
                continue
            par = dump.t[s["tr"]]["parent"]
            pts = [self.pd(*dump.world(par, x, y)) for x, y in f["positions"]]
            m = {"wall_index": wall[0], "mo": mo, "positions": [{"x": x, "y": y} for x, y in pts], "move_dur": f["moveDur"], "pre_move_dur": f["preMoveDur"]}
            if f["isSpring"]:
                m.update(is_spring=True, spring_pause_dur=f["springPauseDur"], spring_wind_back_dur=f["springWindBackDur"])
            if f["randomizedStart"]:
                m["random_start"] = True
            slide[sid] = len(a["moving_walls"])
            a["moving_walls"].append(m)
            # the arena stores every mover at its first stop
            here = self.pd(*dump.world(s["tr"], 0, 0))
            w = a["solid_walls"][wall[0]]
            if "cx" in w:
                w["cx"] += pts[0][0] - here[0]
                w["cy"] += pts[0][1] - here[1]
                # the stops are where the collider's centre goes, not the transform (LevelMist: 0.1 wu apart)
                ox, oy = w["cx"] - pts[0][0], w["cy"] - pts[0][1]
                if math.hypot(ox, oy) > 1e-3:
                    m["positions"] = [{"x": x + ox, "y": y + oy} for x, y in pts]
                    m["pivot_off"] = [ox, oy]

        floor_no = {r["ref"]: i for i, r in enumerate(level.get("allMovingFloors") or [])}
        a["switches"] = []
        sw_ids = []
        for r in level.get("allSwitches") or []:
            s = dump.by_id[r["ref"]]
            col = [c for c in on if c["tr"] == s["tr"] or dump.ancestor(c["tr"], ("Switch",)) is s]
            if not col or not s["f"].get("isActive", True):
                continue
            refs = [x["ref"] for x in s["f"].get("movingObstacles") or [] if x]
            x, y = self.pd(*dump.world(s["tr"], 0, 0))
            ux, uy = self.vec(*dump.up(s["tr"]))
            sw = {"x": x, "y": y, "z": dump.mat(s["tr"])[2][3], "up_x": ux, "up_y": uy, "shape": self.shapes(col[0])[0], "cooldown": s["f"]["cooldownDur"],
                  "targets": [slide[i] for i in refs if i in slide]}
            if any(i in rot for i in refs):
                sw["rot_targets"] = [rot[i] for i in refs if i in rot]
            if fl := [floor_no[x["ref"]] for x in s["f"].get("movingFloors") or [] if x]:
                sw["floor_targets"] = fl
            if s["f"].get("oneShotOnly"):
                sw["one_shot"] = True
            a["switches"].append(sw)
            sw_ids.append(s["id"])

        a["teleportals"] = []
        tp_ids = [r["ref"] for r in level.get("allTeleportals") or []]
        for r in level.get("allTeleportals") or []:
            s = dump.by_id[r["ref"]]
            ex = dump.by_id[s["f"]["exit"]["ref"]]
            col = next(c for c in on if c["tr"] == s["tr"])
            ex_x, ex_y = self.pd(*dump.world(ex["tr"], 0, 0))
            ux, uy = self.vec(*dump.up(ex["tr"]))
            a["teleportals"].append({"shape": self.shapes(col)[0], "exit_x": ex_x, "exit_y": ex_y, "exit_up_x": ux, "exit_up_y": uy,
                                     "exit_thickness": ex["f"]["thickness"], "exit": tp_ids.index(ex["id"])})

        a["moving_floors"] = []
        backs: dict[int, tuple] = {}
        for r in level.get("allMovingFloors") or []:
            s, f = dump.by_id[r["ref"]], dump.by_id[r["ref"]]["f"]
            par = dump.t[s["tr"]]["parent"]
            pm = dump.mat(par) if par else trs([0, 0, 0], [0, 0, 0, 1], [1, 1, 1])
            stops = f["positions"] if s["cls"] == "MovingFloorReactive" else f["positionRotations"]
            pts = [(pm[0][0] * p[0] + pm[0][1] * p[1] + pm[0][3], pm[1][0] * p[0] + pm[1][1] * p[1] + pm[1][3]) for p in stops]
            ox, oy = self.pd(*f["originalPosition"][:2])
            q0 = f["originalRotation"]
            rot0 = math.degrees(2 * math.atan2(q0[2], q0[3]))
            par_deg = math.degrees(math.atan2(pm[1][0], pm[0][0]))  # the stops' angles are in the parent's frame
            # where the dump caught it, for the spawn points that rode along
            (lx, ly), q = self.pd(*dump.live[s["tr"]][0][:2]), dump.live[s["tr"]][1]
            turn = math.radians(rot0) - 2 * math.atan2(q[2], q[3])

            def back(x: float, y: float, lx=lx, ly=ly, ox=ox, oy=oy, c=math.cos(turn), sn=math.sin(turn)) -> tuple[float, float]:
                dx, dy = x - lx, y - ly
                return ox + dx * c - dy * sn, oy + dx * sn + dy * c

            backs[s["id"]] = (back, len(a["moving_floors"]))
            a["moving_floors"].append({
                "floors": of(s["id"], "floor"), "walls": of(s["id"], "wall"), "props": of(s["id"], "prop"), "wet": of(s["id"], "wet"),
                "portals": [k for k, i in enumerate(tp_ids) if dump.ancestor(dump.by_id[i]["tr"], ("MovingFloor",)) is s],
                **({"switches": on_it} if (on_it := [k for k, i in enumerate(sw_ids) if dump.ancestor(dump.by_id[i]["tr"], (s["cls"],)) is s]) else {}),
                "x": ox, "y": oy, "rot_deg": rot0 - (par_deg if f["useRotations"] else 0.0), "axis_deg": math.degrees(math.atan2(pm[1][0], pm[0][0])) - a.get("box_rot_deg", 0.0),
                "stops": [[*self.pd(*p), pr[2]] for p, pr in zip(pts, stops)],
                "use_rotations": f["useRotations"], "counter_clockwise": f["counterClockwise"], "movement": f["movementType"],
                "dur_min": f["moveDurMin"], "dur_max": f["moveDurMax"], "skip_last": f["skipLastPos"]})
            if f["useRotations"] and abs(par_deg) > 1e-3:
                a["moving_floors"][-1]["parent_deg"] = par_deg
            if s["cls"] == "MovingFloorReactive":  # stands still until a switch sends it to its next stop
                a["moving_floors"][-1]["reactive"] = {"pre_move_dur": f["preMoveDur"], "is_spring": f["isSpring"],
                                                      "spring_pause_dur": f["springPauseDur"], "spring_wind_back_dur": f["springWindBackDur"]}
            if s["cls"] == "MovingFloorAnimationCurve":
                a["moving_floors"][-1]["rot_curve"] = [k[:4] for k in f["rotationCurve"]["curve"]]

        # DestructableObstacleDestroyer on something that sees obstacles (layer 14; the tram archways' don't): rollers
        # that smash the crates they lie on. The bull does it as it moves.
        a["crushers"] = [i for i, (_, c) in enumerate(walls) for s in dump.scripts.get(c["tr"], [])
                         if s["cls"] == "DestructableObstacleDestroyer" and s["f"]["collisionLayer"] >> 14 & 1
                         and not any(o["cls"] == "MovingObstacleBull" for o in dump.scripts[c["tr"]])]
        a["turntables"] = []
        for tr in dict.fromkeys(s["tr"] for s in dump.d["scripts"] if s["cls"] == "AutoRotate" and s["enabled"]):
            under = [i for i, (_, c) in enumerate(walls) if tr in dump.above(c["tr"])]
            doors = [k for k, i in enumerate(tp_ids) if tr in dump.above(dump.by_id[i]["tr"])]
            f = next(s for s in dump.scripts[tr] if s["cls"] == "AutoRotate")["f"]
            # most only turn something to look at; with a MovingObstacle too, that one turns the wall
            if not doors or not f["rotateZ"] or f["rotateX"] or f["rotateY"]:
                if under and not any(i in under for r in a["rotators"] for i in [r["wall_index"]]):
                    raise SystemExit(f"{a['id']}: {dump.t[tr]['name']} turns walls in a way the sim doesn't")
                continue
            x, y = self.pd(*dump.world(tr, 0, 0))
            a["turntables"].append({"x": x, "y": y, "angle_deg": f["angle"][2], "deg_per_s": f["speed"], "walls": under, "portals": doors})

        traps, sinks = [], []
        for c in on:
            if c["id"] not in floor_of:
                continue
            for s in dump.scripts.get(c["tr"], []):
                if s["cls"] == "TrapFloor":
                    traps.append({"floor": floor_of[c["id"]], "size": s["f"]["tileSize"]})
                elif s["cls"] == "SinkWhenStoodOn":
                    f = s["f"]
                    sinks.append({"floor": floor_of[c["id"]], "depth": f["sinkZ"] / D, "down": f["sinkDuration"], "up": f["riseDuration"]})
        a["trap_floors"], a["sink_floors"], a["manholes"] = traps, sinks, []
        for r in level.get("allManholes") or []:
            s = dump.by_id[r["ref"]]
            col = next(c for c in on if c["id"] == s["f"]["collider"]["ref"])
            sh = self.shapes(col)[0]
            a["manholes"].append({"x": sh["cx"], "y": sh["cy"], "radius": sh["radius"]})

        a.pop("falling", None)
        fl = [dump.by_id[r["ref"]] for r in level.get("allFallingFloors") or [] if r]
        fl = [s for s in fl if of(s["id"], "floor")]
        if level.get("isFallingApart") and fl:
            size = next(c for c in dump.d["colliders"] if c["id"] == level["box"]["ref"])["size"]
            a["falling"] = {"interval": level["fallingApartDuration"], "box": [size[0] / D, size[1] / D], "tiles": [
                {"floors": of(s["id"], "floor"), "walls": of(s["id"], "wall"), "props": of(s["id"], "prop"),
                 "x": self.pd(*dump.world(s["tr"], 0, 0))[0], "y": self.pd(*dump.world(s["tr"], 0, 0))[1]} for s in fl]}
        for k in ("rotators", "turntables", "moving_floors", "path_movers", "trap_floors", "sink_floors", "manholes", "wet_floor_shapes"):
            if not a[k] and k != "wet_floor_shapes":
                a.pop(k)
        a["allow_oob"] = bool(level.get("allowPlayersOutOfBounds"))
        a["is_cloud"] = bool(level.get("isCloudLevel"))
        if a["id"] in PARENT_CREEP:
            a["parent_creep"] = PARENT_CREEP[a["id"]]
        # spawn points keep the scene's order from the static extraction (the live list is shuffled); the
        # simple dump next to this one says whether they are the right points
        simple = json.loads((Path(str(dump.path).replace(".full.json", ".json"))).read_text(encoding="utf-8"))
        live = [self.pd(p["x"], p["y"]) for p in simple["player_spawns"]]
        # a spawn point on a moving floor travelled with it: undo that, and remember which floor
        for fl in a.get("moving_floors", []):
            fl["spawns"] = []
        fixed = []
        for x, y in live:
            opts = [((x, y), None)] + [(b(x, y), fi) for b, fi in backs.values()]
            (px, py), fi = min(opts, key=lambda o: min(math.hypot(o[0][0] - q["x"], o[0][1] - q["y"]) for q in a["player_spawns"]))
            k = min(range(len(a["player_spawns"])), key=lambda j: math.hypot(px - a["player_spawns"][j]["x"], py - a["player_spawns"][j]["y"]))
            if fi is not None:
                a["moving_floors"][fi]["spawns"].append(k)
            fixed.append((k, px, py))
        if len({k for k, _, _ in fixed}) == len(a["player_spawns"]):
            for k, px, py in fixed:  # exact values; the static extraction nudged a few
                a["player_spawns"][k] = {"x": px, "y": py}
        live = [(px, py) for _, px, py in fixed]
        rep["spawn_err"] = max((min(math.hypot(x - q["x"], y - q["y"]) for q in a["player_spawns"]) for x, y in live), default=0.0)
        if len(live) != len(a["player_spawns"]):
            rep["spawn_count"] = f"{len(a['player_spawns'])}!={len(live)}"
        rep.update(walls=len(walls), props=len(props), floors=len(a["floor_shapes"]), slide=len(a["moving_walls"]), rot=len(rot),
                   mfloors=len(a.get("moving_floors", [])), falling=len(a.get("falling", {}).get("tiles", [])), sw=len(a["switches"]),
                   path=len(a.get("path_movers", [])), trap=len(a.get("trap_floors", [])), sink=len(a.get("sink_floors", [])), manhole=len(a.get("manholes", [])),
                   tp=len(a["teleportals"]), oob=a["allow_oob"], cloud=a["is_cloud"])
        return rep


def rigid(src: list[dict], dst: list[dict]):
    """The turn + shift that puts outline src on dst (same corners, same order up to a rotation of the list)."""
    n, best = len(src), (math.inf, None)
    cen = lambda vs: (sum(v["x"] for v in vs) / n, sum(v["y"] for v in vs) / n)  # noqa: E731
    (ax, ay), (bx, by) = cen(src), cen(dst)
    for k in range(n):
        pair = [(p["x"] - ax, p["y"] - ay, q["x"] - bx, q["y"] - by) for p, q in zip(src, dst[k:] + dst[:k])]
        t = math.atan2(sum(px * qy - py * qx for px, py, qx, qy in pair), sum(px * qx + py * qy for px, py, qx, qy in pair))
        c, s = math.cos(t), math.sin(t)
        err = max(math.hypot(px * c - py * s - qx, px * s + py * c - qy) for px, py, qx, qy in pair)
        if err < best[0]:
            best = (err, lambda p, c=c, s=s: {"x": bx + (p["x"] - ax) * c - (p["y"] - ay) * s, "y": by + (p["x"] - ax) * s + (p["y"] - ay) * c})
    return best


def borrow_pivots(known: list[dict], arena: dict) -> int:
    """For a level that was never dumped: the same pot stands in dumped ones, so take the pivot from there."""
    n = 0
    for w in arena["solid_walls"]:
        if w["type"] != "polygon" or not w.get("is_interactive"):
            continue
        fits = [(*rigid(k["vertices"], w["vertices"]), k) for k in known if len(k["vertices"]) == len(w["vertices"])]
        err, move, k = min(fits, key=lambda f: f[0], default=(math.inf, None, None))
        if err < 1e-3:
            at = move({"x": k["pivot"][0], "y": k["pivot"][1]})
            w["pivot"] = [at["x"], at["y"]]
            n += 1
    return n


def add_pieces(dump: Dump, arena: dict) -> tuple[int, int]:
    """Only copy the real convex pieces onto an arena that is already imported (a dump taken at another
    moment has its moving parts elsewhere, so whatever doesn't match in place is matched by outline)."""
    imp = Importer(dump, arena)
    new = [sh for c in dump.d["colliders"] if c.get("shapes") and c["type"] == "PolygonCollider2D" for sh in imp.shapes(c)]
    olds = [s for s in [*arena["solid_walls"], *(p["shape"] for p in arena["breakable_props"]), *arena["floor_shapes"],
                        *arena["wet_floor_shapes"]] if s["type"] == "polygon"]
    done = 0
    for old in olds:
        same = [n for n in new if len(n["vertices"]) == len(old["vertices"])]
        d, hit = min(((Importer.dist(old, n), i) for i, n in enumerate(same)), default=(math.inf, -1))
        if d < 1e-3:
            old["parts"] = same[hit]["parts"]
        else:
            fits = [(*rigid(n["vertices"], old["vertices"]), n) for n in same]
            err, move, n = min(fits, key=lambda f: f[0], default=(math.inf, None, None))
            if err > 1e-3:
                continue
            old["parts"] = [[move(p) for p in piece] for piece in n["parts"]]
        for k in "xy":
            for f in (min, max):
                a, b = f(p[k] for p in old["vertices"]), f(p[k] for q in old["parts"] for p in q)
                if abs(a - b) > 5e-3:
                    raise SystemExit(f"{arena['id']}: pieces reach {k}={b}, the outline {a}")
        done += 1
    return done, len(olds)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", default="C:/Users/Allen/bfu-data/maps")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--pieces-only", action="store_true", help="only add the convex collision pieces to the arenas")
    ap.add_argument("--pivots-only", action="store_true", help="only note where each obstacle pushes from")
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    arenas = {}
    for p in sorted((REPO / "data/arenas").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        arenas[Path(d["source_scene"]).stem] = (p, d)
    known, dumped = [], set()
    for f in sorted(Path(args.maps).glob("*.full.json")):
        scene = f.name[: -len(".full.json")]
        if scene not in arenas:
            print(f"{scene}: no arena")
            continue
        p, arena = arenas[scene]
        if arena["id"] == "tutorial" or (args.names and scene not in args.names and arena["id"] not in args.names):
            continue
        if args.pieces_only:
            done, total = add_pieces(Dump(f), arena)
            print(f"{arena['id']:14s} pieces for {done}/{total} polygons")
            if args.write and done:
                p.write_text(json.dumps(arena, indent=2) + "\n", encoding="utf-8")
            continue
        if args.pivots_only:
            before = json.dumps(arena)
            n, miss, far = Importer(Dump(f), arena).pivots()
            dumped.add(scene)
            known += [w for w in arena["solid_walls"] if w["type"] == "polygon" and "pivot" in w]
            print(f"{arena['id']:18s} pivots={n} unmatched={miss} furthest={far:.3f} wu")
            if args.write and json.dumps(arena) != before:
                p.write_text(json.dumps(arena, indent=2) + "\n", encoding="utf-8")
            continue
        rep = Importer(Dump(f), arena).run()
        print(f"{arena['id']:14s}", " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rep.items() if v))
        if args.write:
            p.write_text(json.dumps(arena, indent=2) + "\n", encoding="utf-8")
    if args.pivots_only and not args.names:
        for scene, (p, arena) in arenas.items():
            n = 0 if scene in dumped else borrow_pivots(known, arena)
            if n:
                print(f"{arena['id']:18s} pivots={n} borrowed from dumped levels")
                if args.write:
                    p.write_text(json.dumps(arena, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
