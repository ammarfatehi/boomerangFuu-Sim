"""Rewrite an arena's wall geometry at full precision from a recorder map dump.

The arena JSONs store walls in pd rounded to 4 decimals (scripts/extract/extract_all.py r4) and
angles to 5, up to ~9e-5 wu off. The game's thresholds are sharper than that: Actor.CheckForSquishing
fires iff the core distance < R (+~1e-6), so a wall 5e-5 wu off flips pushes. Each arena wall is
matched to the dump collider it came from (box by centre+size, polygon by vertices) and its numbers
are replaced with unrounded values from the dump (wu, converted with the arena's own transform).

usage: python recorder/sim/refine_arena_precision.py recorder/maps/LevelMaze.json data/arenas/maze.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from training.bridge_obs import unity_pos_to_arena_pd  # noqa: E402

D = 1.7556


def main() -> None:
    dump_path, arena_path = Path(sys.argv[1]), Path(sys.argv[2])
    dump = json.loads(dump_path.read_text())
    arena = json.loads(arena_path.read_text())
    rot0 = arena.get("box_rot_deg", 0.0)
    boxes = [o for o in dump["obstacles"] if o["shape"] == "box" and not o["is_trigger"]]
    polys = [o for o in dump["obstacles"] if o["shape"] == "polygon" and not o["is_trigger"]]
    boxes += [o for o in dump.get("moving_obstacles", []) if o.get("shape", "box") == "box" and "w" in o]

    def P(x: float, y: float) -> tuple[float, float]:
        return unity_pos_to_arena_pd(float(x), float(y), arena, wu_per_pd=D)

    changed = unmatched = 0
    shapes = [w.get("shape", w) for w in arena["solid_walls"]] + [p.get("shape", p) for p in arena.get("breakable_props", [])]
    for sh in shapes:
        if sh.get("type") == "obb":
            best = None
            for o in boxes:
                cx, cy = P(o["cx"], o["cy"])
                hw, hh = o["w"] / 2 / D, o["h"] / 2 / D
                dc = math.hypot(cx - sh["cx"], cy - sh["cy"])
                ds = min(abs(hw - sh["half_w"]) + abs(hh - sh["half_h"]), abs(hh - sh["half_w"]) + abs(hw - sh["half_h"]))
                if dc < 2e-3 and ds < 2e-3 and (best is None or dc + ds < best[0]):
                    best = (dc + ds, o, cx, cy, hw, hh)
            if best is None:
                unmatched += 1
                continue
            _, o, cx, cy, hw, hh = best
            ang = math.radians(o.get("rot_z", 0.0) - rot0)
            # keep the arena's half_w/half_h pairing; snap the angle to the nearest equivalent
            if abs(hw - sh["half_w"]) + abs(hh - sh["half_h"]) > abs(hh - sh["half_w"]) + abs(hw - sh["half_h"]):
                hw, hh = hh, hw
                ang += math.pi / 2
            k = round((sh["angle_rad"] - ang) / (math.pi / 2))
            ang += k * math.pi / 2
            if abs(ang - sh["angle_rad"]) > 1e-3:
                unmatched += 1
                continue
            sh.update(cx=cx, cy=cy, half_w=hw, half_h=hh, angle_rad=ang)
            changed += 1
        elif sh.get("type") == "polygon":
            vs = sh["vertices"]
            best = None
            for o in polys:
                for path in o["paths"]:
                    if len(path) != len(vs):
                        continue
                    pts = [P(x, y) for x, y in path]
                    err = sum(min(math.hypot(px - v["x"], py - v["y"]) for px, py in pts) for v in vs)
                    if err < 2e-3 * len(vs) and (best is None or err < best[0]):
                        best = (err, pts)
            if best is None:
                unmatched += 1
                continue
            for v in vs:
                px, py = min(best[1], key=lambda q: math.hypot(q[0] - v["x"], q[1] - v["y"]))
                v["x"], v["y"] = px, py
            changed += 1
    # moving-wall stops (local_positions + parent transform, same as add_dynamic_geometry.py)
    for mw in arena.get("moving_walls", []):
        best = None
        for mo in dump.get("moving_obstacles", []):
            if mo.get("is_rotating"):
                continue
            pr = math.radians(float(mo.get("parent_rot_z", 0.0)))
            px0, py0 = mo.get("parent_pos", [0.0, 0.0])
            stops = []
            for lx, ly in mo["local_positions"]:
                wx = px0 + lx * math.cos(pr) - ly * math.sin(pr)
                wy = py0 + lx * math.sin(pr) + ly * math.cos(pr)
                stops.append(P(wx, wy))
            if len(stops) != len(mw["positions"]):
                continue
            err = sum(math.hypot(q[0] - v["x"], q[1] - v["y"]) for q, v in zip(stops, mw["positions"]))
            if err < 2e-3 * len(stops) and (best is None or err < best[0]):
                best = (err, stops)
        if best is None:
            unmatched += 1
            continue
        for v, (qx, qy) in zip(mw["positions"], best[1]):
            v["x"], v["y"] = qx, qy
        changed += 1
    if "--add-missing" in sys.argv:
        added = add_missing(dump, arena, P, rot0)
        print(f"{arena_path.name}: added {added} dump obstacles the arena lacked")
    arena_path.write_text(json.dumps(arena, indent=2) + "\n")
    print(f"{arena_path.name}: refined {changed} shapes, {unmatched} unmatched (left as is)")


def _centre(sh: dict) -> tuple[float, float]:
    if "cx" in sh:
        return sh["cx"], sh["cy"]
    vs = sh.get("vertices", [])
    return sum(v["x"] for v in vs) / max(len(vs), 1), sum(v["y"] for v in vs) / max(len(vs), 1)


def add_missing(dump: dict, arena: dict, P, rot0: float) -> int:
    """--add-missing: append non-trigger Obstacle-layer colliders the arena dropped. The extractor's
    bounds filter (scripts/extract/extract_all.py) skipped colliders outside the level box, but a
    player out of bounds still collides with them (r2_LevelMaze t529: Mountain_Cliff_Round_02 (1))."""
    have = [_centre(w.get("shape", w)) for w in arena["solid_walls"]]
    have += [_centre(p.get("shape", p)) for p in arena.get("breakable_props", [])]
    added = 0
    for o in dump["obstacles"]:
        if o["is_trigger"] or o.get("is_moving") or o.get("layer") != "Obstacle":
            continue
        if o["shape"] == "box":
            c = P(o["cx"], o["cy"])
            sh = {"type": "obb", "cx": c[0], "cy": c[1], "half_w": o["w"] / 2 / D, "half_h": o["h"] / 2 / D,
                  "angle_rad": math.radians(o.get("rot_z", 0.0) - rot0)}
        elif o["shape"] == "circle":
            c = P(o["cx"], o["cy"])
            sh = {"type": "circle", "cx": c[0], "cy": c[1], "radius": o["r"] / D}
        elif o["shape"] == "polygon" and len(o.get("paths", [])) == 1:
            pts = [P(x, y) for x, y in o["paths"][0]]
            sh = {"type": "polygon", "vertices": [{"x": x, "y": y} for x, y in pts]}
        else:
            continue
        cx, cy = _centre(sh)
        if any(math.hypot(cx - hx, cy - hy) < 0.05 for hx, hy in have):
            continue
        sh.update(tag="oob_obstacle" if not o.get("is_interactive") else "oob_interactive",
                  is_interactive=bool(o.get("is_interactive")), is_oob=False, name=o["name"])
        arena["solid_walls"].append(sh)
        have.append((cx, cy))
        added += 1
    return added


if __name__ == "__main__":
    main()
