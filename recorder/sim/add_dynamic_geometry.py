#!/usr/bin/env python3
"""Add moving walls, switches and teleportals from a schema-2 map dump (recorder/maps/<Scene>.json,
written by the BfuBridge MapDumper) to the sim's arena JSON (data/arenas/<id>.json).

Positions are converted from Unity world units to the arena's player-diameter frame with the same
transform the parity harness uses (training.bridge_obs).

Derivations (Unity transform data the dump gives only indirectly):
- transform.up for a rotation rot_z is (-sin, cos).
- Teleportal: thickness = box.size.y/2 + box.offset.y, so the transform sits
  (thickness - h/2) behind the box centre along up. Exit = exit.pos + exit.up * (r + thickness).
- MovingObstacle.positions are localPositions under the parent transform.

usage: python recorder/sim/add_dynamic_geometry.py recorder/maps/LevelMaze.json data/arenas/maze.json
       (arenas whose static extraction dropped the moving walls, e.g. square/island, get them added
       to solid_walls with tag "moving_wall" from the dump's colliders)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from training.bridge_obs import unity_pos_to_arena_pd, unity_vec_to_arena  # noqa: E402

D = 1.7556


def up_of(rot_deg: float) -> tuple[float, float]:
    a = math.radians(rot_deg)
    return (-math.sin(a), math.cos(a))


def main() -> None:
    dump_path, arena_path = Path(sys.argv[1]), Path(sys.argv[2])
    dump = json.loads(dump_path.read_text())
    arena = json.loads(arena_path.read_text())
    if dump.get("schema_version", 1) < 2:
        raise SystemExit("map dump has no moving_obstacles/switches/teleportals (need schema_version 2)")

    def pos(x: float, y: float) -> list[float]:
        px, py = unity_pos_to_arena_pd(x, y, arena, wu_per_pd=D)
        return [round(px, 4), round(py, 4)]

    def vec(x: float, y: float) -> list[float]:
        vx, vy = unity_vec_to_arena(x, y, arena, scale=1.0)
        return [round(vx, 5), round(vy, 5)]

    def obb(col: dict) -> dict:
        c = pos(col["cx"], col["cy"])
        rot = math.radians(col["rot_z"] - arena.get("box_rot_deg", 0.0))
        return {
            "type": "obb", "cx": c[0], "cy": c[1],
            "half_w": round(col["w"] / 2 / D, 4), "half_h": round(col["h"] / 2 / D, 4),
            "angle_rad": round(rot, 5),
        }

    walls = arena["solid_walls"]
    for mo in dump["moving_obstacles"]:
        if mo["is_rotating"]:
            continue
        start = pos(*mo["start_pos"])
        have = [i for i, w in enumerate(walls) if w.get("tag") == "moving_wall"
                and math.hypot(w["cx"] - start[0], w["cy"] - start[1]) <= 0.05]
        if not have:
            w = obb(mo["collider"])
            w.update({"tag": "moving_wall", "is_interactive": False, "is_oob": False})
            walls.append(w)
            print(f"added moving wall {mo['name']} at {start}")
    moving = []
    for mo in dump["moving_obstacles"]:
        if mo["is_rotating"]:
            print(f"skip rotating obstacle {mo['name']} (not modelled)")
            continue
        start = pos(*mo["start_pos"])
        # the sim's copy of this wall: the moving_wall OBB whose centre is the start position
        best = min(
            (i for i, w in enumerate(walls) if w.get("tag") == "moving_wall"),
            key=lambda i: math.hypot(walls[i]["cx"] - start[0], walls[i]["cy"] - start[1]),
        )
        if math.hypot(walls[best]["cx"] - start[0], walls[best]["cy"] - start[1]) > 0.05:
            raise SystemExit(f"no solid_walls entry at moving obstacle start {start}")
        par = mo["parent_pos"] or [0.0, 0.0]
        pr = math.radians(mo["parent_rot_z"])
        pts = []
        for lx, ly in mo["local_positions"]:
            wx = par[0] + lx * math.cos(pr) - ly * math.sin(pr)
            wy = par[1] + lx * math.sin(pr) + ly * math.cos(pr)
            p = pos(wx, wy)
            pts.append({"x": p[0], "y": p[1]})
        moving.append({"wall_index": best, "positions": pts,
                       "move_dur": mo["move_dur"], "pre_move_dur": mo["pre_move_dur"]})

    names = [m["name"] for m in dump["moving_obstacles"]]
    switches = []
    for sw in dump["switches"]:
        col = sw["collider"]
        targets = sorted({i for i, n in enumerate(names) if n in sw["targets"]})
        p = pos(*sw["pos"])
        switches.append({"x": p[0], "y": p[1], "up_x": vec(*up_of(col["rot_z"]))[0],
                         "up_y": vec(*up_of(col["rot_z"]))[1], "shape": obb(col),
                         "cooldown": sw["cooldown_dur"], "targets": targets})

    portals = dump["teleportals"]
    tps = []
    for i, tp in enumerate(portals):
        # exits are named identically ("Teleportal"), so pair portals by index: 0<->1, 2<->3, ...
        ex = portals[i ^ 1]
        c = ex["collider"]
        up = up_of(c["rot_z"])
        back = ex["thickness"] - c["h"] / 2
        epos = (c["cx"] - up[0] * back, c["cy"] - up[1] * back)
        tps.append({"shape": obb(tp["collider"]), "exit_x": pos(*epos)[0], "exit_y": pos(*epos)[1],
                    "exit_up_x": vec(*up)[0], "exit_up_y": vec(*up)[1],
                    "exit_thickness": round(ex["thickness"], 4)})

    arena["moving_walls"], arena["switches"], arena["teleportals"] = moving, switches, tps
    arena_path.write_text(json.dumps(arena, indent=2) + "\n")
    print(f"{arena_path}: {len(moving)} moving walls, {len(switches)} switches, {len(tps)} teleportals")


if __name__ == "__main__":
    main()
