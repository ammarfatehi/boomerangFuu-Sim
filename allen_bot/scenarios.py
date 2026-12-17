"""D51: solo map-interaction scenario arenas (training only).

Each arena: one player spawns inside a walled room; sudden death starts at `sd_start_s` and shrinks
toward a fixed target OUTSIDE the room (D53: beyond the door, beside the room or behind it) (the final 5.7 x 5.7 pd box never overlaps the room), so the
only way to survive is to get out. The door is blocked by:
  gate   - a moving wall; a switch inside the room (slash it, or hit it with a disc) slides it open
  boxes  - breakable props (slash / disc / dash through)
  open   - nothing (easy warm-up, ~1/6 of arenas)
Round ends at `max_s` with the survivor as winner (sim `scenario` block, see sim_core config.rs).
Layouts are randomised (room size/position, door side, switch spot) and rotated by k*90 degrees.
"""
from __future__ import annotations

import json
import math

import numpy as np

HALF_W, HALF_H = 16.0, 12.0  # arena bounds (pd)
WALL_T = 0.25  # wall half-thickness
DOOR_HALF = 1.3  # door half-width (player diameter is 1)
FINAL_HALF = 5.0 / 1.7556  # sim: shrunk box is 10 wu wide


def _obb(cx, cy, hw, hh, ang=0.0, tag="wall", interactive=True):
    return {"type": "obb", "cx": cx, "cy": cy, "half_w": hw, "half_h": hh, "angle_rad": ang, "tag": tag,
            "is_interactive": interactive, "is_oob": False}


def _rot(x, y, k):
    for _ in range(k % 4):
        x, y = -y, x
    return x, y


def _rot_shape(s: dict, k: int) -> dict:
    s = dict(s)
    s["cx"], s["cy"] = _rot(s["cx"], s["cy"], k)
    if s["type"] == "obb" and k % 2 == 1:
        s["half_w"], s["half_h"] = s["half_h"], s["half_w"]
    return s


def make_scenario(seed: int, kind: str) -> dict:
    rng = np.random.default_rng(seed)
    k = int(rng.integers(4))
    hw = HALF_W if k % 2 == 0 else HALF_H  # room is built in a frame that is rotated back by k
    hh = HALF_H if k % 2 == 0 else HALF_W
    rw, rh = float(rng.uniform(3.0, 4.0)), float(rng.uniform(3.0, 4.0))  # room half sizes
    F = FINAL_HALF
    # D53: the safe spot is beyond the door, beside the room, or behind it, so drifting toward the door
    # does not track the shrinking zone; exiting may mean walking away from safety first.
    tside = ("front", "side", "behind")[int(rng.integers(3))]
    sgn = 1.0 if rng.random() < 0.5 else -1.0  # which side for "side"; which way round for "behind"
    if tside == "front":  # door on the right wall (x1), target right of the room
        lo, hi = -hw + rw + 0.8, hw - 2 * F - 2.0 - rw
        ylo, yhi = -hh + rh + 1.0, hh - rh - 1.0
    elif tside == "side":  # target above (sgn=+1) or below the room; need space for the final box there
        lo, hi = -hw + rw + 1.5, hw - rw - 2.5
        ylo, yhi = (-hh + rh + 1.0, hh - rh - 2 * F - 1.5) if sgn > 0 else (-hh + rh + 2 * F + 1.5, hh - rh - 1.0)
    else:  # behind: target left of the room, route loops round its top or bottom
        lo, hi = -hw + rw + 2 * F + 1.5, hw - rw - 2.5
        ylo, yhi = -hh + rh + 2.4, hh - rh - 2.4
    rcx = float(rng.uniform(lo, max(lo, hi)))
    rcy = float(rng.uniform(ylo, max(ylo, yhi)))
    dy = float(rng.uniform(-rh + DOOR_HALF + 0.3, rh - DOOR_HALF - 0.3))  # door offset on the right wall
    x0, x1, y0, y1 = rcx - rw, rcx + rw, rcy - rh, rcy + rh
    walls = [
        _obb(rcx, y1, rw + WALL_T, WALL_T),  # top
        _obb(rcx, y0, rw + WALL_T, WALL_T),  # bottom
        _obb(x0, rcy, WALL_T, rh + WALL_T),  # left
    ]
    dlo, dhi = rcy + dy - DOOR_HALF, rcy + dy + DOOR_HALF  # right wall with a door gap
    walls.append(_obb(x1, 0.5 * (y0 + dlo), WALL_T, 0.5 * (dlo - y0) + WALL_T))
    walls.append(_obb(x1, 0.5 * (dhi + y1), WALL_T, 0.5 * (y1 - dhi) + WALL_T))
    props, moving, switches = [], [], []
    door_c = (x1, rcy + dy)
    if kind == "gate":
        gdir = 1.0 if tside == "front" else -sgn  # D53: the open gate slides away from the route round the room
        walls.append(_obb(door_c[0], door_c[1], WALL_T, DOOR_HALF + 0.05, tag="moving_wall", interactive=False))
        moving.append({"wall_index": len(walls) - 1, "positions": [{"x": door_c[0], "y": door_c[1]},
                                                                      {"x": door_c[0] + 2 * WALL_T + 0.05, "y": door_c[1] + gdir * (2 * DOOR_HALF + 0.3)}],
                       "move_dur": 0.6, "pre_move_dur": 0.2})
        side = rng.integers(3)  # switch against the top, bottom or left wall, inside the room
        far = rng.random() < 2 / 3  # D53: 2/3 of gates keep the switch in the back 40% of the room
        sxh = x0 + 1 + 0.4 * (x1 - x0 - 2) if far else x1 - 1
        if side == 0:
            sx, sy, ux, uy = float(rng.uniform(x0 + 1, sxh)), y1 - WALL_T - 0.6, 0.0, -1.0
        elif side == 1:
            sx, sy, ux, uy = float(rng.uniform(x0 + 1, sxh)), y0 + WALL_T + 0.6, 0.0, 1.0
        else:
            sx, sy, ux, uy = x0 + WALL_T + 0.6, float(rng.uniform(y0 + 1, y1 - 1)), 1.0, 0.0
        switches.append({"x": sx, "y": sy, "up_x": ux, "up_y": uy,
                         "shape": {"type": "obb", "cx": sx, "cy": sy, "half_w": 0.57, "half_h": 0.57, "angle_rad": 0.0},
                         "cooldown": 0.5, "targets": [0]})
    elif kind == "boxes":
        n = 3
        for i in range(n):
            py = dlo + (i + 0.5) * (dhi - dlo) / n
            props.append({"id": f"scn_prop_{i}", "kind": "crate",
                          "shape": {"type": "circle", "cx": door_c[0], "cy": py, "radius": 0.45, "tag": "crate",
                                    "is_interactive": True, "is_oob": False},
                          "blocks_movement": True, "blocks_boomerang": True, "breaks_on": ["slash", "boomerang", "dash"]})
    spawns = [{"x": float(rng.uniform(x0 + 0.8, x1 - 0.8)), "y": float(rng.uniform(y0 + 0.8, y1 - 0.8))} for _ in range(6)]
    ex = (x1 + 1.5, rcy + dy)  # just outside the door
    if tside == "front":
        tx = float(rng.uniform(x1 + F + 1.0, hw - F))
        ty = float(rng.uniform(-hh + F, hh - F))
        route = [ex]
    elif tside == "side":
        ty = float(rng.uniform(y1 + F + 1.0, hh - F)) if sgn > 0 else float(rng.uniform(-hh + F, y0 - F - 1.0))
        tx = float(rng.uniform(max(-hw + F, x0 - 2.0), min(hw - F, x1 + 2.0)))
        route = [ex, (x1 + 1.5, y1 + 1.5 if sgn > 0 else y0 - 1.5)]
    else:
        tx = float(rng.uniform(-hw + F, x0 - F - 1.0))
        ty = float(rng.uniform(-hh + F, hh - F))
        cy = y1 + 1.2 if sgn > 0 else y0 - 1.2
        route = [ex, (x1 + 1.5, cy), (x0 - 1.5, cy)]
    route.append((tx, ty))

    # rotate everything by k * 90 degrees
    walls = [_rot_shape(w, k) for w in walls]
    for p in props:
        p["shape"] = _rot_shape(p["shape"], k)
    for m in moving:
        m["positions"] = [dict(zip("xy", _rot(q["x"], q["y"], k))) for q in m["positions"]]
    for s in switches:
        s["x"], s["y"] = _rot(s["x"], s["y"], k)
        s["up_x"], s["up_y"] = _rot(s["up_x"], s["up_y"], k)
        s["shape"] = _rot_shape(s["shape"], k)
    spawns = [dict(zip("xy", _rot(q["x"], q["y"], k))) for q in spawns]
    tx, ty = _rot(tx, ty, k)
    route = [list(_rot(px, py, k)) for px, py in route]
    meta = {"kind": kind, "tside": tside, "route": route, "door": list(_rot(door_c[0], door_c[1], k)), "door_out": list(_rot(1.0, 0.0, k)),
            "switch": [switches[0]["x"], switches[0]["y"]] if switches else None, "target": [tx, ty]}
    return {
        "_meta": meta,
        "id": f"scn_{kind}_{seed}", "name": f"scenario {kind} {seed}", "source_scene": "allen_bot.scenarios",
        "bounds": {"min_x": -HALF_W, "max_x": HALF_W, "min_y": -HALF_H, "max_y": HALF_H},
        "solid_walls": walls, "breakable_props": props, "lethal_hazards": [], "floor_shapes": [], "wet_floor_shapes": [],
        "player_spawns": spawns, "powerup_spawns": [], "moving_walls": moving, "switches": switches, "teleportals": [],
        "scenario": {"sd_start_s": float(rng.uniform(3.0, 6.0)) + (1.5 if tside == "behind" else 0.0), "target_x": tx, "target_y": ty, "max_s": 18.0},
    }


def scenario_jsons(n: int = 60, seed: int = 0) -> list[str]:
    kinds = ["gate", "gate", "gate", "boxes", "boxes", "open"]
    return [json.dumps(make_scenario(seed * 1000 + i, kinds[i % len(kinds)])) for i in range(n)]
