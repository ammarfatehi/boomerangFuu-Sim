"""Raw map data for agents: static `map_info` once per round + optional per-tick `map_state`.

Agents may use this freely and encode it however they like. Both are plain JSON-able dicts.

Agent hooks (both optional; agents without them keep working unchanged):

- `on_round_start(self, map_info: dict) -> None`  — called after every round reset, before the
  first `act()`. `map_info` is `build_map_info(...)`: the full arena geometry from
  `data/arenas/<id>.json` (the exact data `sim_core` simulates) plus the scale factors that relate
  obs-normalized values back to arena units.
- `observe_map(self, map_state: dict) -> None`  — called every tick right before `act()` with the
  dynamic part of the map (broken props, moving-wall positions, switch cooldowns, zone radius).

Coordinate frame: everything is in **arena units** ("pd", 1 player diameter) in the canonical
arena frame used by `sim_core` and by the obs (the real-game bridge rotates/scales Unity world
coordinates into this frame). +x right, +y up, angles in radians.
"""

from __future__ import annotations

import copy
import math
from typing import Any

MAP_INFO_SCHEMA_VERSION: int = 1

_STATIC_KEYS = (
    "solid_walls",
    "breakable_props",
    "lethal_hazards",
    "floor_shapes",
    "wet_floor_shapes",
    "player_spawns",
    "powerup_spawns",
    "moving_walls",
    "switches",
    "teleportals",
)


def build_map_info(arena: dict[str, Any], constants: dict[str, Any]) -> dict[str, Any]:
    """Static per-round map description for `arena` (an arena JSON dict) under `constants`."""
    b = arena["bounds"]
    min_x, max_x, min_y, max_y = (float(b[k]) for k in ("min_x", "max_x", "min_y", "max_y"))
    w, h = max_x - min_x, max_y - min_y
    cx, cy = (min_x + max_x) * 0.5, (min_y + max_y) * 0.5
    diag = math.hypot(w, h)
    rules = constants.get("competition_rules", {})
    zone_initial_radius = math.hypot(w * 0.5, h * 0.5) + 1.0
    info: dict[str, Any] = {
        "schema_version": MAP_INFO_SCHEMA_VERSION,
        "arena_id": arena.get("id"),
        "name": arena.get("name"),
        "source_scene": arena.get("source_scene"),
        "units": "arena units (pd = 1 player diameter); canonical arena frame, +y up, radians",
        "bounds": {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
        "center": [cx, cy],
        "size": [w, h],
        "diag": diag,
        "player_radius": float(constants["movement"]["player_radius"]),
        # Multiply an obs-normalized value by these to get arena units back.
        "obs_scales": {
            "self_pos_x": w * 0.5,  # obs[0] = (x - center_x) / (w/2)
            "self_pos_y": h * 0.5,
            "rel_dx": w,  # opponent / boomerang / book dx = (x - me_x) / w
            "rel_dy": h,
            "player_vel": max(float(constants["dash"]["speed"]), 1.0),
            "boomerang_vel": max(float(constants["boomerang"]["max_charge_throw_speed"]), 1.0),
            "ray_dist": diag,  # obs[146:178] = distance / diag
            "zone_radius": zone_initial_radius,  # obs[178] = radius / zone_initial_radius
            "dash_cd": float(constants["dash"]["cooldown_s"]),
            "slash_cd": float(constants["slash"]["cooldown_s"]),
            "charge_time": float(constants["boomerang"]["max_charge_time_s"]),
        },
        "ray_dirs": [[math.cos(2 * math.pi * k / 16), math.sin(2 * math.pi * k / 16)] for k in range(16)],
        "zone": {
            "center": [cx, cy],
            "initial_radius": zone_initial_radius,
            "sudden_death_start_s": float(rules.get("sudden_death_start_s", 0.0)),
            "shrink_rate_per_s": float(rules.get("sudden_death_shrink_rate_per_s", 0.0)),
            "min_radius": float(rules.get("sudden_death_min_radius", 0.0)),
            "max_round_duration_s": float(rules.get("max_round_duration_s", 0.0)),
        },
    }
    for k in _STATIC_KEYS:
        info[k] = copy.deepcopy(arena.get(k, []))
    return info


def _zone_norm(radius: float, info_or_initial: float) -> float:
    return min(max(radius / max(info_or_initial, 1e-4), 0.0), 1.0)


def map_state_from_sim_snapshot(snap: dict[str, Any], map_info: dict[str, Any]) -> dict[str, Any]:
    """Per-tick dynamic map state from a `SimCore.get_snapshot()` frame."""
    zr = float(snap.get("zone_radius", map_info["zone"]["initial_radius"]))
    return {
        "schema_version": MAP_INFO_SCHEMA_VERSION,
        "tick": snap.get("tick"),
        "zone_radius": zr,
        "zone_radius_norm": _zone_norm(zr, map_info["zone"]["initial_radius"]),
        "is_shrinking": bool(snap.get("is_shrinking", False)),
        "broken_prop_ids": [str(x) for x in snap.get("broken_prop_ids", [])],
        "moving_walls": [
            {
                "wall_index": int(m["wall_index"]),
                "x": float(m["x"]),
                "y": float(m["y"]),
                "state": str(m.get("state", "")),
                "move_percent": float(m.get("move_percent", 0.0)),
            }
            for m in snap.get("moving_walls", [])
        ],
        "switch_cooldowns": [float(c) for c in snap.get("switch_cooldowns", [])],
    }


def _nearest_moving_wall(map_info: dict[str, Any], x: float, y: float) -> int | None:
    best, best_d = None, math.inf
    for mw in map_info.get("moving_walls", []):
        pts = mw.get("positions", [])
        for a, c in zip(pts, pts[1:] or pts, strict=False):
            ax, ay, bx, by = float(a["x"]), float(a["y"]), float(c["x"]), float(c["y"])
            dx, dy = bx - ax, by - ay
            L = dx * dx + dy * dy
            t = 0.0 if L < 1e-12 else min(max(((x - ax) * dx + (y - ay) * dy) / L, 0.0), 1.0)
            d = math.hypot(ax + t * dx - x, ay + t * dy - y)
            if d < best_d:
                best, best_d = int(mw["wall_index"]), d
    return best


def bridge_moving_walls(
    tick_msg: dict[str, Any], map_info: dict[str, Any], converter: Any, coords_in_pd: bool = False
) -> list[dict[str, Any]]:
    """Match live obstacle centers to arena wall paths for both map state and rays."""
    moving = []
    for m in tick_msg.get("moving_obstacles", []) or []:
        pos = m.get("pos", (0.0, 0.0))
        x, y = converter._to_arena_pos(float(pos[0]), float(pos[1]), coords_in_pd)
        moving.append(
            {
                "wall_index": _nearest_moving_wall(map_info, x, y),
                "x": x,
                "y": y,
                "state": str(m.get("state", "")),
                "move_percent": float(m.get("move_percent", 0.0)),
            }
        )
    return moving


def map_state_from_bridge_tick(
    tick_msg: dict[str, Any], map_info: dict[str, Any], converter: Any, zone_radius_norm: float
) -> dict[str, Any]:
    """Per-tick dynamic map state from a live BfuBridge `tick` message.

    `converter` is the round's `BridgeObsConverter`; `zone_radius_norm` is the zone field (v1[178] or v2[265])
    (the bridge's zone conversion is stateful, so reuse the value it already computed).
    """
    broken_raw = tick_msg.get("broken_props")
    if broken_raw is None:
        broken_raw = tick_msg.get("broken_prop_ids")
    broken_ids = converter.raycaster.resolve_broken_prop_ids(broken_raw, wu_per_pd=converter.wu_per_pd)
    moving = bridge_moving_walls(tick_msg, map_info, converter)
    zr_norm = float(zone_radius_norm)
    return {
        "schema_version": MAP_INFO_SCHEMA_VERSION,
        "tick": tick_msg.get("tick"),
        "zone_radius": zr_norm * map_info["zone"]["initial_radius"],
        "zone_radius_norm": zr_norm,
        "is_shrinking": bool(tick_msg.get("is_shrinking", False)),
        "broken_prop_ids": [str(x) for x in broken_ids],
        "moving_walls": moving,
        "switch_cooldowns": [float(s.get("cooldown", 0.0)) for s in tick_msg.get("switches", []) or []],
    }


def call_round_start(agent: Any, map_info: dict[str, Any]) -> None:
    """Invoke `agent.on_round_start(map_info)` if the agent defines it (each agent gets its own copy)."""
    fn = getattr(agent, "on_round_start", None)
    if callable(fn):
        fn(copy.deepcopy(map_info))


def wants_map_state(agent: Any) -> bool:
    return callable(getattr(agent, "observe_map", None))
