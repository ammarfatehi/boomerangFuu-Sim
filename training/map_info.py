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

from training import live_geometry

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
    "rotators",
    "moving_floors",
    "path_movers",  # trams, carts, the bull
    "trap_floors",  # floors that drop a moment after someone steps on them, and come back
    "manholes",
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
    info["falling"] = copy.deepcopy(arena.get("falling"))  # tiles that drop during the round, or None
    info["allow_oob"] = bool(arena.get("allow_oob", False))  # leaving the bounds is safe until sudden death
    return info


def _zone_norm(radius: float, info_or_initial: float) -> float:
    return min(max(radius / max(info_or_initial, 1e-4), 0.0), 1.0)


# PowerupType flags (PowerupType.cs), by the game's own names.
POWERUP_FLAGS: dict[str, int] = {
    "MoveFaster": 2, "DashThroughWalls": 4, "ReverseInputs": 8, "Shield": 0x10, "ExplosiveDisc": 0x20,
    "MultiDisc": 0x40, "TeleportDisc": 0x80, "FireDisc": 0x100, "ExtraDisc": 0x200, "SlimeDisc": 0x400,
    "Disguise": 0x800, "TimeImmune": 0x1000, "ControlledDisc": 0x2000, "ShrinkingBounds": 0x4000,
    "Decoy": 0x8000, "DrillDisc": 0x10000,
}


_CELL_KINDS = {1: "fire", 2: "ice"}


def _powerups_from_sim_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    """Powerup state that obs v1/v2 do not carry: every player's active powerups (game names, pickup
    order first) and the books on the map. A book has no power until someone picks it up."""
    return {
        "books": [
            {"id": int(b["id"]), "x": float(b["x"]), "y": float(b["y"])}
            for b in snap.get("powerups", [])
            if not b.get("collected", False)
        ],
        "players": [
            {
                "id": int(p["id"]),
                "active": [str(n) for n in p.get("active_powerups", [])],
                "reverse_inputs_s": float(p.get("reverse_inputs_s", 0.0)),
                # SlimeDisc: iced over (cannot move; dash / attack presses chip the ice) and how
                # long until it thaws; slimed = walked through ice lately, the next touch freezes
                "frozen_s": float(p.get("frozen_s", 0.0)),
                "slimed": bool(p.get("slimed", False)),
                "on_fire": bool(p.get("on_fire", False)),
            }
            for p in snap.get("players", [])
        ],
        # who started a ShrinkingBounds shrink this round: unclaimed deaths are credited to them
        "boundary_owner": snap.get("boundary_owner"),
        # burning / iced floor cells (1.2 wu grid): a player within one cell (plus shape) of one
        # catches fire or slides / freezes
        "cells": [
            {
                "x": float(c[0]),
                "y": float(c[1]),
                "kind": _CELL_KINDS.get(int(c[2]), "fire"),
                "remaining_s": float(c[3]),
                "owner": int(c[4]) if int(c[4]) >= 0 else None,
            }
            for c in snap.get("cells", [])
        ],
        # what each disc in the air carries; same order as the snapshot's boomerangs
        "discs": [
            {
                "owner": int(b.get("owner_id", -1)),
                "is_mini": bool(b.get("is_mini", False)),
                "movement": str(b.get("movement", "")),
                "powerups": [str(n) for n in b.get("disc_powerups", [])],
                "drilling": bool(b.get("drilling", False)),
            }
            for b in snap.get("boomerangs", [])
        ],
    }


def _powerups_from_bridge_tick(tick_msg: dict[str, Any], converter: Any) -> dict[str, Any]:
    books = []
    for i, b in enumerate(tick_msg.get("books") or []):
        pos = b.get("pos", (0.0, 0.0))
        x, y = converter._to_arena_pos(float(pos[0]), float(pos[1]), False)
        books.append({"id": int(b.get("id", i)), "x": x, "y": y})
    players = []
    for p in tick_msg.get("players") or []:
        mask = int(p.get("active_powerups_mask", 0))
        players.append({
            "id": int(p.get("slot", len(players))),
            "active": [n for n, bit in POWERUP_FLAGS.items() if mask & bit],
            # the bridge does not send Player.powerupTimer; 0 unless the flag is up
            "reverse_inputs_s": 6.0 if mask & POWERUP_FLAGS["ReverseInputs"] else 0.0,
            # frozen shows as Actor.drag == 2 (the bridge sends no freeze timer: 7 s assumed);
            # the slimed flag is not sent
            "frozen_s": 7.0 if abs(float(p.get("drag", 0.0)) - 2.0) < 1e-6 else 0.0,
            "slimed": False,
            "on_fire": bool(p.get("is_on_fire", False)),
        })
    # discs and cells name their owner by Unity playerID, players by slot
    pid_to_slot = {
        int(p["id"]): int(p.get("slot", i))
        for i, p in enumerate(tick_msg.get("players") or [])
        if p.get("id") is not None
    }
    cells = []
    for c in tick_msg.get("fire_cells") or []:  # ice cells are not sent by the bridge
        pos = c.get("pos", (0.0, 0.0))
        x, y = converter._to_arena_pos(float(pos[0]), float(pos[1]), False)
        owner = c.get("owner_id")
        cells.append({
            "x": x,
            "y": y,
            "kind": "fire",
            "remaining_s": float(c.get("remaining", 0.0)),
            "owner": pid_to_slot.get(int(owner)) if owner is not None else None,
        })
    discs = []
    for d in tick_msg.get("discs") or []:
        mask = int(d.get("disc_powerup_mask", 0))  # not sent by today's bridge: stays empty
        discs.append({
            "owner": pid_to_slot.get(int(d.get("owner_id", -1)), -1),
            "is_mini": bool(d.get("is_mini", False)),
            "movement": str(d.get("movement", "")),
            "powerups": [n for n, bit in POWERUP_FLAGS.items() if mask & bit],
            "drilling": bool(d.get("is_drilling", False)),
        })
    return {"books": books, "players": players, "boundary_owner": None, "cells": cells, "discs": discs}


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
        "rotators": [{k: r[k] for k in ("wall_index", "x", "y", "angle")} for r in snap.get("rotators", [])],
        "moving_floors": [{k: f[k] for k in ("x", "y", "angle")} for f in snap.get("moving_floors", [])],
        "falling_tiles": [int(t[0]) for t in snap.get("falling_tiles", [])],
        # DLC maps; the real game's mod does not report these two, so they are missing there
        **({"path_movers": [{k: m[k] for k in ("wall_index", "x", "y", "angle")} for m in snap["path_movers"]]} if snap.get("path_movers") else {}),
        **({"trap_floors": [int(t[0]) for t in snap["trap_floors"]]} if snap.get("trap_floors") else {}),
        "powerups": _powerups_from_sim_snapshot(snap),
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
    spin = {int(r.get("mo", -1)) for r in map_info.get("rotators", [])}
    for k, m in enumerate(tick_msg.get("moving_obstacles", []) or []):
        if k in spin:
            continue
        pos = m.get("pos", (0.0, 0.0))
        x, y = live_geometry.wall_center(converter.arena_dict, k, *converter._to_arena_pos(float(pos[0]), float(pos[1]), coords_in_pd))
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

    Pass the round's `BridgeObsConverter` and its `last_zone_radius_norm` after building
    this tick's observation. V2 exposes rectangular bounds instead of a radius field.
    """
    broken_ids = converter.raycaster.resolve_broken_prop_ids(converter.broken_props(tick_msg), wu_per_pd=converter.wu_per_pd)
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
        "rotators": live_geometry.rotators(tick_msg, map_info),
        "moving_floors": live_geometry.moving_floors(tick_msg, map_info, lambda x, y: converter._to_arena_pos(x, y, False)),
        "falling_tiles": [int(s) for s in tick_msg.get("falling_floors") or []],
        "switch_cooldowns": [float(s.get("cooldown", 0.0)) for s in tick_msg.get("switches", []) or []],
        "powerups": _powerups_from_bridge_tick(tick_msg, converter),
    }


def call_round_start(agent: Any, map_info: dict[str, Any]) -> None:
    """Invoke `agent.on_round_start(map_info)` if the agent defines it (each agent gets its own copy)."""
    fn = getattr(agent, "on_round_start", None)
    if callable(fn):
        fn(copy.deepcopy(map_info))


def wants_map_state(agent: Any) -> bool:
    return callable(getattr(agent, "observe_map", None))
