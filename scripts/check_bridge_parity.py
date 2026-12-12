#!/usr/bin/env python3
"""Sim-to-Real parity checker between BfuBridge (Steam Unity) and Rust `sim_core`.

Supports two modes:
1. `--compare-maps`: Compares a runtime Unity collider dump from Allen's PC
   (e.g. `recorder/maps/LevelRooms.json`) against our static extracted arena
   (`data/arenas/rooms.json`) for bounds, coordinate alignment, spawns, wall
   coverage (IoU), and water hazard coverage (IoU).
2. `--trace <path.jsonl>`: Replays a recorded 60 Hz `BfuBridge` JSONL trace
   through Rust `bfu_sim`/`SimCore` using the trace's recorded inputs and reports
   per-tick player position, velocity, dash, and boomerang trajectory parity error
   (mean & max error in player-diameter `pd` units).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.bridge_obs import (
    PLAYER_DIAMETER_WU,
    load_arena_dict,
    load_game_constants,
    resolve_arena_id,
)


def _point_in_polygon_grid(
    gx: np.ndarray,
    gy: np.ndarray,
    verts: list[tuple[float, float]],
) -> np.ndarray:
    """Vectorized even-odd point-in-polygon test over a 2D meshgrid `(gx, gy)`."""
    n = len(verts)
    inside = np.zeros(gx.shape, dtype=bool)
    if n < 3:
        return inside
    xs = [v[0] for v in verts]
    ys = [v[1] for v in verts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    bb = (gx >= min_x) & (gx <= max_x) & (gy >= min_y) & (gy <= max_y)
    if not np.any(bb):
        return inside

    px = gx[bb]
    py = gy[bb]
    sub = np.zeros(px.shape, dtype=bool)
    j = n - 1
    for i in range(n):
        xi, yi = verts[i]
        xj, yj = verts[j]
        cond = (yi > py) != (yj > py)
        if np.any(cond):
            denom = (yj - yi) if abs(yj - yi) > 1e-12 else 1e-12
            x_int = (xj - xi) * (py - yi) / denom + xi
            sub ^= cond & (px < x_int)
        j = i
    inside[bb] = sub
    return inside


def _rasterize_obb(
    gx: np.ndarray,
    gy: np.ndarray,
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    angle_rad: float,
) -> np.ndarray:
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    dx = gx - cx
    dy = gy - cy
    lx = dx * cos_a + dy * sin_a
    ly = -dx * sin_a + dy * cos_a
    return (np.abs(lx) <= half_w) & (np.abs(ly) <= half_h)


def _rasterize_circle(
    gx: np.ndarray,
    gy: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
) -> np.ndarray:
    dx = gx - cx
    dy = gy - cy
    return (dx * dx + dy * dy) <= (radius * radius)


def _rasterize_sim_shapes(
    gx: np.ndarray,
    gy: np.ndarray,
    shapes: list[dict[str, Any]],
) -> np.ndarray:
    mask = np.zeros(gx.shape, dtype=bool)
    for s in shapes:
        stype = str(s.get("type", "")).lower()
        if stype == "obb":
            mask |= _rasterize_obb(
                gx,
                gy,
                float(s["cx"]),
                float(s["cy"]),
                float(s["half_w"]),
                float(s["half_h"]),
                float(s.get("angle_rad", 0.0)),
            )
        elif stype == "circle":
            mask |= _rasterize_circle(
                gx,
                gy,
                float(s["cx"]),
                float(s["cy"]),
                float(s["radius"]),
            )
        elif stype == "polygon":
            verts = [(float(v["x"]), float(v["y"])) for v in s.get("vertices", [])]
            mask |= _point_in_polygon_grid(gx, gy, verts)
    return mask


def _rasterize_recorder_colliders(
    gx: np.ndarray,
    gy: np.ndarray,
    colliders: list[dict[str, Any]],
    inv_wu: float,
) -> np.ndarray:
    mask = np.zeros(gx.shape, dtype=bool)
    for obj in colliders:
        shape = str(obj.get("shape", "")).lower()
        if shape == "box":
            cx = float(obj["cx"]) * inv_wu
            cy = float(obj["cy"]) * inv_wu
            hw = float(obj["w"]) * 0.5 * inv_wu
            hh = float(obj["h"]) * 0.5 * inv_wu
            ang = math.radians(float(obj.get("rot_z", 0.0)))
            mask |= _rasterize_obb(gx, gy, cx, cy, hw, hh, ang)
        elif shape == "circle":
            cx = float(obj["cx"]) * inv_wu
            cy = float(obj["cy"]) * inv_wu
            rad = float(obj.get("r", obj.get("radius", 0.0))) * inv_wu
            mask |= _rasterize_circle(gx, gy, cx, cy, rad)
        elif shape == "polygon":
            for path in obj.get("paths", []):
                verts = [(float(pt[0]) * inv_wu, float(pt[1]) * inv_wu) for pt in path]
                mask |= _point_in_polygon_grid(gx, gy, verts)
    return mask


def _match_spawns(
    rec_spawns_pd: list[tuple[float, float]],
    sim_spawns_pd: list[tuple[float, float]],
) -> dict[str, Any]:
    """Greedy nearest-neighbor 1:1 matching between recorder and sim spawns."""
    remaining = list(enumerate(sim_spawns_pd))
    pairs: list[dict[str, Any]] = []
    dists: list[float] = []

    for r_idx, (rx, ry) in enumerate(rec_spawns_pd):
        if not remaining:
            break
        best_pos = min(
            range(len(remaining)),
            key=lambda k: math.hypot(remaining[k][1][0] - rx, remaining[k][1][1] - ry),
        )
        s_idx, (sx, sy) = remaining.pop(best_pos)
        err = math.hypot(sx - rx, sy - ry)
        dists.append(err)
        pairs.append(
            {
                "recorder_idx": r_idx,
                "sim_idx": s_idx,
                "recorder_pd": [round(rx, 4), round(ry, 4)],
                "sim_pd": [round(sx, 4), round(sy, 4)],
                "error_pd": round(err, 6),
            }
        )

    return {
        "recorder_count": len(rec_spawns_pd),
        "sim_count": len(sim_spawns_pd),
        "matched_count": len(pairs),
        "mean_error_pd": round(float(np.mean(dists)) if dists else 0.0, 6),
        "max_error_pd": round(float(np.max(dists)) if dists else 0.0, 6),
        "pairs": pairs,
    }


def _mask_metrics(rec_mask: np.ndarray, sim_mask: np.ndarray, cell_area: float) -> dict[str, Any]:
    inter = int(np.sum(rec_mask & sim_mask))
    union = int(np.sum(rec_mask | sim_mask))
    rec_cnt = int(np.sum(rec_mask))
    sim_cnt = int(np.sum(sim_mask))
    total = int(rec_mask.size)
    agree = int(np.sum(rec_mask == sim_mask))
    iou = (inter / union) if union > 0 else 1.0
    precision = (inter / sim_cnt) if sim_cnt > 0 else (1.0 if rec_cnt == 0 else 0.0)
    recall = (inter / rec_cnt) if rec_cnt > 0 else (1.0 if sim_cnt == 0 else 0.0)
    return {
        "iou": round(iou, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "pixel_agreement": round(agree / max(1, total), 4),
        "recorder_area_pd2": round(rec_cnt * cell_area, 2),
        "sim_area_pd2": round(sim_cnt * cell_area, 2),
    }


def compare_maps(
    recorder_map_path: Path,
    sim_arena_path: Path,
    *,
    grid_step_pd: float = 0.25,
) -> dict[str, Any]:
    """Compare a Unity BfuBridge map dump against an extracted `data/arenas/*.json`."""
    constants = load_game_constants()
    wu_per_pd = float(constants.get("meta", {}).get("player_diameter_world_units", PLAYER_DIAMETER_WU))
    inv_wu = 1.0 / wu_per_pd

    rec = json.loads(recorder_map_path.read_text(encoding="utf-8"))
    sim = json.loads(sim_arena_path.read_text(encoding="utf-8"))

    # 1. Bounds & coordinate alignment
    rb = rec["bounds"]
    rec_cx = float(rb["cx"]) * inv_wu
    rec_cy = float(rb["cy"]) * inv_wu
    rec_w = float(rb["w"]) * inv_wu
    rec_h = float(rb["h"]) * inv_wu
    rec_min_x, rec_max_x = rec_cx - rec_w * 0.5, rec_cx + rec_w * 0.5
    rec_min_y, rec_max_y = rec_cy - rec_h * 0.5, rec_cy + rec_h * 0.5

    sb = sim["bounds"]
    sim_min_x, sim_max_x = float(sb["min_x"]), float(sb["max_x"])
    sim_min_y, sim_max_y = float(sb["min_y"]), float(sb["max_y"])
    sim_cx = (sim_min_x + sim_max_x) * 0.5
    sim_cy = (sim_min_y + sim_max_y) * 0.5
    sim_w = sim_max_x - sim_min_x
    sim_h = sim_max_y - sim_min_y

    bounds_report = {
        "wu_per_pd": wu_per_pd,
        "recorder_center_pd": [round(rec_cx, 4), round(rec_cy, 4)],
        "sim_center_pd": [round(sim_cx, 4), round(sim_cy, 4)],
        "center_error_pd": round(math.hypot(sim_cx - rec_cx, sim_cy - rec_cy), 6),
        "recorder_size_pd": [round(rec_w, 4), round(rec_h, 4)],
        "sim_size_pd": [round(sim_w, 4), round(sim_h, 4)],
        "max_bound_error_pd": round(
            max(
                abs(sim_min_x - rec_min_x),
                abs(sim_max_x - rec_max_x),
                abs(sim_min_y - rec_min_y),
                abs(sim_max_y - rec_max_y),
            ),
            6,
        ),
    }

    # 2. Player spawns
    rec_spawns = [(float(s["x"]) * inv_wu, float(s["y"]) * inv_wu) for s in rec.get("player_spawns", [])]
    sim_spawns = [(float(s["x"]), float(s["y"])) for s in sim.get("player_spawns", [])]
    spawns_report = _match_spawns(rec_spawns, sim_spawns)

    # 3. Grid-based wall and water coverage comparison over playable bounds
    xs = np.arange(sim_min_x + grid_step_pd * 0.5, sim_max_x, grid_step_pd, dtype=np.float64)
    ys = np.arange(sim_min_y + grid_step_pd * 0.5, sim_max_y, grid_step_pd, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    cell_area = grid_step_pd * grid_step_pd

    rec_obstacles = list(rec.get("obstacles", []))
    rec_wall_mask = _rasterize_recorder_colliders(gx, gy, rec_obstacles, inv_wu)
    sim_wall_shapes = list(sim.get("solid_walls", [])) + [
        p["shape"] for p in sim.get("breakable_props", []) if "shape" in p
    ]
    sim_wall_mask = _rasterize_sim_shapes(gx, gy, sim_wall_shapes)

    # Count recorder obstacles overlapping playable bounds
    in_bounds_rec_obs = 0
    for obj in rec_obstacles:
        m = _rasterize_recorder_colliders(gx, gy, [obj], inv_wu)
        if np.any(m):
            in_bounds_rec_obs += 1

    wall_metrics = _mask_metrics(rec_wall_mask, sim_wall_mask, cell_area)
    wall_metrics["recorder_obstacles_total"] = len(rec_obstacles)
    wall_metrics["recorder_obstacles_in_bounds"] = in_bounds_rec_obs
    wall_metrics["sim_solid_walls"] = len(sim.get("solid_walls", []))
    wall_metrics["sim_breakable_props"] = len(sim.get("breakable_props", []))

    # 4. Water hazards: recorder walkable `floors` complement vs sim `lethal_hazards`
    rec_floors = list(rec.get("floors", []))
    if rec_floors:
        rec_floor_mask = _rasterize_recorder_colliders(gx, gy, rec_floors, inv_wu)
        rec_water_mask = ~rec_floor_mask
    else:
        rec_water_mask = np.zeros(gx.shape, dtype=bool)

    sim_hazard_shapes = [
        h["shape"] for h in sim.get("lethal_hazards", []) if h.get("kills_player", True) and "shape" in h
    ]
    sim_water_mask = _rasterize_sim_shapes(gx, gy, sim_hazard_shapes)
    water_metrics = _mask_metrics(rec_water_mask, sim_water_mask, cell_area)
    water_metrics["recorder_floor_polygons"] = len(rec_floors)
    water_metrics["sim_lethal_hazards"] = len(sim_hazard_shapes)

    return {
        "recorder_map": str(recorder_map_path),
        "sim_arena": str(sim_arena_path),
        "scene": rec.get("scene"),
        "arena_id": sim.get("id"),
        "grid_step_pd": grid_step_pd,
        "grid_cells": int(gx.size),
        "bounds": bounds_report,
        "spawns": spawns_report,
        "walls": wall_metrics,
        "water_hazards": water_metrics,
    }


def _build_aligned_sim_core(
    *,
    constants_json: str,
    arena_dict: dict[str, Any],
    init_positions_pd: list[tuple[float, float]],
    active_players: int,
) -> Any:
    """Create a `SimCore` whose `seed=0` spawn shuffle lands every player at `init_positions_pd`."""
    from bfu_sim._sim_core import SimCore

    # Probe exact spawn permutation for seed=0 using 6 distinct sentinel x-coordinates.
    probe_arena = copy.deepcopy(arena_dict)
    probe_arena["player_spawns"] = [{"x": float(i), "y": 0.0} for i in range(6)]
    probe_sim = SimCore(constants_json, json.dumps(probe_arena), 0, 6)
    probe_snap = probe_sim.get_snapshot()
    perm = [round(float(p["x"])) for p in probe_snap["players"]]

    # Invert permutation so player `slot` lands on `init_positions_pd[slot]`.
    aligned_spawns = [{"x": 0.0, "y": 0.0} for _ in range(6)]
    for slot_idx, spawn_idx in enumerate(perm):
        if slot_idx < len(init_positions_pd):
            x, y = init_positions_pd[slot_idx]
            aligned_spawns[spawn_idx] = {"x": float(x), "y": float(y)}

    custom_arena = copy.deepcopy(arena_dict)
    custom_arena["player_spawns"] = aligned_spawns
    return SimCore(constants_json, json.dumps(custom_arena), 0, active_players)


def replay_trace_parity(
    trace_path: Path,
    *,
    arena_override: str | None = None,
    max_ticks: int = 0,
    coords_in_pd: bool = False,
) -> dict[str, Any]:
    """Replay a 60 Hz BfuBridge JSONL trace through Rust `SimCore` and report trajectory parity."""
    lines = [
        ln.strip()
        for ln in trace_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    ticks: list[dict[str, Any]] = []
    for ln in lines:
        obj = json.loads(ln)
        if obj.get("type", "tick") == "tick" and "players" in obj:
            ticks.append(obj)
    if len(ticks) < 2:
        raise ValueError(f"Trace {trace_path} must contain at least 2 tick records (got {len(ticks)}).")

    if max_ticks > 0:
        ticks = ticks[: max_ticks + 1]

    constants = load_game_constants()
    wu_per_pd = float(constants.get("meta", {}).get("player_diameter_world_units", PLAYER_DIAMETER_WU))
    scale = 1.0 if coords_in_pd else (1.0 / wu_per_pd)

    scene_name = str(arena_override or ticks[0].get("scene") or "rooms")
    arena_id = resolve_arena_id(scene_name)
    arena_dict = load_arena_dict(arena_id)
    constants_json = json.dumps(constants)

    # Extract tick-0 positions in pd ordered by slot
    first_players = sorted(ticks[0]["players"], key=lambda p: int(p.get("slot", 0)))
    n_players = max(1, min(6, len(first_players)))
    init_positions = [
        (float(p["pos"][0]) * scale, float(p["pos"][1]) * scale)
        for p in first_players[:n_players]
    ]
    sim = _build_aligned_sim_core(
        constants_json=constants_json,
        arena_dict=arena_dict,
        init_positions_pd=init_positions,
        active_players=n_players,
    )

    pos_errors: list[float] = []
    short_horizon_pos_errors: list[float] = []
    vel_errors: list[float] = []
    dash_pos_errors: list[float] = []
    dash_matches = 0
    dash_total = 0
    boom_pos_errors: list[float] = []
    boom_vel_errors: list[float] = []

    act_arr = np.zeros((6, 5), dtype=np.float32)

    for step_idx in range(len(ticks) - 1):
        cur_tick = ticks[step_idx]
        nxt_tick = ticks[step_idx + 1]

        act_arr.fill(0.0)
        for p in cur_tick.get("players", []):
            slot = int(p.get("slot", -1))
            if not (0 <= slot < n_players):
                continue
            inp = p.get("inp", {})
            act_arr[slot, 0] = float(inp.get("mx", 0.0))
            act_arr[slot, 1] = float(inp.get("my", 0.0))
            act_arr[slot, 2] = 1.0 if inp.get("th", 0) else 0.0
            act_arr[slot, 3] = 1.0 if inp.get("d", 0) else 0.0
            act_arr[slot, 4] = 1.0 if inp.get("a", 0) else 0.0

        sim.step(act_arr)
        snap = sim.get_snapshot()
        sim_players = {int(p["id"]): p for p in snap["players"]}

        pid_to_slot = {int(p.get("id", p.get("slot", i))): int(p.get("slot", i)) for i, p in enumerate(nxt_tick.get("players", []))}

        for p in nxt_tick.get("players", []):
            slot = int(p.get("slot", -1))
            if slot not in sim_players:
                continue
            sp = sim_players[slot]
            tr_alive = str(p.get("state", "Alive")).lower() not in {"dead", "dying", "sliced", "inactive"}
            if not (tr_alive and sp["alive"]):
                continue

            tx = float(p["pos"][0]) * scale
            ty = float(p["pos"][1]) * scale
            tvx = float(p["vel"][0]) * scale
            tvy = float(p["vel"][1]) * scale

            p_err = math.hypot(float(sp["x"]) - tx, float(sp["y"]) - ty)
            v_err = math.hypot(float(sp["vx"]) - tvx, float(sp["vy"]) - tvy)
            pos_errors.append(p_err)
            vel_errors.append(v_err)
            if step_idx < 30:
                short_horizon_pos_errors.append(p_err)

            tr_dash = bool(p.get("is_dashing", False))
            sim_dash = bool(sp["dashing"])
            dash_total += 1
            if tr_dash == sim_dash:
                dash_matches += 1
            if tr_dash or sim_dash:
                dash_pos_errors.append(p_err)

        # Match boomerangs by owner slot (nearest disc per owner)
        sim_booms = list(snap.get("boomerangs", []))
        for d in nxt_tick.get("discs", []):
            raw_owner = int(d.get("owner_id", -1))
            owner_slot = pid_to_slot.get(raw_owner, raw_owner)
            cands = [b for b in sim_booms if int(b["owner_id"]) == owner_slot]
            if not cands:
                continue
            dx_t = float(d["pos"][0]) * scale
            dy_t = float(d["pos"][1]) * scale
            dvx_t = float(d["vel"][0]) * scale
            dvy_t = float(d["vel"][1]) * scale
            best_b = min(cands, key=lambda b: math.hypot(float(b["x"]) - dx_t, float(b["y"]) - dy_t))
            boom_pos_errors.append(math.hypot(float(best_b["x"]) - dx_t, float(best_b["y"]) - dy_t))
            boom_vel_errors.append(math.hypot(float(best_b["vx"]) - dvx_t, float(best_b["vy"]) - dvy_t))

    def _stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "mean": 0.0, "p95": 0.0, "max": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(arr.size),
            "mean": round(float(np.mean(arr)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "max": round(float(np.max(arr)), 4),
        }

    return {
        "trace": str(trace_path),
        "arena_id": arena_id,
        "ticks_replayed": len(ticks) - 1,
        "active_players": n_players,
        "player_pos_error_pd": _stats(pos_errors),
        "player_pos_error_first_30_ticks_pd": _stats(short_horizon_pos_errors),
        "player_vel_error_pd_s": _stats(vel_errors),
        "dash_state_agreement": round(dash_matches / max(1, dash_total), 4),
        "dash_pos_error_pd": _stats(dash_pos_errors),
        "boomerang_pos_error_pd": _stats(boom_pos_errors),
        "boomerang_vel_error_pd_s": _stats(boom_vel_errors),
    }


def _print_map_report(report: dict[str, Any]) -> None:
    b = report["bounds"]
    sp = report["spawns"]
    w = report["walls"]
    hz = report["water_hazards"]
    print(f"=== Map Parity Report: {report['scene']} (BfuBridge) vs {report['arena_id']} (sim_core) ===")
    print(f"Scale:          1.0 pd = {b['wu_per_pd']:.4f} Unity wu | Grid: {report['grid_step_pd']} pd ({report['grid_cells']} cells)")
    print(
        f"Bounds (pd):    recorder={b['recorder_size_pd']} center={b['recorder_center_pd']} | "
        f"sim={b['sim_size_pd']} center={b['sim_center_pd']} | max_err={b['max_bound_error_pd']:.6f} pd"
    )
    print(
        f"Player Spawns:  {sp['matched_count']}/{sp['recorder_count']} matched | "
        f"mean_err={sp['mean_error_pd']:.6f} pd | max_err={sp['max_error_pd']:.6f} pd"
    )
    print(
        f"Wall Coverage:  IoU={w['iou']:.4f} | precision={w['precision']:.4f} | recall={w['recall']:.4f} | "
        f"grid_agree={w['pixel_agreement']:.4f} | "
        f"area(rec={w['recorder_area_pd2']:.1f}, sim={w['sim_area_pd2']:.1f} pd^2) | "
        f"count(rec_total={w['recorder_obstacles_total']}, rec_in_bounds={w['recorder_obstacles_in_bounds']}, "
        f"sim_walls={w['sim_solid_walls']})"
    )
    print(
        f"Water Hazards:  IoU={hz['iou']:.4f} | precision={hz['precision']:.4f} | recall={hz['recall']:.4f} | "
        f"grid_agree={hz['pixel_agreement']:.4f} | "
        f"area(rec={hz['recorder_area_pd2']:.1f}, sim={hz['sim_area_pd2']:.1f} pd^2) | "
        f"count(rec_floors={hz['recorder_floor_polygons']}, sim_hazards={hz['sim_lethal_hazards']})"
    )


def _print_trace_report(report: dict[str, Any]) -> None:
    pp = report["player_pos_error_pd"]
    p30 = report["player_pos_error_first_30_ticks_pd"]
    pv = report["player_vel_error_pd_s"]
    dp = report["dash_pos_error_pd"]
    bp = report["boomerang_pos_error_pd"]
    bv = report["boomerang_vel_error_pd_s"]
    print(
        f"=== Trace Replay Parity Report: {report['trace']} "
        f"(arena={report['arena_id']}, ticks={report['ticks_replayed']}, players={report['active_players']}) ==="
    )
    print(f"Player Pos (all ticks):    mean={pp['mean']:.4f} pd | p95={pp['p95']:.4f} pd | max={pp['max']:.4f} pd (n={pp['count']})")
    print(f"Player Pos (first 30t):    mean={p30['mean']:.4f} pd | p95={p30['p95']:.4f} pd | max={p30['max']:.4f} pd (n={p30['count']})")
    print(f"Player Vel (all ticks):    mean={pv['mean']:.4f} pd/s | p95={pv['p95']:.4f} pd/s | max={pv['max']:.4f} pd/s")
    print(
        f"Dash Parity:               state_agree={report['dash_state_agreement']*100:.2f}% | "
        f"dash_pos mean={dp['mean']:.4f} pd, max={dp['max']:.4f} pd (n={dp['count']})"
    )
    print(
        f"Boomerang Trajectory:      pos mean={bp['mean']:.4f} pd, max={bp['max']:.4f} pd (n={bp['count']}) | "
        f"vel mean={bv['mean']:.4f} pd/s, max={bv['max']:.4f} pd/s"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check sim-to-real parity between BfuBridge Unity dumps/traces and Rust sim_core."
    )
    parser.add_argument(
        "--compare-maps",
        action="store_true",
        help="Compare a BfuBridge runtime map dump against an extracted data/arenas/*.json file.",
    )
    parser.add_argument(
        "--recorder-map",
        type=str,
        default=str(REPO_ROOT / "recorder" / "maps" / "LevelRooms.json"),
        help="Path to BfuBridge runtime map dump JSON (default recorder/maps/LevelRooms.json).",
    )
    parser.add_argument(
        "--sim-arena",
        type=str,
        default=str(REPO_ROOT / "data" / "arenas" / "rooms.json"),
        help="Path to extracted sim arena JSON (default data/arenas/rooms.json).",
    )
    parser.add_argument(
        "--grid-step",
        type=float,
        default=0.25,
        help="Grid cell size in pd for wall/water coverage IoU (default 0.25).",
    )
    parser.add_argument(
        "--trace",
        type=str,
        default=None,
        help="Path to a recorded 60 Hz BfuBridge JSONL trace to replay through Rust SimCore.",
    )
    parser.add_argument(
        "--arena",
        type=str,
        default=None,
        help="Optional arena id override for `--trace` (defaults to trace's `scene`).",
    )
    parser.add_argument(
        "--max-ticks",
        type=int,
        default=0,
        help="Maximum ticks to replay in `--trace` mode (0 = full trace).",
    )
    parser.add_argument(
        "--coords-in-pd",
        action="store_true",
        help="Treat trace coordinates as already in pd units instead of Unity world units.",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON report(s).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.compare_maps and not args.trace:
        print("Error: Specify `--compare-maps` and/or `--trace <path.jsonl>`.", file=sys.stderr)
        return 1

    results: dict[str, Any] = {}
    try:
        if args.compare_maps:
            map_rep = compare_maps(
                Path(args.recorder_map),
                Path(args.sim_arena),
                grid_step_pd=args.grid_step,
            )
            results["map_parity"] = map_rep
            if not args.json:
                _print_map_report(map_rep)

        if args.trace:
            trace_rep = replay_trace_parity(
                Path(args.trace),
                arena_override=args.arena,
                max_ticks=args.max_ticks,
                coords_in_pd=args.coords_in_pd,
            )
            results["trace_parity"] = trace_rep
            if not args.json:
                _print_trace_report(trace_rep)
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
