#!/usr/bin/env python3
"""Phase 1 repeatable ground-truth extractor for Boomerang Fu (Steam App ID 965680).

Reads:
  - raw_extracted/unity_inventory.json (from inspect_unity_assets.py)
  - raw_extracted/rip/ExportedProject/Assets/ (Unity YAML exported via AssetRipper)

Writes:
  - data/game_constants.json
  - data/arenas/{rooms,temple,crate_yard,pinball,toaster}.json

All linear distances, radii, and speeds are normalized to canonical player-diameter units:
  1.0 unit = player_diameter_world_units = 2 * Player.physicsCollider.radius * Player.localScale.x
           = 2 * 0.66 * 1.33 = 1.7556 Unity world units.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INVENTORY_PATH = ROOT / "raw_extracted" / "unity_inventory.json"
RIP_ASSETS = ROOT / "raw_extracted" / "rip" / "ExportedProject" / "Assets"
DATA_DIR = ROOT / "data"
ARENAS_DIR = DATA_DIR / "arenas"

# Selected 5 pure flat, static, 6-player Deathmatch arenas (zero moving platforms,
# switches, portals, manholes, falling floors, trap floors, or wet-floor ice).
SELECTED_ARENAS = [
    ("rooms", "Rooms", "Assets/Scenes/LevelRooms.unity"),
    ("temple", "Temple", "Assets/Scenes/LevelTemple.unity"),
    ("crate_yard", "Crate Yard", "Assets/Scenes/LevelCrate.unity"),
    ("pinball", "Pinball", "Assets/Scenes/LevelPinball.unity"),
    ("toaster", "Toaster", "Assets/Scenes/LevelToaster.unity"),
]

# Dynamic scripts that disqualify an arena from static extraction
DYNAMIC_SCRIPTS = {
    "MovingObstacle",
    "MovingObstacleBezier",
    "MovingObstacleBull",
    "MovingObstacleButter",
    "MovingObstacleCycling",
    "MovingObstacleRollingPin",
    "MovingObstacleRotating",
    "MovingDoor",
    "MovingFloor",
    "MovingFloorAnimationCurve",
    "MovingFloorReactive",
    "MovingFloorRollingPin",
    "Switch",
    "SwitchManager",
    "Teleportal",
    "Manhole",
    "FallingFloor",
    "TrapFloor",
    "Trap",
    "SinkWhenStoodOn",
    "RotatingObstacleController",
    "WobbleGround",
    "TempHazard",
    "TramBellDetector",
}


def r4(v: float) -> float:
    val = round(float(v), 4)
    return 0.0 if val == 0.0 else val


def quat_to_mat3(q: tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def ease_in(t: float) -> float:
    return 1.0 - math.cos(math.pi * 0.5 * t)


def cubic_in(t: float) -> float:
    return t * t * t


def quat_to_z_angle(q: tuple[float, float, float, float]) -> float:
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def load_script_guid_map(assets_dir: Path) -> dict[str, str]:
    guid_to_script: dict[str, str] = {}
    for meta in (assets_dir / "Scripts").rglob("*.cs.meta"):
        txt = meta.read_text(errors="ignore")
        m = re.search(r"guid:\s*([0-9a-f]+)", txt)
        if m:
            guid_to_script[m.group(1)] = meta.name[:-8]
    return guid_to_script


def parse_prefab_colliders(prefab_path: Path) -> dict[str, Any]:
    """Parse GameObject transforms, 2D colliders, and selected MonoBehaviour fields from a Unity YAML prefab."""
    txt = prefab_path.read_text(errors="ignore")
    docs = txt.split("--- !u!")
    gos: dict[str, dict[str, Any]] = {}
    transforms: dict[str, dict[str, Any]] = {}
    colliders: dict[str, list[dict[str, Any]]] = {}
    mono_fields: dict[str, dict[str, str]] = {}

    for d in docs[1:]:
        hdr = d.splitlines()[0]
        parts = hdr.split("&")
        if len(parts) < 2:
            continue
        cid, fid = parts[0].strip(), parts[1].split()[0]
        if cid == "1":
            nm = re.search(r"m_Name:\s*(.*)", d)
            ly = re.search(r"m_Layer:\s*(\d+)", d)
            gos[fid] = {
                "name": nm.group(1).strip() if nm else "",
                "layer": int(ly.group(1)) if ly else 0,
            }
        elif cid == "4":
            go = re.search(r"m_GameObject:\s*\{fileID:\s*(\d+)\}", d)
            fa = re.search(r"m_Father:\s*\{fileID:\s*(\d+)\}", d)
            pos = re.search(r"m_LocalPosition:\s*\{x:\s*([^,]+),\s*y:\s*([^,]+),\s*z:\s*([^}]+)\}", d)
            sc = re.search(r"m_LocalScale:\s*\{x:\s*([^,]+),\s*y:\s*([^,]+),\s*z:\s*([^}]+)\}", d)
            if go and fa and pos and sc:
                transforms[fid] = {
                    "go": go.group(1),
                    "father": fa.group(1),
                    "pos": tuple(float(pos.group(i)) for i in (1, 2, 3)),
                    "scale": tuple(float(sc.group(i)) for i in (1, 2, 3)),
                }
        elif cid in ("58", "60", "61"):
            go = re.search(r"m_GameObject:\s*\{fileID:\s*(\d+)\}", d)
            if not go:
                continue
            entry: dict[str, Any] = {"cid": cid}
            if cid == "58":
                entry["radius"] = float(re.search(r"m_Radius:\s*([^\s]+)", d).group(1))
            elif cid == "60":
                pblock = d.split("m_Paths:")[1]
                entry["pts"] = [
                    (float(m.group(1)), float(m.group(2)))
                    for m in re.finditer(r"\{x:\s*([^,]+),\s*y:\s*([^}]+)\}", pblock)
                ]
            elif cid == "61":
                sz = re.search(r"m_Size:\s*\{x:\s*([^,]+),\s*y:\s*([^}]+)\}", d)
                entry["size"] = (float(sz.group(1)), float(sz.group(2)))
            colliders.setdefault(go.group(1), []).append(entry)
        elif cid == "114":
            go = re.search(r"m_GameObject:\s*\{fileID:\s*(\d+)\}", d)
            if go:
                fields: dict[str, str] = {}
                for line in d.splitlines():
                    m = re.match(r"^\s{2}([A-Za-z_][A-Za-z0-9_]*):\s*(.+)$", line)
                    if m:
                        fields[m.group(1)] = m.group(2).strip()
                mono_fields.setdefault(go.group(1), {}).update(fields)

    def world_scale(tid: str) -> tuple[float, float, float]:
        sx = sy = sz = 1.0
        cur = tid
        while cur != "0" and cur in transforms:
            t = transforms[cur]
            sx *= t["scale"][0]
            sy *= t["scale"][1]
            sz *= t["scale"][2]
            cur = t["father"]
        return (sx, sy, sz)

    def world_pos_rel_root(tid: str) -> tuple[float, float, float]:
        chain = []
        cur = tid
        while cur != "0" and cur in transforms:
            chain.append(transforms[cur])
            cur = transforms[cur]["father"]
        chain.reverse()
        x = y = z = 0.0
        sx = sy = sz = 1.0
        for idx, t in enumerate(chain):
            if idx > 0:
                x += t["pos"][0] * sx
                y += t["pos"][1] * sy
                z += t["pos"][2] * sz
            sx *= t["scale"][0]
            sy *= t["scale"][1]
            sz *= t["scale"][2]
        return (x, y, z)

    by_name: dict[str, dict[str, Any]] = {}
    for tid, t in transforms.items():
        gid = t["go"]
        name = gos[gid]["name"]
        ws = world_scale(tid)
        wp = world_pos_rel_root(tid)
        by_name[name] = {
            "layer": gos[gid]["layer"],
            "local_pos": t["pos"],
            "local_scale": t["scale"],
            "world_scale": ws,
            "world_pos": wp,
            "colliders": colliders.get(gid, []),
            "fields": mono_fields.get(gid, {}),
        }
    return by_name


def extract_game_constants() -> tuple[dict[str, Any], float]:
    """Extract normalized ground-truth game_constants.json from Unity inventory + prefabs + C# physics."""
    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    unity_version = inv["unity_version"]
    dt = float(inv["time_manager"]["Fixed Timestep"])

    player_pf = parse_prefab_colliders(RIP_ASSETS / "GameObject" / "Player.prefab")
    disc_pf = parse_prefab_colliders(RIP_ASSETS / "GameObject" / "Disc.prefab")
    powerup_pf = parse_prefab_colliders(RIP_ASSETS / "GameObject" / "Powerup.prefab")
    explosion_pf = parse_prefab_colliders(RIP_ASSETS / "GameObject" / "Explosion.prefab")
    grenade_pf = parse_prefab_colliders(RIP_ASSETS / "GameObject" / "Grenade.prefab")

    # Exact player physics collider radius -> canonical diameter D
    player_r_local = player_pf["Player"]["colliders"][0]["radius"]  # 0.66
    player_scale = player_pf["Player"]["world_scale"][0]  # 1.33
    player_r_world = player_r_local * player_scale  # 0.8778
    D = 2.0 * player_r_world  # 1.7556 world units

    # Prefab collider dimensions (world units)
    disc_trigger_r_world = disc_pf["Disc"]["colliders"][0]["radius"] * disc_pf["Disc"]["world_scale"][0]  # 0.7125
    pickup_r_world = player_pf["PickupCollider"]["colliders"][0]["radius"] * player_pf["PickupCollider"]["world_scale"][0]  # 1.4630
    powerup_r_world = powerup_pf["Powerup"]["colliders"][0]["radius"] * powerup_pf["Powerup"]["world_scale"][0]  # 1.1655
    explosion_r_world = float(explosion_pf["Explosion"]["fields"]["radiusFinal"])  # 12.0
    grenade_fuse_s = float(grenade_pf["Grenade"]["fields"]["explosiveTimer"])  # 1.33

    # MeleeCollider PolygonCollider2D world-space reach & arc angle
    melee = player_pf["MeleeCollider"]
    m_wp = melee["world_pos"]
    m_ws = melee["world_scale"]
    melee_pts = [(m_wp[0] + px * m_ws[0], m_wp[1] + py * m_ws[1]) for px, py in melee["colliders"][0]["pts"]]
    melee_range_world = max(math.hypot(px, py) for px, py in melee_pts)  # 3.3637
    melee_angles = [math.degrees(math.atan2(px, py)) for px, py in melee_pts]
    melee_arc_deg = max(melee_angles) - min(melee_angles)  # 174.7 deg

    # Serialized MonoBehaviour fields (verified against C# OnEnable/Start defaults)
    p_fields = player_pf["Player"]["fields"]
    d_fields = disc_pf["Disc"]["fields"]
    speed_limit_world = float(p_fields["speedLimit"])  # 40.0
    aim_duration_s = float(p_fields["aimDuration"])  # 0.9
    disc_throw_speed = float(d_fields["throwSpeed"])  # 190.0
    disc_bounciness = float(d_fields["bounciness"])  # 0.8
    disc_speed_limit_tap = float(d_fields["speedLimit"])  # 45.0 (also reset in Projectile.OnEnable)

    # C# hardcoded physics constants (Actor.cs / Player.cs / Projectile.cs / Disc.cs)
    walk_force = 200.0
    actor_drag = 11.0
    dash_force = 660.0
    dash_duration = 0.2
    dash_cooldown = 0.55
    lunge_force = 800.0
    lunge_duration = 0.1125
    lunge_cooldown = 0.5
    attack_duration = 0.2
    attack_cooldown = 0.66
    aim_start_time = 0.1
    disc_mass = 0.6
    disc_drag = 2.8
    disc_drop_vel_world = 10.0

    # Exact 60 Hz simulation of Actor.FixedUpdate walk
    v = 0.0
    for _ in range(180):
        v += walk_force * dt
        v *= max(0.0, 1.0 - actor_drag * dt)
        v = min(v, speed_limit_world)
    walk_max_world = v  # 14.8486 wu/s
    walk_accel_init_world = walk_force * max(0.0, 1.0 - actor_drag * dt)  # 163.333 wu/s^2

    # Exact 60 Hz simulation of Actor.Dash() from rest to build dash velocity_curve
    v = speed_limit_world * 1.5
    dash_t = 0.0
    dash_vs: list[float] = []
    while dash_t < dash_duration:
        amt = dash_force * (1.0 - ease_in(dash_t / dash_duration))
        dash_t += dt
        v += amt * dt
        v *= max(0.0, 1.0 - actor_drag * dt)
        v = min(v, speed_limit_world * 2.0)
        dash_vs.append(v)
    dash_peak_world = max(dash_vs)
    # Sample 7 key points cleanly across [0, 1]
    sample_indices = [0, 2, 4, 6, 8, 10, len(dash_vs) - 1]
    dash_curve = [
        {"t": r4(idx / (len(dash_vs) - 1)), "value": r4(dash_vs[idx] / dash_peak_world)}
        for idx in sample_indices
    ]

    # Exact 60 Hz simulation of Actor.Attack() lunge peak speed
    v = speed_limit_world * 0.66
    lt = lunge_duration
    lunge_peak_world = 0.0
    for _ in range(15):
        if lt > 0.0:
            v += lunge_force * cubic_in(lt / lunge_duration) * dt
            lt -= dt
        v *= max(0.0, 1.0 - actor_drag * dt)
        v = min(v, speed_limit_world)
        lunge_peak_world = max(lunge_peak_world, v)

    # Exact 60 Hz simulation of Disc.StartThrow(aimPower=0) -> Freeform deceleration
    v = (disc_throw_speed / disc_mass * dt) * 9.0
    tt = 0.0
    while tt < 0.45:
        tt += dt
        f = disc_throw_speed * (1.0 - ease_in(min(1.0, tt / 0.45)))
        v += (f / disc_mass) * dt
        v *= max(0.0, 1.0 - disc_drag * dt)
        v = min(v, disc_speed_limit_tap)
    v_end_throw = v
    free_str = v_end_throw * 0.1
    t_free = 0.0
    while v >= disc_drop_vel_world and t_free < 5.0:
        free_str += (0.0 - free_str) * (dt * 20.0)
        v += (free_str / disc_mass) * dt
        v *= max(0.0, 1.0 - disc_drag * dt)
        t_free += dt
    avg_free_decel_pd = ((v_end_throw - disc_drop_vel_world) / t_free) / D

    # Curve steering equivalent omega at spinAngle = 90 deg: (throwSpeed / mass) / speedLimit_tap
    spin_omega_rad_s = (disc_throw_speed / disc_mass) / disc_speed_limit_tap

    # Powerup spawn cadence for 6 players (LevelManager.InitNewLevel & StartSpawningPowerups)
    powerup_spawn_delay_s = 8.0 / (min(6, 5) * 0.5)  # 3.2s
    powerup_initial_delay_s = powerup_spawn_delay_s * 0.66  # 2.112s

    # Sudden death shrink rate & min radius from LevelManager.cs (levelBoundaryShrinkSpeed=7 wu/s width -> 3.5 wu/s half-width; shrunkWidth=10 wu -> 5 wu radius)
    sd_shrink_rate_pd = (7.0 * 0.5) / D  # 1.9936 pd/s
    sd_min_radius_pd = (10.0 * 0.5) / D  # 2.8480 pd

    constants: dict[str, Any] = {
        "meta": {
            "source_app_id": 965680,
            "unity_version": unity_version,
            "scripting_backend": "Mono",
            "source_fixed_delta_time": round(dt, 6),
            "sim_hz": 60,
            "player_diameter_world_units": r4(D),
            "coordinate_plane": "XY",
            "notes": (
                "Ground-truth constants extracted from Boomerang Fu (Steam App ID 965680, Unity 2022.3.62f2 Mono) "
                "Assembly-CSharp.dll + serialized Unity prefabs (Player, Disc, Powerup, Explosion, Grenade) "
                "and normalized to 1.0 unit = 1.7556 world units (player diameter). "
                "max_charge_throw_speed=57.6726 reflects Disc.Init() double StartThrow (45 * 1.5^2 = 101.25 wu/s, Disc.cs:244,304,885); "
                "caffeinated.slash_cooldown_multiplier=1.0 reflects unreachable dead code at Player.cs:2115-2120. "
                "See data/EXTRACTION_NOTES.md for exact C# force+drag physics equations."
            ),
        },
        "movement": {
            "player_radius": 0.5,
            "max_speed": r4(walk_max_world / D),
            "acceleration": r4(walk_accel_init_world / D),
            "deceleration": r4(walk_accel_init_world / D),
            "turn_rate_rad_s": 12.0,
            "charge_move_speed_multiplier": 0.0,
            "walk_force_armed_wu": 200.0,
            "walk_force_unarmed_wu": 230.0,
            "drag": 11.0,
            "speed_limit_wu": 40.0,
            "edge_assist": 0.5,
            "wet_floor": {
                "slide_factor": 0.25,
                "drag": 1.0,
                "recovery_rate": 7.0,
            },
        },
        "dash": {
            "speed": r4(dash_peak_world / D),
            "duration_s": dash_duration,
            "cooldown_s": dash_cooldown,
            "invulnerable_duration_s": dash_duration,
            "crosses_water": True,
            "velocity_curve": dash_curve,
        },
        "slash": {
            "range": r4(melee_range_world / D),
            "arc_angle_deg": round(melee_arc_deg, 1),
            "windup_s": 0.0,
            "active_s": attack_duration,
            "recovery_s": round(lunge_cooldown - attack_duration, 4),
            "cooldown_s": attack_cooldown,
            "lunge_speed": r4(lunge_peak_world / D),
            "parry_deflect_speed_multiplier": 1.5,
            "parry_stun_or_hitstop_s": 0.25,
            "disarm_lunge_cooldown_s": 0.425,
        },
        "boomerang": {
            "radius": r4(disc_trigger_r_world / D),
            "pickup_radius": r4((pickup_r_world + disc_trigger_r_world) / D),
            "tap_throw_speed": r4(disc_speed_limit_tap / D),
            # Disc.Init() calls base.Init()->StartThrow(reset:false) and then StartThrow(reset:false)
            # again (Disc.cs:244,304,885), squaring the 1.5x charge cap: 45 * 1.5^2 = 101.25 wu/s.
            "max_charge_throw_speed": r4((disc_speed_limit_tap * 1.5 * 1.5) / D),
            "min_charge_time_s": aim_start_time,
            "max_charge_time_s": round(aim_start_time + aim_duration_s, 4),
            "flight_deceleration": r4(avg_free_decel_pd),
            "min_lethal_speed": r4(disc_drop_vel_world / D),
            "drop_speed_threshold": r4(disc_drop_vel_world / D),
            "max_wall_bounces": 12,
            "wall_bounce_restitution": disc_bounciness,
            "curve_steering_rate_rad_s": r4(spin_omega_rad_s),
            "recall_acceleration": r4((disc_throw_speed / disc_mass) / D),
            "recall_max_speed": r4(disc_speed_limit_tap / D),
            "recall_homing_turn_rate_rad_s": 12.0,
            "friendly_fire_self_delay_s": round(4.5 / disc_speed_limit_tap, 4),
            "flies_over_water": True,
            "retrieve_charge_duration_s": 4.0,
        },
        "combat": {
            "kill_hitstop_s": 0.1,
            "water_kills_player": True,
            "self_boomerang_can_kill": False,
        },
        "powerups": {
            "max_stacked": 3,
            "max_books_on_map": 1,
            "book_pickup_radius": r4((pickup_r_world + powerup_r_world) / D),
            "book_spawn_interval_s": round(powerup_spawn_delay_s, 4),
            "book_initial_spawn_delay_s": round(powerup_initial_delay_s, 4),
            "shield": {
                "hits_absorbed": 1,
                "break_invulnerable_s": 0.85,
                "blocks_water": False,
            },
            "caffeinated": {
                "move_speed_multiplier": 1.4,
                "dash_cooldown_multiplier": 0.6,
                # Player.cs:2115-2120 MoveFaster 0.66x slash CD is unreachable dead code after returns at 2103/2113.
                "slash_cooldown_multiplier": 1.0,
                "charge_speed_multiplier": 1.0,
                "dash_force_multiplier": 1.25,
                "dash_timer_start_fraction": 0.2,
            },
            "extra_boomerang": {
                "max_boomerangs": 2,
            },
            "explosive": {
                "blast_radius": r4(explosion_r_world / D),
                "fuse_after_impact_s": grenade_fuse_s,
                "detonates_on_recall": False,
                "kills_owner": True,
            },
            "dash_through_walls": {
                "speed_multiplier": 1.0,
                "duration_multiplier": 1.0,
                "max_wall_thickness_clearance": 6.0,
            },
        },
        "competition_rules": {
            "num_players": 6,
            "max_active_boomerangs": 12,
            "sudden_death_start_s": 45.0,
            "sudden_death_shrink_rate_per_s": r4(sd_shrink_rate_pd),
            "sudden_death_min_radius": r4(sd_min_radius_pd),
            "max_round_duration_s": 75.0,
        },
    }
    return constants, D


# =============================================================================
# 2D GEOMETRY & WATER COMPLEMENT EXTRACTION FOR ARENAS
# =============================================================================

def point_in_poly_np(gx: np.ndarray, gy: np.ndarray, pts: list[tuple[float, float]]) -> np.ndarray:
    inside = np.zeros(gx.shape, dtype=bool)
    n = len(pts)
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        cond = ((yi > gy) != (yj > gy)) & (gx < (xj - xi) * (gy - yi) / ((yj - yi) + 1e-12) + xi)
        inside ^= cond
        j = i
    return inside


def mask_from_shape_np(gx: np.ndarray, gy: np.ndarray, sh: dict[str, Any]) -> np.ndarray:
    t = sh["type"]
    if t == "obb":
        dx = gx - sh["cx"]
        dy = gy - sh["cy"]
        ca = math.cos(-sh["angle_rad"])
        sa = math.sin(-sh["angle_rad"])
        lx = dx * ca - dy * sa
        ly = dx * sa + dy * ca
        return (np.abs(lx) <= sh["half_w"]) & (np.abs(ly) <= sh["half_h"])
    if t == "circle":
        return (gx - sh["cx"]) ** 2 + (gy - sh["cy"]) ** 2 <= sh["radius"] ** 2
    if t == "polygon":
        pts = [(v["x"], v["y"]) for v in sh["vertices"]]
        return point_in_poly_np(gx, gy, pts)
    raise ValueError(f"Unknown shape type {t}")


def point_in_shape_scalar(px: float, py: float, sh: dict[str, Any], inflate: float = 0.0) -> bool:
    t = sh["type"]
    if t == "obb":
        dx = px - sh["cx"]
        dy = py - sh["cy"]
        ca = math.cos(-sh["angle_rad"])
        sa = math.sin(-sh["angle_rad"])
        lx = dx * ca - dy * sa
        ly = dx * sa + dy * ca
        clx = max(-sh["half_w"], min(sh["half_w"], lx))
        cly = max(-sh["half_h"], min(sh["half_h"], ly))
        return (lx - clx) ** 2 + (ly - cly) ** 2 <= inflate * inflate
    if t == "circle":
        return (px - sh["cx"]) ** 2 + (py - sh["cy"]) ** 2 <= (sh["radius"] + inflate) ** 2
    if t == "polygon":
        pts = [(v["x"], v["y"]) for v in sh["vertices"]]
        # inside check
        inside = False
        n = len(pts)
        j = n - 1
        for i in range(n):
            xi, yi = pts[i]
            xj, yj = pts[j]
            if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
                inside = not inside
            j = i
        if inside:
            return True
        if inflate <= 0.0:
            return False
        # distance to edges
        inf_sq = inflate * inflate
        for i in range(n):
            ax, ay = pts[i]
            bx, by = pts[(i + 1) % n]
            abx, aby = bx - ax, by - ay
            l2 = abx * abx + aby * aby
            u = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / l2))
            qx, qy = ax + abx * u, ay + aby * u
            if (px - qx) ** 2 + (py - qy) ** 2 <= inf_sq:
                return True
        return False
    return False


def rdp_closed(pts: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    """Ramer-Douglas-Peucker simplification for a closed polygon loop."""
    if len(pts) <= 4:
        return pts

    def perp_dist(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        abx, aby = b[0] - a[0], b[1] - a[1]
        l2 = abx * abx + aby * aby
        if l2 < 1e-12:
            return math.hypot(p[0] - a[0], p[1] - a[1])
        return abs(abx * (a[1] - p[1]) - (a[0] - p[0]) * aby) / math.sqrt(l2)

    def rdp_open(seq: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(seq) <= 2:
            return seq
        dmax = -1.0
        idx = 0
        for i in range(1, len(seq) - 1):
            d = perp_dist(seq[i], seq[0], seq[-1])
            if d > dmax:
                dmax = d
                idx = i
        if dmax > eps:
            left = rdp_open(seq[: idx + 1])
            right = rdp_open(seq[idx:])
            return left[:-1] + right
        return [seq[0], seq[-1]]

    # Split closed loop at the two most distant points for rotation invariance
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    i0 = max(range(len(pts)), key=lambda i: (pts[i][0] - cx) ** 2 + (pts[i][1] - cy) ** 2)
    i1 = max(range(len(pts)), key=lambda i: (pts[i][0] - pts[i0][0]) ** 2 + (pts[i][1] - pts[i0][1]) ** 2)
    if i0 > i1:
        i0, i1 = i1, i0
    seg1 = rdp_open(pts[i0 : i1 + 1])
    seg2 = rdp_open(pts[i1:] + pts[: i0 + 1])
    out = seg1[:-1] + seg2[:-1]

    # Remove near-collinear consecutive vertices
    cleaned: list[tuple[float, float]] = []
    m = len(out)
    for i in range(m):
        prev_p = out[(i - 1) % m]
        cur_p = out[i]
        next_p = out[(i + 1) % m]
        if perp_dist(cur_p, prev_p, next_p) > eps * 0.5:
            cleaned.append(cur_p)
    return cleaned if len(cleaned) >= 3 else out


def poly_area(pts: list[tuple[float, float]]) -> float:
    a = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return 0.5 * a


def extract_hazard_polygons(
    bounds: dict[str, float],
    floor_shapes: list[dict[str, Any]],
    hazard_kind: str,
    step: float = 0.08,
) -> list[dict[str, Any]]:
    """Extract clean, simplified hazard polygons for regions inside bounds NOT covered by any Floor collider."""
    min_x, max_x = bounds["min_x"], bounds["max_x"]
    min_y, max_y = bounds["min_y"], bounds["max_y"]

    xs = np.arange(min_x + step * 0.5, max_x, step)
    ys = np.arange(min_y + step * 0.5, max_y, step)
    gx, gy = np.meshgrid(xs, ys)  # shape (ny, nx)

    on_floor = np.zeros(gx.shape, dtype=bool)
    for fsh in floor_shapes:
        on_floor |= mask_from_shape_np(gx, gy, fsh)

    hazard = ~on_floor
    if not np.any(hazard):
        return []

    ny, nx = hazard.shape
    # Pad by 1 False ring around perimeter so marching squares always closes loops cleanly
    padded = np.zeros((ny + 2, nx + 2), dtype=bool)
    padded[1:-1, 1:-1] = hazard

    # Connected components on padded grid (4-connected)
    visited = np.zeros_like(padded, dtype=bool)
    components: list[np.ndarray] = []
    for r in range(1, ny + 1):
        for c in range(1, nx + 1):
            if padded[r, c] and not visited[r, c]:
                comp = np.zeros_like(padded, dtype=bool)
                q = deque([(r, c)])
                visited[r, c] = True
                comp[r, c] = True
                count = 0
                while q:
                    cr, cc = q.popleft()
                    count += 1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if padded[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            comp[nr, nc] = True
                            q.append((nr, nc))
                if count * step * step >= 0.4:  # ignore sub-0.4 pd^2 slivers
                    components.append(comp)

    hazards_out: list[dict[str, Any]] = []
    # Trace exact pixel-boundary contour for each component and simplify via RDP
    for idx, comp in enumerate(components):
        # Collect directed boundary edges in integer grid coords (u, v) where cell (r, c) spans [c-1, c] x [r-1, r]
        # Grid corner (u, v) maps to world: x = min_x + u * step, y = min_y + v * step
        adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
        rs, cs = np.where(comp)
        for r, c in zip(rs.tolist(), cs.tolist()):
            u, v = c - 1, r - 1
            # CCW boundary around solid cell:
            if not comp[r - 1, c]:  # bottom edge: (u, v) -> (u+1, v)
                adj.setdefault((u, v), []).append((u + 1, v))
            if not comp[r, c + 1]:  # right edge: (u+1, v) -> (u+1, v+1)
                adj.setdefault((u + 1, v), []).append((u + 1, v + 1))
            if not comp[r + 1, c]:  # top edge: (u+1, v+1) -> (u, v+1)
                adj.setdefault((u + 1, v + 1), []).append((u, v + 1))
            if not comp[r, c - 1]:  # left edge: (u, v+1) -> (u, v)
                adj.setdefault((u, v + 1), []).append((u, v))

        # Walk outer loop (largest unsigned area)
        used_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        loops: list[list[tuple[float, float]]] = []
        for start, nbrs in adj.items():
            for nxt in nbrs:
                if (start, nxt) in used_edges:
                    continue
                loop = [start]
                cur, prev = nxt, start
                used_edges.add((prev, cur))
                while cur != start:
                    loop.append(cur)
                    cands = [n for n in adj.get(cur, []) if (cur, n) not in used_edges]
                    if not cands:
                        break
                    # Prefer turning right (smallest CW turn) to trace simple loops cleanly at pinch points
                    if len(cands) == 1:
                        chosen = cands[0]
                    else:
                        dx, dy = cur[0] - prev[0], cur[1] - prev[1]
                        # right turn: (dy, -dx), straight: (dx, dy), left: (-dy, dx)
                        pref = [(dy, -dx), (dx, dy), (-dy, dx)]
                        chosen = min(
                            cands,
                            key=lambda n: pref.index((n[0] - cur[0], n[1] - cur[1]))
                            if (n[0] - cur[0], n[1] - cur[1]) in pref
                            else 99,
                        )
                    used_edges.add((cur, chosen))
                    prev, cur = cur, chosen
                wloop = [
                    (
                        max(min_x, min(max_x, min_x + u * step)),
                        max(min_y, min(max_y, min_y + v * step)),
                    )
                    for u, v in loop
                ]
                loops.append(wloop)

        if not loops:
            continue
        outer = max(loops, key=lambda lp: abs(poly_area(lp)))
        simp = rdp_closed(outer, eps=step * 1.45)
        if poly_area(simp) < 0:
            simp = list(reversed(simp))
        if len(simp) >= 3 and abs(poly_area(simp)) >= 0.4:
            # Check if 4-vertex axis-aligned rectangle -> emit clean OBB; else polygon
            xs_s = [p[0] for p in simp]
            ys_s = [p[1] for p in simp]
            rect_area = (max(xs_s) - min(xs_s)) * (max(ys_s) - min(ys_s))
            if len(simp) == 4 and abs(abs(poly_area(simp)) - rect_area) / max(rect_area, 1e-6) < 0.02:
                shape_obj: dict[str, Any] = {
                    "type": "obb",
                    "cx": r4(0.5 * (min(xs_s) + max(xs_s))),
                    "cy": r4(0.5 * (min(ys_s) + max(ys_s))),
                    "half_w": r4(0.5 * (max(xs_s) - min(xs_s))),
                    "half_h": r4(0.5 * (max(ys_s) - min(ys_s))),
                    "angle_rad": 0.0,
                    "tag": f"{hazard_kind}_{idx + 1}",
                }
            else:
                shape_obj = {
                    "type": "polygon",
                    "vertices": [{"x": r4(px), "y": r4(py)} for px, py in simp],
                    "tag": f"{hazard_kind}_{idx + 1}",
                }
            hazards_out.append(
                {
                    "kind": hazard_kind,
                    "shape": shape_obj,
                    "kills_player": True,
                    "blocks_boomerang": False,
                }
            )
    return hazards_out


def shape_bbox(sh: dict[str, Any]) -> tuple[float, float, float, float]:
    t = sh["type"]
    if t == "circle":
        return (sh["cx"] - sh["radius"], sh["cy"] - sh["radius"], sh["cx"] + sh["radius"], sh["cy"] + sh["radius"])
    if t == "obb":
        ca = abs(math.cos(sh["angle_rad"]))
        sa = abs(math.sin(sh["angle_rad"]))
        ex = sh["half_w"] * ca + sh["half_h"] * sa
        ey = sh["half_w"] * sa + sh["half_h"] * ca
        return (sh["cx"] - ex, sh["cy"] - ey, sh["cx"] + ex, sh["cy"] + ey)
    xs = [v["x"] for v in sh["vertices"]]
    ys = [v["y"] for v in sh["vertices"]]
    return (min(xs), min(ys), max(xs), max(ys))


def bbox_intersects(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def sanitize_tag(name: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")
    return s or "stone_wall"


def classify_visual_tag(hierarchy_path: str, touches_edge: bool, arena_id: str) -> str:
    """Classify a Unity collider's full Transform hierarchy path into a clean visual object tag.

    Preserves the `perimeter_` prefix when `touches_edge` is True so `sim_core`
    `is_perimeter` invariants stay identical.
    """
    p = hierarchy_path.lower()
    # 1. Trees & foliage
    if "cherryblossom" in p or "sakura" in p:
        base = "tree_sakura"
    elif "birchtree" in p and "red" in p:
        base = "tree_autumn"
    elif "birchtree" in p or "birchtrunk" in p:
        base = "tree_birch"
    elif "tree_fluffy_yellow" in p:
        base = "tree_yellow"
    elif "tree_fluffy_green" in p:
        base = "tree_green"
    elif "bamboo" in p:
        base = "bamboo"
    elif "shrub" in p or "bush" in p:
        base = "bush"
    # 2. Breakable / decorative props
    elif "wood_crate" in p or "/crates/" in p:
        base = "crate"
    elif "pottery" in p or "grassvase" in p:
        base = "pot"
    elif "stonelantern" in p:
        base = "stone_lantern"
    elif "giantstatue" in p or "plinth_boomerang" in p or "royaltoasterking" in p:
        base = "statue"
    elif "flag" in p or "poleforbunting" in p:
        base = "flag_pole"
    # 3. Architectural stone walls, pillars, garden beds
    elif "royaltempletower" in p:
        base = "stone_pillar"
    elif "gardenbedgrass" in p:
        base = "garden_bed"
    elif (
        "cracked_stonewall" in p
        or "royaltemplewall" in p
        or "royaltemplegate" in p
        or "royaltempleshade" in p
        or "royaltemplegardenbedpiece" in p
        or "terraincolliders/wall" in p
    ):
        base = "stone_wall"
    # 4. Cliffs, plateaus, pinball bumpers & grass-capped rock mesas
    elif "cliff_autumn" in p or "mountains_wall" in p:
        base = "cliff_rim"
    elif "mountain_plateau" in p:
        base = "cliff_rim" if touches_edge else ("bumper" if arena_id == "pinball" else "rock_mesa")
    elif "mountain_cliff_03" in p and arena_id == "pinball":
        base = "cliff_rim" if touches_edge else "bumper"
    elif "mountain_cliff" in p:
        base = "cliff_rim" if (touches_edge and arena_id == "pinball") else "rock_mesa"
    elif "village_rock" in p or "rock_slab" in p or "customrock" in p:
        base = "rock_mesa"
    else:
        base = sanitize_tag(hierarchy_path.split("/")[-1])

    return f"perimeter_{base}" if touches_edge else base


def extract_arena(
    arena_id: str,
    arena_name: str,
    source_scene: str,
    D: float,
    guid_to_script: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    scene_file = RIP_ASSETS / "Scenes" / Path(source_scene).name
    txt = scene_file.read_text(errors="ignore")
    docs = txt.split("--- !u!")

    gos: dict[str, dict[str, Any]] = {}
    tfs: dict[str, dict[str, Any]] = {}
    cols: list[dict[str, Any]] = []
    sc_by_go: dict[str, set[str]] = {}
    lvl: dict[str, Any] = {"spawns": [], "hide_roots": set(), "box_fid": None, "is_cloud": False, "is_falling": False}

    for d in docs[1:]:
        hdr = d.splitlines()[0]
        parts = hdr.split("&")
        if len(parts) < 2:
            continue
        cid, fid = parts[0].strip(), parts[1].split()[0]
        if cid == "1":
            gos[fid] = {
                "name": re.search(r"m_Name:\s*(.*)", d).group(1).strip(),
                "layer": int(re.search(r"m_Layer:\s*(\d+)", d).group(1)),
                "active": re.search(r"m_IsActive:\s*(\d+)", d).group(1) == "1",
                "tag": re.search(r"m_TagString:\s*(.*)", d).group(1).strip(),
            }
        elif cid == "4":
            pos = re.search(r"m_LocalPosition:\s*\{x:\s*([^,]+),\s*y:\s*([^,]+),\s*z:\s*([^}]+)\}", d)
            rot = re.search(r"m_LocalRotation:\s*\{x:\s*([^,]+),\s*y:\s*([^,]+),\s*z:\s*([^,]+),\s*w:\s*([^}]+)\}", d)
            sc = re.search(r"m_LocalScale:\s*\{x:\s*([^,]+),\s*y:\s*([^,]+),\s*z:\s*([^}]+)\}", d)
            tfs[fid] = {
                "go": re.search(r"m_GameObject:\s*\{fileID:\s*(\d+)\}", d).group(1),
                "father": re.search(r"m_Father:\s*\{fileID:\s*(\d+)\}", d).group(1),
                "pos": tuple(float(pos.group(i)) for i in (1, 2, 3)),
                "rot": tuple(float(rot.group(i)) for i in (1, 2, 3, 4)),
                "scale": tuple(float(sc.group(i)) for i in (1, 2, 3)),
            }
        elif cid == "114":
            gm = re.search(r"m_GameObject:\s*\{fileID:\s*(\d+)\}", d)
            sm = re.search(r"m_Script:\s*\{fileID:\s*\d+,\s*guid:\s*([0-9a-f]+)", d)
            if gm and sm and sm.group(1) in guid_to_script:
                sn = guid_to_script[sm.group(1)]
                sc_by_go.setdefault(gm.group(1), set()).add(sn)
                if sn == "Level":
                    bm = re.search(r"box:\s*\{fileID:\s*(\d+)\}", d)
                    if bm:
                        lvl["box_fid"] = bm.group(1)
                    cm = re.search(r"isCloudLevel:\s*(\d+)", d)
                    if cm:
                        lvl["is_cloud"] = cm.group(1) == "1"
                    fm = re.search(r"isFallingApart:\s*(\d+)", d)
                    if fm:
                        lvl["is_falling"] = fm.group(1) == "1"
                    spm = re.search(r"playerSpawnPoints:\n((?:\s+- \{fileID:[^\n]+\n)+)", d)
                    if spm:
                        lvl["spawns"] = re.findall(r"fileID:\s*(\d+)", spm.group(1))
                    hrm = re.search(r"hideAndSeekPropRoots:\n((?:\s+- \{fileID:[^\n]+\n)+)", d)
                    if hrm:
                        lvl["hide_roots"] = set(re.findall(r"fileID:\s*(\d+)", hrm.group(1)))
        elif cid in ("58", "60", "61"):
            gm = re.search(r"m_GameObject:\s*\{fileID:\s*(\d+)\}", d)
            en = re.search(r"m_Enabled:\s*(\d+)", d)
            if not gm or (en and en.group(1) == "0"):
                continue
            c: dict[str, Any] = {"fid": fid, "cls": cid, "go": gm.group(1)}
            off = re.search(r"m_Offset:\s*\{x:\s*([^,]+),\s*y:\s*([^}]+)\}", d)
            c["offset"] = (float(off.group(1)), float(off.group(2))) if off else (0.0, 0.0)
            if cid == "58":
                c["r"] = float(re.search(r"m_Radius:\s*([^\s]+)", d).group(1))
            elif cid == "61":
                sz = re.search(r"m_Size:\s*\{x:\s*([^,]+),\s*y:\s*([^}]+)\}", d)
                c["sz"] = (float(sz.group(1)), float(sz.group(2)))
            elif cid == "60":
                pblock = d.split("m_Paths:")[1]
                c["pts"] = [
                    (float(m.group(1)), float(m.group(2)))
                    for m in re.finditer(r"\{x:\s*([^,]+),\s*y:\s*([^}]+)\}", pblock)
                ]
            cols.append(c)

    # Assert strictly static scene
    all_scene_scripts = {s for ss in sc_by_go.values() for s in ss}
    dyn_found = all_scene_scripts & DYNAMIC_SCRIPTS
    if dyn_found or lvl["is_falling"]:
        raise RuntimeError(f"Scene {source_scene} is NOT static! dynamic={dyn_found}, is_falling={lvl['is_falling']}")

    go2tf = {t["go"]: fid for fid, t in tfs.items()}

    def is_active_in_dm(gfid: str) -> bool:
        tid = go2tf.get(gfid)
        while tid and tid != "0" and tid in tfs:
            g = tfs[tid]["go"]
            if g in lvl["hide_roots"] or not gos.get(g, {}).get("active", True):
                return False
            tid = tfs[tid]["father"]
        return True

    def world_mat(tid: str) -> tuple[float, float, float, float, float, float]:
        """Compose exact 3D 4x4 homogeneous transforms from root to `tid`, then project to XY."""
        chain = []
        cur = tid
        while cur and cur != "0" and cur in tfs:
            chain.append(tfs[cur])
            cur = tfs[cur]["father"]
        M = np.eye(4, dtype=np.float64)
        for t in reversed(chain):
            R = quat_to_mat3(t["rot"])
            S = np.diag(t["scale"])
            L = np.eye(4, dtype=np.float64)
            L[:3, :3] = R @ S
            L[:3, 3] = t["pos"]
            M = M @ L
        return (
            float(M[0, 0]),
            float(M[0, 1]),
            float(M[0, 3]),
            float(M[1, 0]),
            float(M[1, 1]),
            float(M[1, 3]),
        )

    # Extract Level.box to center and unrotate (e.g. LevelPinball has 180 deg box rotation)
    box_col = next(c for c in cols if c["fid"] == lvl["box_fid"])
    bm = world_mat(go2tf[box_col["go"]])
    b_ox, b_oy = box_col["offset"]
    bcx = bm[0] * b_ox + bm[1] * b_oy + bm[2]
    bcy = bm[3] * b_ox + bm[4] * b_oy + bm[5]
    bsx = math.hypot(bm[0], bm[3])
    bsy = math.hypot(bm[1], bm[4])
    box_ang = math.atan2(bm[3], bm[0])
    box_rot_deg = r4(math.degrees(box_ang))
    if box_rot_deg == -180.0:
        box_rot_deg = 180.0
    box_hw_pd = (box_col["sz"][0] * bsx * 0.5) / D
    box_hh_pd = (box_col["sz"][1] * bsy * 0.5) / D

    cos_inv = math.cos(-box_ang)
    sin_inv = math.sin(-box_ang)

    def to_arena_pt(wx: float, wy: float) -> tuple[float, float]:
        dx, dy = wx - bcx, wy - bcy
        rx = dx * cos_inv - dy * sin_inv
        ry = dx * sin_inv + dy * cos_inv
        return (rx / D, ry / D)

    def wrap_pi(a: float) -> float:
        while a > math.pi:
            a -= 2.0 * math.pi
        while a <= -math.pi:
            a += 2.0 * math.pi
        return a

    def col_to_shape(col: dict[str, Any], tag: str | None = None) -> dict[str, Any] | None:
        m = world_mat(go2tf[col["go"]])
        a, b, tx, cc, dd, ty = m
        ox, oy = col["offset"]
        if col["cls"] == "61":
            sx = math.hypot(a, cc)
            sy = math.hypot(b, dd)
            if sx < 1e-4 or sy < 1e-4:
                return None
            ortho = abs(a * b + cc * dd) <= 1e-4 * sx * sy
            if ortho:
                wcx = a * ox + b * oy + tx
                wcy = cc * ox + dd * oy + ty
                cx, cy = to_arena_pt(wcx, wcy)
                hw = (col["sz"][0] * sx * 0.5) / D
                hh = (col["sz"][1] * sy * 0.5) / D
                if hw < 1e-4 or hh < 1e-4:
                    return None
                ang = wrap_pi(math.atan2(cc, a) - box_ang)
                sh: dict[str, Any] = {
                    "type": "obb",
                    "cx": r4(cx),
                    "cy": r4(cy),
                    "half_w": r4(hw),
                    "half_h": r4(hh),
                    "angle_rad": r4(ang),
                }
            else:
                hw_l = col["sz"][0] * 0.5
                hh_l = col["sz"][1] * 0.5
                local_corners = [
                    (-hw_l + ox, -hh_l + oy),
                    (hw_l + ox, -hh_l + oy),
                    (hw_l + ox, hh_l + oy),
                    (-hw_l + ox, hh_l + oy),
                ]
                wpts = [
                    to_arena_pt(a * px + b * py + tx, cc * px + dd * py + ty)
                    for px, py in local_corners
                ]
                if abs(poly_area(wpts)) < 1e-4:
                    return None
                if poly_area(wpts) < 0:
                    wpts.reverse()
                sh = {"type": "polygon", "vertices": [{"x": r4(px), "y": r4(py)} for px, py in wpts]}
            if tag:
                sh["tag"] = tag
            return sh
        if col["cls"] == "58":
            wcx = a * ox + b * oy + tx
            wcy = cc * ox + dd * oy + ty
            cx, cy = to_arena_pt(wcx, wcy)
            sx = math.hypot(a, cc)
            sy = math.hypot(b, dd)
            rad = (col["r"] * max(sx, sy)) / D
            if rad < 1e-4:
                return None
            sh = {"type": "circle", "cx": r4(cx), "cy": r4(cy), "radius": r4(rad)}
            if tag:
                sh["tag"] = tag
            return sh
        if col["cls"] == "60":
            wpts = [
                to_arena_pt(a * (px + ox) + b * (py + oy) + tx, cc * (px + ox) + dd * (py + oy) + ty)
                for px, py in col["pts"]
            ]
            if len(wpts) < 3 or abs(poly_area(wpts)) < 1e-4:
                return None
            if poly_area(wpts) < 0:
                wpts.reverse()
            sh = {"type": "polygon", "vertices": [{"x": r4(px), "y": r4(py)} for px, py in wpts]}
            if tag:
                sh["tag"] = tag
            return sh
        return None

    bounds = {
        "min_x": r4(-box_hw_pd),
        "max_x": r4(box_hw_pd),
        "min_y": r4(-box_hh_pd),
        "max_y": r4(box_hh_pd),
    }
    bounds_box = (bounds["min_x"], bounds["min_y"], bounds["max_x"], bounds["max_y"])
    # Include walls intersecting slightly expanded bounds so perimeter walls are captured
    keep_box = (bounds["min_x"] - 0.2, bounds["min_y"] - 0.2, bounds["max_x"] + 0.2, bounds["max_y"] + 0.2)

    floor_shapes: list[dict[str, Any]] = []
    wet_floor_shapes: list[dict[str, Any]] = []
    solid_walls: list[dict[str, Any]] = []
    breakable_props: list[dict[str, Any]] = []
    seen_wall_idx: dict[tuple, int] = {}
    prop_idx = 0

    def hierarchy_path(gfid: str) -> str:
        parts: list[str] = []
        tid = go2tf.get(gfid)
        while tid and tid != "0" and tid in tfs:
            g_node = gos.get(tfs[tid]["go"], {})
            parts.append(g_node.get("name", ""))
            tid = tfs[tid]["father"]
        return "/".join(reversed(parts))

    for c in cols:
        if c["fid"] == lvl["box_fid"] or not is_active_in_dm(c["go"]):
            continue
        g = gos[c["go"]]
        ly = g["layer"]
        scripts = sc_by_go.get(c["go"], set())
        hpath = hierarchy_path(c["go"])
        is_interactive = g["tag"] == "InteractiveObstacle"
        is_oob = g["tag"] == "OOB"
        if ly == 16:
            sh = col_to_shape(c)
            if sh:
                floor_shapes.append(sh)
        elif ly == 26:
            sh = col_to_shape(c)
            if sh:
                wet_floor_shapes.append(sh)
        elif ly == 8:
            if "DestructableObstacle" in scripts:
                sh = col_to_shape(c)
                if not sh or not bbox_intersects(shape_bbox(sh), bounds_box):
                    continue
                sh["is_interactive"] = is_interactive
                sh["is_oob"] = is_oob
                prop_idx += 1
                hlow = hpath.lower()
                kind = "crate" if "crate" in hlow else ("pot" if ("pottery" in hlow or "vase" in hlow) else sanitize_tag(g["name"]))
                sh["tag"] = kind
                breakable_props.append(
                    {
                        "id": f"{arena_id}_prop_{prop_idx:02d}",
                        "kind": kind,
                        "shape": sh,
                        "blocks_movement": True,
                        "blocks_boomerang": True,
                        "breaks_on": ["slash", "boomerang"],
                    }
                )
            else:
                sh = col_to_shape(c)
                if not sh or not bbox_intersects(shape_bbox(sh), keep_box):
                    continue
                # Tag walls touching/straddling outer bounds as perimeter so DashThroughWalls won't escape
                bb = shape_bbox(sh)
                touches_edge = (
                    bb[0] <= bounds["min_x"] + 0.15
                    or bb[2] >= bounds["max_x"] - 0.15
                    or bb[1] <= bounds["min_y"] + 0.15
                    or bb[3] >= bounds["max_y"] - 0.15
                )
                sh["tag"] = classify_visual_tag(hpath, touches_edge, arena_id)
                sh["is_interactive"] = is_interactive
                sh["is_oob"] = is_oob
                # Deduplicate exact coincident colliders, merging flags if coincident
                if sh["type"] == "polygon":
                    verts = sh["vertices"]
                    mcx = sum(v["x"] for v in verts) / len(verts)
                    mcy = sum(v["y"] for v in verts) / len(verts)
                    sig = (
                        "polygon",
                        round(mcx, 2),
                        round(mcy, 2),
                        len(verts),
                        round(verts[0]["x"], 2),
                        round(verts[0]["y"], 2),
                    )
                else:
                    sig = (
                        sh["type"],
                        round(sh.get("cx", 0.0), 2),
                        round(sh.get("cy", 0.0), 2),
                        round(sh.get("half_w", sh.get("radius", 0.0)), 2),
                        round(sh.get("half_h", 0.0), 2),
                        round(sh.get("angle_rad", 0.0), 2),
                    )
                if sig not in seen_wall_idx:
                    seen_wall_idx[sig] = len(solid_walls)
                    solid_walls.append(sh)
                else:
                    existing = solid_walls[seen_wall_idx[sig]]
                    existing["is_interactive"] = bool(existing.get("is_interactive")) or is_interactive
                    existing["is_oob"] = bool(existing.get("is_oob")) or is_oob

    # Extract exact lethal hazards as complement of Floor colliders inside bounds
    hazard_kind = "cliff" if lvl["is_cloud"] else "water"
    lethal_hazards = extract_hazard_polygons(bounds, floor_shapes, hazard_kind)

    # Extract player spawn points
    player_spawns: list[dict[str, float]] = []
    for stid in lvl["spawns"]:
        if stid in tfs:
            m = world_mat(stid)
            sx, sy = to_arena_pt(m[2], m[5])
            player_spawns.append({"x": r4(sx), "y": r4(sy)})

    # Verify all player spawns are clear of walls & hazards & inside safe bounds
    for i, sp in enumerate(player_spawns):
        px, py = sp["x"], sp["y"]
        assert bounds["min_x"] + 0.5 <= px <= bounds["max_x"] - 0.5, f"{arena_id} spawn {i} OOB x={px}"
        assert bounds["min_y"] + 0.5 <= py <= bounds["max_y"] - 0.5, f"{arena_id} spawn {i} OOB y={py}"
        for w in solid_walls:
            if point_in_shape_scalar(px, py, w, inflate=0.45):
                raise RuntimeError(f"{arena_id} spawn {i} ({px},{py}) overlaps wall {w.get('tag')}")
        for h in lethal_hazards:
            if point_in_shape_scalar(px, py, h["shape"], inflate=0.1):
                raise RuntimeError(f"{arena_id} spawn {i} ({px},{py}) overlaps hazard")

    # Deterministically sample 6-8 clean powerup spawn points matching LevelManager.IsSpawnPointClear
    # (3.0 wu = 1.709 pd clearance from walls, hazards, and arena boundary; >= 4.0 pd apart)
    clearance_pd = 3.0 / D  # 1.7088 pd
    candidates: list[tuple[float, float]] = []
    gx_vals = np.linspace(bounds["min_x"] + clearance_pd, bounds["max_x"] - clearance_pd, 25)
    gy_vals = np.linspace(bounds["min_y"] + clearance_pd, bounds["max_y"] - clearance_pd, 21)
    for py in gy_vals:
        for px in gx_vals:
            fpx, fpy = float(px), float(py)
            if any(point_in_shape_scalar(fpx, fpy, w, inflate=clearance_pd) for w in solid_walls):
                continue
            if any(point_in_shape_scalar(fpx, fpy, h["shape"], inflate=clearance_pd) for h in lethal_hazards):
                continue
            if any(point_in_shape_scalar(fpx, fpy, bp["shape"], inflate=1.1) for bp in breakable_props):
                continue
            candidates.append((fpx, fpy))

    # Farthest-point greedy selection starting near center for balanced symmetric coverage
    powerup_spawns: list[dict[str, float]] = []
    if candidates:
        first = min(candidates, key=lambda p: p[0] * p[0] + p[1] * p[1])
        chosen = [first]
        target_k = 8
        while len(chosen) < target_k:
            best_pt = None
            best_d = -1.0
            for c in candidates:
                md = min(math.hypot(c[0] - ch[0], c[1] - ch[1]) for ch in chosen)
                # also prefer slight separation from player spawns
                sp_d = min(math.hypot(c[0] - sp["x"], c[1] - sp["y"]) for sp in player_spawns)
                score = min(md, sp_d * 1.25)
                if md >= 4.0 and score > best_d:
                    best_d = score
                    best_pt = c
            if best_pt is None:
                break
            chosen.append(best_pt)
        powerup_spawns = [{"x": r4(x), "y": r4(y)} for x, y in chosen]

    arena_doc = {
        "id": arena_id,
        "name": arena_name,
        "source_scene": source_scene,
        "box_center_wu": [r4(bcx), r4(bcy)],
        "box_rot_deg": box_rot_deg,
        "bounds": bounds,
        "solid_walls": solid_walls,
        "breakable_props": breakable_props,
        "lethal_hazards": lethal_hazards,
        "floor_shapes": floor_shapes,
        "wet_floor_shapes": wet_floor_shapes,
        "player_spawns": player_spawns,
        "powerup_spawns": powerup_spawns,
    }
    stats = {
        "size_pd": f"{bounds['max_x'] - bounds['min_x']:.1f}x{bounds['max_y'] - bounds['min_y']:.1f}",
        "box_rot_deg": box_rot_deg,
        "walls": len(solid_walls),
        "interactive_walls": sum(1 for w in solid_walls if w.get("is_interactive")),
        "oob_walls": sum(1 for w in solid_walls if w.get("is_oob")),
        "props": len(breakable_props),
        "floors": len(floor_shapes),
        "wet_floors": len(wet_floor_shapes),
        "hazards": len(lethal_hazards),
        "spawns": len(player_spawns),
        "powerup_spawns": len(powerup_spawns),
    }
    return arena_doc, stats


def main() -> int:
    if not INVENTORY_PATH.exists():
        print(f"ERROR: Missing {INVENTORY_PATH}. Run scripts/extract/inspect_unity_assets.py first.", file=sys.stderr)
        return 1
    if not RIP_ASSETS.exists():
        print(
            f"ERROR: Missing {RIP_ASSETS}. Export raw_game_files/Boomerang Fu_Data via AssetRipper into raw_extracted/rip first.",
            file=sys.stderr,
        )
        return 1

    print("=== Extracting Boomerang Fu Ground-Truth Constants ===")
    constants, D = extract_game_constants()
    constants_out = DATA_DIR / "game_constants.json"
    constants_out.write_text(json.dumps(constants, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {constants_out.relative_to(ROOT)} (D = {D:.4f} wu, unity = {constants['meta']['unity_version']})")

    print("\n=== Extracting 5 Pure Flat Static Arenas ===")
    guid_to_script = load_script_guid_map(RIP_ASSETS)
    ARENAS_DIR.mkdir(parents=True, exist_ok=True)
    for arena_id, arena_name, source_scene in SELECTED_ARENAS:
        doc, stats = extract_arena(arena_id, arena_name, source_scene, D, guid_to_script)
        out_path = ARENAS_DIR / f"{arena_id}.json"
        out_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        print(f"  {str(out_path.relative_to(ROOT)):28s} {stats}")

    print("\nExtraction complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
