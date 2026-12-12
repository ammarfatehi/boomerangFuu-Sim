#!/usr/bin/env python3
"""Headless 60 FPS Replay JSON v1 renderer producing MP4 + GIF smoke tests via Pillow & ffmpeg.

Usage examples:
  uv run --no-sync python scripts/render_smoke_test.py --demo --out replays/demo_smoke
  uv run --no-sync python scripts/render_smoke_test.py --replay replays/sample_bot_match.json --out replays/bot_smoke
  uv run --no-sync python scripts/render_smoke_test.py --from-sim --arena rooms --out replays/sim_smoke
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# Character palette matching viewer/src/types.ts
CHARACTERS: list[dict[str, Any]] = [
    {"id": 0, "name": "Avocado", "body": (101, 163, 13), "accent": (217, 249, 157), "outline": (54, 83, 20), "blade": (190, 242, 100)},
    {"id": 1, "name": "Coffee", "body": (146, 64, 14), "accent": (253, 230, 138), "outline": (69, 26, 3), "blade": (251, 191, 36)},
    {"id": 2, "name": "Bacon", "body": (220, 38, 38), "accent": (254, 202, 202), "outline": (127, 29, 29), "blade": (251, 113, 133)},
    {"id": 3, "name": "Donut", "body": (236, 72, 153), "accent": (251, 207, 232), "outline": (131, 24, 67), "blade": (244, 114, 182)},
    {"id": 4, "name": "Sushi", "body": (249, 115, 22), "accent": (255, 237, 213), "outline": (124, 45, 18), "blade": (251, 146, 60)},
    {"id": 5, "name": "Eggplant", "body": (124, 58, 237), "accent": (221, 214, 254), "outline": (59, 7, 100), "blade": (192, 132, 252)},
]

POWERUP_COLORS: dict[str, tuple[tuple[int, int, int], str]] = {
    "shield": ((56, 189, 248), "S"),
    "caffeinated": ((245, 158, 11), "C"),
    "extra_boomerang": ((163, 230, 53), "+1"),
    "explosive": ((249, 115, 22), "E"),
    "dash_through_walls": ((192, 132, 252), "W"),
}


ARENAS_DIR = Path(__file__).resolve().parent.parent / "data" / "arenas"


def discover_default_arena() -> str:
    if ARENAS_DIR.is_dir():
        found = sorted(p.stem for p in ARENAS_DIR.glob("*.json"))
        if "rooms" in found:
            return "rooms"
        if found:
            return found[0]
    return "rooms"


def get_character(pid: int) -> dict[str, Any]:
    return CHARACTERS[pid % len(CHARACTERS)]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Synthetic 6-player demo Replay JSON v1 generator
# ---------------------------------------------------------------------------


def generate_demo_replay(seed: int = 2026, duration_ticks: int = 600) -> dict[str, Any]:
    rng = random.Random(seed)
    hz = 60
    dt = 1.0 / hz

    arena: dict[str, Any] = {
        "id": "demo_bamboo_courtyard",
        "name": "Bamboo Courtyard (Demo)",
        "source_scene": "demo_synthetic_courtyard",
        "bounds": {"min_x": -13.0, "max_x": 13.0, "min_y": -8.5, "max_y": 8.5},
        "solid_walls": [
            {"type": "obb", "cx": -5.5, "cy": 3.4, "half_w": 1.9, "half_h": 0.65, "angle_rad": 0.12, "tag": "wood_wall"},
            {"type": "obb", "cx": 5.5, "cy": -3.4, "half_w": 1.9, "half_h": 0.65, "angle_rad": 0.12, "tag": "wood_wall"},
            {"type": "circle", "cx": -5.4, "cy": -3.4, "radius": 1.15, "tag": "stone_pillar"},
            {"type": "circle", "cx": 5.4, "cy": 3.4, "radius": 1.15, "tag": "stone_pillar"},
            {
                "type": "polygon",
                "tag": "stone_shrine",
                "vertices": [
                    {"x": 0.0, "y": 1.3},
                    {"x": 1.2, "y": 0.45},
                    {"x": 0.75, "y": -1.0},
                    {"x": -0.75, "y": -1.0},
                    {"x": -1.2, "y": 0.45},
                ],
            },
        ],
        "breakable_props": [
            {
                "id": "crate_nw",
                "kind": "wood_crate",
                "shape": {"type": "obb", "cx": -2.4, "cy": 4.9, "half_w": 0.6, "half_h": 0.6, "angle_rad": 0.2},
                "blocks_movement": True,
                "blocks_boomerang": True,
                "breaks_on": ["slash", "boomerang", "dash", "explosion"],
            },
            {
                "id": "crate_se",
                "kind": "wood_crate",
                "shape": {"type": "obb", "cx": 2.4, "cy": -4.9, "half_w": 0.6, "half_h": 0.6, "angle_rad": -0.2},
                "blocks_movement": True,
                "blocks_boomerang": True,
                "breaks_on": ["slash", "boomerang", "dash", "explosion"],
            },
            {
                "id": "bush_w",
                "kind": "bamboo_bush",
                "shape": {"type": "circle", "cx": -8.8, "cy": 0.0, "radius": 0.85},
                "blocks_movement": False,
                "blocks_boomerang": False,
                "breaks_on": ["slash", "boomerang", "explosion"],
            },
            {
                "id": "bush_e",
                "kind": "bamboo_bush",
                "shape": {"type": "circle", "cx": 8.8, "cy": 0.0, "radius": 0.85},
                "blocks_movement": False,
                "blocks_boomerang": False,
                "breaks_on": ["slash", "boomerang", "explosion"],
            },
        ],
        "lethal_hazards": [
            {
                "kind": "water",
                "shape": {"type": "obb", "cx": -11.4, "cy": -6.4, "half_w": 1.5, "half_h": 1.9, "angle_rad": 0.0},
                "kills_player": True,
                "blocks_boomerang": False,
            },
            {
                "kind": "water",
                "shape": {"type": "obb", "cx": 11.4, "cy": 6.4, "half_w": 1.5, "half_h": 1.9, "angle_rad": 0.0},
                "kills_player": True,
                "blocks_boomerang": False,
            },
        ],
        "player_spawns": [
            {"x": -9.5, "y": 5.2},
            {"x": 0.0, "y": 6.2},
            {"x": 9.2, "y": 2.4},
            {"x": 9.5, "y": -5.2},
            {"x": 0.0, "y": -6.2},
            {"x": -9.2, "y": -2.4},
        ],
        "powerup_spawns": [
            {"x": -2.6, "y": 0.0},
            {"x": 2.6, "y": 0.0},
            {"x": 0.0, "y": 3.4},
            {"x": 0.0, "y": -3.4},
        ],
    }

    players: list[dict[str, Any]] = []
    for idx, sp in enumerate(arena["player_spawns"]):
        players.append(
            {
                "id": idx,
                "x": sp["x"],
                "y": sp["y"],
                "vx": 0.0,
                "vy": 0.0,
                "facing": math.atan2(-sp["y"], -sp["x"]),
                "alive": True,
                "dashing": False,
                "slashing": False,
                "slash_timer": 0.0,
                "charging": False,
                "charge_level": 0.0,
                "boomerangs_held": 1,
                "shield": idx == 1,
                "powerups": ["shield"] if idx == 1 else [],
                "kills": 0,
                "_dash_t": 0.0,
                "_dash_cd": 0.4 + idx * 0.2,
                "_slash_cd": 0.5 + idx * 0.15,
                "_charge_ticks": 0,
                "_orbit_a": math.atan2(sp["y"], sp["x"]),
                "_orbit_r": 4.4 + (idx % 3) * 1.4,
                "_orbit_spd": (1 if idx % 2 == 0 else -1) * (0.58 + rng.random() * 0.32),
                "_phase": rng.random() * math.tau,
            }
        )

    boomerangs: list[dict[str, Any]] = []
    books: list[dict[str, Any]] = [
        {"id": 1, "x": -2.6, "y": 0.0, "kind": "explosive"},
        {"id": 2, "x": 2.6, "y": 0.0, "kind": "caffeinated"},
        {"id": 3, "x": 0.0, "y": 3.4, "kind": "extra_boomerang"},
        {"id": 4, "x": 0.0, "y": -3.4, "kind": "dash_through_walls"},
    ]
    broken_props: set[str] = set()
    frames: list[dict[str, Any]] = []
    next_rang_id = 1
    winner_id: int | None = None

    for tick in range(duration_ticks):
        events: list[dict[str, Any]] = []
        alive = [p for p in players if p["alive"]]
        zone_radius = 18.0 if tick < 300 else max(3.0, 16.0 - ((tick - 300) / hz) * 2.4)

        for p in alive:
            nearest = None
            nearest_d = 1e9
            for other in alive:
                if other["id"] == p["id"]:
                    continue
                d = math.hypot(other["x"] - p["x"], other["y"] - p["y"])
                if d < nearest_d:
                    nearest_d = d
                    nearest = other

            p["_orbit_a"] += p["_orbit_spd"] * dt
            desired_r = min(p["_orbit_r"], max(1.8, zone_radius - 2.0))
            tx = math.cos(p["_orbit_a"]) * desired_r * 1.35 + math.sin(tick * 0.03 + p["_phase"]) * 1.3
            ty = math.sin(p["_orbit_a"]) * desired_r * 0.85 + math.cos(tick * 0.025 + p["_phase"]) * 1.0

            for bk in books:
                if math.hypot(bk["x"] - p["x"], bk["y"] - p["y"]) < 3.6 and len(p["powerups"]) < 3:
                    tx, ty = bk["x"], bk["y"]
                    break

            dc = math.hypot(p["x"], p["y"])
            if dc < 2.2:
                tx += (p["x"] / (dc + 1e-4)) * 4.0
                ty += (p["y"] / (dc + 1e-4)) * 4.0

            dx, dy = tx - p["x"], ty - p["y"]
            dlen = math.hypot(dx, dy) + 1e-6
            spd_mult = 1.32 if "caffeinated" in p["powerups"] else 1.0

            if p["_dash_t"] > 0:
                p["_dash_t"] -= dt
                p["dashing"] = p["_dash_t"] > 0
            else:
                p["dashing"] = False
                base_spd = (3.2 if p["charging"] else 5.8) * spd_mult
                p["vx"] += ((dx / dlen) * base_spd - p["vx"]) * min(1.0, dt * 10.0)
                p["vy"] += ((dy / dlen) * base_spd - p["vy"]) * min(1.0, dt * 10.0)

            p["_dash_cd"] = max(0.0, p["_dash_cd"] - dt)
            p["_slash_cd"] = max(0.0, p["_slash_cd"] - dt)

            if nearest is not None:
                p["facing"] = math.atan2(nearest["y"] - p["y"], nearest["x"] - p["x"])

            if p["_dash_cd"] <= 0 and not p["dashing"] and rng.random() < 0.032:
                p["dashing"] = True
                p["_dash_t"] = 0.2
                p["_dash_cd"] = 1.1 if "caffeinated" in p["powerups"] else 1.65
                da = p["facing"] + (rng.random() - 0.5) * 0.85
                p["vx"] = math.cos(da) * 16.5
                p["vy"] = math.sin(da) * 16.5
                events.append({"type": "dash", "tick": tick, "killer_id": p["id"], "victim_id": None, "cause": None, "x": p["x"], "y": p["y"]})

            incoming = next(
                (
                    b
                    for b in boomerangs
                    if b["owner_id"] != p["id"]
                    and math.hypot(b["x"] - p["x"], b["y"] - p["y"]) < 1.9
                    and math.hypot(b["vx"], b["vy"]) > 3.0
                ),
                None,
            )
            if p["_slash_cd"] <= 0 and ((nearest is not None and nearest_d < 2.2) or incoming is not None):
                p["slashing"] = True
                p["slash_timer"] = 0.18
                p["_slash_cd"] = 0.65 if "caffeinated" in p["powerups"] else 0.95
                if incoming is not None:
                    p["facing"] = math.atan2(incoming["y"] - p["y"], incoming["x"] - p["x"])
                    incoming["vx"] = -incoming["vx"] * 1.25
                    incoming["vy"] = -incoming["vy"] * 1.25
                    incoming["owner_id"] = p["id"]
                    incoming["returning"] = False
                    events.append({"type": "parry", "tick": tick, "killer_id": p["id"], "victim_id": None, "cause": "slash", "x": incoming["x"], "y": incoming["y"]})
                events.append({"type": "slash", "tick": tick, "killer_id": p["id"], "victim_id": None, "cause": None, "x": p["x"], "y": p["y"]})
            elif p["slash_timer"] > 0:
                p["slash_timer"] = max(0.0, p["slash_timer"] - dt)
                p["slashing"] = p["slash_timer"] > 0
            else:
                p["slashing"] = False

            if p["boomerangs_held"] > 0 and nearest is not None and not p["dashing"]:
                if not p["charging"] and rng.random() < 0.036:
                    p["charging"] = True
                    p["_charge_ticks"] = 0
                if p["charging"]:
                    p["_charge_ticks"] += 1
                    p["charge_level"] = min(1.0, p["_charge_ticks"] / 26.0)
                    if p["_charge_ticks"] >= 15 + rng.randint(0, 12):
                        p["charging"] = False
                        p["boomerangs_held"] -= 1
                        spd = 12.0 + p["charge_level"] * 10.0
                        aim = p["facing"] + (rng.random() - 0.5) * 0.14
                        boomerangs.append(
                            {
                                "id": next_rang_id,
                                "owner_id": p["id"],
                                "x": p["x"] + math.cos(aim) * 0.75,
                                "y": p["y"] + math.sin(aim) * 0.75,
                                "vx": math.cos(aim) * spd,
                                "vy": math.sin(aim) * spd,
                                "spin_angle": 0.0,
                                "state": "flying",
                                "explosive": "explosive" in p["powerups"],
                                "returning": False,
                                "_age": 0.0,
                            }
                        )
                        next_rang_id += 1
                        p["charge_level"] = 0.0
                        events.append({"type": "throw", "tick": tick, "killer_id": p["id"], "victim_id": None, "cause": None, "x": p["x"], "y": p["y"]})
            else:
                p["charging"] = False
                p["charge_level"] = 0.0

            p["x"] = max(-12.0, min(12.0, p["x"] + p["vx"] * dt))
            p["y"] = max(-7.5, min(7.5, p["y"] + p["vy"] * dt))

            for cx, cy, rad in ((0.0, 0.0, 1.75), (-5.4, -3.4, 1.72), (5.4, 3.4, 1.72)):
                px, py = p["x"] - cx, p["y"] - cy
                dist = math.hypot(px, py)
                if 1e-4 < dist < rad:
                    p["x"] = cx + (px / dist) * rad
                    p["y"] = cy + (py / dist) * rad

            for bi in range(len(books) - 1, -1, -1):
                bk = books[bi]
                if math.hypot(bk["x"] - p["x"], bk["y"] - p["y"]) < 1.15 and len(p["powerups"]) < 3:
                    if bk["kind"] not in p["powerups"]:
                        p["powerups"].append(bk["kind"])
                        if bk["kind"] == "shield":
                            p["shield"] = True
                        if bk["kind"] == "extra_boomerang":
                            p["boomerangs_held"] = min(2, p["boomerangs_held"] + 1)
                    events.append({"type": "powerup_pickup", "tick": tick, "killer_id": p["id"], "victim_id": None, "cause": bk["kind"], "x": bk["x"], "y": bk["y"]})
                    books.pop(bi)

            if p["slashing"] and p["slash_timer"] > 0.11:
                for prop in arena["breakable_props"]:
                    if prop["id"] in broken_props:
                        continue
                    sh = prop["shape"]
                    pcx, pcy = sh.get("cx", 0.0), sh.get("cy", 0.0)
                    if math.hypot(pcx - p["x"], pcy - p["y"]) < 2.2:
                        broken_props.add(prop["id"])
                        events.append({"type": "prop_break", "tick": tick, "killer_id": p["id"], "victim_id": None, "cause": "slash", "x": pcx, "y": pcy})
                for victim in alive:
                    if victim["id"] == p["id"] or not victim["alive"] or victim["dashing"]:
                        continue
                    if math.hypot(victim["x"] - p["x"], victim["y"] - p["y"]) < 1.65:
                        if victim["shield"]:
                            victim["shield"] = False
                            victim["powerups"] = [k for k in victim["powerups"] if k != "shield"]
                            events.append({"type": "shield_break", "tick": tick, "killer_id": p["id"], "victim_id": victim["id"], "cause": "slash", "x": victim["x"], "y": victim["y"]})
                        else:
                            victim["alive"] = False
                            p["kills"] += 1
                            events.append({"type": "kill", "tick": tick, "killer_id": p["id"], "victim_id": victim["id"], "cause": "slash", "x": victim["x"], "y": victim["y"]})

        for bi in range(len(boomerangs) - 1, -1, -1):
            b = boomerangs[bi]
            b["_age"] += dt
            b["spin_angle"] += 24.0 * dt
            owner = players[b["owner_id"]]

            if not b["returning"] and b["_age"] > 0.65 and owner["alive"]:
                b["returning"] = True
                b["state"] = "returning"
                events.append({"type": "recall", "tick": tick, "killer_id": owner["id"], "victim_id": None, "cause": None, "x": b["x"], "y": b["y"]})

            if b["returning"] and owner["alive"]:
                dx, dy = owner["x"] - b["x"], owner["y"] - b["y"]
                d = math.hypot(dx, dy) + 1e-6
                b["vx"] += ((dx / d) * 18.0 - b["vx"]) * min(1.0, dt * 6.0)
                b["vy"] += ((dy / d) * 18.0 - b["vy"]) * min(1.0, dt * 6.0)
                if d < 0.95:
                    cap = 2 if "extra_boomerang" in owner["powerups"] else 1
                    owner["boomerangs_held"] = min(cap, owner["boomerangs_held"] + 1)
                    boomerangs.pop(bi)
                    continue
            else:
                b["vx"] += -b["vy"] * 0.35 * dt
                b["vy"] += b["vx"] * 0.35 * dt
                b["vx"] *= 0.992
                b["vy"] *= 0.992

            b["x"] += b["vx"] * dt
            b["y"] += b["vy"] * dt

            bounced = False
            if b["x"] < -12.6 or b["x"] > 12.6:
                b["vx"] = -b["vx"] * 0.92
                b["x"] = max(-12.6, min(12.6, b["x"]))
                bounced = True
            if b["y"] < -8.1 or b["y"] > 8.1:
                b["vy"] = -b["vy"] * 0.92
                b["y"] = max(-8.1, min(8.1, b["y"]))
                bounced = True

            for prop in arena["breakable_props"]:
                if prop["id"] in broken_props:
                    continue
                sh = prop["shape"]
                pcx, pcy = sh.get("cx", 0.0), sh.get("cy", 0.0)
                if math.hypot(pcx - b["x"], pcy - b["y"]) < 1.05:
                    broken_props.add(prop["id"])
                    events.append({"type": "prop_break", "tick": tick, "killer_id": b["owner_id"], "victim_id": None, "cause": "boomerang", "x": pcx, "y": pcy})

            detonated = False
            if b["explosive"] and (bounced or b["_age"] > 1.15):
                detonated = True
                events.append({"type": "explosion", "tick": tick, "killer_id": b["owner_id"], "victim_id": None, "cause": "explosive", "x": b["x"], "y": b["y"]})
                for victim in players:
                    if not victim["alive"] or victim["id"] == b["owner_id"]:
                        continue
                    if math.hypot(victim["x"] - b["x"], victim["y"] - b["y"]) < 3.1:
                        if victim["shield"]:
                            victim["shield"] = False
                            victim["powerups"] = [k for k in victim["powerups"] if k != "shield"]
                            events.append({"type": "shield_break", "tick": tick, "killer_id": b["owner_id"], "victim_id": victim["id"], "cause": "explosion", "x": victim["x"], "y": victim["y"]})
                        else:
                            victim["alive"] = False
                            owner["kills"] += 1
                            events.append({"type": "kill", "tick": tick, "killer_id": b["owner_id"], "victim_id": victim["id"], "cause": "explosion", "x": victim["x"], "y": victim["y"]})

            if detonated or b["_age"] > 2.4:
                if owner["alive"]:
                    cap = 2 if "extra_boomerang" in owner["powerups"] else 1
                    owner["boomerangs_held"] = min(cap, owner["boomerangs_held"] + 1)
                boomerangs.pop(bi)
                continue

            for victim in players:
                if not victim["alive"] or victim["id"] == b["owner_id"] or victim["dashing"]:
                    continue
                if math.hypot(victim["x"] - b["x"], victim["y"] - b["y"]) < 0.85:
                    if victim["shield"]:
                        victim["shield"] = False
                        victim["powerups"] = [k for k in victim["powerups"] if k != "shield"]
                        b["vx"] *= -0.8
                        b["vy"] *= -0.8
                        events.append({"type": "shield_break", "tick": tick, "killer_id": b["owner_id"], "victim_id": victim["id"], "cause": "boomerang", "x": victim["x"], "y": victim["y"]})
                    else:
                        victim["alive"] = False
                        owner["kills"] += 1
                        events.append({"type": "kill", "tick": tick, "killer_id": b["owner_id"], "victim_id": victim["id"], "cause": "boomerang", "x": victim["x"], "y": victim["y"]})

        for p in players:
            if p["alive"] and math.hypot(p["x"], p["y"]) > zone_radius:
                p["alive"] = False
                events.append({"type": "kill", "tick": tick, "killer_id": None, "victim_id": p["id"], "cause": "sudden_death", "x": p["x"], "y": p["y"]})

        frames.append(
            {
                "tick": tick,
                "zone_radius": round(zone_radius, 3),
                "players": [
                    {
                        "id": p["id"],
                        "x": round(p["x"], 3),
                        "y": round(p["y"], 3),
                        "vx": round(p["vx"], 3),
                        "vy": round(p["vy"], 3),
                        "facing": round(p["facing"], 3),
                        "alive": p["alive"],
                        "dashing": p["dashing"],
                        "slashing": p["slashing"],
                        "slash_timer": round(p["slash_timer"], 3),
                        "charging": p["charging"],
                        "charge_level": round(p["charge_level"], 3),
                        "boomerangs_held": p["boomerangs_held"],
                        "shield": p["shield"],
                        "powerups": list(p["powerups"]),
                        "kills": p["kills"],
                    }
                    for p in players
                ],
                "boomerangs": [
                    {
                        "id": b["id"],
                        "owner_id": b["owner_id"],
                        "x": round(b["x"], 3),
                        "y": round(b["y"], 3),
                        "vx": round(b["vx"], 3),
                        "vy": round(b["vy"], 3),
                        "spin_angle": round(b["spin_angle"], 3),
                        "state": b["state"],
                        "explosive": b["explosive"],
                        "returning": b["returning"],
                    }
                    for b in boomerangs
                ],
                "powerups": [dict(bk) for bk in books],
                "broken_prop_ids": sorted(broken_props),
                "events": events,
            }
        )

        still_alive = [p["id"] for p in players if p["alive"]]
        if len(still_alive) <= 1 and winner_id is None:
            winner_id = still_alive[0] if still_alive else None

    return {
        "schema_version": 1,
        "hz": hz,
        "seed": seed,
        "arena_id": arena["id"],
        "arena": arena,
        "frames": frames,
        "winner_id": winner_id,
        "duration_ticks": len(frames),
    }


def generate_sim_replay(arena_id: str, seed: int, max_ticks: int) -> dict[str, Any]:
    import numpy as np

    from bfu_sim.bots import BoomerangSpammerBot, ChaserBot, RandomBot
    from bfu_sim.env import BoomerangFuEnv

    env = BoomerangFuEnv(arena_id=arena_id, record_replay=True)
    obs, _infos = env.reset(seed=seed)
    bot_classes = [ChaserBot, BoomerangSpammerBot, RandomBot]
    bots = {f"player_{i}": bot_classes[i % len(bot_classes)]() for i in range(6)}
    for b in bots.values():
        if hasattr(b, "reset"):
            b.reset()

    frames: list[dict[str, Any]] = [env.get_snapshot()]
    for _ in range(max_ticks - 1):
        if not env.agents:
            break
        actions = {
            name: np.asarray(bots[name].act(obs[name]), dtype=np.float32)
            for name in env.agents
        }
        obs, _rew, terms, truncs, _info = env.step(actions)
        frames.append(env.get_snapshot())
        if (terms and all(terms.values())) or (truncs and all(truncs.values())):
            break

    last_alive = [p["id"] for p in frames[-1]["players"] if p["alive"]]
    winner_id = last_alive[0] if len(last_alive) == 1 else None
    return {
        "schema_version": 1,
        "hz": 60,
        "seed": seed,
        "arena_id": arena_id,
        "arena": env.get_arena_dict(),
        "frames": frames,
        "winner_id": winner_id,
        "duration_ticks": len(frames),
    }


# ---------------------------------------------------------------------------
# Pillow frame renderer
# ---------------------------------------------------------------------------


@dataclass
class Camera:
    scale: float
    cx: float
    cy: float
    mid_x: float
    mid_y: float

    def w2s(self, wx: float, wy: float) -> tuple[float, float]:
        return (self.cx + (wx - self.mid_x) * self.scale, self.cy - (wy - self.mid_y) * self.scale)


class HeadlessRenderer:
    def __init__(self, width: int, height: int, arena: dict[str, Any]) -> None:
        self.width = width
        self.height = height
        self.arena = arena
        self.font_sm = load_font(13)
        self.font_md = load_font(16)
        self.font_lg = load_font(34)

        b = arena["bounds"]
        aw = max(1.0, float(b["max_x"]) - float(b["min_x"]))
        ah = max(1.0, float(b["max_y"]) - float(b["min_y"]))
        pad_x, pad_top, pad_bot = 30.0, 50.0, 22.0
        scale = min((width - pad_x * 2) / aw, (height - pad_top - pad_bot) / ah)
        self.cam = Camera(
            scale=scale,
            cx=width * 0.5,
            cy=pad_top + (height - pad_top - pad_bot) * 0.5,
            mid_x=(float(b["min_x"]) + float(b["max_x"])) * 0.5,
            mid_y=(float(b["min_y"]) + float(b["max_y"])) * 0.5,
        )

        self.trails: dict[int, deque[tuple[float, float]]] = {}
        self.ghosts: list[dict[str, Any]] = []
        self.shockwaves: list[dict[str, Any]] = []
        self.feed: deque[tuple[str, int]] = deque(maxlen=5)
        self.base_bg = self._render_static_backdrop()

    def _shape_points(self, shape: dict[str, Any]) -> list[tuple[float, float]]:
        stype = shape["type"]
        if stype == "obb":
            cx, cy = self.cam.w2s(shape["cx"], shape["cy"])
            hw = shape["half_w"] * self.cam.scale
            hh = shape["half_h"] * self.cam.scale
            ang = -float(shape["angle_rad"])
            cos_a, sin_a = math.cos(ang), math.sin(ang)
            pts = []
            for lx, ly in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)):
                pts.append((cx + lx * cos_a - ly * sin_a, cy + lx * sin_a + ly * cos_a))
            return pts
        if stype == "polygon":
            return [self.cam.w2s(v["x"], v["y"]) for v in shape["vertices"]]
        return []

    def _draw_shape(
        self,
        draw: ImageDraw.ImageDraw,
        shape: dict[str, Any],
        fill: tuple[int, ...],
        outline: tuple[int, ...] | None = None,
        width: int = 2,
        offset: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        ox, oy = offset
        if shape["type"] == "circle":
            cx, cy = self.cam.w2s(shape["cx"], shape["cy"])
            r = shape["radius"] * self.cam.scale
            draw.ellipse((cx - r + ox, cy - r + oy, cx + r + ox, cy + r + oy), fill=fill, outline=outline, width=width)
        else:
            pts = [(x + ox, y + oy) for x, y in self._shape_points(shape)]
            if len(pts) >= 3:
                draw.polygon(pts, fill=fill, outline=outline)
                if outline and width > 1:
                    draw.line([*pts, pts[0]], fill=outline, width=width, joint="curve")

    def _render_static_backdrop(self) -> Image.Image:
        aid = str(self.arena.get("id", "")).lower()
        if "temple" in aid:
            outer_bg = (101, 139, 151, 255)
            deck_fill = (149, 154, 201, 255)
            rim_fill = (107, 114, 180, 255)
            grid_col = (65, 70, 118, 70)
            is_meadow = False
        elif "toaster" in aid or "pinball" in aid:
            outer_bg = (98, 146, 161, 255)
            deck_fill = (188, 233, 124, 255)
            rim_fill = (125, 135, 207, 255)
            grid_col = (91, 145, 86, 36)
            is_meadow = False
        else:
            outer_bg = (153, 214, 104, 255)
            deck_fill = (188, 233, 124, 255)
            rim_fill = (140, 150, 223, 255)
            grid_col = (91, 145, 86, 32)
            is_meadow = True

        img = Image.new("RGBA", (self.width, self.height), outer_bg)
        draw = ImageDraw.Draw(img, "RGBA")

        if not is_meadow:
            for y in range(0, self.height, 40):
                draw.line([(0, y), (self.width, y)], fill=(240, 253, 250, 24), width=2)

        b = self.arena["bounds"]
        x0, y0 = self.cam.w2s(b["min_x"], b["max_y"])
        x1, y1 = self.cam.w2s(b["max_x"], b["min_y"])

        if not is_meadow:
            draw.rounded_rectangle((x0 - 6, y0 + 8, x1 + 6, y1 + 10), radius=14, fill=(56, 70, 96, 75))
            draw.rounded_rectangle((x0 - 6, y0 - 6, x1 + 6, y1 + 6), radius=13, fill=rim_fill)
        draw.rounded_rectangle((x0, y0, x1, y1), radius=10, fill=deck_fill)

        # Tile grid (adaptive step for large 27-46 pd arenas)
        arena_span = max(b["max_x"] - b["min_x"], b["max_y"] - b["min_y"])
        grid_step = 4 if arena_span >= 34 else 2
        for gx in range(math.ceil(b["min_x"]), int(b["max_x"])):
            if gx % grid_step == 0:
                sx, _ = self.cam.w2s(gx, 0)
                draw.line([(sx, y0 + 2), (sx, y1 - 2)], fill=grid_col, width=1)
        for gy in range(math.ceil(b["min_y"]), int(b["max_y"])):
            if gy % grid_step == 0:
                _, sy = self.cam.w2s(0, gy)
                draw.line([(x0 + 2, sy), (x1 - 2, sy)], fill=grid_col, width=1)

        # Lethal hazards (bright stylized turquoise water with white foam edges)
        for haz in self.arena.get("lethal_hazards", []):
            if haz["kind"] == "water":
                self._draw_shape(draw, haz["shape"], fill=(91, 198, 216, 255), outline=(240, 253, 250, 240), width=3)
            else:
                self._draw_shape(draw, haz["shape"], fill=(59, 72, 107, 255), outline=(124, 133, 196, 255), width=3)

        # Solid walls (periwinkle stone walls, grass-capped rock mesas, bamboo, blossom trees)
        for wall in self.arena.get("solid_walls", []):
            tag = str(wall.get("tag", "")).lower()
            is_mesa = any(k in tag for k in ("rock_mesa", "bumper", "cliff_rim", "garden_bed"))
            if "tree_yellow" in tag or "yellow" in tag:
                fill, edge = (229, 169, 56, 255), (139, 129, 166, 255)
            elif "tree_sakura" in tag or "sakura" in tag:
                fill, edge = (242, 121, 153, 255), (139, 129, 166, 255)
            elif "tree_birch" in tag or "tree_autumn" in tag or "birch" in tag:
                fill, edge = (222, 96, 76, 255), (139, 129, 166, 255)
            elif any(k in tag for k in ("tree_green", "bamboo", "bush", "shrub")):
                fill, edge = (89, 171, 77, 255), (63, 125, 58, 255)
            elif "pole" in tag:
                fill, edge = (139, 111, 92, 255), (92, 70, 56, 255)
            else:
                fill, edge = (140, 150, 223, 255), (95, 104, 178, 255)
            self._draw_shape(draw, wall, fill=(59, 99, 64, 58), offset=(3, 4))
            self._draw_shape(draw, wall, fill=fill, outline=edge, width=2)
            if is_mesa:
                self._draw_shape(draw, wall, fill=(151, 230, 118, 255), outline=(140, 150, 223, 255), width=4)

        return img

    def render_frame(self, frame: dict[str, Any], winner_banner: int | None = None) -> Image.Image:
        img = self.base_bg.copy()
        draw = ImageDraw.Draw(img, "RGBA")
        # Separate RGBA overlay for properly alpha-composited translucent VFX
        fx = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        fx_draw = ImageDraw.Draw(fx, "RGBA")
        tick = int(frame["tick"])
        broken = set(frame.get("broken_prop_ids", []))

        # Ingest events into shockwaves & kill feed
        for ev in frame.get("events", []):
            etype = ev.get("type")
            if etype == "kill":
                vid = ev.get("victim_id")
                kid = ev.get("killer_id")
                vname = get_character(vid)["name"] if vid is not None else "?"
                if kid is not None:
                    kname = get_character(kid)["name"]
                    self.feed.appendleft((f"{kname} KO {vname} ({ev.get('cause') or 'hit'})", tick + 210))
                else:
                    self.feed.appendleft((f"{vname} eliminated ({ev.get('cause') or 'zone'})", tick + 210))
                col = get_character(vid)["body"] if vid is not None else (239, 68, 68)
                self.shockwaves.append({"x": ev["x"], "y": ev["y"], "r": 0.3, "max_r": 2.6, "color": col, "life": 18, "max_life": 18})
            elif etype == "explosion":
                self.feed.appendleft(("BOOM! Explosive detonation", tick + 180))
                self.shockwaves.append({"x": ev["x"], "y": ev["y"], "r": 0.4, "max_r": 3.5, "color": (249, 115, 22), "life": 22, "max_life": 22})
            elif etype == "parry":
                kid = ev.get("killer_id")
                kname = get_character(kid)["name"] if kid is not None else "Player"
                self.feed.appendleft((f"PARRY by {kname}!", tick + 180))
                self.shockwaves.append({"x": ev["x"], "y": ev["y"], "r": 0.2, "max_r": 1.8, "color": (56, 189, 248), "life": 14, "max_life": 14})
            elif etype == "shield_break":
                vid = ev.get("victim_id")
                vname = get_character(vid)["name"] if vid is not None else "Player"
                self.feed.appendleft((f"{vname}'s shield shattered!", tick + 180))
                self.shockwaves.append({"x": ev["x"], "y": ev["y"], "r": 0.4, "max_r": 2.0, "color": (125, 211, 252), "life": 16, "max_life": 16})

        # Intact breakable props (plum-brown crates, terracotta pots, green bushes)
        for prop in self.arena.get("breakable_props", []):
            if prop["id"] in broken:
                continue
            pkind = str(prop["kind"]).lower()
            if "bush" in pkind or "bamboo" in pkind:
                fill, edge = (93, 168, 78, 255), (63, 125, 58, 255)
            elif "pot" in pkind or "vase" in pkind:
                fill, edge = (140, 88, 76, 255), (166, 109, 94, 255)
            else:
                fill, edge = (156, 113, 130, 255), (122, 84, 109, 255)
            self._draw_shape(draw, prop["shape"], fill=(59, 99, 64, 55), offset=(2, 3))
            self._draw_shape(draw, prop["shape"], fill=fill, outline=edge, width=2)

        # Power-up books
        for bk in frame.get("powerups", []):
            sx, sy = self.cam.w2s(bk["x"], bk["y"])
            col, label = POWERUP_COLORS.get(bk["kind"], ((251, 191, 36), "?"))
            r = max(10.0, self.cam.scale * 0.38)
            fx_draw.ellipse((sx - r * 1.4, sy - r * 1.4, sx + r * 1.4, sy + r * 1.4), fill=(*col, 70))
            draw.rounded_rectangle((sx - r * 0.85, sy - r * 0.95, sx + r * 0.85, sy + r * 0.95), radius=4, fill=(30, 41, 59, 255), outline=(*col, 255), width=2)
            draw.text((sx, sy), label, fill=(255, 255, 255, 255), font=self.font_sm, anchor="mm")

        # Update & draw dash ghosts
        for p in frame.get("players", []):
            if p["alive"] and p.get("dashing") and tick % 2 == 0:
                self.ghosts.append({"x": p["x"], "y": p["y"], "id": p["id"], "life": 14, "max_life": 14})
        for g in list(self.ghosts):
            g["life"] -= 1
            if g["life"] <= 0:
                self.ghosts.remove(g)
                continue
            sx, sy = self.cam.w2s(g["x"], g["y"])
            ch = get_character(g["id"])
            alpha = int(120 * (g["life"] / g["max_life"]))
            r = self.cam.scale * 0.48
            fx_draw.ellipse((sx - r, sy - r, sx + r, sy + r), fill=(*ch["accent"], alpha))

        # Update & draw boomerang trails
        active_bids: set[int] = set()
        for b in frame.get("boomerangs", []):
            bid = int(b["id"])
            active_bids.add(bid)
            if math.hypot(b["vx"], b["vy"]) > 1.0:
                dq = self.trails.setdefault(bid, deque(maxlen=14))
                dq.append((b["x"], b["y"]))
                pts = [self.cam.w2s(px, py) for px, py in dq]
                ch = get_character(b["owner_id"])
                col = (251, 146, 60) if b.get("explosive") else ((56, 189, 248) if b.get("returning") else ch["blade"])
                for idx in range(1, len(pts)):
                    frac = idx / len(pts)
                    fx_draw.line([pts[idx - 1], pts[idx]], fill=(*col, int(175 * frac)), width=max(2, int(self.cam.scale * 0.32 * frac)))
        for bid in list(self.trails):
            if bid not in active_bids:
                del self.trails[bid]

        # Composite under-player VFX (auras, ghosts, trails) before drawing characters
        img = Image.alpha_composite(img, fx)
        draw = ImageDraw.Draw(img, "RGBA")
        fx_top = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        fx_top_draw = ImageDraw.Draw(fx_top, "RGBA")

        # Draw players
        for p in frame.get("players", []):
            sx, sy = self.cam.w2s(p["x"], p["y"])
            ch = get_character(p["id"])
            r = self.cam.scale * 0.5
            if not p["alive"]:
                xr = r * 0.55
                fx_top_draw.line([(sx - xr, sy - xr), (sx + xr, sy + xr)], fill=(*ch["body"], 130), width=3)
                fx_top_draw.line([(sx + xr, sy - xr), (sx - xr, sy + xr)], fill=(*ch["body"], 130), width=3)
                continue

            ang_deg = math.degrees(-float(p["facing"]))

            # Slash arc (translucent sweep on fx_top)
            if p.get("slashing"):
                sr = self.cam.scale * 1.45
                fx_top_draw.pieslice((sx - sr, sy - sr, sx + sr, sy + sr), start=ang_deg - 65, end=ang_deg + 65, fill=(*ch["blade"], 115), outline=(255, 255, 255, 235), width=3)

            # Charge ring
            if p.get("charging"):
                cr = r * 1.38
                lvl = max(0.05, min(1.0, float(p.get("charge_level", 0.0))))
                draw.arc((sx - cr, sy - cr, sx + cr, sy + cr), start=-90, end=-90 + 360 * lvl, fill=(250, 204, 21, 240), width=4)

            # Shadow & body
            fx_top_draw.ellipse((sx - r * 0.85, sy + r * 0.45, sx + r * 0.85, sy + r * 1.05), fill=(0, 0, 0, 65))
            draw.ellipse((sx - r, sy - r, sx + r, sy + r), fill=(*ch["body"], 255), outline=(*ch["outline"], 255), width=3)
            # Inner highlight / food accent
            ir = r * 0.58
            draw.ellipse((sx - ir, sy - ir, sx + ir, sy + ir), fill=(*ch["accent"], 255))

            # Directional eyes
            fx_dir, fy_dir = math.cos(-p["facing"]), math.sin(-p["facing"])
            px, py = -fy_dir, fx_dir
            er = max(2.2, r * 0.18)
            for side in (-1, 1):
                ex = sx + fx_dir * r * 0.36 + px * r * 0.28 * side
                ey = sy + fy_dir * r * 0.36 + py * r * 0.28 * side
                draw.ellipse((ex - er, ey - er, ex + er, ey + er), fill=(255, 255, 255, 255))
                draw.ellipse((ex + fx_dir * er * 0.3 - er * 0.5, ey + fy_dir * er * 0.3 - er * 0.5, ex + fx_dir * er * 0.3 + er * 0.5, ey + fy_dir * er * 0.3 + er * 0.5), fill=(15, 23, 42, 255))

            # Translucent shield bubble on fx_top so character stays crisp inside!
            if p.get("shield"):
                sh_r = r * 1.36
                fx_top_draw.ellipse((sx - sh_r, sy - sh_r, sx + sh_r, sy + sh_r), fill=(56, 189, 248, 62), outline=(125, 211, 252, 235), width=3)

            draw.text((sx, sy + r + 9), f"P{p['id']}", fill=(255, 255, 255, 230), font=self.font_sm, anchor="mm")

        # Draw boomerangs
        for b in frame.get("boomerangs", []):
            sx, sy = self.cam.w2s(b["x"], b["y"])
            ch = get_character(b["owner_id"])
            br = max(6.0, self.cam.scale * 0.41)
            st = str(b.get("state", "")).lower()
            speed = math.hypot(b["vx"], b["vy"])
            is_dropped = st in ("dropped", "grounded") or (st not in ("returning", "retrieving") and speed < 0.8)
            is_returning = bool(b.get("returning")) or st in ("returning", "retrieving")

            if is_dropped and not b.get("explosive"):
                fx_top_draw.ellipse((sx - br * 1.25, sy - br * 1.25, sx + br * 1.25, sy + br * 1.25), fill=(15, 23, 42, 60), outline=(*ch["accent"], 190), width=2)
            if b.get("explosive"):
                fx_top_draw.ellipse((sx - br * 1.6, sy - br * 1.6, sx + br * 1.6, sy + br * 1.6), fill=(249, 115, 22, 80), outline=(239, 68, 68, 240), width=2)
            elif is_returning:
                fx_top_draw.ellipse((sx - br * 1.3, sy - br * 1.3, sx + br * 1.3, sy + br * 1.3), outline=(56, 189, 248, 220), width=2)

            ang = -float(b["spin_angle"])
            c, s = math.cos(ang), math.sin(ang)
            scale_r = br * (0.85 if is_dropped else 1.05)
            local_pts = [(-scale_r * 0.9, -scale_r * 0.35), (scale_r * 0.25, -scale_r * 0.65), (scale_r * 0.9, scale_r * 0.45), (scale_r * 0.1, -scale_r * 0.1)]
            world_pts = [(sx + lx * c - ly * s, sy + lx * s + ly * c) for lx, ly in local_pts]
            bcol = (249, 115, 22, 255) if b.get("explosive") else (*ch["blade"], 255)
            draw.polygon(world_pts, fill=bcol, outline=(15, 23, 42, 255))

        # Shockwaves
        for sw in list(self.shockwaves):
            sw["life"] -= 1
            if sw["life"] <= 0:
                self.shockwaves.remove(sw)
                continue
            prog = 1.0 - sw["life"] / sw["max_life"]
            rad = sw["max_r"] * (1.0 - (1.0 - prog) ** 3) * self.cam.scale
            sx, sy = self.cam.w2s(sw["x"], sw["y"])
            alpha = int(230 * (sw["life"] / sw["max_life"]))
            fx_top_draw.ellipse((sx - rad, sy - rad, sx + rad, sy + rad), outline=(*sw["color"], alpha), width=4)

        img = Image.alpha_composite(img, fx_top)
        draw = ImageDraw.Draw(img, "RGBA")

        # Sudden-death shrinking zone ring
        zr = float(frame.get("zone_radius", 99.0))
        b = self.arena["bounds"]
        half_diag = math.hypot(b["max_x"] - b["min_x"], b["max_y"] - b["min_y"]) * 0.5
        sudden_death_active = zr < half_diag + 0.5
        if sudden_death_active:
            zx, zy = self.cam.w2s(0.0, 0.0)
            rz = max(1.0, zr * self.cam.scale)
            zone_mask = Image.new("RGBA", (self.width, self.height), (220, 38, 38, 62))
            zdraw = ImageDraw.Draw(zone_mask, "RGBA")
            zdraw.ellipse((zx - rz, zy - rz, zx + rz, zy + rz), fill=(0, 0, 0, 0))
            img = Image.alpha_composite(img, zone_mask)
            draw = ImageDraw.Draw(img, "RGBA")
            draw.ellipse((zx - rz, zy - rz, zx + rz, zy + rz), outline=(239, 68, 68, 240), width=4)

        # Top HUD bar
        draw.rectangle((0, 0, self.width, 40), fill=(17, 24, 39, 225))
        alive_count = sum(1 for p in frame.get("players", []) if p["alive"])
        sec = tick / 60.0
        hud_left = f"BOOMERANG FU  |  {self.arena['name']}  |  {sec:05.2f}s  |  Alive: {alive_count}/6"
        draw.text((16, 20), hud_left, fill=(241, 245, 249, 255), font=self.font_md, anchor="lm")
        if sudden_death_active:
            draw.rounded_rectangle((self.width - 170, 8, self.width - 14, 32), radius=8, fill=(220, 38, 38, 235))
            draw.text((self.width - 92, 20), "SUDDEN DEATH", fill=(255, 255, 255, 255), font=self.font_sm, anchor="mm")

        # Kill feed overlay
        fy = 52
        for text, expires in list(self.feed):
            if tick > expires:
                continue
            tw = len(text) * 7 + 22
            draw.rounded_rectangle((self.width - tw - 14, fy, self.width - 14, fy + 24), radius=6, fill=(15, 23, 42, 210), outline=(71, 85, 105, 180))
            draw.text((self.width - 24, fy + 12), text, fill=(248, 250, 252, 255), font=self.font_sm, anchor="rm")
            fy += 28

        # Winner banner on final frames
        if winner_banner is not None:
            ch = get_character(winner_banner)
            draw.rounded_rectangle((self.width // 2 - 210, self.height // 2 - 52, self.width // 2 + 210, self.height // 2 + 52), radius=14, fill=(15, 23, 42, 228), outline=(*ch["accent"], 255), width=3)
            draw.text((self.width // 2, self.height // 2 - 10), f"{ch['name'].upper()} WINS!", fill=(*ch["accent"], 255), font=self.font_lg, anchor="mm")
            draw.text((self.width // 2, self.height // 2 + 26), "Boomerang Fu Smoke Test", fill=(203, 213, 225, 255), font=self.font_md, anchor="mm")

        return img.convert("RGB")


# ---------------------------------------------------------------------------
# Encoding pipeline (Pillow -> ffmpeg MP4 + GIF)
# ---------------------------------------------------------------------------


def render_replay_to_media(
    replay: dict[str, Any],
    out_prefix: Path,
    width: int,
    height: int,
    duration_s: float,
    preview_png: Path | None = None,
) -> tuple[Path, Path]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found in PATH. Install via `brew install ffmpeg`.")

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    mp4_path = out_prefix.with_suffix(".mp4")
    gif_path = out_prefix.with_suffix(".gif")

    hz = int(replay.get("hz", 60))
    target_frames = max(1, round(duration_s * hz))
    frames = replay["frames"]
    if not frames:
        raise ValueError("Replay contains zero frames.")

    renderer = HeadlessRenderer(width, height, replay["arena"])

    # Pick an action-packed frame for optional preview PNG
    preview_idx = min(len(frames) - 1, max(1, target_frames // 2))
    for idx, f in enumerate(frames[:target_frames]):
        if any(e.get("type") in ("kill", "explosion", "parry") for e in f.get("events", [])) and idx > 45:
            preview_idx = idx
            break

    cmd_mp4 = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(hz),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]

    proc = subprocess.Popen(cmd_mp4, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(target_frames):
            frame = frames[min(i, len(frames) - 1)]
            show_winner = replay.get("winner_id") if i >= len(frames) - 45 else None
            rgb_img = renderer.render_frame(frame, winner_banner=show_winner)
            if preview_png is not None and i == preview_idx:
                preview_png.parent.mkdir(parents=True, exist_ok=True)
                rgb_img.save(preview_png)
            proc.stdin.write(rgb_img.tobytes())
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg MP4 encoding failed with exit code {ret}")

    # Generate clean, compact 24 FPS GIF using two-pass palette filter
    gif_w = min(width, 640)
    cmd_gif = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(mp4_path),
        "-vf",
        f"fps=24,scale={gif_w}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
        "-loop",
        "0",
        str(gif_path),
    ]
    subprocess.run(cmd_gif, check=True)
    return mp4_path, gif_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Boomerang Fu Replay JSON v1 to 60 FPS MP4 + GIF")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--replay", type=Path, help="Path to Replay JSON v1 file")
    src.add_argument("--demo", action="store_true", help="Generate and render built-in 6-player synthetic demo")
    src.add_argument("--from-sim", action="store_true", help="Run a live 6-bot match in bfu_sim and render it")

    parser.add_argument("--arena", default=discover_default_arena(), help="Arena ID when using --from-sim (default: auto-discovered, preferring rooms)")
    parser.add_argument("--seed", type=int, default=2026, help="PRNG seed for --demo or --from-sim")
    parser.add_argument("--duration", type=float, default=10.0, help="Output clip duration in seconds (default: 10.0)")
    parser.add_argument("--width", type=int, default=960, help="Video width in pixels (default: 960)")
    parser.add_argument("--height", type=int, default=600, help="Video height in pixels (default: 600)")
    parser.add_argument("--out", type=Path, required=True, help="Output path prefix (writes <out>.mp4 and <out>.gif)")
    parser.add_argument("--preview-png", type=Path, default=None, help="Optional PNG path to save a highlight preview frame")
    args = parser.parse_args()

    max_ticks = max(60, round(args.duration * 60))
    if args.demo:
        replay = generate_demo_replay(seed=args.seed, duration_ticks=max_ticks)
    elif args.from_sim:
        replay = generate_sim_replay(arena_id=args.arena, seed=args.seed, max_ticks=max_ticks)
    else:
        replay = json.loads(args.replay.read_text(encoding="utf-8"))

    mp4_path, gif_path = render_replay_to_media(
        replay=replay,
        out_prefix=args.out,
        width=args.width,
        height=args.height,
        duration_s=args.duration,
        preview_png=args.preview_png,
    )
    print(f"Rendered MP4: {mp4_path} ({mp4_path.stat().st_size:,} bytes)")
    print(f"Rendered GIF: {gif_path} ({gif_path.stat().st_size:,} bytes)")
    if args.preview_png and args.preview_png.is_file():
        print(f"Saved preview PNG: {args.preview_png} ({args.preview_png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
