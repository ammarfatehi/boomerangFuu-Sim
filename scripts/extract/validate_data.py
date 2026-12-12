#!/usr/bin/env python3
"""Phase 1 exit-gate validator for data/game_constants.json and data/arenas/*.json."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SCHEMA_DIR = DATA_DIR / "schemas"


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_against_schema(doc: dict, schema_path: Path, label: str) -> list[str]:
    schema = load_json(schema_path)
    validator = Draft202012Validator(schema)
    errors = []
    for err in sorted(validator.iter_errors(doc), key=lambda e: list(e.path)):
        loc = ".".join(str(p) for p in err.path) or "<root>"
        errors.append(f"[{label}] {loc}: {err.message}")
    return errors


def _point_in_shape(px: float, py: float, sh: dict) -> bool:
    t = sh["type"]
    if t == "obb":
        dx = px - sh["cx"]
        dy = py - sh["cy"]
        ca = math.cos(-sh["angle_rad"])
        sa = math.sin(-sh["angle_rad"])
        lx = dx * ca - dy * sa
        ly = dx * sa + dy * ca
        return abs(lx) <= sh["half_w"] and abs(ly) <= sh["half_h"]
    if t == "circle":
        return (px - sh["cx"]) ** 2 + (py - sh["cy"]) ** 2 <= sh["radius"] ** 2
    if t == "polygon":
        pts = [(v["x"], v["y"]) for v in sh["vertices"]]
        inside = False
        n = len(pts)
        j = n - 1
        for i in range(n):
            xi, yi = pts[i]
            xj, yj = pts[j]
            if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
                inside = not inside
            j = i
        return inside
    return False


def check_arena_semantics(arena: dict, constants: dict | None, label: str) -> list[str]:
    errors: list[str] = []
    b = arena["bounds"]
    if b["max_x"] <= b["min_x"] or b["max_y"] <= b["min_y"]:
        errors.append(f"[{label}] Invalid bounds: {b}")

    player_r = constants["movement"]["player_radius"] if constants else 0.5
    spawns = arena["player_spawns"]
    floor_shapes = arena.get("floor_shapes") or []
    for i, sp in enumerate(spawns):
        x, y = sp["x"], sp["y"]
        if not (b["min_x"] + player_r <= x <= b["max_x"] - player_r and b["min_y"] + player_r <= y <= b["max_y"] - player_r):
            errors.append(f"[{label}] player_spawns[{i}] ({x}, {y}) is outside safe arena bounds.")
        if floor_shapes and not any(_point_in_shape(x, y, fsh) for fsh in floor_shapes):
            errors.append(f"[{label}] player_spawns[{i}] ({x}, {y}) is not on any floor_shapes polygon.")
        for j in range(i + 1, len(spawns)):
            dx = x - spawns[j]["x"]
            dy = y - spawns[j]["y"]
            if math.hypot(dx, dy) < 2.0 * player_r:
                errors.append(f"[{label}] player_spawns[{i}] and [{j}] overlap (dist < player diameter).")

    return errors


def main() -> int:
    all_errors: list[str] = []

    constants_path = DATA_DIR / "game_constants.json"
    constants_schema = SCHEMA_DIR / "game_constants.schema.json"
    arena_schema = SCHEMA_DIR / "arena.schema.json"

    constants = None
    if not constants_path.exists():
        all_errors.append(f"Missing required file: {constants_path.relative_to(ROOT)}")
    else:
        constants = load_json(constants_path)
        all_errors.extend(validate_against_schema(constants, constants_schema, "game_constants.json"))

    arena_files = sorted((DATA_DIR / "arenas").glob("*.json"))
    if len(arena_files) < 3:
        all_errors.append(f"Expected at least 3 static arena JSON files in data/arenas/, found {len(arena_files)}.")

    for arena_path in arena_files:
        arena = load_json(arena_path)
        label = f"arenas/{arena_path.name}"
        all_errors.extend(validate_against_schema(arena, arena_schema, label))
        if not all_errors:
            all_errors.extend(check_arena_semantics(arena, constants, label))

    notes_path = DATA_DIR / "EXTRACTION_NOTES.md"
    if not notes_path.exists():
        all_errors.append(f"Missing required file: {notes_path.relative_to(ROOT)}")

    if all_errors:
        print("VALIDATION FAILED:")
        for e in all_errors:
            print(f"  - {e}")
        return 1

    print(f"VALIDATION PASSED: game_constants.json + {len(arena_files)} arenas + EXTRACTION_NOTES.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
