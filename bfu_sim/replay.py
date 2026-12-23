"""Replay JSON v1 serialization, loading, and schema validation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPLAY_SCHEMA_VERSION = 1

VALID_EVENT_TYPES = frozenset(
    {
        "kill",
        "shield_break",
        "parry",
        "clash",
        "disarm",
        "explosion",
        "powerup_pickup",
        "prop_break",
        "dash",
        "slash",
        "throw",
        "recall",
        "orbit_charged",
        "orbit_shield",
        "orbiter_launch",
        "tram_hit",
        "bull_hit",
    }
)

VALID_POWERUP_NAMES = frozenset(
    {
        "shield",
        "caffeinated",
        "extra_boomerang",
        "explosive",
        "dash_through_walls",
    }
)

# A book on the map has no power yet: the game rolls it at pickup (Powerup.GetCollected).
VALID_BOOK_KINDS = VALID_POWERUP_NAMES | {"random", "none"}

VALID_BOOMERANG_STATES = frozenset({"flying", "returning", "dropped"})

REQUIRED_TOP_KEYS = {
    "schema_version",
    "hz",
    "seed",
    "arena_id",
    "arena",
    "frames",
    "winner_id",
    "duration_ticks",
}

REQUIRED_FRAME_KEYS = {
    "tick",
    "zone_radius",
    "players",
    "boomerangs",
    "powerups",
    "broken_prop_ids",
    "events",
}

REQUIRED_PLAYER_KEYS = {
    "id",
    "x",
    "y",
    "vx",
    "vy",
    "facing",
    "alive",
    "dashing",
    "slashing",
    "slash_timer",
    "charging",
    "charge_level",
    "boomerangs_held",
    "shield",
    "powerups",
    "kills",
}

REQUIRED_BOOMERANG_KEYS = {
    "id",
    "owner_id",
    "x",
    "y",
    "vx",
    "vy",
    "spin_angle",
    "state",
    "explosive",
    "returning",
}

REQUIRED_POWERUP_KEYS = {"id", "x", "y", "kind"}

REQUIRED_EVENT_KEYS = {"type", "tick", "killer_id", "victim_id", "cause", "x", "y"}


def build_replay_dict(
    *,
    seed: int,
    arena_id: str,
    arena: dict[str, Any],
    frames: list[dict[str, Any]],
    winner_id: int | None,
    hz: int = 60,
) -> dict[str, Any]:
    """Assemble a Replay JSON v1 payload from recorded frame snapshots."""
    duration_ticks = int(frames[-1]["tick"]) if frames else 0
    return {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "hz": int(hz),
        "seed": int(seed),
        "arena_id": str(arena_id),
        "arena": arena,
        "frames": frames,
        "winner_id": None if winner_id is None else int(winner_id),
        "duration_ticks": duration_ticks,
    }


def save_replay(replay: dict[str, Any], path: str | Path) -> Path:
    """Save a Replay JSON v1 dictionary to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(replay, f, separators=(",", ":"), allow_nan=False)
    return out_path


def load_replay(path: str | Path) -> dict[str, Any]:
    """Load a Replay JSON v1 file from disk."""
    in_path = Path(path)
    with in_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def validate_replay_dict(replay: dict[str, Any]) -> list[str]:
    """Validate a Replay JSON v1 dictionary and return a list of human-readable errors."""
    errors: list[str] = []
    if not isinstance(replay, dict):
        return ["Replay root must be a dict."]

    missing_top = REQUIRED_TOP_KEYS - set(replay.keys())
    if missing_top:
        errors.append(f"Missing top-level keys: {sorted(missing_top)}")
        return errors

    if replay["schema_version"] != REPLAY_SCHEMA_VERSION:
        errors.append(f"Expected schema_version={REPLAY_SCHEMA_VERSION}, got {replay['schema_version']!r}")
    if replay["hz"] != 60:
        errors.append(f"Expected hz=60, got {replay['hz']!r}")
    if not isinstance(replay["seed"], int):
        errors.append(f"seed must be int, got {type(replay['seed']).__name__}")
    if not isinstance(replay["arena_id"], str) or not replay["arena_id"]:
        errors.append("arena_id must be a non-empty string")
    if not isinstance(replay["arena"], dict):
        errors.append("arena must be a dict")
    if replay["winner_id"] is not None and not (isinstance(replay["winner_id"], int) and 0 <= replay["winner_id"] < 6):
        errors.append(f"winner_id must be None or 0..5, got {replay['winner_id']!r}")
    if not isinstance(replay["duration_ticks"], int) or replay["duration_ticks"] < 0:
        errors.append(f"duration_ticks must be non-negative int, got {replay['duration_ticks']!r}")

    frames = replay["frames"]
    if not isinstance(frames, list) or len(frames) == 0:
        errors.append("frames must be a non-empty list")
        return errors

    for fi, frame in enumerate(frames):
        if not isinstance(frame, dict):
            errors.append(f"frames[{fi}] must be a dict")
            break
        missing_f = REQUIRED_FRAME_KEYS - set(frame.keys())
        if missing_f:
            errors.append(f"frames[{fi}] missing keys: {sorted(missing_f)}")
            break
        if not isinstance(frame["tick"], int) or frame["tick"] < 0:
            errors.append(f"frames[{fi}].tick invalid: {frame['tick']!r}")
        if not _is_finite_num(frame["zone_radius"]):
            errors.append(f"frames[{fi}].zone_radius invalid: {frame['zone_radius']!r}")

        players = frame["players"]
        if not isinstance(players, list) or len(players) != 6:
            errors.append(f"frames[{fi}].players must have length 6")
        else:
            for pi, p in enumerate(players):
                missing_p = REQUIRED_PLAYER_KEYS - set(p.keys())
                if missing_p:
                    errors.append(f"frames[{fi}].players[{pi}] missing keys: {sorted(missing_p)}")
                    break
                for num_k in ("x", "y", "vx", "vy", "facing", "slash_timer", "charge_level"):
                    if not _is_finite_num(p[num_k]):
                        errors.append(f"frames[{fi}].players[{pi}].{num_k} not finite: {p[num_k]!r}")
                for pu in p["powerups"]:
                    if pu not in VALID_POWERUP_NAMES:
                        errors.append(f"frames[{fi}].players[{pi}] invalid powerup: {pu!r}")

        for bi, b in enumerate(frame["boomerangs"]):
            missing_b = REQUIRED_BOOMERANG_KEYS - set(b.keys())
            if missing_b:
                errors.append(f"frames[{fi}].boomerangs[{bi}] missing keys: {sorted(missing_b)}")
                break
            if b["state"] not in VALID_BOOMERANG_STATES:
                errors.append(f"frames[{fi}].boomerangs[{bi}].state invalid: {b['state']!r}")
            if "orbit_charged" in b and not isinstance(b["orbit_charged"], bool):
                errors.append(f"frames[{fi}].boomerangs[{bi}].orbit_charged must be bool")
            if "orbit_progress" in b and not _is_finite_num(b["orbit_progress"]):
                errors.append(f"frames[{fi}].boomerangs[{bi}].orbit_progress not finite")

        for ki, bk in enumerate(frame["powerups"]):
            missing_k = REQUIRED_POWERUP_KEYS - set(bk.keys())
            if missing_k:
                errors.append(f"frames[{fi}].powerups[{ki}] missing keys: {sorted(missing_k)}")
                break
            if bk["kind"] not in VALID_BOOK_KINDS:
                errors.append(f"frames[{fi}].powerups[{ki}].kind invalid: {bk['kind']!r}")

        for ei, ev in enumerate(frame["events"]):
            missing_e = REQUIRED_EVENT_KEYS - set(ev.keys())
            if missing_e:
                errors.append(f"frames[{fi}].events[{ei}] missing keys: {sorted(missing_e)}")
                break
            if ev["type"] not in VALID_EVENT_TYPES:
                errors.append(f"frames[{fi}].events[{ei}].type invalid: {ev['type']!r}")

        if len(errors) >= 20:
            break

    return errors
