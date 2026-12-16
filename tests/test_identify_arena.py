"""The bridge's scene name can lie; the arena is identified from round-start spawn positions."""

from __future__ import annotations

from training.bridge_obs import arena_pos_to_unity_wu, identify_arena_from_tick, load_arena_dict


def _spawn_tick(arena_id: str, scene: str, n: int = 2) -> dict:
    a = load_arena_dict(arena_id)
    players = []
    for i, s in enumerate(a["player_spawns"][:n]):
        x, y = arena_pos_to_unity_wu(s["x"], s["y"], a)
        players.append({"slot": i, "state": "Alive", "pos": [x, y]})
    return {"type": "tick", "tick": 0, "scene": scene, "players": players}


def test_hint_kept_when_spawns_fit() -> None:
    assert identify_arena_from_tick(_spawn_tick("rooms", "LevelRooms"), "LevelRooms") == "rooms"


def test_mislabelled_level_is_detected() -> None:
    # seen live: start_match asked for LevelTemple/LevelRooms, the game played the square geometry
    assert identify_arena_from_tick(_spawn_tick("square", "LevelRooms"), "LevelRooms") == "square"
    assert identify_arena_from_tick(_spawn_tick("rooms", "LevelSquare"), "LevelSquare") == "rooms"


def test_mid_round_positions_give_none() -> None:
    t = _spawn_tick("rooms", "LevelRooms")
    for p in t["players"]:
        p["pos"] = [p["pos"][0] * 0.3 + 3.1, p["pos"][1] * 0.3 - 2.7]
    assert identify_arena_from_tick(t, "LevelRooms") is None
