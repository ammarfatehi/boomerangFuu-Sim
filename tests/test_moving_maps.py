"""Map details found by replaying recorded rounds of maps with moving parts."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from bfu_sim.env import BoomerangFuEnv
from training.bridge_obs import BridgeObsConverter
from training.live_geometry import rest_pos, wall_center

ARENAS = Path(__file__).resolve().parents[1] / "data" / "arenas"


def _arena(name: str) -> dict:
    return json.loads((ARENAS / f"{name}.json").read_text(encoding="utf-8"))


def _same(x: float, y: float) -> tuple[float, float]:
    return x, y


def test_rest_pos_undoes_a_drifted_floor() -> None:
    arena = {"moving_floors": [{"x": 3.0, "y": -1.0, "rot_deg": 10.0}]}
    # a crate 2 to the right of the floor's centre at rest; the floor has since moved and turned 90 degrees
    item = {"pos": [5.0, 6.0], "floor": 0, "floor_at": [5.0, 4.0, 100.0]}
    assert rest_pos(arena, item, _same) == pytest.approx((5.0, -1.0))


def test_rest_pos_leaves_other_crates_alone() -> None:
    for item in ({"pos": [5.0, 6.0]}, {"pos": [5.0, 6.0], "floor": -1, "floor_at": [0, 0, 0]}):
        assert rest_pos({"moving_floors": []}, item, _same) == (5.0, 6.0)


def _drift_ticks() -> list[dict]:
    """Ticks as an older mod sends them: drift's first floor glides by, a crate it carries breaks later on.
    The crate is reported where it was at tick 0, without the floor it stood on."""
    arena = _arena("drift")
    f, g = arena["moving_floors"]
    crate = arena["breakable_props"][f["props"][0]]["shape"]
    at = lambda t: (f["x"] - 2.0 + 0.01 * t, f["y"] + 1.5)  # noqa: E731
    pos = [crate["cx"] + at(0)[0] - f["x"], crate["cy"] + at(0)[1] - f["y"]]
    return [{"tick": t, "round": 1, "players": [],
             "moving_floors": [{"pos": list(at(t)), "rot_z": f["rot_deg"]}, {"pos": [g["x"], g["y"]], "rot_z": g["rot_deg"]}],
             "broken_props": [{"name": "Crate", "pos": pos}] if t > 90 else []} for t in range(100)]


@pytest.mark.parametrize("first", [0, 40])
def test_broken_crate_on_a_moving_floor_is_found_without_the_mods_help(first: int) -> None:
    arena = _arena("drift")
    want = arena["breakable_props"][arena["moving_floors"][0]["props"][0]]["id"]
    conv = BridgeObsConverter(arena)
    found = []
    for t in _drift_ticks()[first:]:
        found = conv.raycaster.resolve_broken_prop_ids(conv.broken_props(t, coords_in_pd=True), coords_in_pd=True)
        assert found == ([want] if t["tick"] > 90 else [])
    # the next round starts over, with the floor somewhere else
    again = {**_drift_ticks()[0], "round": 2}
    assert conv.broken_props(again, coords_in_pd=True) == []


def test_mist_wall_is_drawn_and_hit_at_its_collider() -> None:
    arena = _arena("mist")
    m = next(m for m in arena["moving_walls"] if "pivot_off" in m)
    assert wall_center(arena, m["mo"], 1.0, 2.0) == pytest.approx((1.0 + m["pivot_off"][0], 2.0 + m["pivot_off"][1]))


def test_wheel_carries_a_standing_player_outwards() -> None:
    drift = {}
    for name in ("wheel", "rooms"):
        env = BoomerangFuEnv(arena_id=name, active_players=2)
        env.reset(seed=1)
        still = np.zeros((6, 5), dtype=np.float32)
        for _ in range(120):
            env.sim.step(still)
        a = env.sim.get_snapshot()["players"][0]
        for _ in range(600):
            env.sim.step(still)
        b = env.sim.get_snapshot()["players"][0]
        drift[name] = math.hypot(b["x"], b["y"]) - math.hypot(a["x"], a["y"])
    assert drift["rooms"] == pytest.approx(0.0, abs=1e-6)
    assert drift["wheel"] > 1e-4


def test_pinball_has_the_trigger_cliff() -> None:
    """The game's casts hit this trigger collider, so it stops discs and players like any wall."""
    assert any(w.get("name") == "Mountain_Cliff_01 (19)" for w in _arena("pinball")["solid_walls"])


MOVING = sorted(p.stem for p in ARENAS.glob("*.json") if json.loads(p.read_text(encoding="utf-8")).get("moving_floors"))


@pytest.mark.parametrize("arena_id", MOVING)
def test_nobody_spawns_beside_a_moving_floor(arena_id):
    """The floors have been moving for a while by GO, and the players with them: whoever does nothing stays on."""
    env = BoomerangFuEnv(arena_id=arena_id, active_players=6, powerups_enabled=False, combat_delay_at_start_s=1.2)
    still = np.zeros(5, dtype=np.float32)
    for seed in range(12):
        for options in ({}, {"spawn_jitter": 1.5}, {"absent_seats": [0, 3, 4, 5]}):
            env.reset(seed=seed, options={"arena_id": arena_id, "active_players": 6, "round_end_delay_s": 1.45, **options})
            absent = options.get("absent_seats", [])
            for _ in range(45):
                env.step({a: still for a in env.agents})
            for p in env.get_snapshot()["players"]:
                assert p["id"] in absent or (p["alive"] and not p["falling"]), (seed, options, p["id"], p["x"], p["y"])
    env.close()
