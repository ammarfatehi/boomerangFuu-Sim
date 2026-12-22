"""Map details found by replaying recorded rounds of maps with moving parts."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from bfu_sim.env import BoomerangFuEnv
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
