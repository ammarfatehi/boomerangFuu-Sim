"""Decoy, Disguise, and books against moving parts. The decoy's exact motion is checked against recordings (recorder/validate/maze_parity.py)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from bfu_sim.env import BoomerangFuEnv

ACT = tuple[float, float, float, float, float]
STILL: ACT = (0.0, 0.0, 0.0, 0.0, 0.0)


def _sim(arena: str = "rooms", players: int = 3, seed: int = 3):
    env = BoomerangFuEnv(arena_id=arena, active_players=players)
    env.reset(seed=seed)
    return env.sim


def _step(sim, act: dict[int, ACT] | None = None) -> dict:
    a = np.zeros((6, 5), dtype=np.float32)
    for i, v in (act or {}).items():
        a[i] = v
    sim.step(a)
    return sim.get_snapshot()


def _with_decoy(sim) -> dict:
    assert sim.debug_grant_powerup(0, "Decoy")
    snap = _step(sim, {0: (1.0, 0.0, 0.0, 1.0, 0.0)})
    assert snap["players"][0]["dashing"]
    return snap


def test_first_dash_leaves_one_decoy_that_runs_off() -> None:
    sim = _sim()
    d0 = _with_decoy(sim)["decoys"][0]
    assert d0["owner_id"] == 0
    snap = _step(sim)
    assert snap["decoys"][0]["dashing"], "the decoy dashes on its second tick"
    for _ in range(60):
        snap = _step(sim)
    d1 = snap["decoys"][0]
    assert math.dist((d0["x"], d0["y"]), (d1["x"], d1["y"])) > 1.0
    snap = _step(sim, {0: (1.0, 0.0, 0.0, 1.0, 0.0)})
    assert len(snap["decoys"]) == 1, "one per round"


def test_no_power_no_decoy() -> None:
    sim = _sim()
    assert "decoys" not in _step(sim, {0: (1.0, 0.0, 0.0, 1.0, 0.0)})


def test_a_swing_ends_it_and_its_owner_keeps_playing() -> None:
    sim = _sim()
    _with_decoy(sim)
    for _ in range(30):
        snap = _step(sim)
    d = snap["decoys"][0]
    sim.debug_set_decoy(0, True, False, {"x": d["x"], "y": d["y"], "prev_x": d["x"], "prev_y": d["y"]})
    sim.debug_set_player_pose(1, d["x"] - 1.2, d["y"], 0.0)
    deaths = 0
    for k in range(12):
        snap = _step(sim, {1: (1.0, 0.0, 0.0, 0.0, 1.0 if k == 0 else 0.0)})
        deaths += sum(e["type"] == "kill" for e in snap["events"])
    assert "decoys" not in snap
    assert deaths == 0 and snap["players"][0]["alive"]


def test_it_vanishes_a_third_of_a_second_after_its_owner() -> None:
    sim = _sim(players=4)
    _with_decoy(sim)
    for _ in range(20):
        _step(sim)
    sim.debug_set_player_fields(0, {"alive": False})
    left = 0
    while "decoys" in _step(sim):
        left += 1
    assert left == 20


@pytest.mark.parametrize("arena", ["rooms", "bridges", "circle_maze", "bamboo_grove"])
def test_free_running_decoys_keep_the_sim_sound(arena: str) -> None:
    rng = np.random.default_rng(5)
    lives = []
    for seed in range(8):
        sim = _sim(arena, players=6, seed=seed)
        for i in range(6):
            sim.debug_grant_powerup(i, "Decoy")
        n = 0
        for _ in range(400):
            a = np.zeros((6, 5), dtype=np.float32)
            a[:, :2] = rng.uniform(-1, 1, (6, 2))
            a[:, 2:] = rng.random((6, 3)) < (0.3, 0.05, 0.05)
            sim.step(a)
            sim.check_invariants()
            for d in sim.get_snapshot().get("decoys", []):
                assert all(math.isfinite(d[k]) for k in ("x", "y", "vx", "vy", "facing"))
                n += 1
            if sim.done:
                break
        lives.append(n)
    assert sum(lives) > 100


def test_disguise_when_standing_still() -> None:
    sim = _sim()
    assert sim.debug_grant_powerup(0, "Disguise")
    on = [_step(sim)["players"][0]["disguised"] for _ in range(20)]
    assert not on[5] and on[-1]
    assert 11 <= on.index(True) <= 13  # 0.2 s
    assert not _step(sim, {0: (0.0, 0.0, 1.0, 0.0, 0.0)})["players"][0]["disguised"], "aiming drops it"


def test_a_spinner_breaks_a_book_in_its_way() -> None:
    sim = _sim("whisk")
    r = _step(sim)["rotators"][0]
    pts = [(r["x"] + 2.0 * math.cos(a), r["y"] + 2.0 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 16)]
    broken = 0
    for x, y in pts:
        sim.debug_place_book(x, y)
        for _ in range(300):
            if not any(b["id"] == 999 for b in _step(sim)["powerups"]):
                broken += 1
                break
    assert broken == len(pts)


def test_a_book_rides_a_moving_floor() -> None:
    sim = _sim("tracks")
    f0 = _step(sim)["moving_floors"][0]
    sim.debug_place_book(f0["x"] + 1.0, f0["y"])
    for _ in range(3):
        snap = _step(sim)
    gap = lambda s: math.dist((s["powerups"][0]["x"], s["powerups"][0]["y"]), (s["moving_floors"][0]["x"], s["moving_floors"][0]["y"]))  # noqa: E731
    g0, at0 = gap(snap), (snap["powerups"][0]["x"], snap["powerups"][0]["y"])
    for _ in range(200):
        snap = _step(sim)
    assert abs(gap(snap) - g0) < 1e-3
    assert math.dist(at0, (snap["powerups"][0]["x"], snap["powerups"][0]["y"])) > 0.05
