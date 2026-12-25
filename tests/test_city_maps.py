"""Moving parts of the DLC maps: floors that drop away and come back, manholes, trams, the bull, switched rafts.
Their exact motion is checked against recordings of the game (recorder/validate/maze_parity.py)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from bfu_sim.env import BoomerangFuEnv

ARENAS = Path(__file__).resolve().parents[1] / "data" / "arenas"
IDLE, WARNING, FALLING, GONE, RISING = range(5)


def _arena(name: str) -> dict:
    return json.loads((ARENAS / f"{name}.json").read_text(encoding="utf-8"))


def _with(key: str) -> list[str]:
    return sorted(p.stem for p in ARENAS.glob("*.json") if json.loads(p.read_text(encoding="utf-8")).get(key))


def _sim(arena: str, players: int = 2, seed: int = 3):
    env = BoomerangFuEnv(arena_id=arena, active_players=players)
    env.reset(seed=seed)
    return env.sim


def _step(sim, act: dict[int, tuple] | None = None) -> dict:
    a = np.zeros((6, 5), dtype=np.float32)
    for i, v in (act or {}).items():
        a[i] = v
    sim.step(a)
    return sim.get_snapshot()


def _middle(shape: dict) -> tuple[float, float]:
    if "cx" in shape:
        return shape["cx"], shape["cy"]
    v = shape["vertices"]
    return sum(p["x"] for p in v) / len(v), sum(p["y"] for p in v) / len(v)


def _started(sim) -> dict:
    """Past the count-in."""
    for _ in range(400):
        snap = _step(sim)
        if not any(p.get("spawning") for p in snap["players"][:2]):
            return snap
    raise AssertionError("the round never started")


def _lone_trap(arena: dict) -> int:
    """A tile whose middle lies on no floor that stays."""
    from shapely.geometry import Point, Polygon

    traps = {t["floor"] for t in arena["trap_floors"]}
    firm = [Polygon([(p["x"], p["y"]) for p in s["vertices"]]) for i, s in enumerate(arena["floor_shapes"]) if i not in traps and "vertices" in s]
    for i, t in enumerate(arena["trap_floors"]):
        at = Point(_middle(arena["floor_shapes"][t["floor"]]))
        if all(f.distance(at) > 1.0 for f in firm):
            return i
    raise AssertionError("no such tile")


def test_a_tile_warns_drops_and_comes_back() -> None:
    pytest.importorskip("shapely")
    arena = _arena("trap")
    t = _lone_trap(arena)
    sim = _sim("trap")
    snap = _started(sim)
    assert all(ph == IDLE for ph, _ in snap["trap_floors"]) or snap["trap_floors"][t][0] == IDLE
    x, y = _middle(arena["floor_shapes"][arena["trap_floors"][t]["floor"]])
    sim.debug_set_player_pose(0, x, y, 0.0)
    seen: list[tuple[int, int]] = []
    fell = None
    for n in range(1200):
        snap = _step(sim)
        ph = snap["trap_floors"][t][0]
        if not seen or seen[-1][0] != ph:
            seen.append((ph, n))
        if fell is None and snap["players"][0].get("falling"):
            fell = n
        if len(seen) > 1 and ph == IDLE:
            break
    phases = [p for p, _ in seen]
    phases = phases[phases.index(WARNING):]
    assert phases == [WARNING, FALLING, GONE, RISING, IDLE]
    at = dict(seen[::-1])
    tick = 0.02
    assert (at[FALLING] - at[WARNING]) * tick == pytest.approx(2.5, abs=0.06)
    assert (at[GONE] - at[FALLING]) * tick == pytest.approx(1.0, abs=0.06)
    assert (at[RISING] - at[GONE]) * tick == pytest.approx(4.0, abs=0.06)
    assert fell is not None and 0 <= fell - at[FALLING] <= 10, "whoever still stands there falls with it"


@pytest.mark.parametrize("name", _with("manholes"))
def test_a_manhole_sends_you_out_of_another(name: str) -> None:
    holes = _arena(name)["manholes"]
    for k, h in enumerate(holes):
        sim = _sim(name, seed=k + 1)
        _started(sim)
        sim.debug_set_player_pose(0, h["x"] + 0.9, h["y"], math.pi)
        came = None
        for _ in range(120):
            snap = _step(sim, {0: (-1.0, 0.0, 0.0, 0.0, 0.0)})
            way = snap["players"][0].get("manhole")
            if way and way[0] == 2:
                came = way[2]
                break
        if came is None:
            continue  # something stands beside this one: walked into from one side only
        assert came != k
        assert math.dist((snap["players"][0]["x"], snap["players"][0]["y"]), (holes[came]["x"], holes[came]["y"])) < 1.0
        return
    raise AssertionError("nobody could go down any of them")


@pytest.mark.parametrize("name", _with("path_movers"))
def test_trams_keep_moving_and_stay_on_their_way(name: str) -> None:
    arena = _arena(name)
    sim = _sim(name)
    first = _started(sim)["path_movers"]
    far = [0.0] * len(first)
    for _ in range(500):
        for i, m in enumerate(_step(sim)["path_movers"]):
            assert all(math.isfinite(m[k]) for k in ("x", "y", "angle", "vx", "vy"))
            far[i] = max(far[i], math.dist((m["x"], m["y"]), (first[i]["x"], first[i]["y"])))
            path = arena["path_movers"][i].get("path")
            if path:
                assert min(math.dist((m["x"], m["y"]), p[:2]) for p in path) < max(1.0, max(math.dist(a[:2], b[:2]) for a, b in zip(path, path[1:])))
    assert min(far) > 1.0


def test_the_bull_throws_you_back() -> None:
    sim = _sim("city_bullring")
    for _ in range(3):
        _started(sim)
        for _ in range(400):
            m = sim.get_snapshot()["path_movers"][0]
            v = math.hypot(m["vx"], m["vy"]) or 1.0
            if not sim.get_snapshot()["players"][0]["alive"]:
                break
            sim.debug_set_player_pose(0, m["x"] + 1.6 * m["vx"] / v, m["y"] + 1.6 * m["vy"] / v, 0.0)
            if any(e["type"] == "tram_hit" and e["victim_id"] == 0 for e in _step(sim)["events"]):
                return
    raise AssertionError("it ran through")


@pytest.mark.parametrize("name", sorted({n for k in ("path_movers", "trap_floors", "manholes", "sink_floors") for n in _with(k)} | {"raft_switches", "big_raft"}))
def test_the_same_seed_plays_the_same(name: str) -> None:
    runs = []
    for _ in range(2):
        sim, rng = _sim(name, 4, 11), np.random.default_rng(5)
        for _ in range(300):
            a = rng.uniform(-1, 1, (6, 5)).astype(np.float32)
            sim.step(a)
        runs.append(json.dumps(sim.get_snapshot(), sort_keys=True, default=str))
    assert runs[0] == runs[1]


@pytest.mark.parametrize("angle", [45, 135, 225, 315])
def test_all_of_the_donut_carries_you(angle: int) -> None:
    """The ring is stored as two halves; both turn with whoever stands on them."""
    sim = _sim("donut")
    _started(sim)
    a = math.radians(angle)
    sim.debug_set_player_pose(0, 12.0 * math.cos(a), 12.0 * math.sin(a), 0.0)
    start = _step(sim)
    start = _step(sim)
    snap = start
    for _ in range(30):
        snap = _step(sim)
    p, q, f, g = start["players"][0], snap["players"][0], start["moving_floors"][0], snap["moving_floors"][0]
    went = math.remainder(math.atan2(q["y"], q["x"]) - math.atan2(p["y"], p["x"]), math.tau)
    assert went == pytest.approx(math.remainder(g["angle"] - f["angle"], math.tau), abs=0.01) and abs(went) > 0.05


def test_sections_with_teleporters_turn() -> None:
    sim = _sim("turn_teleportals")
    a = list(_started(sim)["turntables"])
    for _ in range(60):
        snap = _step(sim)
    turned = [math.remainder(t - b, 360) for t, b in zip(snap["turntables"], a)]
    want = [t["deg_per_s"] for t in _arena("turn_teleportals")["turntables"]]
    assert turned == pytest.approx(want, abs=0.5)


def test_switches_ride_the_floor_they_stand_on() -> None:
    """Every switch mounted on a moving floor is listed with it."""
    for name in ("circle_maze", "raft_pair", "raft_crusher"):
        on = [k for f in _arena(name)["moving_floors"] for k in f.get("switches", [])]
        assert on and len(set(on)) == len(on) and max(on) < len(_arena(name)["switches"])


def test_rollers_smash_crates() -> None:
    assert _with("crushers") == ["big_raft", "roller_sweep"]
    sim = _sim("roller_sweep")
    broken = len(_started(sim)["broken_prop_ids"])
    for _ in range(900):
        snap = _step(sim)
    assert len(snap["broken_prop_ids"]) > broken + 2
