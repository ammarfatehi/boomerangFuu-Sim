"""Obs v2 (human-visible layout, 277 floats), v1 unchanged, and map_info/map_state."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bfu_sim import OBS_DIM, OBS_DIM_V2, BoomerangFuEnv
from bfu_sim._sim_core import SimCore, VecSimCore
from scripts.run_live_game import MockBfuBridgeServer
from scripts.validate_agent import validate_agent_instance
from training.agents import agent_obs_version, obs_dim_for_version
from training.bridge_obs import BridgeObsConverter, load_arena_dict, load_game_constants

def _actions(rng: np.random.Generator, step: int) -> np.ndarray:
    acts = np.zeros((6, 5), dtype=np.float32)
    acts[:, 0:2] = rng.uniform(-1.0, 1.0, size=(6, 2))
    acts[:, 2] = 1.0 if (step % 40) < 25 else 0.0  # hold throw -> charge, release -> throw
    acts[:, 3] = 1.0 if step % 31 == 0 else 0.0
    acts[:, 4] = 1.0 if step % 17 == 0 else 0.0
    return acts


def _rollout(sim, steps: int = 300) -> np.ndarray:
    rng = np.random.default_rng(5)
    out = [np.asarray(sim.reset(11), dtype=np.float32)]
    for t in range(steps):
        obs = sim.step(_actions(rng, t))[0]
        out.append(np.asarray(obs, dtype=np.float32))
    return np.stack(out)


def _make(version: int | None) -> SimCore:
    c = json.dumps(load_game_constants())
    a = json.dumps(load_arena_dict("rooms"))
    if version is None:
        return SimCore(c, a, 0, 6, False, False)
    return SimCore(c, a, 0, 6, False, False, obs_version=version)


def test_dims() -> None:
    assert (OBS_DIM, OBS_DIM_V2) == (179, 277)
    assert obs_dim_for_version(1) == 179 and obs_dim_for_version(2) == 277
    with pytest.raises(ValueError):
        _make(4)


def test_v1_rollout_regression() -> None:
    """Check every value across builds, and exact reproducibility within a build."""
    actual = _rollout(_make(None))
    assert actual.shape == (301, 6, OBS_DIM)
    assert actual.dtype == np.float32
    assert np.isfinite(actual).all()
    assert actual.tobytes() == _rollout(_make(1)).tobytes()

    # Re-pinned for origin/main (12a4409). libm rounding differs across
    # platforms even with identical actions (first observed in sin at tick 45).
    fixture = Path(__file__).parent / "fixtures" / "v1_rooms.npz"
    with np.load(fixture, allow_pickle=False) as data:
        np.testing.assert_allclose(actual, data["observations"], rtol=0, atol=1e-6)


def _rollout_with_snaps(sim, steps: int):
    rng = np.random.default_rng(5)
    sim.reset(11)
    for t in range(steps):
        sim.step(_actions(rng, t))
        yield t, np.asarray(sim.get_observations(), dtype=np.float32), sim.get_snapshot()


def test_v2_layout_matches_sim_state() -> None:
    sim = _make(2)
    consts = load_game_constants()
    inv_b = 1.0 / max(consts["boomerang"]["max_charge_throw_speed"], 1.0)
    seen = dict(charge=0, dash=0, slash=0, disc=0, accel=0, dropped=0)
    arena_bounds = load_arena_dict("rooms")["bounds"]
    prev_snap = None
    for t, obs, snap in _rollout_with_snaps(sim, 500):
        assert obs.shape == (6, OBS_DIM_V2)
        players = snap["players"]
        alive = [p["alive"] for p in players]
        for a in range(6):
            if not players[a]["alive"]:
                continue
            o = obs[a]
            me = players[a]
            assert o[14] == me["id"]
            assert o[13] == float(me["out_of_bounds"])
            assert o[4] == pytest.approx(np.cos(me["facing"]), abs=1e-5)
            assert o[7] == float(me["is_aiming"]) and o[9] == float(me["dashing"])
            assert o[10] == float(me["slashing"] or me["is_lunging"])
            assert o[11] == float(me["is_stunned"]) and o[12] == float(me["is_falling"])
            seen["charge"] += o[8] > 0.2
            seen["dash"] += o[9]
            seen["slash"] += o[10]
            order = sorted(
                (j for j in range(6) if j != a and alive[j]),
                key=lambda j: ((players[j]["x"] - me["x"]) ** 2 + (players[j]["y"] - me["y"]) ** 2, j),
            )
            for slot in range(5):
                f = o[15 + slot * 16 : 31 + slot * 16]
                if slot >= len(order):
                    assert f[15] == -1.0 and not f[:15].any()
                    continue
                q = players[order[slot]]
                assert f[4] == 1.0 and f[15] == q["id"] and f[14] == float(q["out_of_bounds"])
                assert f[5] == pytest.approx(np.cos(q["facing"]), abs=1e-5)
                assert f[8] == float(q["is_aiming"]) and f[9] == pytest.approx(q["charge_level"], abs=1e-5)
                assert f[10] == float(q["dashing"]) and f[13] == float(q["is_falling"])
            discs = o[95:239].reshape(12, 12)
            n = sum(1 for b in snap["boomerangs"])
            assert discs[:, 6].sum() == n
            assert np.all(discs[n:, 8] == -1.0)
            for d in discs[:n]:
                assert d[7] == float(d[8] == me["id"])
                seen["disc"] += 1
                seen["accel"] += bool(np.any(d[4:6] != 0.0))
                seen["dropped"] += d[10]
            assert o[276] == sum(alive)
            lb = snap["live_bounds"]
            b = arena_bounds
            hw, hh = (b["max_x"] - b["min_x"]) / 2, (b["max_y"] - b["min_y"]) / 2
            cx, cy = (b["max_x"] + b["min_x"]) / 2, (b["max_y"] + b["min_y"]) / 2
            want = [(lb[0] - cx) / hw, (lb[1] - cy) / hh, (lb[2] - cx) / hw, (lb[3] - cy) / hh]
            assert o[271:275] == pytest.approx(want, abs=1e-5)
            assert o[275] == float(snap["boundary_shrinking"])

        # Disc acceleration == velocity change since last tick (same disc id).
        if prev_snap is not None:
            pv = {b["id"]: (b["vx"], b["vy"]) for b in prev_snap["boomerangs"]}
            a0 = next((a for a in range(6) if players[a]["alive"]), None)
            if a0 is not None:
                for d in obs[a0, 95:239].reshape(12, 12):
                    if d[6] == 0:
                        continue
                    b = next(
                        b for b in snap["boomerangs"]
                        if abs((b["vx"]) * inv_b - d[2]) < 1e-4 and abs(b["vy"] * inv_b - d[3]) < 1e-4
                    )
                    if b["id"] in pv:
                        assert d[4] == pytest.approx((b["vx"] - pv[b["id"]][0]) * inv_b, abs=1e-4)
        prev_snap = snap
    assert all(v > 0 for v in seen.values()), seen


@pytest.mark.parametrize("arena_id", ["rooms", "big_raft"])
def test_v2_sudden_death_bounds_and_oob_sim_vs_bridge(arena_id: str) -> None:
    """Idle players through sudden death: live-bounds rect shrinks, OOB flags light up, bridge agrees."""
    constants = load_game_constants()
    arena = load_arena_dict(arena_id)
    sim = SimCore(json.dumps(constants), json.dumps(arena), 1, 6, False, False, obs_version=2)
    conv = BridgeObsConverter(arena, constants_dict=constants)
    sim.reset(1)
    idle = np.zeros((6, 5), dtype=np.float32)
    seen_shrink = seen_oob = 0
    prev_rect = None
    for t in range(60 * 60):
        sim.step(idle)
        snap = sim.get_snapshot()
        if t % 15:
            continue
        obs = np.asarray(sim.get_observations())
        tick = MockBfuBridgeServer.snapshot_to_bridge_tick(
            snap, arena, tick=t, round_num=1, scene_name=arena_id, active_players=6, controlled_slots={0}
        )
        for slot in range(6):
            if not snap["players"][slot]["alive"]:
                continue
            o = obs[slot]
            b2 = conv.build_obs(tick, slot, obs_version=2)
            assert np.abs(b2[271:277] - o[271:277]).max() < 2e-3, (t, slot, b2[271:277], o[271:277])
            assert b2[13] == o[13] and np.array_equal(b2[29:95:16], o[29:95:16])
            seen_oob += o[13]
        rect = obs[[s for s in range(6) if snap["players"][s]["alive"]][0], 271:275] if any(
            p["alive"] for p in snap["players"]) else None
        if rect is not None and prev_rect is not None and snap["boundary_shrinking"]:
            assert np.all(rect[:2] >= prev_rect[:2] - 1e-6) and np.all(rect[2:] <= prev_rect[2:] + 1e-6)
        prev_rect = rect
        seen_shrink += snap["boundary_shrinking"]
        if sum(p["alive"] for p in snap["players"]) < 2:
            break
    assert seen_shrink > 0 and seen_oob > 0, (seen_shrink, seen_oob)


def test_vec_sim_v2_with_bots() -> None:
    c = json.dumps(load_game_constants())
    a = json.dumps(load_arena_dict("rooms"))
    v1 = VecSimCore(c, [a], 2, seed=3, powerups_enabled=False)
    v2 = VecSimCore(c, [a], 2, seed=3, powerups_enabled=False, obs_version=2)
    bots = np.full((2, 6), 2, dtype=np.int32)
    bots[:, 0] = 0
    for v in (v1, v2):
        v.reset_all()
        v.set_bot_types(bots)
    rng = np.random.default_rng(1)
    for t in range(300):
        acts = np.stack([_actions(rng, t)] * 2)
        r1, r2 = v1.step(acts), v2.step(acts)
        assert r2[0].shape == (2, 6, OBS_DIM_V2) and r1[0].shape == (2, 6, OBS_DIM)
        # Same game (bots read v1 in both): self position identical in both layouts.
        assert np.array_equal(r1[0][..., 0:4], r2[0][..., 0:4])
        assert np.array_equal(r1[1], r2[1])


def test_get_observations_version() -> None:
    sim = _make(1)
    _rollout(sim, 30)
    assert np.array_equal(np.asarray(sim.get_observations_version(1)), np.asarray(sim.get_observations()))
    sim2 = _make(2)
    _rollout(sim2, 30)
    assert np.array_equal(np.asarray(sim.get_observations_version(2)), np.asarray(sim2.get_observations()))


DISC_TAG_IDX = [95 + i * 12 + 11 for i in range(12)]


@pytest.mark.parametrize("arena_id", ["rooms", "pinball", "big_raft"])
def test_bridge_v2_parity(arena_id: str) -> None:
    constants = load_game_constants()
    arena = load_arena_dict(arena_id)
    sim = SimCore(json.dumps(constants), json.dumps(arena), 9, 6, False, False, obs_version=2)
    conv = BridgeObsConverter(arena, constants_dict=constants)
    rng = np.random.default_rng(2)
    sim.reset(9)
    mask = np.ones(OBS_DIM_V2, dtype=bool)
    mask[DISC_TAG_IDX] = False
    tag_by_sim_id: dict = {}
    for t in range(150):
        sim.step(_actions(rng, t))
        sim_obs = np.asarray(sim.get_observations())
        snap = sim.get_snapshot()
        tick = MockBfuBridgeServer.snapshot_to_bridge_tick(
            snap, arena, tick=t, round_num=1, scene_name=arena_id, active_players=6, controlled_slots={0}
        )
        for slot in range(6):
            if not snap["players"][slot]["alive"]:
                continue
            b2 = conv.build_obs(tick, slot, obs_version=2)
            assert b2.shape == (OBS_DIM_V2,)
            diff = np.abs(b2 - sim_obs[slot]) * mask
            assert diff.max() < 2e-3, (t, slot, int(np.argmax(diff)), b2[int(np.argmax(diff))], sim_obs[slot, int(np.argmax(diff))])
            # Disc tags differ in value between sim and bridge but must map 1:1 and stay stable.
            for i in range(12):
                if b2[95 + i * 12 + 6] == 0:
                    continue
                key = round(float(sim_obs[slot, DISC_TAG_IDX[i]]), 6)
                assert tag_by_sim_id.setdefault(key, float(b2[DISC_TAG_IDX[i]])) == float(b2[DISC_TAG_IDX[i]])


class _V2Agent:
    obs_version = 2

    def __init__(self) -> None:
        self.dims: set[int] = set()

    def act(self, obs: np.ndarray) -> np.ndarray:
        self.dims.add(int(np.asarray(obs).shape[0]))
        return np.zeros(5, dtype=np.float32)


def test_agents_get_obs_for_their_version() -> None:
    agent = _V2Agent()
    assert agent_obs_version(agent) == 2 and agent_obs_version(object()) == 1
    report = validate_agent_instance(agent, agent_label="v2", benchmark_iters=20, with_env=True, env_max_steps=30)
    assert report.passed, report.errors
    assert agent.dims == {OBS_DIM_V2}
    env = BoomerangFuEnv(arena_id="rooms", obs_version=2)
    obs, _ = env.reset(seed=1)
    assert obs["player_0"].shape == (OBS_DIM_V2,)
    assert env.observation_space("player_0").shape == (OBS_DIM_V2,)
    env1 = BoomerangFuEnv(arena_id="rooms")
    env1.reset(seed=1)
    assert np.array_equal(env1.get_observations_version(2)["player_0"], obs["player_0"])


# ---- map_info / map_state -------------------------------------------------------------------

class _MapAgent:
    def __init__(self) -> None:
        self.infos: list[dict] = []
        self.states: list[dict] = []

    def on_round_start(self, map_info: dict) -> None:
        self.infos.append(map_info)

    def observe_map(self, map_state: dict) -> None:
        self.states.append(map_state)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.zeros(5, dtype=np.float32)


def test_map_info_contents_and_json() -> None:
    from training.map_info import MAP_INFO_SCHEMA_VERSION, build_map_info

    arena = load_arena_dict("maze")
    info = build_map_info(arena, load_game_constants())
    json.dumps(info)
    assert info["schema_version"] == MAP_INFO_SCHEMA_VERSION and info["arena_id"] == "maze"
    for k in ("solid_walls", "lethal_hazards", "breakable_props", "player_spawns", "moving_walls", "switches", "zone"):
        assert k in info
    assert info["solid_walls"] == arena["solid_walls"] and len(info["moving_walls"]) == 3
    # obs_scales map obs back to arena units: opponent dx * size_x == world dx.
    assert info["obs_scales"]["rel_dx"] == pytest.approx(info["size"][0])


def test_map_hooks_validator_and_tournament(tmp_path) -> None:
    agent = _MapAgent()
    report = validate_agent_instance(agent, agent_label="map", benchmark_iters=20, with_env=True, env_max_steps=30)
    assert report.passed, report.errors
    assert len(agent.infos) == 1 and agent.infos[0]["schema_version"] == 1
    assert len(agent.states) >= 10 and "zone_radius_norm" in agent.states[0]
    # Plain agents without hooks are unaffected (covered by the existing suite).


def test_map_state_sim_vs_bridge_parity() -> None:
    from training.map_info import build_map_info, map_state_from_bridge_tick, map_state_from_sim_snapshot

    constants = load_game_constants()
    arena = load_arena_dict("maze")
    info = build_map_info(arena, constants)
    sim = SimCore(json.dumps(constants), json.dumps(arena), 4, 6, False, False)
    conv = BridgeObsConverter(arena, constants_dict=constants)
    rng = np.random.default_rng(3)
    sim.reset(4)
    for t in range(60):
        sim.step(_actions(rng, t))
        snap = sim.get_snapshot()
        s = map_state_from_sim_snapshot(snap, info)
        tick = MockBfuBridgeServer.snapshot_to_bridge_tick(
            snap, arena, tick=t, round_num=1, scene_name="maze", active_players=6, controlled_slots={0}
        )
        b = map_state_from_bridge_tick(tick, info, conv, float(conv.build_obs(tick, 0)[178]))
        assert b["broken_prop_ids"] == s["broken_prop_ids"]
        assert b["zone_radius_norm"] == pytest.approx(s["zone_radius_norm"], abs=2e-3)
        assert len(b["moving_walls"]) == len(s["moving_walls"]) == 3
        for mb, ms in zip(*(sorted(x["moving_walls"], key=lambda m: m["wall_index"]) for x in (b, s)), strict=True):
            assert mb["wall_index"] == ms["wall_index"]
            assert (mb["x"], mb["y"]) == pytest.approx((ms["x"], ms["y"]), abs=2e-3)
        assert b["switch_cooldowns"] == pytest.approx(s["switch_cooldowns"], abs=1e-4)


@pytest.mark.parametrize("version,offset", [(1, 146), (2, 239)])
def test_bridge_rays_follow_maze_wall_and_return(version, offset):
    arena = load_arena_dict("maze")
    constants = load_game_constants()
    sim = SimCore(json.dumps(constants), json.dumps(arena), 9, 2, False, False)
    sim.reset(9)
    converter = BridgeObsConverter(arena, constants_dict=constants)
    first, second = arena["moving_walls"][0]["positions"]
    start, end = (first["x"], first["y"]), (second["x"], second["y"])
    sim.debug_set_player_pose(0, -2.0, end[1], 0.0)
    for t, center in enumerate([start, end, start]):
        sim.debug_set_moving_wall(
            0, *center, "Static", 0.0, center, center, t % 2, False, 0.0, (0.0, 0.0)
        )
        msg = MockBfuBridgeServer.snapshot_to_bridge_tick(
            sim.get_snapshot(), arena, tick=t, round_num=1, scene_name="maze",
            active_players=2, controlled_slots={0},
        )
        rays = slice(offset, offset + 32, 2)
        expected = sim.get_observations_version(version)[0, rays]
        observed = converter.build_obs(msg, 0, obs_version=version)[rays]
        np.testing.assert_allclose(observed, expected, atol=2e-3, err_msg=f"tick {t}")
