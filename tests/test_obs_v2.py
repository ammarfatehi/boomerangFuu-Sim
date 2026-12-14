"""Obs v2: v1's 179 floats unchanged + per-opponent facing/charge/is_aiming (199 total)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from bfu_sim import OBS_DIM, OBS_DIM_V2, BoomerangFuEnv
from bfu_sim._sim_core import SimCore, VecSimCore
from scripts.run_live_game import MockBfuBridgeServer
from scripts.validate_agent import validate_agent_instance
from training.agents import agent_obs_version, obs_dim_for_version
from training.bridge_obs import BridgeObsConverter, load_arena_dict, load_game_constants

# sha256 of the float32 bytes of _rollout(SimCore v1) taken with the pre-v2 build (commit 64c0745).
V1_GOLDEN_SHA256 = "dbbfa00bd7282b1f97760c7cbea7a466e76096b64476882c60398d7c30f23fa1"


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
    assert (OBS_DIM, OBS_DIM_V2) == (179, 199)
    assert obs_dim_for_version(1) == 179 and obs_dim_for_version(2) == 199
    with pytest.raises(ValueError):
        _make(3)


def test_v1_byte_identical_to_pre_v2_build() -> None:
    v1 = _rollout(_make(None))
    assert v1.shape[-1] == OBS_DIM
    assert hashlib.sha256(v1.tobytes()).hexdigest() == V1_GOLDEN_SHA256


def test_v2_is_v1_plus_opponent_fields() -> None:
    v1 = _rollout(_make(1))
    v2 = _rollout(_make(2))
    assert v2.shape[-1] == OBS_DIM_V2
    assert np.array_equal(v2[..., :OBS_DIM], v1)
    ext = v2[..., OBS_DIM:].reshape(*v2.shape[:-1], 5, 4)
    alive = v1[..., 15:50].reshape(*v1.shape[:-1], 5, 7)[..., 4] > 0.5
    # Empty / dead opponent slots are all zero; live ones carry a unit facing vector.
    assert np.all(ext[~alive] == 0.0)
    norms = np.hypot(ext[..., 0], ext[..., 1])[alive]
    assert np.allclose(norms, 1.0, atol=1e-4)
    assert np.all((ext[..., 2] >= 0.0) & (ext[..., 2] <= 1.0))
    assert set(np.unique(ext[..., 3])) <= {0.0, 1.0}
    assert ext[..., 3].max() == 1.0 and ext[..., 2].max() > 0.2, "rollout never saw an opponent aiming"


def test_v2_opponent_fields_match_snapshot() -> None:
    sim = _make(2)
    obs = _rollout(sim, 20)[-1]
    snap = sim.get_snapshot()
    players = snap["players"]
    me = players[0]
    order = sorted(
        (j for j in range(1, 6) if players[j]["alive"]),
        key=lambda j: ((players[j]["x"] - me["x"]) ** 2 + (players[j]["y"] - me["y"]) ** 2, j),
    )
    for slot, j in enumerate(order):
        f = obs[0, OBS_DIM + slot * 4 : OBS_DIM + slot * 4 + 4]
        assert f[0] == pytest.approx(np.cos(players[j]["facing"]), abs=1e-5)
        assert f[1] == pytest.approx(np.sin(players[j]["facing"]), abs=1e-5)
        assert f[2] == pytest.approx(players[j]["charge_level"], abs=1e-5)
        assert f[3] == float(players[j]["is_aiming"])


def test_vec_sim_v2_matches_single() -> None:
    c = json.dumps(load_game_constants())
    a = json.dumps(load_arena_dict("rooms"))
    vec = {v: VecSimCore(c, [a], 2, seed=3, powerups_enabled=False, obs_version=v) for v in (1, 2)}
    rng = np.random.default_rng(1)
    o1, o2 = vec[1].reset_all(), vec[2].reset_all()
    for t in range(200):
        assert o2.shape == (2, 6, OBS_DIM_V2) and o1.shape == (2, 6, OBS_DIM)
        assert np.array_equal(o2[..., :OBS_DIM], o1)
        acts = np.stack([_actions(rng, t)] * 2)
        o1 = vec[1].step(acts)[0]
        o2 = vec[2].step(acts)[0]


@pytest.mark.parametrize("arena_id", ["rooms", "pinball", "big_raft"])
def test_bridge_v2_parity(arena_id: str) -> None:
    constants = load_game_constants()
    arena = load_arena_dict(arena_id)
    sim = SimCore(json.dumps(constants), json.dumps(arena), 9, 6, False, False, obs_version=2)
    conv = BridgeObsConverter(arena, constants_dict=constants)
    rng = np.random.default_rng(2)
    sim.reset(9)
    saw_aim = False
    for t in range(90):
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
            assert np.array_equal(b2[:OBS_DIM], conv.build_obs(tick, slot))
            diff = np.abs(b2[OBS_DIM:] - sim_obs[slot, OBS_DIM:])
            assert diff.max() < 2e-3, (t, slot, int(np.argmax(diff)))
            saw_aim |= bool(b2[OBS_DIM + 3 :: 4].max() > 0.5)
    assert saw_aim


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
