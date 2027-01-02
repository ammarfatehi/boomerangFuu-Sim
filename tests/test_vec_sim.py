"""Tests for VecSimCore, SpatialGrid DDA raycasting, tick stats, alive-first obs sorting, and arena cache."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from bfu_sim._sim_core import V2_RAY_OFF
from bfu_sim import (
    ACTION_DIM,
    BOT_CHASER,
    BOT_NONE,
    BOT_RANDOM,
    BOT_SPAMMER,
    NUM_PLAYERS,
    OBS_DIM,
    TICK_STAT_NAMES,
    TICK_STATS_DIM,
    BoomerangFuEnv,
    SimCore,
    VecSimCore,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _load_constants_and_arenas() -> tuple[str, list[str], list[str]]:
    constants_json = (DATA_DIR / "game_constants.json").read_text(encoding="utf-8")
    arena_paths = sorted((DATA_DIR / "arenas").glob("*.json"))
    arena_jsons = [p.read_text(encoding="utf-8") for p in arena_paths]
    arena_ids = [json.loads(raw)["id"] for raw in arena_jsons]
    return constants_json, arena_jsons, arena_ids


def test_arena_cache_speeds_up_env_instantiation() -> None:
    # Warm cache
    _ = BoomerangFuEnv(arena_id="rooms")
    t0 = time.perf_counter()
    for _ in range(10):
        _ = BoomerangFuEnv(arena_id="rooms")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    # Cached instantiation should avoid reloading 79 arena JSON files (~21ms previously)
    assert elapsed_ms < 10.0, f"Expected cached BoomerangFuEnv init < 10ms, got {elapsed_ms:.2f}ms"


def test_snapshot_new_fields_and_tick_stats() -> None:
    env = BoomerangFuEnv(arena_id="crate_yard", active_players=2)
    obs, infos = env.reset(seed=7)
    assert TICK_STATS_DIM == 15
    assert len(TICK_STAT_NAMES) == 15
    stat_idx = {name: i for i, name in enumerate(TICK_STAT_NAMES)}

    snap0 = env.get_snapshot()
    assert snap0["is_shrinking"] is False
    for p in snap0["players"]:
        assert "dash_cd" in p
        assert "slash_cd" in p
        assert "aim_timer" in p
        assert p["dash_cd"] == 0.0
        assert p["slash_cd"] == 0.0
        assert p["aim_timer"] == 0.0

    # 1. Verify throw, dash, slash, and kill stats
    sim = env.sim
    sim.debug_set_player_pose(0, -2.0, -11.5, 0.0)
    sim.debug_set_player_pose(1, -0.7, -11.5, math.pi)
    _, _, _, _, step_infos = env.step(
        {
            "player_0": np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            "player_1": np.zeros(5, dtype=np.float32),
        }
    )
    ts0 = step_infos["player_0"]["tick_stats"]
    assert ts0.shape == (TICK_STATS_DIM,)
    assert ts0.dtype == np.int32
    assert ts0[stat_idx["slashes"]] == 1
    snap1 = sim.get_snapshot()
    assert snap1["players"][0]["slash_cd"] > 0.0

    # Step until player 1 dies from slash (may happen on the initial slash tick or subsequent active ticks)
    slash_killed = bool(ts0[stat_idx["kills"]] > 0)
    if slash_killed:
        assert step_infos["player_1"]["tick_stats"][stat_idx["deaths"]] == 1
        assert step_infos["player_1"]["tick_stats"][stat_idx["slash_deaths"]] == 1
    for _ in range(15):
        if slash_killed or not env.agents:
            break
        _, _, _, _, step_infos = env.step(
            {a: np.zeros(5, dtype=np.float32) for a in env.agents}
        )
        if step_infos["player_0"]["tick_stats"][stat_idx["kills"]] > 0:
            slash_killed = True
            assert step_infos["player_1"]["tick_stats"][stat_idx["deaths"]] == 1
            assert step_infos["player_1"]["tick_stats"][stat_idx["slash_deaths"]] == 1
            break
    assert slash_killed, "Expected slash kill and slash_deaths tick stats"

    # 2. Verify dash_cd, aim_timer, throws, dashes
    env.reset(seed=8, options={"arena_id": "crate_yard", "active_players": 2})
    sim = env.sim
    sim.debug_set_player_pose(0, -8.5, -11.5, 0.0)
    sim.debug_set_player_pose(1, 8.5, -11.5, math.pi)
    # Charge aim for 4 ticks -> aim_timer > 0, then release -> throw stat == 1
    for _ in range(4):
        env.step(
            {
                "player_0": np.array([1.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
                "player_1": np.zeros(5, dtype=np.float32),
            }
        )
    assert sim.get_snapshot()["players"][0]["aim_timer"] > 0.04
    _, _, _, _, infos_rel = env.step(
        {
            "player_0": np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "player_1": np.array([0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float32),
        }
    )
    assert infos_rel["player_0"]["tick_stats"][stat_idx["throws"]] == 1
    assert infos_rel["player_1"]["tick_stats"][stat_idx["dashes"]] == 1
    assert sim.get_snapshot()["players"][1]["dash_cd"] > 0.0

    # 3. Verify is_shrinking after 45s (dt = 0.016666 -> 2701 * dt >= 45.0)
    sim.debug_set_tick(2701)
    assert sim.get_snapshot()["is_shrinking"] is True


def test_alive_first_opponent_sorting_and_dead_player_obs_skip() -> None:
    env = BoomerangFuEnv(arena_id="crate_yard", active_players=3)
    obs, _ = env.reset(seed=10)
    sim = env.sim
    # Inactive seats 3, 4, 5 must have all-zero obs rows
    full_obs = sim.get_observations()
    for dead_seat in (3, 4, 5):
        assert np.all(full_obs[dead_seat] == 0.0), f"Inactive seat {dead_seat} obs should be zeroed"

    # Place player 0 at (-2, -11.5), player 1 close at (-0.7, -11.5), player 2 far at (8.5, -11.5)
    sim.debug_set_player_pose(0, -2.0, -11.5, 0.0)
    sim.debug_set_player_pose(1, -0.7, -11.5, math.pi)
    sim.debug_set_player_pose(2, 8.5, -11.5, math.pi)
    o0 = sim.get_observations()[0]
    # Alive opponents in slots 0 and 1, dead/inactive slots 2, 3, 4 zeroed!
    assert o0[15 + 0 * 7 + 4] == 1.0
    assert o0[15 + 1 * 7 + 4] == 1.0
    assert abs(o0[15 + 0 * 7]) < abs(o0[15 + 1 * 7]), "Closer alive opponent must be in slot 0"
    for slot in (2, 3, 4):
        assert np.all(o0[15 + slot * 7 : 15 + (slot + 1) * 7] == 0.0)

    # Kill player 1 (the closer one!) -> player 2 must jump to slot 0, and dead player 1 must be zeroed in slot 1+
    act = np.zeros((6, 5), dtype=np.float32)
    act[0] = [0.0, 0.0, 0.0, 0.0, 1.0]
    for step_i in range(15):
        if step_i > 0:
            act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
        sim.step(act)
        if not sim.get_snapshot()["players"][1]["alive"]:
            break
    assert not sim.get_snapshot()["players"][1]["alive"]
    # Step one more tick so player 1 is already-dead (tick_died == False)
    sim.step(np.zeros((6, 5), dtype=np.float32))
    obs_after = sim.get_observations()
    # Already-dead seat 1 must have zeroed obs row
    assert np.all(obs_after[1] == 0.0)
    # Player 0 sees only alive player 2 in slot 0; slots 1..4 are completely zeroed (no corpse coords!)
    o0_after = obs_after[0]
    assert o0_after[15 + 0 * 7 + 4] == 1.0
    assert o0_after[15 + 0 * 7] > 0.2  # player 2 is far east
    for slot in (1, 2, 3, 4):
        assert np.all(o0_after[15 + slot * 7 : 15 + (slot + 1) * 7] == 0.0)


def test_hazard_raycast_matches_floor_physics_on_trap_maze_2_and_crate_yard() -> None:
    # crate_yard has zero water/cliff hazards -> all 16 hazard rays must be 1.0
    env_cy = BoomerangFuEnv(arena_id="crate_yard", active_players=1)
    obs_cy, _ = env_cy.reset(seed=1)
    haz_rays_cy = obs_cy["player_0"][147:178:2]
    np.testing.assert_allclose(haz_rays_cy, np.ones(16, dtype=np.float32), atol=1e-6)

    # trap_maze_2 has 120 floor polygons with many non-floor pits that lethal_hazards missed
    env_tm = BoomerangFuEnv(arena_id="trap_maze_2", active_players=1)
    obs_tm, _ = env_tm.reset(seed=1)
    haz_rays_tm = obs_tm["player_0"][147:178:2]
    assert np.any(haz_rays_tm < 0.99), "Expected !on_floor hazard grid rays to detect pits in trap_maze_2"


def test_vec_sim_core_shapes_determinism_final_obs_and_rust_bots() -> None:
    constants_json, arena_jsons, arena_ids = _load_constants_and_arenas()
    num_envs = 8
    v1 = VecSimCore(
        constants_json,
        arena_jsons,
        num_envs=num_envs,
        seed=12345,
        active_players=6,
        powerups_enabled=True,
        merged_dash_slash=False,
        auto_reset=True,
    )
    v2 = VecSimCore(
        constants_json,
        arena_jsons,
        num_envs=num_envs,
        seed=12345,
        active_players=6,
        powerups_enabled=True,
        merged_dash_slash=False,
        auto_reset=True,
    )
    assert v1.num_envs == num_envs
    assert v1.num_arenas == len(arena_jsons)
    assert v1.arena_ids == arena_ids

    bot_types = np.array(
        [[BOT_NONE, BOT_RANDOM, BOT_CHASER, BOT_SPAMMER, BOT_CHASER, BOT_SPAMMER]] * num_envs,
        dtype=np.int32,
    )
    v1.set_bot_types(bot_types)
    v2.set_bot_types(bot_types)

    o1_init = v1.get_observations()
    o2_init = v2.get_observations()
    assert o1_init.shape == (num_envs, NUM_PLAYERS, OBS_DIM)
    assert o1_init.dtype == np.float32
    np.testing.assert_array_equal(o1_init, o2_init)

    rng = np.random.default_rng(999)
    total_throws = 0
    total_slashes = 0
    total_dashes = 0
    saw_done = False
    stat_idx = {name: i for i, name in enumerate(TICK_STAT_NAMES)}

    for _ in range(400):
        acts = rng.uniform(
            low=[-1.0, -1.0, 0.0, 0.0, 0.0],
            high=[1.0, 1.0, 1.0, 1.0, 1.0],
            size=(num_envs, NUM_PLAYERS, ACTION_DIM),
        ).astype(np.float32)
        res1 = v1.step(acts)
        res2 = v2.step(acts)
        obs, rew, alive, term, trunc, win, stats, final_obs = res1

        assert obs.shape == (num_envs, NUM_PLAYERS, OBS_DIM) and obs.dtype == np.float32
        assert rew.shape == (num_envs, NUM_PLAYERS) and rew.dtype == np.float32
        assert alive.shape == (num_envs, NUM_PLAYERS) and alive.dtype == np.bool_
        assert term.shape == (num_envs,) and term.dtype == np.bool_
        assert trunc.shape == (num_envs,) and trunc.dtype == np.bool_
        assert win.shape == (num_envs,) and win.dtype == np.int32
        assert stats.shape == (num_envs, NUM_PLAYERS, TICK_STATS_DIM) and stats.dtype == np.int32
        assert final_obs.shape == (num_envs, NUM_PLAYERS, OBS_DIM) and final_obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
        assert np.all(np.isfinite(final_obs))

        for a, b in zip(res1, res2, strict=True):
            np.testing.assert_array_equal(a, b)

        total_throws += int(stats[:, :, stat_idx["throws"]].sum())
        total_slashes += int(stats[:, :, stat_idx["slashes"]].sum())
        total_dashes += int(stats[:, :, stat_idx["dashes"]].sum())

        done_mask = term | trunc
        if np.any(done_mask):
            saw_done = True
            # On auto-reset, obs has fresh episode (all 6 seats alive in get_alive()),
            # while alive reflects pre-reset terminal state (<=1 alive on term).
            cur_alive = v1.get_alive()
            for e in np.where(done_mask)[0]:
                assert cur_alive[e].all(), "Auto-reset env should start with all 6 seats alive"
                if term[e]:
                    assert int(alive[e].sum()) <= 1
                # At least one seat in final_obs should be non-zero (the winner or dying seat)
                assert np.any(final_obs[e] != 0.0)
        # Non-done envs must have zero final_obs
        for e in np.where(~done_mask)[0]:
            assert np.all(final_obs[e] == 0.0)

    assert total_throws > 0, "Expected Rust bots/actions to throw boomerangs"
    assert total_slashes > 0, "Expected Rust bots/actions to slash in 3-button mode"
    assert total_dashes > 0, "Expected Rust bots/actions to dash"


def test_vec_sim_core_curriculum_pool_and_truncation_final_obs() -> None:
    constants_json, arena_jsons, arena_ids = _load_constants_and_arenas()
    crate_idx = arena_ids.index("crate_yard")
    rooms_idx = arena_ids.index("rooms")

    vec = VecSimCore(
        constants_json,
        arena_jsons,
        num_envs=4,
        seed=77,
        active_players=2,
        powerups_enabled=False,
        merged_dash_slash=False,
        auto_reset=True,
    )
    vec.set_arena_pool([crate_idx, rooms_idx])
    obs0 = vec.reset_all(arena_indices=[crate_idx, rooms_idx, crate_idx, rooms_idx], active_players=2)
    assert obs0.shape == (4, 6, OBS_DIM)
    assert np.all(vec.get_active_players() == 2)
    alive0 = vec.get_alive()
    assert np.all(alive0[:, :2])
    assert not np.any(alive0[:, 2:])
    # Inactive seats 2..5 have zero obs
    assert np.all(obs0[:, 2:, :] == 0.0)

    # reset_env works for a single slot
    obs_e1 = vec.reset_env(1, arena_idx=crate_idx, seed=555, active_players=4, powerups_enabled=True)
    assert obs_e1.shape == (6, OBS_DIM)
    assert vec.get_active_players()[1] == 4
    assert vec.get_arena_indices()[1] == crate_idx
    assert np.all(vec.get_alive()[1, :4])
    assert not np.any(vec.get_alive()[1, 4:])

    # step_fast works and skips obs
    env = BoomerangFuEnv(arena_id="rooms")
    env.reset(seed=1)
    done, trunc, win = env.sim.step_fast(np.zeros((6, 5), dtype=np.float32))
    assert done is False and trunc is False and win is None


@pytest.mark.parametrize("method", ["step", "step_fast"])
def test_single_sim_action_memory_order(method):
    actions = np.zeros((NUM_PLAYERS, ACTION_DIM), dtype=np.float32)
    actions[0, 0] = actions[0, 3] = 1
    actions[1, 1] = -1

    def run(batch):
        env = BoomerangFuEnv(arena_id="rooms", active_players=2)
        env.reset(seed=123)
        getattr(env.sim, method)(batch)
        return env.sim.get_observations()

    np.testing.assert_array_equal(run(actions), run(np.asfortranarray(actions)))


@pytest.mark.parametrize("path", ["actions", "inline_bots", "set_bots"])
def test_vector_sim_input_memory_order(path):
    constants, arenas, ids = _load_constants_and_arenas()

    def run(order):
        sim = VecSimCore(constants, [arenas[ids.index("rooms")]], num_envs=2, seed=123)
        actions = np.zeros((2, NUM_PLAYERS, ACTION_DIM), dtype=np.float32, order=order)
        bots = np.full((2, NUM_PLAYERS), BOT_NONE, dtype=np.int32, order=order)
        if path == "actions":
            actions[0, 1, 0] = 1
            actions[1, 0, 1] = -1
        else:
            bots[0, 1] = BOT_CHASER
            bots[1, 0] = BOT_SPAMMER
        if path == "set_bots":
            sim.set_bot_types(bots)
        sim.step(actions, bots if path == "inline_bots" else None)
        return sim.get_observations()

    np.testing.assert_array_equal(run("C"), run("F"))


def test_vec_sim_core_step_into_matches_step() -> None:
    """`step_into` (caller-owned buffers) must produce exactly what `step` returns."""
    constants_json, arena_jsons, _ = _load_constants_and_arenas()
    n = 6
    a = VecSimCore(constants_json, arena_jsons, n, seed=11)
    b = VecSimCore(constants_json, arena_jsons, n, seed=11)
    bt = np.zeros((n, 6), dtype=np.int32)
    bt[:, 3:] = 2
    a.set_bot_types(bt)
    b.set_bot_types(bt)
    bufs = (
        np.empty((n, 6, OBS_DIM), np.float32),
        np.empty((n, 6), np.float32),
        np.empty((n, 6), bool),
        np.empty(n, bool),
        np.empty(n, bool),
        np.empty(n, np.int32),
        np.empty((n, 6, TICK_STATS_DIM), np.int32),
        np.empty((n, 6, OBS_DIM), np.float32),
    )
    rng = np.random.default_rng(0)
    for t in range(1500):
        act = rng.uniform(-1, 1, size=(n, 6, 5)).astype(np.float32)
        if t % 2:
            act = np.asfortranarray(act)  # non-contiguous actions take the copy path
        ref = a.step(act)
        b.step_into(act, *bufs)
        for r, o in zip(ref, bufs):
            np.testing.assert_array_equal(r, o)
    strided = np.empty((n, 6, OBS_DIM * 2), np.float32)[:, :, ::2]
    with pytest.raises(ValueError, match="C-contiguous"):
        b.step_into(act, strided, *bufs[1:])
    with pytest.raises(ValueError, match="C-contiguous"):
        b.step_into(act, np.asfortranarray(bufs[0]), *bufs[1:])
    with pytest.raises(ValueError, match="shape"):
        b.step_into(act, bufs[0][:-1], *bufs[1:])
    with pytest.raises(ValueError, match="overlaps"):
        b.step_into(act, *bufs[:7], bufs[0])  # final_obs aliases obs
    with pytest.raises(TypeError):
        b.step_into(act, *bufs[:7], bufs[0].astype(np.float64))


@pytest.mark.parametrize("obs_version", [1, 2])
def test_vec_sim_core_frame_skip_equals_repeated_single_steps(obs_version: int) -> None:
    """frame_skip=k == k plain steps with the same actions (rewards/tick stats summed,
    stop at episode end), with Rust bots acting every tick and auto-reset."""
    constants_json, arena_jsons, _ = _load_constants_and_arenas()
    k = 4
    rng = np.random.default_rng(1)
    episodes = 0
    for env_seed, arena_idx in ((3, 0), (4, 17), (5, 40)):
        kw = dict(seed=env_seed, obs_version=obs_version)
        a = VecSimCore(constants_json, [arena_jsons[arena_idx]], 1, **kw)
        b = VecSimCore(constants_json, [arena_jsons[arena_idx]], 1, **kw)
        bt = np.array([[0, 0, 1, 2, 3, 2]], dtype=np.int32)
        a.set_bot_types(bt)
        b.set_bot_types(bt)
        for _ in range(1200):
            act = rng.uniform(-1, 1, size=(1, 6, 5)).astype(np.float32)
            got = a.step(act, frame_skip=k)
            rew = np.zeros((1, 6), np.float32)
            stats = None
            for j in range(k):
                ref = list(b.step(act))
                rew = ref[1] if j == 0 else rew + ref[1]
                stats = ref[6] if j == 0 else stats + ref[6]
                if ref[3][0] or ref[4][0]:
                    episodes += 1
                    break
            ref[1], ref[6] = rew, stats
            for r, g in zip(ref, got):
                np.testing.assert_array_equal(r, g)
    assert episodes >= 2  # early stop + auto-reset inside a skip were exercised
    with pytest.raises(ValueError):
        a.step(act, frame_skip=0)


@pytest.mark.parametrize("obs_version", [1, 2])
def test_ray_seats_only_blank_the_rays_of_the_other_seats(obs_version: int) -> None:
    """set_ray_seats: same match, same obs, but 0 for the rays of seats nobody reads; built-in bots play as before."""
    constants_json, arena_jsons, _ = _load_constants_and_arenas()
    n = 6
    off = 146 if obs_version == 1 else V2_RAY_OFF
    kw = dict(seed=21, obs_version=obs_version)
    a, b = VecSimCore(constants_json, arena_jsons, n, **kw), VecSimCore(constants_json, arena_jsons, n, **kw)
    bt = np.zeros((n, 6), dtype=np.int32)
    bt[:, 4:] = 2
    want = np.zeros((n, 6), dtype=bool)
    want[:, 0] = True
    want[3, 1] = True
    for v in (a, b):
        v.set_bot_types(bt)
    b.set_ray_seats(want)
    sees = want | (bt > 0) if obs_version == 1 else want  # bots read obs v1, so there their rows keep the rays
    blank = np.zeros((n, 6, a.get_observations().shape[2]), dtype=bool)
    blank[:, :, off:off + 32] = ~sees[:, :, None]
    rng = np.random.default_rng(3)
    ended = 0
    for _ in range(1500):
        act = rng.uniform(-1, 1, size=(n, 6, 5)).astype(np.float32)
        full, part = a.step(act), b.step(act)
        for i, (x, y) in enumerate(zip(full, part, strict=True)):
            np.testing.assert_array_equal(np.where(blank, 0.0, x) if i in (0, 7) else x, y)
        ended += int((full[3] | full[4]).sum())
    assert ended > 0
    b.set_ray_seats(None)
    np.testing.assert_array_equal(a.get_observations(), b.get_observations())
    with pytest.raises(ValueError):
        b.set_ray_seats(want[:2])
