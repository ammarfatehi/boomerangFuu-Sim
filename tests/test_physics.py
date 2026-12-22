"""Phase 2 physics, real C# movement/boomerang feel, PettingZoo API, determinism, and replay tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from bfu_sim._sim_core import SimCore
from pettingzoo.test import parallel_api_test

from bfu_sim.bots import BoomerangSpammerBot, ChaserBot, RandomBot
from bfu_sim.env import BoomerangFuEnv
from bfu_sim.replay import load_replay, validate_replay_dict


def _zero_actions() -> np.ndarray:
    return np.zeros((6, 5), dtype=np.float32)


def test_pettingzoo_parallel_api() -> None:
    env = BoomerangFuEnv(arena_id="rooms")
    parallel_api_test(env, num_cycles=250)


def test_observation_and_action_space_contracts() -> None:
    env = BoomerangFuEnv(arena_id="rooms")
    obs, _ = env.reset(seed=123)

    assert env.possible_agents == [f"player_{i}" for i in range(6)]
    assert set(obs.keys()) == set(env.possible_agents)

    for agent in env.possible_agents:
        o = obs[agent]
        assert isinstance(o, np.ndarray)
        assert o.shape == (179,)
        assert o.dtype == np.float32
        assert np.all(np.isfinite(o))

        act_sp = env.action_space(agent)
        assert act_sp.shape == (5,)
        assert act_sp.dtype == np.float32
        np.testing.assert_allclose(act_sp.low, [-1.0, -1.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(act_sp.high, [1.0, 1.0, 1.0, 1.0, 1.0])

        assert np.all(o[146:179] >= 0.0)
        assert np.all(o[146:179] <= 1.0)
        assert math.isclose(float(o[178]), 1.0, rel_tol=1e-5)


def test_real_movement_unarmed_boost_and_charge_foot_plant() -> None:
    env = BoomerangFuEnv(arena_id="temple", active_players=2)
    env.reset(seed=10)
    sim = env.sim

    # Open corridor in temple: place player 0 armed, player 1 unarmed (spawned boomerang away)
    sim.debug_set_player_pose(0, -10.0, 0.0, 0.0)
    sim.debug_set_player_pose(1, -10.0, -2.5, 0.0)
    sim.debug_spawn_boomerang(1, 0.0, -2.5, 0.0, 0.0, False)
    # Player.IsDisarmed is set when the own disc goes freeform (Disc.StartFreeform), not by empty hands
    sim.debug_set_player_fields(1, {"disarmed": True})

    # Walk east for 25 ticks -> unarmed player should run ~15% faster than armed player
    act = _zero_actions()
    act[0] = [1.0, 0.0, 0.0, 0.0, 0.0]
    act[1] = [1.0, 0.0, 0.0, 0.0, 0.0]
    for _ in range(25):
        sim.step(act)
    snap = sim.get_snapshot()
    assert snap["players"][1]["vx"] > snap["players"][0]["vx"] * 1.10, (
        f"Expected unarmed speed boost (+15%), got armed={snap['players'][0]['vx']}, unarmed={snap['players'][1]['vx']}"
    )

    # Unity Player.Aim: first 0.10s (6 ticks at dt=0.016666s) is aim windup at full walk speed,
    # then is_aiming engages (aimSpeed = 0) and feet plant cleanly to a halt.
    sim.debug_set_player_pose(0, -5.0, 0.0, 0.0)
    act = _zero_actions()
    act[0] = [1.0, 0.0, 1.0, 0.0, 0.0]  # move east while holding throw
    for _ in range(6):
        sim.step(act)
    p0_windup = sim.get_snapshot()["players"][0]
    assert p0_windup["vx"] > 2.0, f"Player should still walk during 0.10s aim windup, vx={p0_windup['vx']}"
    for _ in range(24):
        sim.step(act)
    p0_planted = sim.get_snapshot()["players"][0]
    assert abs(p0_planted["vx"]) < 0.05, f"Player should plant feet once aiming (aimSpeed=0), vx={p0_planted['vx']}"
    x_planted = p0_planted["x"]
    for _ in range(10):
        sim.step(act)
    p0_later = sim.get_snapshot()["players"][0]
    assert abs(p0_later["x"] - x_planted) < 0.02, (
        f"Planted player should not drift while holding aim: {x_planted} -> {p0_later['x']}"
    )


def test_dash_never_tunnels_through_solid_wall() -> None:
    env = BoomerangFuEnv(arena_id="rooms", active_players=1)
    env.reset(seed=1)
    sim = env.sim

    # Test thinnest solid walls in `rooms` (0.57 pd thick stone walls & seams) at normal AND Caffeinated speeds
    # without dash_through_walls, with running momentum + dash + optional dash-slash cancel.
    rooms_wall_cases = [
        # (start_x, start_y, dir_x, dir_y, wall_center_proj, axis)
        (-5.7, 3.3, 0.0, 1.0, 4.8416, "y"),  # cracked_stonewall_02_1 (0.57 pd thick)
        (-9.6, 3.3, 0.0, 1.0, 4.8416, "y"),  # cracked_stonewall_03_2
        (-7.6, 3.3, 0.0, 1.0, 4.8416, "y"),  # seam between wall 15 & wall 12
        (-1.4, 9.6, 0.0, 1.0, 11.1073, "y"),  # cracked_stonewall_03_4
        (-1.5, -6.27, 1.0, 0.0, 0.0, "x"),  # cracked_stonewall_01 (vertical 0.57 pd thick)
    ]
    for sx, sy, dx, dy, wall_coord, axis in rooms_wall_cases:
        for caffeinated in (False, True):
            for slash_cancel in (False, True):
                env.reset(seed=1)
                sim.debug_set_player_pose(0, sx, sy, math.atan2(dy, dx))
                if caffeinated:
                    assert sim.debug_grant_powerup(0, "caffeinated")
                act = _zero_actions()
                # Build full running speed into wall, then dash (and optionally dash-slash cancel)
                act[0] = [dx, dy, 0.0, 0.0, 0.0]
                for _ in range(10):
                    sim.step(act)
                act[0] = [dx, dy, 0.0, 1.0, 0.0]
                sim.step(act)
                for step_i in range(30):
                    act[0] = [dx, dy, 0.0, 0.0, 1.0 if (slash_cancel and step_i == 1) else 0.0]
                    sim.step(act)
                    sim.check_invariants()
                    p0 = sim.get_snapshot()["players"][0]
                    assert "dash_through_walls" not in p0["powerups"]
                    coord = p0["y"] if axis == "y" else p0["x"]
                    assert coord < wall_coord - 0.70, (
                        f"Player tunneled into/past rooms wall ({axis}={wall_coord}): "
                        f"pos=({p0['x']:.3f},{p0['y']:.3f}) caff={caffeinated} slash={slash_cancel}"
                    )
                    assert not sim.player_overlaps_solid_wall(0)


def test_dash_never_tunnels_through_thin_test_wall() -> None:
    constants_json = (Path(__file__).resolve().parents[1] / "data" / "game_constants.json").read_text(
        encoding="utf-8"
    )
    for wall_thickness in (0.20, 0.05):
        half_h = wall_thickness * 0.5
        thin_arena = {
            "id": "thin_wall_regression",
            "name": "Thin Wall Regression",
            "source_scene": "test",
            "bounds": {"min_x": -12.0, "max_x": 12.0, "min_y": -12.0, "max_y": 12.0},
            "solid_walls": [
                {
                    "type": "obb",
                    "cx": 0.0,
                    "cy": 0.0,
                    "half_w": 8.0,
                    "half_h": half_h,
                    "angle_rad": 0.0,
                    "tag": "thin_test_wall",
                }
            ],
            "breakable_props": [],
            "lethal_hazards": [],
            "player_spawns": [{"x": -5.0 + i * 2.0, "y": -6.0} for i in range(6)],
            "powerup_spawns": [{"x": 0.0, "y": 6.0}],
        }
        sim = SimCore(constants_json, json.dumps(thin_arena), 1, 1)

        for caffeinated in (False, True):
            for start_y in (-0.52 - half_h, -1.0, -2.0):
                sim.reset(1, 1)
                sim.debug_set_player_pose(0, 0.0, start_y, math.pi / 2.0)
                if caffeinated:
                    assert sim.debug_grant_powerup(0, "caffeinated")
                act = _zero_actions()
                act[0] = [0.0, 1.0, 0.0, 0.0, 0.0]
                for _ in range(10):
                    sim.step(act)
                act[0] = [0.0, 1.0, 0.0, 1.0, 0.0]
                sim.step(act)
                act[0] = [0.0, 1.0, 0.0, 0.0, 0.0]
                for _ in range(25):
                    sim.step(act)
                    p0 = sim.get_snapshot()["players"][0]
                    assert p0["y"] <= -(0.5 + half_h) + 0.02, (
                        f"Tunneled across {wall_thickness}pd thin wall (caff={caffeinated}, "
                        f"start_y={start_y}): y={p0['y']:.4f}"
                    )
                    assert not sim.player_overlaps_solid_wall(0)


def test_dash_through_walls_phases_cleanly_without_getting_stuck() -> None:
    env = BoomerangFuEnv(arena_id="rooms", active_players=1)
    env.reset(seed=2)
    sim = env.sim

    # Same interior wall cracked_stonewall_02_1 (y in [4.56, 5.13])
    sim.debug_set_player_pose(0, -5.7, 3.6, math.pi / 2.0)
    assert sim.debug_grant_powerup(0, "dash_through_walls")

    act = _zero_actions()
    act[0] = [0.0, 1.0, 0.0, 1.0, 0.0]
    sim.step(act)

    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    for _ in range(30):
        sim.step(act)
        sim.check_invariants()

    p0 = sim.get_snapshot()["players"][0]
    assert p0["y"] >= 5.6, f"Expected player to phase cleanly past wall (y>=5.6), got y={p0['y']}"
    assert not sim.player_overlaps_solid_wall(0), "Player stuck inside solid wall after phasing"

    # Also verify Dash Through Walls cannot escape arena outer bounds
    sim.debug_set_player_pose(0, 0.0, 12.2, math.pi / 2.0)
    act[0] = [0.0, 1.0, 0.0, 1.0, 0.0]
    sim.step(act)
    act[0] = [0.0, 1.0, 0.0, 0.0, 0.0]
    for _ in range(35):
        sim.step(act)
        sim.check_invariants()
    # Real game: bounds are not a wall. Leaving them starts a 3s out-of-bounds timer
    # (Player.CheckIfPlayerIsInBounds) after which the player dies.
    p0_after = sim.get_snapshot()["players"][0]
    if p0_after["y"] > 13.9553:
        for _ in range(int(3.1 * 60)):
            sim.step(_zero_actions())
            sim.check_invariants()
        assert not sim.get_snapshot()["players"][0]["alive"], "Out-of-bounds player must die within 3s"


def test_boomerang_auto_return_apex_and_telekinetic_retrieve() -> None:
    # 1. Open throw automatically transitions Throwing -> Returning and whips back into owner's hand!
    env = BoomerangFuEnv(arena_id="crate_yard", active_players=1)
    env.reset(seed=3)
    sim = env.sim

    # Open horizontal lane along y = -11.5 in crate_yard (south of rocks)
    sim.debug_set_player_pose(0, -8.5, -11.5, 0.0)

    # Tap throw east (charge 2 ticks, release)
    act = _zero_actions()
    act[0] = [0.0, 0.0, 1.0, 0.0, 0.0]
    for _ in range(2):
        sim.step(act)
    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    sim.step(act)

    snap = sim.get_snapshot()
    assert snap["players"][0]["boomerangs_held"] == 0
    assert len(snap["boomerangs"]) == 1
    assert any(e["type"] == "throw" for e in snap["events"])

    saw_returning = False
    caught = False
    max_x = -8.5
    for _ in range(140):
        sim.step(act)
        s = sim.get_snapshot()
        if s["boomerangs"]:
            b = s["boomerangs"][0]
            max_x = max(max_x, b["x"])
            if b["returning"]:
                saw_returning = True
        if s["players"][0]["boomerangs_held"] == 1 and len(s["boomerangs"]) == 0:
            caught = True
            break
    # Exact Unity tap throw (aimPower=0, speedLimit=45/1.7556, throwDur=0.45s) flies ~4.86 pd east (~ -3.64)
    assert max_x > -4.0, f"Tap-thrown boomerang did not fly out far enough (~4.86 pd expected): max_x={max_x}"
    assert saw_returning, "Normal boomerang should automatically transition to Returning at apex"
    assert caught, "Returning boomerang should whip back cleanly into owner's hand"

    # 2. Telekinetic Retrieve lifts a Dropped disc off the floor back to owner!
    sim.debug_set_player_pose(0, -8.5, -11.5, 0.0)
    # Spawn slow boomerang 6 pd away so it drops to floor
    sim.debug_spawn_boomerang(0, -2.5, -11.5, 0.5, 0.0, False)
    for _ in range(5):
        sim.step(act)
    assert sim.get_snapshot()["boomerangs"][0]["state"] == "dropped"

    # Hold throw_hold while unarmed -> telekinetic pull!
    act[0] = [0.0, 0.0, 1.0, 0.0, 0.0]
    saw_recall_event = False
    retrieved = False
    for _ in range(120):
        sim.step(act)
        s = sim.get_snapshot()
        if any(e["type"] == "recall" for e in s["events"]):
            saw_recall_event = True
        if s["players"][0]["boomerangs_held"] == 1 and len(s["boomerangs"]) == 0:
            retrieved = True
            break
    assert saw_recall_event, "Expected recall event on telekinetic pull"
    assert retrieved, "Telekinetic retrieve failed to pull dropped disc back to owner"


def test_pre_release_flick_curves_boomerang() -> None:
    env = BoomerangFuEnv(arena_id="crate_yard", active_players=1)
    env.reset(seed=33)
    sim = env.sim

    sim.debug_set_player_pose(0, -8.5, -8.54, 0.0)
    act = _zero_actions()
    # Aim east for 6 ticks, then flick northeast -> north over next 6 ticks while charging, then release
    for i in range(12):
        ang = 0.0 if i < 6 else (i - 5) * 0.14
        act[0] = [math.cos(ang), math.sin(ang), 1.0, 0.0, 0.0]
        sim.step(act)
    # Release
    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    sim.step(act)
    b0 = sim.get_snapshot()["boomerangs"][0]
    init_dir = math.atan2(b0["vy"], b0["vx"])

    # Step 15 ticks and check velocity angle curved noticeably
    for _ in range(15):
        sim.step(act)
    b1 = sim.get_snapshot()["boomerangs"][0]
    later_dir = math.atan2(b1["vy"], b1["vx"])
    angle_delta = abs(math.atan2(math.sin(later_dir - init_dir), math.cos(later_dir - init_dir)))
    assert angle_delta > 0.15, f"Expected pre-release flick to curve boomerang flight, delta={angle_delta:.3f} rad"


def test_mid_air_parry_deflects_without_killing() -> None:
    env = BoomerangFuEnv(arena_id="crate_yard", active_players=2)
    env.reset(seed=4)
    sim = env.sim

    # Open horizontal lane along y = -11.5 in crate_yard (no rocks in deflection path)
    sim.debug_set_player_pose(0, -8.5, -11.5, 0.0)
    sim.debug_set_player_pose(1, 0.0, -11.5, math.pi)
    sim.debug_spawn_boomerang(0, -1.6, -11.5, 24.0, 0.0, False)

    parried = False
    deflected_vx = 0.0
    act = _zero_actions()
    act[1] = [0.0, 0.0, 0.0, 0.0, 1.0]  # 3-button slash parries incoming boomerang
    for tick_i in range(20):
        if tick_i > 0:
            act[1] = [0.0, 0.0, 0.0, 0.0, 0.0]
        sim.step(act)
        snap = sim.get_snapshot()
        assert snap["players"][1]["alive"] is True, "Parrying player was killed by boomerang"
        if any(e["type"] == "parry" and e["killer_id"] == 1 for e in snap["events"]):
            parried = True
            assert len(snap["boomerangs"]) == 1
            deflected_vx = snap["boomerangs"][0]["vx"]
            break

    assert parried, "Expected mid-air parry event"
    # The deflect lands before this tick's disc movement (as in the recordings), so the
    # StartFreeform(2000) kick is already clamped to the disc speed limit here.
    assert deflected_vx < -10.0, f"Expected boomerang deflected left (vx < -10), got vx={deflected_vx}"


def test_merged_dash_slash_armed_vs_unarmed_and_slash_key_ignored() -> None:
    # 0. Default merged_dash_slash=False (true 3-button Unity parity): action[4] slashes!
    env_default = BoomerangFuEnv(arena_id="crate_yard", active_players=2)
    env_default.reset(seed=39)
    assert env_default.merged_dash_slash is False
    assert env_default.sim.merged_dash_slash is False
    env_default.sim.debug_set_player_pose(0, -2.0, -11.5, 0.0)
    env_default.sim.debug_set_player_pose(1, -0.7, -11.5, math.pi)
    act_slash = _zero_actions()
    act_slash[0] = [0.0, 0.0, 0.0, 0.0, 1.0]
    env_default.sim.step(act_slash)
    snap_def = env_default.sim.get_snapshot()
    assert snap_def["players"][0]["slashing"] is True
    assert any(e["type"] == "slash" for e in snap_def["events"])

    # 1. Explicit merged_dash_slash=True: action[4] alone does NOT slash
    env = BoomerangFuEnv(arena_id="crate_yard", active_players=2, merged_dash_slash=True)
    env.reset(seed=40)
    sim = env.sim
    assert env.merged_dash_slash is True
    assert sim.merged_dash_slash is True

    sim.debug_set_player_pose(0, -2.0, -11.5, 0.0)
    sim.debug_set_player_pose(1, -0.7, -11.5, math.pi)
    act = _zero_actions()
    act[0] = [0.0, 0.0, 0.0, 0.0, 1.0]  # legacy slash slot alone
    for _ in range(10):
        sim.step(act)
        snap = sim.get_snapshot()
        assert snap["players"][0]["slashing"] is False
        assert not any(e["type"] == "slash" for e in snap["events"])
        assert snap["players"][1]["alive"] is True

    # 2. Armed dash (boomerangs_held > 0): dashes AND slashes simultaneously without stopping dash, kills enemy
    sim.debug_set_player_pose(0, -2.2, -11.5, 0.0)
    sim.debug_set_player_pose(1, -0.5, -11.5, math.pi)
    act = _zero_actions()
    act[0] = [1.0, 0.0, 0.0, 1.0, 0.0]
    sim.step(act)
    snap0 = sim.get_snapshot()
    assert snap0["players"][0]["dashing"] is True, "Armed dash-slash must NOT cancel dash"
    assert snap0["players"][0]["slashing"] is True, "Armed dash must activate slash arc"
    ev_types = {e["type"] for e in snap0["events"]}
    assert "dash" in ev_types and "slash" in ev_types

    killed = not snap0["players"][1]["alive"]
    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    for _ in range(10):
        if killed:
            break
        sim.step(act)
        if not sim.get_snapshot()["players"][1]["alive"]:
            killed = True
    assert killed, "Armed dash-slash must kill adjacent enemy"

    # 3. Unarmed dash (boomerangs_held == 0): pure dash ONLY — no slash arc, no slash event, does NOT slice enemy
    env.reset(seed=41)
    sim.debug_set_player_pose(0, -2.2, -11.5, 0.0)
    sim.debug_set_player_pose(1, -0.5, -11.5, math.pi)
    # Spawn player 0's boomerang far away so player 0 is unarmed (boomerangs_held == 0)
    sim.debug_spawn_boomerang(0, -10.0, -11.5, 0.0, 0.0, False)
    assert sim.get_snapshot()["players"][0]["boomerangs_held"] == 0

    act = _zero_actions()
    act[0] = [1.0, 0.0, 0.0, 1.0, 0.0]
    sim.step(act)
    snap_u = sim.get_snapshot()
    assert snap_u["players"][0]["dashing"] is True, "Unarmed dash must still dash"
    assert snap_u["players"][0]["slashing"] is False, "Unarmed dash must NOT activate slash"
    assert any(e["type"] == "dash" for e in snap_u["events"])
    assert not any(e["type"] == "slash" for e in snap_u["events"])
    assert snap_u["players"][1]["alive"] is True

    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    for _ in range(12):
        sim.step(act)
        snap_u = sim.get_snapshot()
        assert snap_u["players"][0]["slashing"] is False
        assert not any(e["type"] == "slash" for e in snap_u["events"])
        assert snap_u["players"][1]["alive"] is True, "Unarmed dash must NOT slice enemy"


def test_all_five_powerups_and_max_three_stacking() -> None:
    # 1. Shield absorbs 1 lethal hit, grants 0.85s i-frames, then second hit kills
    env = BoomerangFuEnv(arena_id="crate_yard", active_players=2)
    env.reset(seed=5)
    sim = env.sim
    sim.debug_set_player_pose(0, -2.0, -11.5, 0.0)
    sim.debug_set_player_pose(1, -0.7, -11.5, math.pi)
    assert sim.debug_grant_powerup(1, "shield")
    assert sim.get_observations()[1, 10] == 1.0  # shield index 0

    act = _zero_actions()
    act[0] = [0.0, 0.0, 0.0, 0.0, 1.0]  # melee slash breaks shield
    shield_broke = False
    for step_i in range(15):
        if step_i > 0:
            act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
        sim.step(act)
        snap = sim.get_snapshot()
        if any(e["type"] == "shield_break" and e["victim_id"] == 1 for e in snap["events"]):
            shield_broke = True
            break
    assert shield_broke
    assert sim.get_snapshot()["players"][1]["alive"] is True
    assert sim.get_snapshot()["players"][1]["shield"] is False

    # Wait out 0.85s i-frames + slash cooldown (~60 ticks), then slash again -> kill!
    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    for _ in range(60):
        sim.step(act)
    sim.debug_set_player_pose(0, -2.0, -11.5, 0.0)
    sim.debug_set_player_pose(1, -0.7, -11.5, math.pi)
    act[0] = [0.0, 0.0, 0.0, 0.0, 1.0]
    killed = False
    for step_i in range(15):
        if step_i > 0:
            act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
        sim.step(act)
        if not sim.get_snapshot()["players"][1]["alive"]:
            killed = True
            break
    assert killed

    # 2. Caffeinated increases run speed by 1.4x
    env.reset(seed=6)
    sim = env.sim
    sim.debug_set_player_pose(0, -8.5, -8.54, 0.0)
    sim.debug_set_player_pose(1, -8.5, 8.54, 0.0)
    assert sim.debug_grant_powerup(1, "caffeinated")
    assert sim.get_observations()[1, 11] == 1.0  # caffeinated index 1

    act = _zero_actions()
    act[0] = [1.0, 0.0, 0.0, 0.0, 0.0]
    act[1] = [1.0, 0.0, 0.0, 0.0, 0.0]
    for _ in range(25):
        sim.step(act)
    snap = sim.get_snapshot()
    assert snap["players"][1]["x"] > snap["players"][0]["x"] + 0.8

    # 3. Extra Boomerang allows carrying & throwing 2 boomerangs simultaneously
    env.reset(seed=7)
    sim = env.sim
    sim.debug_set_player_pose(0, -8.5, -8.54, 0.0)
    sim.debug_set_player_pose(1, 8.5, 8.54, 0.0)
    assert sim.debug_grant_powerup(0, "extra_boomerang")
    assert sim.get_observations()[0, 12] == 1.0  # extra_boomerang index 2
    assert sim.get_snapshot()["players"][0]["boomerangs_held"] == 2

    act = _zero_actions()
    for _ in range(2):
        act[0] = [0.0, 0.0, 1.0, 0.0, 0.0]
        sim.step(act)
        act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
        sim.step(act)
    snap = sim.get_snapshot()
    assert snap["players"][0]["boomerangs_held"] == 0
    assert len(snap["boomerangs"]) == 2

    # 4. Explosive Grenade: 1.33s fuse, wall-occluded expanding blast, kills unoccluded enemy & respawns disc
    env = BoomerangFuEnv(arena_id="crate_yard", active_players=3)
    env.reset(seed=8)
    sim = env.sim
    # Rock at (2.848, -2.848, half=1.424) spans x in [1.42, 4.27], y in [-4.27, -1.42]
    # Place explosive disc at (0.0, -3.9) (clear of crate_yard_prop_02 at (0.65, -2.61)):
    # - Player 1 at (0.0, -6.8) is 2.9 pd south in clear LOS -> MUST DIE
    # - Player 2 at (5.2, -3.2) is 5.25 pd away (within 6.84 pd radius) BUT behind the rock -> MUST SURVIVE!
    # - Player 0 (owner) far away at (-8.5, 8.54) -> survives and disc respawns after 1.75s!
    sim.debug_set_player_pose(0, -8.5, 8.54, 0.0)
    sim.debug_set_player_pose(1, 0.0, -6.8, 0.0)
    sim.debug_set_player_pose(2, 5.2, -3.2, 0.0)
    assert sim.debug_grant_powerup(0, "explosive")
    assert sim.get_observations()[0, 13] == 1.0  # explosive index 3
    sim.debug_spawn_boomerang(0, 0.0, -3.9, 0.1, 0.0, True)

    act = _zero_actions()
    exploded = False
    for _ in range(110):  # 1.33s = 80 ticks + expansion
        sim.step(act)
        snap = sim.get_snapshot()
        if any(e["type"] == "explosion" for e in snap["events"]):
            exploded = True
    assert exploded, "Expected explosive grenade to detonate after 1.33s fuse"
    snap_end = sim.get_snapshot()
    assert snap_end["players"][1]["alive"] is False, "Unoccluded enemy inside blast radius must die"
    assert snap_end["players"][2]["alive"] is True, "Wall-occluded enemy behind rock must survive explosion"

    # Wait 1.75s (105 ticks) for explosive boomerang respawn on player 0
    for _ in range(110):
        sim.step(act)
    assert sim.get_snapshot()["players"][0]["boomerangs_held"] == 1, "Explosive disc should respawn after 1.75s"

    # 5. Max 3 stacked power-ups with Unity FIFO eviction (Player.cs:2981-2985)
    env = BoomerangFuEnv(arena_id="crate_yard", active_players=2)
    env.reset(seed=10)
    sim = env.sim
    assert sim.debug_grant_powerup(0, "shield") is True
    assert sim.debug_grant_powerup(0, "caffeinated") is True
    assert sim.debug_grant_powerup(0, "explosive") is True
    assert sim.debug_grant_powerup(0, "explosive") is False  # duplicate rejected
    assert sim.debug_grant_powerup(0, "extra_boomerang") is True  # evicts oldest ("shield")
    assert sim.get_snapshot()["players"][0]["powerups"] == ["caffeinated", "explosive", "extra_boomerang"]
    assert sim.debug_grant_powerup(0, "dash_through_walls") is True  # evicts "caffeinated"
    assert sim.get_snapshot()["players"][0]["powerups"] == ["explosive", "extra_boomerang", "dash_through_walls"]
    assert len(sim.get_snapshot()["players"][0]["powerups"]) == 3


def test_breakable_props() -> None:
    env = BoomerangFuEnv(arena_id="crate_yard", active_players=1)
    env.reset(seed=11)
    sim = env.sim

    # crate_yard_prop_01 is wood_crate at (-7.7855, -1.4378)
    sim.debug_set_player_pose(0, -9.2, -1.44, 0.0)
    act = _zero_actions()
    act[0] = [0.0, 0.0, 0.0, 0.0, 1.0]  # slash east at crate
    broke = False
    for step_i in range(15):
        if step_i > 0:
            act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
        sim.step(act)
        snap = sim.get_snapshot()
        if "crate_yard_prop_01" in snap["broken_prop_ids"]:
            broke = True
            assert any(e["type"] == "prop_break" for e in snap["events"])
            break
    assert broke, "Expected slash to break wood crate in crate_yard"


def test_water_hazard_kills_player_with_affordance_and_boomerang_flies_over() -> None:
    env = BoomerangFuEnv(arena_id="rooms", active_players=2)
    env.reset(seed=12)
    sim = env.sim

    # West water pond in rooms: x in [-13.33, -6.93], y in [-2.20, 2.04] (clear east entry at y = 0.0)
    # 1. Boomerang flies cleanly over water pond (spawn > pickup_radius from owner)
    sim.debug_set_player_pose(0, -3.5, 0.0, math.pi)
    sim.debug_set_player_pose(1, 5.0, 0.0, 0.0)
    sim.debug_spawn_boomerang(0, -6.5, 0.0, -25.0, 0.0, False)

    act = _zero_actions()
    crossed_water = False
    for _ in range(45):
        sim.step(act)
        booms = sim.get_snapshot()["boomerangs"]
        if booms and booms[0]["x"] < -11.5:
            crossed_water = True
            break
    assert crossed_water, "Boomerang should fly cleanly over water pond"

    # 2. Walking into water kills player after 9-point hazard entry + 0.66s water fallDuration (~40 ticks)
    sim.debug_set_player_pose(0, -6.2, 0.0, math.pi)
    act[0] = [-1.0, 0.0, 0.0, 0.0, 0.0]
    died_water = False
    death_tick = None
    for tick_i in range(1, 90):
        sim.step(act)
        snap = sim.get_snapshot()
        if any(e["type"] == "kill" and e["victim_id"] == 0 and e["cause"] == "water" for e in snap["events"]):
            died_water = True
            death_tick = tick_i
            break
    assert died_water, "Walking into water hazard should kill player after 0.66s water fall"
    assert death_tick is not None and death_tick >= 40, (
        f"Player should not die before 0.66s (~40 ticks) water fallDuration, died at tick {death_tick}"
    )


def test_sudden_death_shrinks_after_45s_and_kills_outside() -> None:
    env = BoomerangFuEnv(arena_id="rooms")
    env.reset(seed=13)
    sim = env.sim

    initial_r = sim.zone_radius
    sim.debug_set_tick(2700)  # 45.0s
    # Place player 0 near outer corner so shrinking zone hits them first, others near center
    sim.debug_set_player_pose(0, -10.25, 7.40, 0.0)
    for pid in range(1, 6):
        sim.debug_set_player_pose(pid, -2.5 + pid * 1.0, 0.0, 0.0)

    act = _zero_actions()
    for _ in range(240):
        sim.step(act)
    assert sim.zone_radius < initial_r - 3.0, "Sudden death zone should shrink after 45s"
    assert sim.get_snapshot()["players"][0]["alive"], "Shrinking boundary feeds 3.75s OOB countdown (no instant kill)"

    sd_kill = False
    for _ in range(450):
        sim.step(act)
        snap = sim.get_snapshot()
        if any(e["type"] == "kill" and e["victim_id"] == 0 and e["cause"] == "sudden_death" for e in snap["events"]):
            sd_kill = True
            break
    assert sd_kill, "Expected sudden-death OOB countdown to kill corner camper"


def test_bit_identical_determinism() -> None:
    def run_episode(seed: int) -> tuple[list[np.ndarray], list[dict], dict]:
        env = BoomerangFuEnv(arena_id="temple")
        obs, _ = env.reset(seed=seed)
        bots = {
            "player_0": RandomBot(seed=10),
            "player_1": ChaserBot(seed=20),
            "player_2": BoomerangSpammerBot(seed=30),
            "player_3": RandomBot(seed=40),
            "player_4": ChaserBot(seed=50),
            "player_5": BoomerangSpammerBot(seed=60),
        }
        obs_trace = [obs["player_0"].copy()]
        rew_trace = []
        for _ in range(300):
            if not env.agents:
                break
            acts = {a: bots[a].act(obs[a]) for a in env.agents}
            obs, rew, _, _, _ = env.step(acts)
            if "player_0" in obs:
                obs_trace.append(obs["player_0"].copy())
            rew_trace.append(rew)
        return obs_trace, rew_trace, env.get_snapshot()

    o1, r1, s1 = run_episode(777)
    o2, r2, s2 = run_episode(777)

    assert len(o1) == len(o2)
    for a, b in zip(o1, o2, strict=True):
        assert np.array_equal(a, b), "Observations diverged between identical seeded runs!"
    assert r1 == r2
    assert s1 == s2


def test_replay_save_load_and_schema_validation(tmp_path: Path) -> None:
    env = BoomerangFuEnv(arena_id="toaster", record_replay=True)
    obs, _ = env.reset(seed=42)
    bots = {
        "player_0": ChaserBot(seed=1),
        "player_1": BoomerangSpammerBot(seed=2),
        "player_2": ChaserBot(seed=3),
        "player_3": BoomerangSpammerBot(seed=4),
        "player_4": RandomBot(seed=5),
        "player_5": RandomBot(seed=6),
    }

    for _ in range(240):
        if not env.agents:
            break
        acts = {a: bots[a].act(obs[a]) for a in env.agents}
        obs, _, _, _, _ = env.step(acts)

    out_file = tmp_path / "test_replay.json"
    env.save_replay(out_file)
    loaded = load_replay(out_file)
    errors = validate_replay_dict(loaded)
    assert errors == [], f"Replay validation failed: {errors}"
    assert loaded["schema_version"] == 1
    assert loaded["hz"] == 60
    assert loaded["arena_id"] == "toaster"
    assert len(loaded["frames"]) >= 2


@pytest.mark.parametrize("arena_id", ["rooms", "temple", "crate_yard", "pinball", "toaster"])
def test_all_arenas_load_and_step_cleanly(arena_id: str) -> None:
    env = BoomerangFuEnv(arena_id=arena_id)
    obs, _ = env.reset(seed=99)
    assert len(obs) == 6
    for _ in range(120):
        if not env.agents:
            break
        acts = {a: env.action_space(a).sample() for a in env.agents}
        obs, _, _, _, _ = env.step(acts)
        env.sim.check_invariants()


def test_active_players_solo_and_duel() -> None:
    # 1. Solo mode (active_players=1): only player_0 spawns alive, no auto-end, no sudden-death shrink
    env = BoomerangFuEnv(arena_id="toaster", active_players=1)
    obs, _ = env.reset(seed=55)
    assert env.agents == ["player_0"]
    assert list(obs.keys()) == ["player_0"]

    snap0 = env.get_snapshot()
    assert snap0["players"][0]["alive"] is True
    assert snap0["players"][0]["boomerangs_held"] == 1
    for pid in range(1, 6):
        assert snap0["players"][pid]["alive"] is False
        assert snap0["players"][pid]["boomerangs_held"] == 0
        assert snap0["players"][pid]["kills"] == 0

    initial_zone = env.sim.zone_radius
    env.sim.debug_set_tick(2750)
    idle = {"player_0": np.zeros(5, dtype=np.float32)}
    for _ in range(120):
        obs, _, terms, truncs, _ = env.step(idle)
        assert not terms["player_0"]
        assert not truncs["player_0"]
        assert env.agents == ["player_0"]
    assert not env.sim.done
    assert math.isclose(env.sim.zone_radius, initial_zone, rel_tol=1e-6)

    # Walking player_0 into toaster water_2 from south (clear of wall_10) ends solo run cleanly after 0.66s fall
    env.sim.debug_set_player_pose(0, 12.8, -11.2, math.pi / 2.0)
    walk_n = {"player_0": np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)}
    for _ in range(95):
        if not env.agents:
            break
        env.step(walk_n)
    assert env.sim.done is True
    assert env.agents == []

    # 2. Duel mode (active_players=2 via reset options): 2 alive, ends when 1 remains
    obs2, _ = env.reset(seed=56, options={"arena_id": "crate_yard", "active_players": 2})
    assert env.agents == ["player_0", "player_1"]
    assert list(obs2.keys()) == ["player_0", "player_1"]
    snap2 = env.get_snapshot()
    assert snap2["players"][0]["alive"] is True
    assert snap2["players"][1]["alive"] is True
    for pid in range(2, 6):
        assert snap2["players"][pid]["alive"] is False
        assert snap2["players"][pid]["boomerangs_held"] == 0

    env.sim.debug_set_player_pose(0, -2.0, -11.5, 0.0)
    env.sim.debug_set_player_pose(1, -0.7, -11.5, math.pi)
    for step_i in range(20):
        if not env.agents:
            break
        acts = {
            "player_0": np.array([0.0, 0.0, 0.0, 0.0, 1.0 if step_i == 0 else 0.0], dtype=np.float32),
            "player_1": np.zeros(5, dtype=np.float32),
        }
        env.step(acts)
    assert env.sim.done is True
    assert env.sim.winner_id == 0
    assert env.agents == []


def test_boomerang_orbit_stage1_charge_and_stage2_free_shield() -> None:
    """Exact real Boomerang Fu Disc.cs:405-435 two-stage proximity orbit -> free Shield.

    - Stage 1: >1.0s Returning within orbit_charge_radius (5.6961 pd) -> orbit_charged=True,
      aim_power=1.0, orbit_progress >= 0.5, emits 'orbit_charged'. Does NOT grant shield if
      kept outside orbit_shield_radius (2.8480 pd).
    - Stage 2: additional 1.0s Returning within orbit_shield_radius (2.8480 pd) -> grants
      FREE Shield directly WITHOUT evicting 3 stacked power-ups (and works even when
      powerups_enabled=False), emits 'orbit_shield', updates obs[10] + opponent shield obs,
      and absorbs 1 lethal hit with shield_break!
    """
    env = BoomerangFuEnv(arena_id="temple", active_players=2, powerups_enabled=False, record_replay=True)
    env.reset(seed=101)
    sim = env.sim

    # Wide-open clear area in temple (9+ pd wall/hazard clearance around (10.0, 0.0))
    ox, oy = 10.0, 0.0
    sim.debug_set_player_pose(0, ox, oy, 0.0)
    sim.debug_set_player_pose(1, 16.0, 0.0, math.pi)
    sim.set_player_state(0, {"boomerangs_held": 0, "disarmed": True})

    # Pre-stack 3 distinct non-Shield power-ups on player 0
    assert sim.debug_grant_powerup(0, "caffeinated") is True
    assert sim.debug_grant_powerup(0, "extra_boomerang") is True
    assert sim.debug_grant_powerup(0, "explosive") is True
    sim.set_player_state(0, {"boomerangs_held": 0, "disarmed": True})
    assert set(sim.get_snapshot()["players"][0]["powerups"]) == {
        "caffeinated",
        "extra_boomerang",
        "explosive",
    }
    assert sim.get_snapshot()["players"][0]["shield"] is False

    # Place player 0's boomerang in Returning state at radius 3.8 pd (inside 5.6961, outside 2.8480)
    sim.debug_set_boomerang(
        0,
        0,
        "Returning",
        {
            "x": ox + 3.8,
            "y": oy,
            "vx": 0.0,
            "vy": 12.0,
            "can_collide_with_owner": True,
            "can_be_picked_up": True,
        },
    )

    zero_dict = {"player_0": np.zeros(5, dtype=np.float32), "player_1": np.zeros(5, dtype=np.float32)}
    stage1_events: list[dict] = []
    # Stage 1: hold disc orbiting at radius 3.8 pd for 65 ticks (> 1.0s)
    for tick_i in range(65):
        angle = tick_i * 0.12
        sim.set_boomerang_state(
            0,
            {
                "x": ox + 3.8 * math.cos(angle),
                "y": oy + 3.8 * math.sin(angle),
                "vx": -12.0 * math.sin(angle),
                "vy": 12.0 * math.cos(angle),
                "state": "returning",
            },
        )
        obs, _, _, _, _ = env.step(zero_dict)
        snap = env.get_snapshot()
        for ev in snap["events"]:
            if ev["type"] == "orbit_charged":
                stage1_events.append(ev)

    assert len(stage1_events) == 1, f"Expected exactly 1 orbit_charged event, got {stage1_events}"
    assert stage1_events[0]["killer_id"] == 0
    b_snap = env.get_snapshot()["boomerangs"][0]
    assert b_snap["orbit_charged"] is True
    assert 0.5 <= b_snap["orbit_progress"] < 0.6
    assert sim.get_boomerang_state(0)["aim_power"] == pytest.approx(1.0)
    # Still outside 2.8480 pd -> must NOT grant shield yet
    assert env.get_snapshot()["players"][0]["shield"] is False

    # Confirm staying at r = 3.8 pd for another 70 ticks STILL does not advance Stage 2
    for tick_i in range(70):
        angle = (65 + tick_i) * 0.12
        sim.set_boomerang_state(
            0,
            {
                "x": ox + 3.8 * math.cos(angle),
                "y": oy + 3.8 * math.sin(angle),
                "vx": -12.0 * math.sin(angle),
                "vy": 12.0 * math.cos(angle),
                "state": "returning",
            },
        )
        env.step(zero_dict)
    assert env.get_snapshot()["players"][0]["shield"] is False

    # Stage 2: tighten orbit inside orbit_shield_radius (< 2.8480 pd, outside catch radius ~1.24 pd)
    shield_events: list[dict] = []
    for tick_i in range(65):
        angle = tick_i * 0.16
        sim.set_boomerang_state(
            0,
            {
                "x": ox + 2.1 * math.cos(angle),
                "y": oy + 2.1 * math.sin(angle),
                "vx": -10.0 * math.sin(angle),
                "vy": 10.0 * math.cos(angle),
                "state": "returning",
            },
        )
        obs, _, _, _, _ = env.step(zero_dict)
        snap = env.get_snapshot()
        for ev in snap["events"]:
            if ev["type"] == "orbit_shield":
                shield_events.append(ev)

    assert len(shield_events) == 1, f"Expected exactly 1 orbit_shield event, got {shield_events}"
    assert shield_events[0]["killer_id"] == 0
    snap_after = env.get_snapshot()
    p0 = snap_after["players"][0]
    assert p0["shield"] is True
    # Must NOT evict ANY of the 3 stacked power-ups!
    assert set(p0["powerups"]) == {"caffeinated", "extra_boomerang", "explosive"}
    assert len(p0["powerups"]) == 3
    assert snap_after["boomerangs"][0]["orbit_progress"] == pytest.approx(1.0)
    # Observations immediately reflect the free shield (self index 10 + opponent's other-player shield slot)
    assert obs["player_0"][10] == 1.0
    assert obs["player_1"][15 + 6] == 1.0

    # Verify the free shield absorbs 1 lethal melee hit from player 1 while keeping all 3 stacked power-ups
    sim.debug_clear_boomerangs()
    sim.debug_set_player_pose(0, ox, oy, 0.0)
    sim.debug_set_player_pose(1, ox + 1.1, oy, math.pi)
    shield_broke = False
    for step_i in range(12):
        acts = {
            "player_0": np.zeros(5, dtype=np.float32),
            "player_1": np.array([-1.0, 0.0, 0.0, 0.0, 1.0 if step_i == 0 else 0.0], dtype=np.float32),
        }
        env.step(acts)
        if any(e["type"] == "shield_break" and e["victim_id"] == 0 for e in env.get_snapshot()["events"]):
            shield_broke = True
            break
    assert shield_broke, "Free orbit shield must absorb a lethal hit and emit shield_break"
    p0_post = env.get_snapshot()["players"][0]
    assert p0_post["alive"] is True
    assert p0_post["shield"] is False
    assert set(p0_post["powerups"]) == {"caffeinated", "extra_boomerang", "explosive"}

    # Replay validation on episode containing orbit_charged + orbit_shield
    from bfu_sim.replay import build_replay_dict

    replay = build_replay_dict(
        seed=101,
        arena_id="temple",
        arena=env.get_arena_dict(),
        frames=env._replay_frames,
        winner_id=env.sim.winner_id,
    )
    assert validate_replay_dict(replay) == []


def test_boomerang_orbit_resets_when_far_or_free() -> None:
    """Leaving orbit_charge_radius (>= 5.6961 pd) or transitioning to Free/Dropped resets orbit state."""
    env = BoomerangFuEnv(arena_id="crate_yard", active_players=2, powerups_enabled=False)
    env.reset(seed=102)
    sim = env.sim

    ox, oy = -2.0, -11.5
    sim.debug_set_player_pose(0, ox, oy, 0.0)
    sim.debug_set_player_pose(1, 6.0, -11.5, math.pi)
    sim.set_player_state(0, {"boomerangs_held": 0, "disarmed": True})

    # Seed an already orbit-charged Returning boomerang inside radius, then move it outside 5.70 pd
    sim.debug_set_boomerang(
        0,
        0,
        "Returning",
        {
            "x": ox + 6.2,
            "y": oy,
            "vx": 0.0,
            "vy": 10.0,
            "orbit_timer": 1.4,
            "orbit_is_charged": True,
            "can_collide_with_owner": True,
        },
    )
    zero = _zero_actions()
    sim.step(zero)
    b0 = sim.get_snapshot()["boomerangs"][0]
    assert b0["orbit_charged"] is False
    assert b0["orbit_progress"] == 0.0

    # Seed an orbit-charged disc in Free state right next to owner -> must immediately reset
    sim.debug_set_boomerang(
        0,
        0,
        "Free",
        {
            "x": ox + 2.5,
            "y": oy,
            "vx": 0.0,
            "vy": 15.0,
            "orbit_timer": 1.5,
            "orbit_is_charged": True,
            "can_collide_with_owner": True,
        },
    )
    sim.step(zero)
    b1 = sim.get_snapshot()["boomerangs"][0]
    assert b1["orbit_charged"] is False
    assert b1["orbit_progress"] == 0.0


def test_boomerang_trigger_orbiter_tangential_launch() -> None:
    """Pressing Throw while unarmed with an orbit-charged Returning disc triggers TriggerOrbiter.

    Slings the boomerang tangentially along its velocity at orbiter_launch_speed (~34.18 pd/s),
    resets orbit_charged/orbit_progress, emits 'orbiter_launch', and validates in replay schema.
    """
    env = BoomerangFuEnv(arena_id="crate_yard", active_players=2, powerups_enabled=False, record_replay=True)
    env.reset(seed=103)
    sim = env.sim

    ox, oy = -2.0, -11.5
    sim.debug_set_player_pose(0, ox, oy, 0.0)
    sim.debug_set_player_pose(1, 6.0, -11.5, math.pi)
    sim.set_player_state(0, {"boomerangs_held": 0, "disarmed": True})

    # Place an orbit-charged Returning disc at (ox + 2.2, oy) moving tangentially along +Y (0, 20.0)
    sim.debug_set_boomerang(
        0,
        0,
        "Returning",
        {
            "x": ox + 2.2,
            "y": oy,
            "vx": 0.0,
            "vy": 20.0,
            "orbit_timer": 1.3,
            "orbit_is_charged": True,
            "aim_power": 1.0,
            "can_collide_with_owner": True,
        },
    )

    # Press Throw while unarmed (rising edge of throw_hold)
    throw_press = {
        "player_0": np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "player_1": np.zeros(5, dtype=np.float32),
    }
    env.step(throw_press)
    snap = env.get_snapshot()

    launch_events = [e for e in snap["events"] if e["type"] == "orbiter_launch"]
    assert len(launch_events) == 1, f"Expected 1 orbiter_launch event, got {snap['events']}"
    assert launch_events[0]["killer_id"] == 0
    # Must NOT have emitted a spurious recall on the same press
    assert not any(e["type"] == "recall" for e in snap["events"])

    b = snap["boomerangs"][0]
    assert b["state"] == "flying"
    assert b["returning"] is False
    assert b["orbit_charged"] is False
    assert b["orbit_progress"] == 0.0
    spd = math.hypot(b["vx"], b["vy"])
    assert math.isclose(spd, 34.1764, rel_tol=0.02), f"Expected ~34.18 pd/s launch speed, got {spd:.3f}"
    assert b["vy"] > 33.0 and abs(b["vx"]) < 0.5, f"Expected tangential +Y launch, got ({b['vx']}, {b['vy']})"

    # Holding throw for another tick and releasing must not emit recall or throw
    env.step(throw_press)
    assert not any(e["type"] in ("recall", "throw", "orbiter_launch") for e in env.get_snapshot()["events"])
    env.step({"player_0": np.zeros(5, dtype=np.float32), "player_1": np.zeros(5, dtype=np.float32)})
    assert not any(e["type"] in ("recall", "throw", "orbiter_launch") for e in env.get_snapshot()["events"])

    from bfu_sim.replay import build_replay_dict

    replay = build_replay_dict(
        seed=103,
        arena_id="crate_yard",
        arena=env.get_arena_dict(),
        frames=env._replay_frames,
        winner_id=env.sim.winner_id,
    )
    assert validate_replay_dict(replay) == []
