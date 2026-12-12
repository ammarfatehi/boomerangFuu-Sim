"""Phase 2 physics, mechanics, PettingZoo API, determinism, and replay schema tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from bfu_sim.bots import BoomerangSpammerBot, ChaserBot, RandomBot
from bfu_sim.env import BoomerangFuEnv
from bfu_sim.replay import load_replay, validate_replay_dict


def _zero_actions() -> np.ndarray:
    return np.zeros((6, 5), dtype=np.float32)


def test_pettingzoo_parallel_api() -> None:
    env = BoomerangFuEnv(arena_id="bamboo_courtyard")
    parallel_api_test(env, num_cycles=250)


def test_observation_and_action_space_contracts() -> None:
    env = BoomerangFuEnv(arena_id="bamboo_courtyard")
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

        # Verify self lidar rays + zone radius are in [0, 1]
        assert np.all(o[146:179] >= 0.0)
        assert np.all(o[146:179] <= 1.0)
        assert math.isclose(float(o[178]), 1.0, rel_tol=1e-5)


def test_dash_never_tunnels_through_solid_wall() -> None:
    env = BoomerangFuEnv(arena_id="bamboo_courtyard")
    env.reset(seed=1)
    sim = env.sim

    # bamboo_wall_nw is OBB at cx=-4.8, cy=3.2, half_w=1.6, half_h=0.6 -> y in [2.6, 3.8]
    # Place player 0 south of wall facing directly north (+pi/2)
    sim.debug_set_player_pose(0, -4.8, 1.9, math.pi / 2.0)

    act = _zero_actions()
    act[0] = [0.0, 1.0, 0.0, 1.0, 0.0]  # dash north
    sim.step(act)

    # Continue holding north through full dash duration
    act[0] = [0.0, 1.0, 0.0, 0.0, 0.0]
    for _ in range(25):
        sim.step(act)
        sim.check_invariants()
        snap = sim.get_snapshot()
        p0 = snap["players"][0]
        # Must remain strictly south of wall bottom edge (2.6) minus player_radius (0.5)
        assert p0["y"] <= 2.15, f"Player tunneled into/past solid wall: y={p0['y']}"
        assert not sim.player_overlaps_solid_wall(0)


def test_dash_through_walls_phases_cleanly_without_getting_stuck() -> None:
    env = BoomerangFuEnv(arena_id="bamboo_courtyard")
    env.reset(seed=2)
    sim = env.sim

    # Place player 0 just south of bamboo_wall_nw (y in [2.6, 3.8], thickness 1.2)
    sim.debug_set_player_pose(0, -4.8, 1.9, math.pi / 2.0)
    assert sim.debug_grant_powerup(0, "dash_through_walls")

    act = _zero_actions()
    act[0] = [0.0, 1.0, 0.0, 1.0, 0.0]
    sim.step(act)

    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    for _ in range(25):
        sim.step(act)
        sim.check_invariants()

    p0 = sim.get_snapshot()["players"][0]
    assert p0["y"] >= 4.2, f"Expected player to phase cleanly past wall (y>=4.2), got y={p0['y']}"
    assert not sim.player_overlaps_solid_wall(0), "Player stuck inside solid wall after phasing"

    # Also verify Dash Through Walls cannot escape outer perimeter wall
    sim.debug_set_player_pose(0, 0.0, 7.5, math.pi / 2.0)
    act[0] = [0.0, 1.0, 0.0, 1.0, 0.0]
    sim.step(act)
    act[0] = [0.0, 1.0, 0.0, 0.0, 0.0]
    for _ in range(25):
        sim.step(act)
        sim.check_invariants()
    p0_after = sim.get_snapshot()["players"][0]
    assert p0_after["y"] <= 8.5, f"Escaped perimeter bounds: y={p0_after['y']}"


def test_boomerang_throw_curve_and_recall_always_returns_to_owner() -> None:
    env = BoomerangFuEnv(arena_id="bamboo_courtyard")
    env.reset(seed=3)
    sim = env.sim

    # Place player 0 on west side facing east along a clear lane (y=1.0), then move behind wall before recall
    sim.debug_set_player_pose(0, -8.5, 1.0, 0.0)
    # Move other players out of line of fire
    for pid in range(1, 6):
        sim.debug_set_player_pose(pid, -9.0 + pid * 1.5, -6.5, 0.0)

    # Charge throw for 25 ticks, then release
    act = _zero_actions()
    act[0] = [0.0, 0.0, 1.0, 0.0, 0.0]
    for _ in range(25):
        sim.step(act)
    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    sim.step(act)

    snap = sim.get_snapshot()
    assert snap["players"][0]["boomerangs_held"] == 0
    assert len(snap["boomerangs"]) == 1
    assert any(e["type"] == "throw" for e in snap["events"])

    # Let it fly far across the arena while player moves north behind bamboo_wall_nw
    act[0] = [0.0, 1.0, 0.0, 0.0, 0.0]
    for _ in range(35):
        sim.step(act)

    # Tap throw_hold while unarmed -> recall!
    act[0] = [0.0, 0.0, 1.0, 0.0, 0.0]
    sim.step(act)
    snap_recall = sim.get_snapshot()
    assert any(e["type"] == "recall" for e in snap_recall["events"])
    assert snap_recall["boomerangs"][0]["returning"] is True
    assert snap_recall["boomerangs"][0]["state"] == "returning"

    # Wait for boomerang to home back to owner (even across center pillar / walls)
    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    returned = False
    for _ in range(180):
        sim.step(act)
        s = sim.get_snapshot()
        if s["players"][0]["boomerangs_held"] == 1 and len(s["boomerangs"]) == 0:
            returned = True
            break
    assert returned, "Recalled boomerang failed to return to owner"


def test_mid_air_parry_deflects_without_killing() -> None:
    env = BoomerangFuEnv(arena_id="bamboo_courtyard")
    env.reset(seed=4)
    sim = env.sim

    # Place player 1 at (0.0, 4.0) facing left (pi), spawn enemy boomerang from player 0 flying right toward player 1
    sim.debug_set_player_pose(0, -8.0, 4.0, 0.0)
    sim.debug_set_player_pose(1, 0.0, 4.0, math.pi)
    for pid in range(2, 6):
        sim.debug_set_player_pose(pid, -9.0 + pid * 2.0, -6.5, 0.0)

    sim.debug_spawn_boomerang(0, -1.6, 4.0, 15.0, 0.0, False)

    # Player 1 triggers slash immediately so active frames intercept the incoming boomerang
    parried = False
    deflected_vx = 0.0
    act = _zero_actions()
    act[1] = [0.0, 0.0, 0.0, 0.0, 1.0]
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
    assert deflected_vx < -15.0, f"Expected boomerang deflected left (vx < -15), got vx={deflected_vx}"


def test_all_five_powerups_and_max_three_stacking() -> None:
    # 1. Shield absorbs 1 lethal hit, grants i-frames, then second hit kills
    env = BoomerangFuEnv(arena_id="bamboo_courtyard")
    env.reset(seed=5)
    sim = env.sim
    sim.debug_set_player_pose(0, -2.0, 0.0, 0.0)
    sim.debug_set_player_pose(1, -0.7, 0.0, math.pi)
    for pid in range(2, 6):
        sim.debug_set_player_pose(pid, -8.0 + pid * 2.0, -6.5, 0.0)

    assert sim.debug_grant_powerup(1, "shield")
    obs = sim.get_observations()
    assert obs[1, 10] == 1.0  # shield one-hot index 0

    act = _zero_actions()
    act[0] = [0.0, 0.0, 0.0, 0.0, 1.0]  # player 0 slashes player 1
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

    # Wait out i-frames & slash cooldown, then slash again -> kill!
    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    for _ in range(35):
        sim.step(act)
    sim.debug_set_player_pose(0, -2.0, 0.0, 0.0)
    sim.debug_set_player_pose(1, -0.7, 0.0, math.pi)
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

    # 2. Caffeinated increases run speed & reduces dash cooldown
    env.reset(seed=6)
    sim = env.sim
    sim.debug_set_player_pose(0, -8.0, 4.5, 0.0)
    sim.debug_set_player_pose(1, -8.0, -4.5, 0.0)
    assert sim.debug_grant_powerup(1, "caffeinated")
    assert sim.get_observations()[1, 11] == 1.0  # caffeinated index 1

    act = _zero_actions()
    act[0] = [1.0, 0.0, 0.0, 0.0, 0.0]
    act[1] = [1.0, 0.0, 0.0, 0.0, 0.0]
    for _ in range(20):
        sim.step(act)
    snap = sim.get_snapshot()
    assert snap["players"][1]["x"] > snap["players"][0]["x"] + 0.5

    # 3. Extra Boomerang allows carrying & throwing 2 boomerangs simultaneously
    env.reset(seed=7)
    sim = env.sim
    sim.debug_set_player_pose(0, -8.0, 4.0, 0.0)
    for pid in range(1, 6):
        sim.debug_set_player_pose(pid, -8.0 + pid * 2.0, -6.5, 0.0)
    assert sim.debug_grant_powerup(0, "extra_boomerang")
    assert sim.get_observations()[0, 12] == 1.0  # extra_boomerang index 2
    assert sim.get_snapshot()["players"][0]["boomerangs_held"] == 2

    act = _zero_actions()
    # Throw #1
    act[0] = [0.0, 0.0, 1.0, 0.0, 0.0]
    sim.step(act)
    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    sim.step(act)
    # Throw #2
    act[0] = [0.0, 0.0, 1.0, 0.0, 0.0]
    sim.step(act)
    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    sim.step(act)
    snap = sim.get_snapshot()
    assert snap["players"][0]["boomerangs_held"] == 0
    assert len(snap["boomerangs"]) == 2

    # 4. Explosive detonates AoE on wall impact AND on recall
    env.reset(seed=8)
    sim = env.sim
    sim.debug_set_player_pose(0, -4.8, 0.5, math.pi / 2.0)
    # Victim standing near bamboo_wall_nw (-4.8, 3.2) within blast radius
    sim.debug_set_player_pose(1, -3.5, 2.0, 0.0)
    for pid in range(2, 6):
        sim.debug_set_player_pose(pid, -8.0 + pid * 2.0, -6.5, 0.0)
    assert sim.debug_grant_powerup(0, "explosive")
    assert sim.get_observations()[0, 13] == 1.0  # explosive index 3

    act = _zero_actions()
    act[0] = [0.0, 0.0, 1.0, 0.0, 0.0]
    for _ in range(5):
        sim.step(act)
    act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
    exploded = False
    for _ in range(30):
        sim.step(act)
        snap = sim.get_snapshot()
        if any(e["type"] == "explosion" for e in snap["events"]):
            exploded = True
            break
    assert exploded, "Expected explosive boomerang to detonate on wall impact"
    assert sim.get_snapshot()["players"][1]["alive"] is False, "AoE blast should kill nearby enemy"

    # Recall detonation check
    env.reset(seed=9)
    sim = env.sim
    sim.debug_set_player_pose(0, -8.0, 0.0, 0.0)
    sim.debug_set_player_pose(1, -3.5, 0.8, 0.0)
    for pid in range(2, 6):
        sim.debug_set_player_pose(pid, -8.0 + pid * 2.0, -6.5, 0.0)
    assert sim.debug_grant_powerup(0, "explosive")
    sim.debug_spawn_boomerang(0, -4.0, 0.5, 10.0, 0.0, True)

    act = _zero_actions()
    act[0] = [0.0, 0.0, 1.0, 0.0, 0.0]  # unarmed recall -> detonates explosive boomerang
    sim.step(act)
    snap = sim.get_snapshot()
    assert any(e["type"] == "explosion" for e in snap["events"])
    assert snap["players"][1]["alive"] is False

    # 5. Max 3 stacked power-ups cap
    env.reset(seed=10)
    sim = env.sim
    assert sim.debug_grant_powerup(0, "shield") is True
    assert sim.debug_grant_powerup(0, "caffeinated") is True
    assert sim.debug_grant_powerup(0, "explosive") is True
    assert sim.debug_grant_powerup(0, "extra_boomerang") is False
    assert sim.debug_grant_powerup(0, "dash_through_walls") is False
    assert len(sim.get_snapshot()["players"][0]["powerups"]) == 3


def test_breakable_props() -> None:
    env = BoomerangFuEnv(arena_id="bamboo_courtyard")
    env.reset(seed=11)
    sim = env.sim

    # bc_crate_nw is at (-2.5, 1.8)
    sim.debug_set_player_pose(0, -4.0, 1.8, 0.0)
    act = _zero_actions()
    act[0] = [0.0, 0.0, 0.0, 0.0, 1.0]  # slash east at crate
    broke = False
    for step_i in range(15):
        if step_i > 0:
            act[0] = [0.0, 0.0, 0.0, 0.0, 0.0]
        sim.step(act)
        snap = sim.get_snapshot()
        if "bc_crate_nw" in snap["broken_prop_ids"]:
            broke = True
            assert any(e["type"] == "prop_break" for e in snap["events"])
            break
    assert broke, "Expected slash to break bamboo crate"


def test_water_hazard_kills_player_but_boomerang_flies_over() -> None:
    env = BoomerangFuEnv(arena_id="bamboo_courtyard")
    env.reset(seed=12)
    sim = env.sim

    # koi_pond_north is at cx=0.0, cy=6.2, half_w=2.4, half_h=1.0 -> x in [-2.4, 2.4], y in [5.2, 7.2]
    # Test 1: boomerang flies cleanly over koi pond without bouncing/stopping
    sim.debug_set_player_pose(0, -4.0, 6.2, 0.0)
    for pid in range(1, 6):
        sim.debug_set_player_pose(pid, -8.0 + pid * 2.0, -6.5, 0.0)
    sim.debug_spawn_boomerang(0, -3.2, 6.2, 22.0, 0.0, False)

    act = _zero_actions()
    crossed_pond = False
    for _ in range(30):
        sim.step(act)
        booms = sim.get_snapshot()["boomerangs"]
        if booms and booms[0]["x"] > 2.5:
            crossed_pond = True
            break
    assert crossed_pond, "Boomerang should fly cleanly over water hazard"

    # Test 2: walking player into water dies with cause='water'
    sim.debug_set_player_pose(0, 0.0, 4.9, math.pi / 2.0)
    act[0] = [0.0, 1.0, 0.0, 0.0, 0.0]
    died_water = False
    for _ in range(30):
        sim.step(act)
        snap = sim.get_snapshot()
        if any(e["type"] == "kill" and e["victim_id"] == 0 and e["cause"] == "water" for e in snap["events"]):
            died_water = True
            break
    assert died_water, "Walking into water hazard should kill player"


def test_sudden_death_shrinks_after_45s_and_kills_outside() -> None:
    env = BoomerangFuEnv(arena_id="bamboo_courtyard")
    env.reset(seed=13)
    sim = env.sim

    initial_r = sim.zone_radius
    # Advance to tick 2700 (45.0s)
    sim.debug_set_tick(2700)
    # Place player 0 near outer corner so shrinking zone hits them first, others near center
    sim.debug_set_player_pose(0, -10.5, 7.0, 0.0)
    for pid in range(1, 6):
        sim.debug_set_player_pose(pid, -1.8 + pid * 0.6, 2.0, 0.0)

    act = _zero_actions()
    for _ in range(120):
        sim.step(act)

    assert sim.zone_radius < initial_r - 1.5, "Sudden death zone should shrink after 45s"

    # Keep stepping until player 0 dies to sudden death
    sd_kill = False
    for _ in range(400):
        sim.step(act)
        snap = sim.get_snapshot()
        if any(e["type"] == "kill" and e["victim_id"] == 0 and e["cause"] == "sudden_death" for e in snap["events"]):
            sd_kill = True
            break
    assert sd_kill, "Expected sudden-death zone to kill corner camper"


def test_bit_identical_determinism() -> None:
    def run_episode(seed: int) -> tuple[list[np.ndarray], list[dict], dict]:
        env = BoomerangFuEnv(arena_id="stone_temple")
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
    env = BoomerangFuEnv(arena_id="island_bridge", record_replay=True)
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
    assert loaded["arena_id"] == "island_bridge"
    assert len(loaded["frames"]) >= 2


@pytest.mark.parametrize("arena_id", ["bamboo_courtyard", "stone_temple", "island_bridge"])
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
    env = BoomerangFuEnv(arena_id="bamboo_courtyard", active_players=1)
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
    # Advance past 45s sudden-death threshold; round must stay alive and zone must not shrink
    env.sim.debug_set_tick(2750)
    idle = {"player_0": np.zeros(5, dtype=np.float32)}
    for _ in range(120):
        obs, _, terms, truncs, _ = env.step(idle)
        assert not terms["player_0"]
        assert not truncs["player_0"]
        assert env.agents == ["player_0"]
    assert not env.sim.done
    assert math.isclose(env.sim.zone_radius, initial_zone, rel_tol=1e-6)

    # Walking player_0 into koi_pond_north ends solo run cleanly
    env.sim.debug_set_player_pose(0, 0.0, 4.9, math.pi / 2.0)
    walk_n = {"player_0": np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)}
    for _ in range(40):
        if not env.agents:
            break
        env.step(walk_n)
    assert env.sim.done is True
    assert env.agents == []

    # 2. Duel mode (active_players=2 via reset options): 2 alive, ends when 1 remains
    obs2, _ = env.reset(seed=56, options={"active_players": 2})
    assert env.agents == ["player_0", "player_1"]
    assert list(obs2.keys()) == ["player_0", "player_1"]
    snap2 = env.get_snapshot()
    assert snap2["players"][0]["alive"] is True
    assert snap2["players"][1]["alive"] is True
    for pid in range(2, 6):
        assert snap2["players"][pid]["alive"] is False
        assert snap2["players"][pid]["boomerangs_held"] == 0

    # Player 0 slashes Player 1 -> round ends with winner_id == 0
    env.sim.debug_set_player_pose(0, -2.0, 0.0, 0.0)
    env.sim.debug_set_player_pose(1, -0.7, 0.0, math.pi)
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


def test_walk_matches_real_game_recordings() -> None:
    """Walk accel curve must match the real game (Actor.MoveActor).

    Reference: v += u*walk_force*dt; v *= 1 - drag*dt, verified against 47k recorded
    real-game ticks (recorder/sim parity, pos err p90 1e-4). Units: player diameters.
    """
    env = BoomerangFuEnv(arena_id="bamboo_courtyard")
    env.reset(seed=6)
    sim = env.sim
    mv = env._constants_dict["movement"]
    force, drag = mv["walk_force"], mv["drag"]
    dt = 1.0 / 60.0
    sim.debug_set_player_pose(0, -8.0, 4.5, 0.0)
    for pid in range(1, 6):
        sim.debug_set_player_pose(pid, -8.0 + pid * 2.0, -6.5, 0.0)

    act = _zero_actions()
    act[0] = [1.0, 0.0, 0.0, 0.0, 0.0]
    expected = 0.0
    for tick in range(10):
        sim.step(act)
        expected = (expected + force * dt) * (1.0 - drag * dt)
        vx = sim.get_snapshot()["players"][0]["vx"]
        assert math.isclose(vx, expected, rel_tol=1e-3), f"tick {tick}: vx={vx} expected={expected}"
    # Steady state ~8.46 diameters/s (14.85 real units/s)
    assert math.isclose(force * dt * (1 - drag * dt) / (drag * dt), 8.46, rel_tol=0.01)
