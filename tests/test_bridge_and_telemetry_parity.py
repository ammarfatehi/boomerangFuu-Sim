"""Automated bridge-parity, observation-parity, replay, and tournament reproducibility tests."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bfu_sim._sim_core import SimCore
from bfu_sim.bots import ChaserBot
from bfu_sim.replay import build_replay_dict, load_replay, validate_replay_dict
from scripts.check_bridge_parity import _build_aligned_sim_core
from scripts.run_live_game import MockBfuBridgeServer, run_live_session
from scripts.run_tournament import run_tournament
from scripts.validate_agent import run_live_env_check
from training.bridge_obs import (
    PLAYER_DIAMETER_WU,
    BridgeObsConverter,
    arena_pos_to_unity_wu,
    bridge_tick_to_replay_frame,
    load_arena_dict,
    load_game_constants,
    sim_action_to_bridge_cmd,
    unity_vec_to_arena,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _ConstantMoveAgent:
    """Deterministic test agent that outputs a constant canonical arena move vector."""

    def __init__(self, mx: float = 1.0, my: float = 0.0) -> None:
        self._action = np.array([mx, my, 0.0, 0.0, 0.0], dtype=np.float32)

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self._action.copy()


@pytest.mark.parametrize(
    ("arena_id", "expected_rot_deg"),
    [
        ("pinball", 180.0),
        ("big_raft", 45.0),
        ("bridges", 141.0),
        ("mist", 140.0),
    ],
)
def test_action_rotation_roundtrip_rotated_arenas(
    arena_id: str, expected_rot_deg: float
) -> None:
    """sim_action_to_bridge_cmd rotates canonical actions by +box_rot_deg into Unity frame."""
    arena = load_arena_dict(arena_id)
    conv = BridgeObsConverter(arena)
    assert math.isclose(conv.box_rot_deg, expected_rot_deg, abs_tol=1e-4)

    for mx, my in [(1.0, 0.0), (0.0, 1.0), (-0.6, 0.8), (0.5, -0.5)]:
        act = np.array([mx, my, 1.0, 1.0, 0.0], dtype=np.float32)
        cmd = sim_action_to_bridge_cmd(
            act, slot=0, tick=5, box_rot_deg=conv.box_rot_deg
        )
        umx, umy = cmd["move"]

        # Expected Unity vector is R(+box_rot_deg) @ [mx, my]
        rad = math.radians(expected_rot_deg)
        exp_x = mx * math.cos(rad) - my * math.sin(rad)
        exp_y = mx * math.sin(rad) + my * math.cos(rad)
        assert math.isclose(umx, exp_x, abs_tol=1e-3)
        assert math.isclose(umy, exp_y, abs_tol=1e-3)

        # Rotating back via unity_vec_to_arena must recover canonical [mx, my]
        rmx, rmy = unity_vec_to_arena(umx, umy, arena, scale=1.0)
        assert math.isclose(rmx, mx, abs_tol=1e-3)
        assert math.isclose(rmy, my, abs_tol=1e-3)


def test_action_edge_trigger_vs_level_trigger() -> None:
    """Verify rising-edge default vs optional level-triggered dash/attack semantics."""
    held = np.array([0.5, 0.0, 1.0, 1.0, 1.0], dtype=np.float32)
    released = np.array([0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    prev_edge: dict[str, Any] = {"dash": False, "attack": False, "throw_held": False}
    c0 = sim_action_to_bridge_cmd(held, slot=0, tick=0, prev_state=prev_edge, edge_trigger=True)
    c1 = sim_action_to_bridge_cmd(held, slot=0, tick=1, prev_state=prev_edge, edge_trigger=True)
    c2 = sim_action_to_bridge_cmd(released, slot=0, tick=2, prev_state=prev_edge, edge_trigger=True)
    c3 = sim_action_to_bridge_cmd(held, slot=0, tick=3, prev_state=prev_edge, edge_trigger=True)
    assert (c0["dash"], c0["attack"], c0["throw_held"]) == (True, True, True)
    assert (c1["dash"], c1["attack"], c1["throw_held"]) == (False, False, True)
    assert (c2["dash"], c2["attack"], c2["throw_held"]) == (False, False, False)
    assert (c3["dash"], c3["attack"], c3["throw_held"]) == (True, True, True)

    prev_level: dict[str, Any] = {"dash": False, "attack": False, "throw_held": False}
    l0 = sim_action_to_bridge_cmd(held, slot=0, tick=0, prev_state=prev_level, edge_trigger=False)
    l1 = sim_action_to_bridge_cmd(held, slot=0, tick=1, prev_state=prev_level, edge_trigger=False)
    assert (l0["dash"], l0["attack"], l0["throw_held"]) == (True, True, True)
    assert (l1["dash"], l1["attack"], l1["throw_held"]) == (True, True, True)


@pytest.mark.parametrize(
    "arena_id",
    ["rooms", "pinball", "big_raft", "bridges", "mist", "turnstile", "trap_maze_2", "square", "washer", "whisk", "spin", "drift", "split", "falling_2"],
)
def test_bridge_obs_vs_sim_core_parity_across_arenas(arena_id: str) -> None:
    """BridgeObsConverter.build_obs() matches SimCore.get_observations() on standard, rotated, offset, and floor-hazard arenas."""
    constants = load_game_constants()
    arena = load_arena_dict(arena_id)
    consts_json = json.dumps(constants)
    arena_json = json.dumps(arena)

    for active_players in (4, 6):
        sim = SimCore(
            consts_json,
            arena_json,
            seed=123,
            active_players=active_players,
            powerups_enabled=True,
            merged_dash_slash=False,
        )
        converter = BridgeObsConverter(arena, constants_dict=constants)
        rng = np.random.default_rng(77 + active_players)

        for step_idx in range(30):
            if step_idx > 0:
                acts = np.zeros((6, 5), dtype=np.float32)
                for p in range(active_players):
                    acts[p, 0] = float(rng.uniform(-1.0, 1.0))
                    acts[p, 1] = float(rng.uniform(-1.0, 1.0))
                    acts[p, 2] = 1.0 if (step_idx % 8) < 4 else 0.0
                    acts[p, 3] = 1.0 if step_idx == 5 else 0.0
                    acts[p, 4] = 1.0 if step_idx == 10 else 0.0
                sim.step(acts)

            sim_obs = np.asarray(sim.get_observations(), dtype=np.float32)
            snap = sim.get_snapshot()
            tick_msg = MockBfuBridgeServer.snapshot_to_bridge_tick(
                snap,
                arena,
                tick=step_idx,
                round_num=1,
                scene_name=arena_id,
                active_players=active_players,
                controlled_slots={0, 1},
            )

            for slot in range(active_players):
                if not snap["players"][slot]["alive"]:
                    continue
                # Mirrored spawn points: two opponents exactly as far away sort by float rounding.
                me = snap["players"][slot]
                d2 = sorted((q["x"] - me["x"]) ** 2 + (q["y"] - me["y"]) ** 2 for q in snap["players"] if q["alive"] and q is not me)
                if any(b - a < 1e-3 for a, b in zip(d2, d2[1:])):
                    continue
                bridge_obs = converter.build_obs(tick_msg, slot)
                diff = np.abs(bridge_obs - sim_obs[slot])
                max_diff = float(np.max(diff))
                worst_idx = int(np.argmax(diff))
                assert max_diff < 2e-3, (
                    f"Obs parity mismatch on arena={arena_id} active={active_players} "
                    f"tick={step_idx} slot={slot} idx={worst_idx}: "
                    f"bridge={bridge_obs[worst_idx]:.6f} vs sim={sim_obs[slot, worst_idx]:.6f} "
                    f"(max_diff={max_diff:.6f})"
                )

            # Inactive slots (>= active_players) must match sim_core's zero-filled row
            for inactive_slot in range(active_players, 6):
                bridge_obs = converter.build_obs(tick_msg, inactive_slot)
                assert np.allclose(bridge_obs, sim_obs[inactive_slot], atol=1e-6)


def test_spawning_book_filtering_and_alive_first_opponent_sorting() -> None:
    """Spawning books are excluded from obs/replay; living opponents sort ahead of zeroed dead slots."""
    arena = load_arena_dict("rooms")
    conv = BridgeObsConverter(arena)
    wu = conv.wu_per_pd

    tick_msg = {
        "type": "tick",
        "tick": 10,
        "scene": "LevelRooms",
        "zone_radius": conv.raycaster.zone_initial_radius * wu,
        "is_shrinking": False,
        "players": [
            {
                "slot": 0,
                "id": 0,
                "state": "Alive",
                "pos": [0.0, 0.0],
                "vel": [0.0, 0.0],
                "up": [1.0, 0.0],
                "has_discs": 1,
            },
            # Closer dead opponent (distance 1 pd)
            {
                "slot": 1,
                "id": 1,
                "state": "Dead",
                "pos": [1.0 * wu, 0.0],
                "vel": [2.0 * wu, 0.0],
                "up": [1.0, 0.0],
                "has_discs": 1,
                "is_shielded": True,
            },
            # Farther living opponent (distance 4 pd)
            {
                "slot": 2,
                "id": 2,
                "state": "Alive",
                "pos": [4.0 * wu, 0.0],
                "vel": [0.0, 0.0],
                "up": [-1.0, 0.0],
                "has_discs": 1,
            },
        ],
        "discs": [],
        "books": [
            # Closer but Spawning -> must be filtered out
            {"id": 100, "kind": "shield", "state": "Spawning", "pos": [1.0 * wu, 0.0]},
            # Collected -> must be filtered out
            {"id": 101, "kind": "caffeinated", "state": "Collected", "pos": [1.5 * wu, 0.0]},
            # Active -> must land in slot 0
            {"id": 102, "kind": "explosive", "state": "Active", "pos": [5.0 * wu, 0.0]},
        ],
        "broken_props": [],
    }

    obs = conv.build_obs(tick_msg, slot=0)
    # Slot 0 opponent must be alive player 2 (dx = +4 / width), NOT closer dead player 1
    assert obs[15 + 4] == pytest.approx(1.0)
    assert obs[15] == pytest.approx(4.0 / conv.raycaster.width, abs=1e-4)
    # Dead/inactive opponent slots 1..4 must be all zeros
    assert np.all(obs[15 + 7 : 50] == 0.0)

    # Only the Active explosive book (norm 0.8) should populate slot 0; slots 1..3 zeroed
    assert obs[134] == pytest.approx(5.0 / conv.raycaster.width, abs=1e-4)
    assert obs[136] == pytest.approx(0.8, abs=1e-5)
    assert np.all(obs[137:146] == 0.0)

    # Replay frame also filters Spawning/Collected books
    frame = bridge_tick_to_replay_frame(tick_msg, conv)
    assert len(frame["powerups"]) == 1
    assert frame["powerups"][0]["id"] == 102
    assert frame["powerups"][0]["kind"] == "explosive"


def test_smooth_zone_radius_normalization() -> None:
    """Zone radius normalization has no discontinuous step jump when is_shrinking flips True."""
    arena = load_arena_dict("rooms")
    conv = BridgeObsConverter(arena)
    wu = conv.wu_per_pd
    half_diag = math.hypot(conv.raycaster.half_w, conv.raycaster.half_h)

    base_player = {
        "slot": 0,
        "id": 0,
        "state": "Alive",
        "pos": [0.0, 0.0],
        "vel": [0.0, 0.0],
        "up": [1.0, 0.0],
        "has_discs": 1,
    }
    tick_pre = {
        "type": "tick",
        "tick": 0,
        "zone_radius": half_diag * wu,
        "boundary_size": [conv.raycaster.width * wu, conv.raycaster.height * wu],
        "is_shrinking": False,
        "players": [base_player],
        "discs": [],
        "books": [],
    }
    tick_shrink_1 = {
        **tick_pre,
        "tick": 1,
        "zone_radius": (half_diag - 0.05) * wu,
        "is_shrinking": True,
    }
    tick_shrink_2 = {
        **tick_pre,
        "tick": 2,
        "zone_radius": (half_diag - 0.10) * wu,
        "is_shrinking": True,
    }

    z0 = float(conv.build_obs(tick_pre, 0)[178])
    z1 = float(conv.build_obs(tick_shrink_1, 0)[178])
    z2 = float(conv.build_obs(tick_shrink_2, 0)[178])

    assert z0 == pytest.approx(1.0, abs=1e-5)
    assert z0 > z1 > z2
    assert (z0 - z1) < 0.01  # smooth transition (old buggy jump was ~0.05-0.08)
    assert math.isclose(z0 - z1, z1 - z2, abs_tol=1e-4)


def test_replay_broken_props_resolution_and_unowned_disc() -> None:
    """bridge_tick_to_replay_frame resolves Unity broken_props positions and keeps owner_id=-1."""
    # Use a rotated arena that has breakable_props (check rooms or city_docks)
    arena = load_arena_dict("city_docks")
    assert arena.get("breakable_props"), "city_docks should have breakable_props"
    conv = BridgeObsConverter(arena)
    wu = conv.wu_per_pd

    prop0 = arena["breakable_props"][0]
    expected_prop_id = str(prop0["id"])
    shape = prop0["shape"]
    if shape["type"] in ("obb", "circle"):
        pcx, pcy = float(shape["cx"]), float(shape["cy"])
    else:
        verts = shape["vertices"]
        pcx = sum(float(v["x"]) for v in verts) / len(verts)
        pcy = sum(float(v["y"]) for v in verts) / len(verts)
    pwx, pwy = arena_pos_to_unity_wu(pcx, pcy, arena, wu_per_pd=wu)

    tick_msg = {
        "type": "tick",
        "tick": 42,
        "zone_radius": conv.raycaster.zone_initial_radius * wu,
        "is_shrinking": False,
        "players": [
            {
                "slot": 0,
                "id": 1001,
                "state": "Alive",
                "pos": [0.0, 0.0],
                "vel": [0.0, 0.0],
                "up": [1.0, 0.0],
                "has_discs": 1,
            }
        ],
        "discs": [
            {
                "id": 77,
                "owner_id": -1,
                "movement": "Dropped",
                "pos": [0.0, 0.0],
                "vel": [0.0, 0.0],
                "explosive": True,
            }
        ],
        "books": [],
        "broken_props": [{"name": "CrateObj", "pos": [pwx, pwy]}],
    }

    frame = bridge_tick_to_replay_frame(tick_msg, conv)
    assert frame["broken_prop_ids"] == [expected_prop_id]
    assert len(frame["boomerangs"]) == 1
    assert frame["boomerangs"][0]["owner_id"] == -1
    assert frame["boomerangs"][0]["explosive"] is True

    # Validate assembled Replay JSON v1 passes schema validator
    replay = build_replay_dict(
        seed=1, arena_id="city_docks", arena=arena, frames=[frame], winner_id=None
    )
    assert validate_replay_dict(replay) == []


@pytest.mark.parametrize("arena_id", ["rooms", "pinball", "mist"])
def test_mock_bridge_live_session_and_telemetry(arena_id: str, tmp_path: Path) -> None:
    """End-to-end MockBfuBridgeServer TCP loop exercises rotated/offset arenas, replay saving, and telemetry."""
    replay_path = tmp_path / f"live_{arena_id}.json"
    summary = run_live_session(
        host="127.0.0.1",
        port=0,
        map_name=arena_id,
        agent_specs=["bot:chaser", "bot:spammer"],
        slots=[0, 1],
        total_players=4,
        delay_ticks=0,
        start_match=True,
        powerups=True,
        max_ticks=25,
        save_replay_path=replay_path,
        mock_bridge=True,
        seed=99,
    )
    assert summary["mode"] == "mock-bridge"
    assert summary["arena_id"] == arena_id
    assert summary["ticks_processed"] == 25

    tel = summary["telemetry"]
    assert tel["tick_rtt_mean_ms"] >= 0.0
    assert tel["tick_rtt_p95_ms"] >= tel["tick_rtt_mean_ms"] * 0.5
    assert tel["tick_gaps"] == 0
    assert tel["missed_ticks"] == 0
    assert tel["stale_ticks"] == 0
    assert tel["stale_actions"] == 0

    assert len(summary["slots"]) == 2
    for row in summary["slots"]:
        assert row["actions_sent"] == 25
        rates = row["action_rates"]
        assert 0.0 <= rates["move_mag_mean"] <= 1.0
        assert 0.0 <= rates["move_active_rate"] <= 1.0
        assert 0.0 <= rates["throw_hold_rate"] <= 1.0
        assert 0.0 <= rates["dash_rate"] <= 1.0
        assert 0.0 <= rates["attack_rate"] <= 1.0

    # Saved live replay must be valid Replay JSON v1
    assert replay_path.is_file()
    replay = load_replay(replay_path)
    assert len(replay["frames"]) == 25
    assert validate_replay_dict(replay) == []


def test_rotated_live_session_moves_in_canonical_direction(tmp_path: Path) -> None:
    """On 180-deg rotated `pinball`, an agent outputting [+1, 0] moves in +x canonical arena coords."""
    replay_path = tmp_path / "pinball_move.json"
    summary = run_live_session(
        host="127.0.0.1",
        port=0,
        map_name="pinball",
        agent_specs=[f"{__name__}:_ConstantMoveAgent"],
        slots=[0],
        total_players=2,
        delay_ticks=0,
        start_match=True,
        powerups=False,
        max_ticks=15,
        save_replay_path=replay_path,
        mock_bridge=True,
        seed=7,
    )
    assert summary["ticks_processed"] == 15
    replay = load_replay(replay_path)
    p0_start = replay["frames"][0]["players"][0]
    p0_end = replay["frames"][-1]["players"][0]
    # Moving in +x canonical direction must increase x (without box_rot_deg fix, 180-deg pinball moved -x!)
    assert p0_end["x"] > p0_start["x"] + 0.5, (
        f"Expected +x movement on 180-deg rotated pinball, got start={p0_start['x']} -> end={p0_end['x']}"
    )


def test_seeded_tournament_reproducibility_and_balanced_pods(tmp_path: Path) -> None:
    """run_tournament is strictly reproducible under fixed --seed and balances rounds for >6 entrants."""
    res_a = run_tournament(
        raw_agents=["bot:chaser", "bot:spammer"],
        rounds_per_arena=2,
        arenas_arg="rooms,pinball",
        seed=2026,
        max_ticks=300,
        out_dir=tmp_path / "run_a",
        save_replays=False,
    )
    res_b = run_tournament(
        raw_agents=["bot:chaser", "bot:spammer"],
        rounds_per_arena=2,
        arenas_arg="rooms,pinball",
        seed=2026,
        max_ticks=300,
        out_dir=tmp_path / "run_b",
        save_replays=False,
    )

    def _strip_timing(lb: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {k: v for k, v in row.items() if k != "mean_latency_ms"}
            for row in lb
        ]

    assert _strip_timing(res_a["leaderboard"]) == _strip_timing(res_b["leaderboard"])
    assert res_a["matches"] == res_b["matches"]

    # Balanced pod sampling with 8 entrants (> 6 seats) across 4 rounds
    res_8 = run_tournament(
        raw_agents=[
            "a1=bot:chaser",
            "a2=bot:chaser",
            "a3=bot:spammer",
            "a4=bot:spammer",
            "a5=bot:random",
            "a6=bot:random",
            "a7=bot:chaser",
            "a8=bot:spammer",
        ],
        rounds_per_arena=4,
        arenas_arg="rooms",
        seed=42,
        max_ticks=120,
        out_dir=tmp_path / "run_8",
        save_replays=False,
    )
    rounds = [row["rounds_played"] for row in res_8["leaderboard"]]
    assert sum(rounds) == 4 * 6
    assert max(rounds) - min(rounds) <= 1


def test_validate_agent_live_env_reproducible() -> None:
    """run_live_env_check uses deterministically seeded bots for reproducible outcomes."""
    agent_a = ChaserBot(seed=11)
    agent_b = ChaserBot(seed=11)
    ok_a, ticks_a, err_a = run_live_env_check(agent_a, arena_id="rooms", seed=55, max_steps=180)
    ok_b, ticks_b, err_b = run_live_env_check(agent_b, arena_id="rooms", seed=55, max_steps=180)
    assert ok_a and ok_b and err_a is None and err_b is None
    assert ticks_a == ticks_b


def test_parity_harness_uses_unmerged_dash_slash() -> None:
    """check_bridge_parity._build_aligned_sim_core sets merged_dash_slash=False."""
    constants = load_game_constants()
    arena = load_arena_dict("rooms")
    sim = _build_aligned_sim_core(
        constants_json=json.dumps(constants),
        arena_dict=arena,
        init_positions_pd=[(0.0, 0.0), (2.0, 0.0)],
        active_players=2,
    )
    assert sim.merged_dash_slash is False


def test_state_snapshot_cs_serializes_explosive_and_boomerangs_held() -> None:
    """StateSnapshot.cs includes disc explosive flag and player integer boomerangs_held."""
    cs_text = (REPO_ROOT / "recorder" / "mod" / "StateSnapshot.cs").read_text(encoding="utf-8")
    assert "has_discs = p.HasDiscs," in cs_text
    assert "boomerangs_held = p.HasDiscs," in cs_text
    assert "explosive = d.IsAnExplosive()" in cs_text


def test_a_book_that_was_picked_up_is_gone_for_live_bots_too() -> None:
    """Its picture stays for a moment after the pickup; the stand-in for the real game still called it active, and check_bot failed bots for it."""
    from bfu_sim.env import BoomerangFuEnv

    env = BoomerangFuEnv(arena_id="rooms", active_players=2, powerups_enabled=True)
    env.reset(seed=1)
    arena = env.get_arena_dict()
    snap = env.get_snapshot()
    me = snap["players"][0]
    book = {"id": 1, "x": me["x"] + 1.0, "y": me["y"], "kind": "shield"}
    for collected in (False, True):
        tick = MockBfuBridgeServer.snapshot_to_bridge_tick(
            {**snap, "powerups": [{**book, "collected": collected}]}, arena, tick=0, round_num=1, scene_name="rooms",
            active_players=2, controlled_slots={0})
        obs = BridgeObsConverter(arena).build_obs(tick, 0, obs_version=1)
        assert bool(np.any(obs[134:146] != 0.0)) is not collected
