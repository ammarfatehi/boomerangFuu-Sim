"""Checks for the raw Week 1 contract and the fixed three-tick input queue."""

import json
from collections import deque

import numpy as np
import pytest

from bfu_sim import BOT_CHASER, BoomerangFuEnv, OBS_DIM_V3, VecSimCore
from scripts.run_live_game import MockBfuBridgeServer
from training.agents import load_agent
from training.bridge_obs import BridgeObsConverter, load_arena_dict, load_game_constants

ARENAS = ("rooms", "enclosed", "maze")


def duel(arena="rooms", version=3):
    return BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False, obs_version=version)


def vector():
    return VecSimCore(json.dumps(load_game_constants()), [json.dumps(load_arena_dict(a)) for a in ARENAS],
                      2, seed=42, active_players=2, powerups_enabled=False, obs_version=3)


def packet(env, tick):
    return MockBfuBridgeServer.snapshot_to_bridge_tick(
        env.get_snapshot(), env.get_arena_dict(), tick=tick, round_num=1,
        scene_name=env.arena_id, active_players=2, controlled_slots={0, 1},
    )


@pytest.mark.parametrize("arena", ARENAS)
def test_layout_and_static_arena(arena):
    env = duel(arena)
    obs, _ = env.reset(seed=4)
    a, b = obs.values()
    assert a.shape == (OBS_DIM_V3,) == (167,)
    assert a.dtype == np.float32 and a.flags.c_contiguous and not a.flags.writeable
    assert (a[0], b[0]) == (0, 1)
    np.testing.assert_array_equal(a[1:], b[1:])
    assert a[1] == a[11] == 1 and not a[21:121].any()
    assert env.observation_space("player_0").contains(a)
    geom = env.get_map_info()
    assert set(geom) == {"solid_walls", "floor_shapes", "wet_floor_shapes", "breakable_props",
                         "lethal_hazards", "moving_walls", "switches", "teleportals"}
    assert all(set(m) == {"wall_index"} for m in geom["moving_walls"])
    assert "tag" not in geom["solid_walls"][0]
    geom["solid_walls"].clear()
    assert env.get_map_info()["solid_walls"]
    env.sim.debug_set_bounds(-5, 8, -3, 6)
    np.testing.assert_array_equal(env.sim.get_observations()[0, 121:125], [-5, -3, 8, 6])
    if arena == "enclosed":
        env.sim.debug_set_broken_props(["enclosed_prop_02"])
        assert env.sim.get_observations()[0, 125:127].tolist() == [0, 1]
    if arena == "maze":
        assert a[161:167].any()


@pytest.mark.parametrize("fast", [False, True])
def test_delay_edges_and_reset_match_reference(fast):
    env, ref = duel(), duel(version=1)
    for seed in [11, 12]:
        env.reset(seed=seed)
        ref.reset(seed=seed)
        pending = deque(np.zeros((6, 5), np.float32) for _ in range(3))
        for t in range(70):
            raw = np.zeros((6, 5), np.float32)
            raw[0] = [1, 1, t < 20, 2 <= t < 50, t >= 40]
            raw[1] = [-1, 0, 0, 0, 0]
            pulse = raw.copy()
            pulse[0, 3:] = [t == 2, t == 40]
            pending.append(pulse)
            (env.sim.step_fast if fast else env.sim.step)(raw)
            ref.sim.step(pending.popleft())
            assert env.sim.get_snapshot() == ref.sim.get_snapshot()


def test_vector_queue_and_inline_bot_reset():
    vec = vector()
    initial = vec.reset_all(seeds=[4, 4], arena_indices=[0, 0])
    assert initial.shape == (2, 6, 167)
    bots = np.zeros((2, 6), np.int32)
    bots[0, 1] = BOT_CHASER
    actions = np.zeros((2, 6, 5), np.float32)
    actions[0, 0, 0] = 1
    for i in range(4):
        obs = vec.step(actions, bots)[0]
        if i < 3:
            np.testing.assert_array_equal(obs[0], obs[1])
    assert not np.array_equal(obs[0, 0, 2:4], obs[1, 0, 2:4])
    assert not np.array_equal(obs[0, 0, 12:14], obs[1, 0, 12:14])
    vec.reset_env(0, arena_idx=0, seed=4)
    obs = vec.step(actions)[0]
    np.testing.assert_array_equal(obs[0], obs[1])
    with pytest.raises(ValueError):
        vec.set_env_config(powerups_enabled=True)
    with pytest.raises(ValueError):
        vec.reset_all(active_players=4)


@pytest.mark.parametrize("arena", ARENAS)
def test_bridge_v3_parity(arena):
    env = duel(arena)
    env.reset(seed=9)
    conv = BridgeObsConverter(env.get_arena_dict())
    saw_disc = False
    for t in range(100):
        msg = packet(env, t)
        expected = env.sim.get_observations()
        for slot in (1, 0):
            actual = conv.build_obs(msg, slot, obs_version=3)
            assert not actual.flags.writeable
            flags = [0, 1, *range(5, 12), *range(15, 21), *range(125, 161)]
            for base in range(61, 121, 5):
                flags.extend([base, base+3, base+4])
            np.testing.assert_array_equal(actual[flags], expected[slot, flags])
            np.testing.assert_allclose(actual, expected[slot], atol=1e-4, rtol=0)
        saw_disc |= bool(msg["discs"])
        if not env.agents:
            break
        env.step({s: np.array([1 if s=="player_0" else -1, 0, t % 40 < 20, 0, 0], np.float32)
                  for s in env.agents})
    assert saw_disc


def test_tags_owner_changes_retirement_gaps_and_overflow():
    env = duel()
    env.reset(seed=123)
    msg = packet(env, 0)
    conv = BridgeObsConverter(env.get_arena_dict())

    def frame(t, ids, owner=0):
        owner_id = -1 if owner == -1 else msg["players"][owner]["id"]
        discs = [dict(id=i, owner_id=owner_id, pos=[i, 1], movement="Free") for i in ids]
        return conv.build_obs(dict(msg, tick=t, discs=discs), 0, obs_version=3, coords_in_pd=True)

    assert frame(0, [7, 2])[61:71].tolist() == [1, 2, 1, 0, 0, 2, 7, 1, 0, 0]
    assert frame(1, [7], 1)[61:65].tolist() == [2, 7, 1, 1]
    assert frame(2, [2], -1)[61:65].tolist() == [3, 2, 1, -1]
    with pytest.raises(ValueError):
        frame(4, [])
    with pytest.raises(ValueError):
        frame(3, range(13))
    assert frame(0, [8])[61] == 1


def test_week1_train_reload_and_validate(tmp_path):
    pytest.importorskip("torch")
    from training.train_ppo import PPOConfig, train
    from scripts.validate_agent import validate_agent_instance

    cfg = PPOConfig(week1=True, smoke_test=True, out_dir=str(tmp_path), num_envs=3,
                    num_steps=32, total_timesteps=128, hidden_size=32, normalize_obs=True)
    result = train(cfg)
    assert result["obs_version"] == 3 and result["delay_ticks"] == 3
    assert cfg.active_players == 2 and not cfg.curriculum and not cfg.powerups_enabled
    assert cfg.arenas == ",".join(ARENAS)
    a, b = (load_agent(tmp_path / f"policy_latest.{fmt}") for fmt in ("pt", "npz"))
    obs = duel().reset(seed=2)[0]["player_1"]
    assert a.obs_version == b.obs_version == 3
    np.testing.assert_allclose(a.act(obs), b.act(obs), atol=1e-5)
    report = validate_agent_instance(b, agent_label="duel", benchmark_iters=20, with_env=True, env_max_steps=20)
    assert report.passed, report.errors

    from scripts.run_live_game import run_live_session

    summary = run_live_session(
        host="127.0.0.1", port=0, map_name="maze", total_players=2,
        agent_specs=[str(tmp_path / "policy_latest.npz")] * 2,
        delay_ticks=3, max_ticks=20, mock_bridge=True,
    )
    assert summary["ticks_processed"] == 20
    assert summary["telemetry"]["missed_ticks"] == 0


def test_queue_clears_on_vector_autoreset():
    constants = load_game_constants()
    constants["competition_rules"]["max_round_duration_s"] = 5 / 60
    vec = VecSimCore(json.dumps(constants), [json.dumps(load_arena_dict("rooms"))],
                     1, active_players=2, powerups_enabled=False, obs_version=3)
    actions = np.zeros((1, 6, 5), np.float32)
    actions[0, 0, 0] = 1
    for _ in range(5):
        obs, _, _, _, truncated, _, _, final = vec.step(actions)
    assert truncated[0] and final[0, 0, 1] == 1
    seed_state = obs.copy()
    for _ in range(3):
        np.testing.assert_array_equal(vec.step(actions)[0], seed_state)


def test_config_and_invalid_actions_cannot_advance_world():
    with pytest.raises(ValueError):
        BoomerangFuEnv(arena_id="rooms", active_players=6, powerups_enabled=False, obs_version=3)
    env = duel()
    env.reset(seed=13)
    with pytest.raises(ValueError):
        env.powerups_enabled = True
    with pytest.raises(ValueError):
        env.reset(options={"active_players": 3})
    for a in (np.zeros(5), np.full(5, np.nan, np.float32), np.ones(10, np.float32)[::2],
              np.full(5, 1.01, np.float32)):
        with pytest.raises(ValueError):
            env.step({s: a for s in env.agents})
    assert env.sim.tick == 0 and not env.powerups_enabled


def test_schedule_byes_seed_wrap_and_ties():
    from scripts.run_week1 import fixtures, standings

    games = list(fixtures(["ccc", "aaa", "bbb"], 2**32-1))
    assert len(games) == 36
    assert games[:3] == [(1, 1, "rooms", 2**32-1, ("bbb", "ccc")),
                         (1, 2, "rooms", 2**32-1, ("ccc", "bbb")),
                         (1, 3, "rooms", 0, ("bbb", "ccc"))]
    for a, b in zip(games[::2], games[1::2], strict=True):
        assert a[2:4] == b[2:4] and a[4] == b[4][::-1]
    rows = standings(["a", "b", "c"], [("a", "b", 6, 6), ("a", "c", 7, 5), ("b", "c", 7, 5)])
    assert [r["rank"] for r in rows] == [1, 1, 3]
    assert [r["points"] for r in rows] == [4, 4, 0]


def test_deadline_fallback_and_faults(monkeypatch):
    from scripts import run_week1 as runner
    from unittest.mock import Mock

    policy = Mock()
    controller = runner.Controller(policy, {})
    clock = iter([0, 4, 5, 10, 11, 16, 17, 22, 23, 36, 37, 38])
    monkeypatch.setattr(runner.time, "perf_counter_ns", lambda: next(clock) * 1_000_000)
    policy.act.return_value = np.ones(5, np.float32)
    controller.decide(None)
    policy.act.return_value.fill(0)
    for _ in range(2):
        assert controller.decide(None).tolist() == [1]*5 and controller.fault is None
    controller.decide(None)
    assert controller.fault == "deadline" and controller.late == 3
    controller = runner.Controller(policy, {})
    assert not controller.decide(None).any() and controller.fault == "deadline"
    policy.act.return_value = np.full(5, np.nan, np.float32)
    controller = runner.Controller(policy, {})
    controller.decide(None)
    assert controller.fault == "invalid output"


def test_double_fault_voids_series(tmp_path):
    from scripts.run_week1 import run_league

    class Bad:
        def act(self, obs):
            raise RuntimeError("bad policy")

    result = run_league({"aaa": Bad(), "bbb": Bad()}, 7, tmp_path)
    assert result["disqualified"] == ["aaa", "bbb"] and result["champions"] == []
    assert len(result["games"]) == 2 and result["games"][0]["winner"] is None


def test_export_rejects_oversize_and_invalid_weights(tmp_path):
    from scripts.run_week1 import Export

    path = tmp_path / "policy.npz"
    weights = dict(obs_version=3, w0=np.zeros((167, 5), np.float32), b0=np.zeros(5, np.float32))
    np.savez(path, **weights)
    policy = Export(path, "cpu")
    assert not policy.act(np.zeros(167, np.float32)).any()
    np.savez(path, **weights, extra=np.zeros(1024**2, np.float32))
    with pytest.raises(ValueError, match="budget"):
        Export(path, "cpu")
    weights["w0"][0, 0] = np.nan
    np.savez(path, **weights)
    with pytest.raises(ValueError, match="Non-finite"):
        Export(path, "cpu")
    np.savez(path, obs_version=3, w0=np.zeros((167, 6000), np.float32), b0=np.zeros(6000, np.float32),
             w1=np.zeros((6000, 5), np.float32), b1=np.zeros(5, np.float32))
    with pytest.raises(ValueError, match="1M"):
        Export(path, "cpu")
