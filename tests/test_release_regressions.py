"""Regression checks for the v0.1.0 competition runners."""
from unittest.mock import Mock

import numpy as np
import pytest

from bfu_sim import env
from bfu_sim.replay import load_replay, validate_replay_dict
from scripts import run_live_game as live
from scripts.run_tournament import run_tournament
from scripts.validate_agent import run_live_env_check
from training.bridge_obs import BridgeObsConverter, load_arena_dict


class Observer:
    def __init__(self, version):
        self.obs_version = version
        self.zones = []

    def observe_map(self, state):
        self.zones.append(state["zone_radius_norm"])

    def act(self, obs):
        return np.zeros(5, dtype=np.float32)


def tick(t, number=1, scene="LevelRooms"):
    return {
        "type": "tick", "round": number, "tick": t, "scene": scene,
        "players": [
            {"id": i, "slot": i, "state": "Alive", "pos": [i, 0], "up": [1, 0]}
            for i in range(2)
        ],
    }


def run_stream(monkeypatch, messages, agents, path=None):
    client = Mock()
    client.call.return_value = {}
    client.recv.side_effect = [*messages, None]
    monkeypatch.setattr(live, "BridgeTcpClient", lambda *a, **kw: client)
    monkeypatch.setattr(live, "load_agent", lambda name: agents[int(name)])
    return live.run_live_session(
        host="localhost", port=0, map_name="rooms",
        agent_specs=[str(i) for i in range(len(agents))], save_replay_path=path,
    )


@pytest.mark.parametrize("order", [(2, 1), (1, 2)])
def test_map_zone_independent_of_seat_order(monkeypatch, order):
    agents = [Observer(v) for v in order]
    conv = BridgeObsConverter(load_arena_dict("rooms"))
    radius = conv.raycaster.zone_initial_radius * conv.wu_per_pd
    run_stream(monkeypatch, [
        dict(tick(0), zone_radius=radius),
        dict(tick(1), zone_radius=radius / 2, is_shrinking=True),
    ], agents)
    for agent in agents:
        assert agent.zones == pytest.approx([1, 0.5])


def test_replays_split_at_round_change_and_skip_duplicates(monkeypatch, tmp_path):
    path = tmp_path / "match.json"
    summary = run_stream(monkeypatch, [
        tick(0), tick(1), tick(1), tick(0, 2), tick(1, 2), tick(2, 3, "LevelMaze")
    ], [Observer(2)], path)
    assert summary["telemetry"]["stale_ticks"] == 1
    assert summary["replay_saved"] == str(path)
    assert [f["tick"] for f in load_replay(path)["frames"]] == [0, 1]
    assert summary["ticks_processed"] == 5
    assert len(summary["replay_paths"]) == 3
    for name, arena, ticks in zip(summary["replay_paths"], ["rooms", "rooms", "maze"],
                                  [[0, 1], [0, 1], [2]], strict=True):
        replay = load_replay(name)
        assert validate_replay_dict(replay) == []
        assert replay["arena_id"] == arena == replay["arena"]["id"]
        assert [f["tick"] for f in replay["frames"]] == ticks
        assert replay["duration_ticks"] == ticks[-1]


def test_untimed_bridge_sample_has_no_velocity_history():
    conv = BridgeObsConverter(load_arena_dict("rooms"))
    sample = tick(1)
    sample["discs"] = [{"id": 8, "pos": [1, 0], "vel": [1, 0]}]
    del sample["tick"]
    assert np.all(conv.build_obs(sample, 0, obs_version=2)[99:101] == 0)


@pytest.mark.parametrize("runner", ["validator", "tournament"])
def test_competition_disables_powerups(monkeypatch, tmp_path, runner):
    settings = []
    original = env.BoomerangFuEnv.reset

    def record(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        settings.append(self.powerups_enabled)
        return result

    monkeypatch.setattr(env.BoomerangFuEnv, "reset", record)
    if runner == "validator":
        ok, _, error = run_live_env_check(Observer(2), arena_id="rooms", seed=1, max_steps=2)
        assert ok, error
    else:
        run_tournament(raw_agents=["bot:random"], arenas_arg="rooms", rounds_per_arena=1,
                       max_ticks=2, out_dir=tmp_path, save_replays=False)
    assert settings and not any(settings)


@pytest.mark.parametrize("slots", [[0, 0], [-1, 0], [0, 2]])
def test_invalid_duel_slots_rejected_before_loading_agents(monkeypatch, slots):
    monkeypatch.setattr(live, "load_agent", lambda spec: pytest.fail("Loaded invalid roster"))
    with pytest.raises(ValueError, match="slot"):
        live.run_live_session(
            host="localhost", port=0, map_name="rooms", total_players=2,
            agent_specs=["bot:chaser", "bot:spammer"], slots=slots,
        )


def test_mock_round_reset_discards_held_and_delayed_input(monkeypatch):
    # End round one after five steps, with three actions still in flight.
    applied = []
    step = env.BoomerangFuEnv.step

    def short_round(self, actions):
        applied.append(float(actions["player_0"][0]))
        result = step(self, actions)
        if len(applied) == 5:
            self.agents = []
        return result

    agent = Observer(1)
    agent.act = lambda obs: np.array([1 if len(applied) < 5 else -1, 0, 0, 0, 0], dtype=np.float32)
    monkeypatch.setattr(live, "load_agent", lambda spec: agent)
    monkeypatch.setattr(env.BoomerangFuEnv, "step", short_round)
    live.run_live_session(
        host="localhost", port=0, map_name="rooms", total_players=2,
        agent_specs=["test"], delay_ticks=3, mock_bridge=True, max_ticks=10,
    )
    assert applied[:5] == pytest.approx([0, 0, 0, 1, 1])
    assert applied[5:9] == pytest.approx([0, 0, 0, -1])


@pytest.mark.parametrize("version", [1, 2])
def test_live_worker_tracks_shrinking_zone(monkeypatch, version):
    from training.live_agents import _worker

    agent = Observer(version)
    monkeypatch.setattr("training.agents.load_agent", lambda spec: agent)
    conv = BridgeObsConverter(load_arena_dict("rooms"))
    radius = conv.raycaster.zone_initial_radius * conv.wu_per_pd
    conn = Mock()
    conn.recv.side_effect = [
        ("arena", "rooms"),
        ("reset", 13),
        ("act", dict(tick(0), zone_radius=radius)),
        ("act", dict(tick(1), zone_radius=radius / 2, is_shrinking=True)),
        ("close", None),
    ]
    _worker(conn, "observer", 0, [])
    assert agent.zones == pytest.approx([1, 0.5])


def test_checker_times_map_hook_and_action(monkeypatch):
    from scripts import check_bot

    clock = [0.0]

    class SlowMapBot:
        def observe_map(self, state):
            clock[0] += 0.006

        def act(self, obs):
            clock[0] += 0.001
            return np.zeros(5, dtype=np.float32)

    monkeypatch.setattr(check_bot.time, "perf_counter", lambda: clock[0])
    spy = check_bot.Spy(SlowMapBot())
    for _ in range(2):
        spy.observe_map({})
        spy.act(np.zeros(179, dtype=np.float32))
    assert spy.times == pytest.approx([7, 7])


def test_checker_uses_competition_maps():
    import json
    from scripts import check_bot

    config = check_bot.REPO_ROOT / "tournament" / "example_config.json"
    arenas = tuple(json.loads(config.read_text(encoding="utf-8"))["arenas"])
    assert check_bot.MATCH_ARENAS == check_bot.LIVE_ARENAS == arenas


def test_spammer_seeded_reset_ignores_previous_round():
    from bfu_sim.bots import BoomerangSpammerBot

    bot = BoomerangSpammerBot(seed=7)
    obs = np.zeros(179, dtype=np.float32)
    obs[15], obs[19] = 0.5, 1.0  # visible opponent to the right
    obs[146:178] = 1.0  # clear movement rays
    bot.reset(seed=23)
    first = bot.act(obs)
    for _ in range(39):  # cross the first strafe reversal
        bot.act(obs)
    bot.reset(seed=23)
    np.testing.assert_array_equal(bot.act(obs), first)
