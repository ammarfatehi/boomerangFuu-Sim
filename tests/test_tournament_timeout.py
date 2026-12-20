"""Tournament limits and simulation timeouts use different clocks."""

import pytest

from bfu_sim.env import BoomerangFuEnv
from training.agents import load_agent
from tournament.backends import SimBackend


@pytest.mark.parametrize("cap, truncate", [(5400, True), (1, False)])
def test_round_timeout(monkeypatch, cap, truncate):
    step = BoomerangFuEnv.step

    def truncate_on_first_tick(env, actions):
        obs, rewards, terms, truncs, infos = step(env, actions)
        env.agents = []
        return obs, rewards, terms, dict.fromkeys(truncs, True), infos

    if truncate:
        monkeypatch.setattr(BoomerangFuEnv, "step", truncate_on_first_tick)
    be = SimBackend(record_replays=False, max_ticks=cap)
    try:
        result = be.play_round([load_agent("bot:chaser"), load_agent("bot:spammer")], "rooms", 1)
        assert result.ticks == 1 and result.winner_seat is None and result.timed_out
    finally:
        be.close()


def test_decisive_last_tick_is_not_a_timeout():
    def play(cap):
        be = SimBackend(record_replays=False, max_ticks=cap)
        try:
            return be.play_round([load_agent("bot:chaser"), load_agent("bot:spammer")], "rooms", 1)
        finally:
            be.close()

    complete = play(5400)
    assert complete.winner_seat is not None
    at_cap = play(complete.ticks)
    assert at_cap.winner_seat == complete.winner_seat
    assert not at_cap.timed_out
