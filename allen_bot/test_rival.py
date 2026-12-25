"""D146: a submitted bot plays the same in the training env as in a real match: fed the training env's inputs, a second copy
that gets the simulator's full map_state picks the same action on every tick. Skipped without the submissions."""
import os
from pathlib import Path

import numpy as np
import pytest

FIELD = Path(os.environ.get("ALLEN_FIELD", os.path.expanduser("~/bfu-field")))
pytestmark = pytest.mark.skipif(not (FIELD / "ian").is_dir(), reason="no submissions here")
os.environ.setdefault("ALLEN_ARENAS", "rooms,maze,enclosed,square,temple,pinball")
os.environ.setdefault("ALLEN_BIAS_DIR", "1")


@pytest.mark.parametrize("owner", ["chiraag", "ian"])
@pytest.mark.parametrize("arena", ["rooms", "maze", "pinball"])
def test_same_actions_as_with_the_full_map_state(owner, arena):
    """Match env: one copy as the tournament drives it, one through Rival with the arrays the training sim has."""
    from allen_bot.mapgrid import MapGrid
    from allen_bot.rival import Rival, load
    from bfu_sim.env import BoomerangFuEnv
    from tournament.backends import _clean_action
    from training.map_info import call_round_start
    env = BoomerangFuEnv(arena_id=arena, active_players=2, powerups_enabled=False, combat_delay_at_start_s=1.2)
    n = 0
    for seed in range(3):
        env.reset(seed=seed, options={"arena_id": arena, "active_players": 2, "powerups_enabled": False, "spawn_jitter": 1.5})
        mi = env.get_map_info(); grid = MapGrid([mi])
        full, foe, r = load(owner), load("ian"), Rival("r_" + owner, 0)
        for b in (full, foe):
            b.reset(seed=1); call_round_start(b, mi)
        r.start_round(mi, lambda: grid.dyn_from_map_state(0, env.get_map_state(mi)))
        for t in range(900):
            if len(env.agents) < 2:
                break
            o, ms = env.get_observations_version(2), env.get_map_state(mi)
            full.observe_map(ms); foe.observe_map(ms)
            a, b = _clean_action(full.act(np.array(o["player_0"]))), r.act(o["player_0"])
            assert np.array_equal(a, b), (seed, t, a, b)
            env.step({"player_0": a, "player_1": _clean_action(foe.act(np.array(o["player_1"])))}); n += 1
    assert n > 200


def test_unknown_rival():
    from allen_bot.snapshot import pool_member
    with pytest.raises(ValueError):
        pool_member("rival:nobody")
