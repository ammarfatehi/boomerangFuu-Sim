"""Very small changes at a tangent can move the next wall by many units."""

import numpy as np

from bfu_sim.env import BoomerangFuEnv
from scripts.run_live_game import MockBfuBridgeServer
from training.bridge_obs import BridgeObsConverter, load_game_constants


def test_enclosed_grazing_ray():
    env = BoomerangFuEnv(arena_id="enclosed", active_players=2)
    try:
        env.reset(seed=5)
        env.sim.debug_set_player_pose(0, -2.2682631, 9.6596823, 0.0)
        arena = env.get_arena_dict()
        converter = BridgeObsConverter(arena, constants_dict=load_game_constants())
        tick = MockBfuBridgeServer.snapshot_to_bridge_tick(
            env.get_snapshot(), arena, tick=0, round_num=1, scene_name="enclosed",
            active_players=2, controlled_slots={0})
        expected = env.get_observations_version(2)["player_0"]
        actual = converter.build_obs(tick, 0, obs_version=2)
        np.testing.assert_allclose(actual[239:271], expected[239:271], atol=0.002)
    finally:
        env.close()
