"""Boomerang Fu AI Competition headless simulator, PettingZoo env, bots, and replay IO."""

from bfu_sim._sim_core import (
    ACTION_DIM,
    BOT_CHASER,
    BOT_NONE,
    BOT_RANDOM,
    BOT_SPAMMER,
    MAX_BOOKS,
    MAX_BOOMERANGS,
    NUM_PLAYERS,
    OBS_DIM,
    OBS_DIM_V2,
    OBS_DIM_V3,
    TICK_STAT_NAMES,
    TICK_STATS_DIM,
    SimCore,
    VecSimCore,
)
from bfu_sim.bots import BoomerangSpammerBot, ChaserBot, RandomBot
from bfu_sim.env import BoomerangFuEnv
from bfu_sim.replay import (
    REPLAY_SCHEMA_VERSION,
    VALID_EVENT_TYPES,
    VALID_POWERUP_NAMES,
    build_replay_dict,
    load_replay,
    save_replay,
    validate_replay_dict,
)

__all__ = [
    "ACTION_DIM",
    "BOT_CHASER",
    "BOT_NONE",
    "BOT_RANDOM",
    "BOT_SPAMMER",
    "MAX_BOOKS",
    "MAX_BOOMERANGS",
    "NUM_PLAYERS",
    "OBS_DIM",
    "OBS_DIM_V2",
    "OBS_DIM_V3",
    "REPLAY_SCHEMA_VERSION",
    "TICK_STAT_NAMES",
    "TICK_STATS_DIM",
    "VALID_EVENT_TYPES",
    "VALID_POWERUP_NAMES",
    "BoomerangFuEnv",
    "BoomerangSpammerBot",
    "ChaserBot",
    "RandomBot",
    "SimCore",
    "VecSimCore",
    "build_replay_dict",
    "load_replay",
    "save_replay",
    "validate_replay_dict",
]
