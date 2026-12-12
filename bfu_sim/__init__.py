"""Boomerang Fu AI Competition headless simulator, PettingZoo env, bots, and replay IO."""

from bfu_sim._sim_core import (
    ACTION_DIM,
    MAX_BOOKS,
    MAX_BOOMERANGS,
    NUM_PLAYERS,
    OBS_DIM,
    SimCore,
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
    "MAX_BOOKS",
    "MAX_BOOMERANGS",
    "NUM_PLAYERS",
    "OBS_DIM",
    "REPLAY_SCHEMA_VERSION",
    "VALID_EVENT_TYPES",
    "VALID_POWERUP_NAMES",
    "BoomerangFuEnv",
    "BoomerangSpammerBot",
    "ChaserBot",
    "RandomBot",
    "SimCore",
    "build_replay_dict",
    "load_replay",
    "save_replay",
    "validate_replay_dict",
]
