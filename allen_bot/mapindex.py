"""D308 (Allen: "give the bot [...] the map index [...] it could be useful to learn"): which map this is, INDEX_W = 6 numbers, a 1 at this map's place. A standard input of every bot (--map-input, standard.py).
Without it a net could only work the map out from walls and water near it (D173: right in 64 to 84% of the looks). A map that is not in MAPS: all 0. For the actor only.
Place: behind the navigator (navigator.py) in the last but one enemy slot, empty in a duel. Not for matches of 5 and more."""
from __future__ import annotations

import numpy as np

from allen_bot.navigator import NAV_AT, NAV_W

MAPS = ("rooms", "maze", "enclosed", "square", "temple", "pinball")  # the first three are the tournament's. The order is in the weights of every net: never change it
INDEX_AT, INDEX_W = NAV_AT + NAV_W, len(MAPS)


def index_of(obs):
    return obs[:, INDEX_AT:INDEX_AT + INDEX_W]


def index_rows(infos: list[dict]) -> np.ndarray:
    """(maps, INDEX_W): what a bot on each of these maps is told"""
    return np.asarray([[float(mi.get("arena_id") == m) for m in MAPS] for mi in infos], np.float32).reshape(-1, INDEX_W)
