"""Row 228 (Allen: "I think we should have some feature that tells it, hey, the map is changing right now"): somebody hit a switch and the walls are on their way. CHANGE_W = 2 numbers, a standard input of every bot
(--change-input, standard.py):    the map is changing (0 or 1) | how long still until every wall stands, in half seconds (Maze .4 s in all, .2 of them before anything moves; Square 1.5 s)
Without it the only sign in the first .2 s is a switch that cools down on the map picture. Which wall goes where, and who stands in its way, is not said: every switch of Maze and Square moves all walls,
each between two places, and a bot knows where it is and on which map. Walls that slide only, not the turning walls and floors of other maps. For the actor only.
left() and the simulator's get_map_moving (allen_walls.rs) do the same sums in the same order. Place: behind the map's number (mapindex.py) in the last but one enemy slot, empty in a duel. Not for matches of 5 and more."""
from __future__ import annotations

import numpy as np

from allen_bot.mapindex import INDEX_AT, INDEX_W

CHANGE_AT, CHANGE_W, UNIT = INDEX_AT + INDEX_W, 2, 0.5


def change_of(obs):
    return obs[:, CHANGE_AT:CHANGE_AT + CHANGE_W]


def put_change(feat, left) -> np.ndarray:
    """feat (M, inputs), in place; left (M,): seconds until all walls stand. Training, pool, quick exam and match bot all call this."""
    left = np.asarray(left, np.float32)
    change_of(feat)[:] = np.stack([left > 0, left / np.float32(UNIT)], -1)
    return feat


def left(info: dict, state: dict | None) -> float:
    """A match: map_info and what observe_map gives -> seconds until all walls stand"""
    F, out = np.float32, np.float32(0)
    if state is None:
        return out
    cd, now = state.get("switch_cooldowns", []), {m["wall_index"]: m for m in state.get("moving_walls", [])}
    for i, w in enumerate(info.get("moving_walls", [])):
        m = now.get(w["wall_index"])
        if m is None or m["state"] == "Static":
            continue
        t = F(w["move_dur"]) * max(F(1) - F(m["move_percent"]), F(0))
        if m["state"] == "PreMoving":  # since when: the switch that was hit last
            ago = min([F(s["cooldown"]) - F(c) for s, c in zip(info.get("switches", []), cd) if c > 0 and i in s["targets"]], default=F(w["pre_move_dur"]))
            t = t + max(F(w["pre_move_dur"]) - ago, F(0))
        out = max(out, t)
    return out
