"""A bot from the tournament as a training opponent: pool member `rival:<owner>` (D146), e.g. `rival:chiraag`, `rival:ian`.

For bots that are MEANT to be overfitted to that opponent. A net trained this way must not be scored against the same
opponent as if it were unseen: for every other net the field stays a held-out test, so keep `rival:` out of their pools.

The submission runs as it was handed in, from $ALLEN_FIELD (default ~/bfu-field); nothing of it is copied into this branch.
It gets what `tournament.backends.SimBackend` gives it: reset(seed), on_round_start(map_info), then per tick
observe_map(map_state) and act(obs v2). The training sim has no full map_state; it has the moving walls, switch cooldowns and
broken props, which is all that these bots read on the six duel maps. `test_rival.py` replays a match to check it.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=None)
def entry(owner: str) -> tuple[str, str]:
    """-> (folder, absolute spec) of the submission of `owner`."""
    from tournament.submissions import find_submissions
    field = Path(os.environ.get("ALLEN_FIELD", os.path.expanduser("~/bfu-field")))
    if field.is_dir():
        for e in find_submissions(field)[0]:
            if e["owner"] == owner:
                return str(e["path"]), str(e["spec"])
    raise ValueError(f"rival:{owner}: no such submission in {field}")


def load(owner: str):
    path, spec = entry(owner)
    if path not in sys.path:
        sys.path.append(path)  # after the repo, like the tournament runner
    from training.agents import load_agent
    return load_agent(spec)


class Rival:
    """One seat of the training env. Same calls as a MickBot in mick_pool.MickDriver, plus `start_round`."""

    def __init__(self, kind: str, seed: int):
        self.bot = load(kind.removeprefix("r_"))
        if getattr(self.bot, "obs_version", 1) != 2:
            raise ValueError(f"{kind}: only bots on obs v2 can be driven here")
        self.rng = np.random.default_rng(seed)
        self.sees_map = callable(getattr(self.bot, "observe_map", None))
        self.portals: list = []

    def start_round(self, map_info: dict, dyn, flipped: bool = False) -> None:
        from tournament.backends import _reset_agent
        from training.map_info import call_round_start
        _reset_agent(self.bot, int(self.rng.integers(0, 2**31 - 1)))
        call_round_start(self.bot, map_info)
        self.dyn, self.flipped = dyn, flipped
        self.walls = [int(m["wall_index"]) for m in map_info.get("moving_walls", [])]
        self.props = [str(p["id"]) for p in map_info.get("breakable_props", [])]
        self.n_sw = len(map_info.get("switches", []))

    def map_state(self) -> dict:
        mw, sw, pb = self.dyn()
        return {"moving_walls": [{"wall_index": w, "x": float(mw[i, 0]), "y": float(mw[i, 1])} for i, w in enumerate(self.walls)],
                "broken_prop_ids": [p for i, p in enumerate(self.props) if pb[i] > 0.5],
                "switch_cooldowns": [float(x) for x in sw[: self.n_sw]]}

    def act(self, obs: np.ndarray) -> np.ndarray:
        from tournament.backends import _clean_action
        if self.flipped:  # it is really player 0: give it its true id, as a match does
            from allen_bot.seatflip import swap_ids
            obs = swap_ids(obs)
        if self.sees_map:
            self.bot.observe_map(self.map_state())
        return _clean_action(self.bot.act(np.array(obs, dtype=np.float32)))
