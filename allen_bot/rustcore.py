"""Our compiled code (sim_core/src/allen_*.rs), wherever it is: next to this file in a bot that is taken along to a game (`bfu play` puts it there: the game's own
simulator is that of main and has none of it), else in bfu_sim, as in training. None: there is none, and everything runs in numpy."""
from __future__ import annotations

import functools


@functools.cache
def core():
    try:
        from allen_bot import _sim_core
        return _sim_core
    except ImportError:
        pass
    try:
        from bfu_sim import _sim_core
        return _sim_core
    except Exception:
        return None
