"""Whiffing-committer variants of MickBot (juke-discovery test).

MickBot only swings when it is sure of a hit, so it never whiffs and cannot be baited. These variants commit
to swings that can be dodged, so a bait-and-punish player (juker) has something to punish:

  commit:reach  over-long reach: treats 4.6 as sure reach (real sure reach ~2.6), swings from too far
  commit:early  early slash: swings as soon as the target is roughly in range (close_reach = reach = 3.6),
                with no sure-hit / punishable check
  commit:delay  reaction delay: MickBot acting on the observation from DELAY ticks ago (default 8)

All are parameter changes or a thin obs-buffer wrapper; the decision code is MickBot's.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from allen_bot.mickbot import MickBot


class ReachCommitter(MickBot):
    def __init__(self, seed: int = 0, **kw) -> None:
        kw.setdefault("reach", 5.2)
        kw.setdefault("close_reach", 4.6)
        super().__init__(seed=seed, **kw)


class EarlyCommitter(MickBot):
    def __init__(self, seed: int = 0, **kw) -> None:
        kw.setdefault("reach", 3.6)
        kw.setdefault("close_reach", 3.6)
        super().__init__(seed=seed, **kw)


class DelayCommitter(MickBot):
    def __init__(self, seed: int = 0, delay: int = 8, **kw) -> None:
        self.delay = int(delay)
        self._buf: deque = deque()
        super().__init__(seed=seed, **kw)

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self._buf = deque()

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._buf.append(np.array(obs, np.float32, copy=True))
        if len(self._buf) > self.delay + 1:
            self._buf.popleft()
        return super().act(self._buf[0])  # until the buffer fills: the oldest obs we have


KINDS = {"commit_reach": ReachCommitter, "commit_early": EarlyCommitter, "commit_delay": DelayCommitter}
SPECS = {"commit:reach": "commit_reach", "commit:early": "commit_early", "commit:delay": "commit_delay"}


def make(spec: str, seed: int = 0):
    """'commit:reach' | 'commit:early' | 'commit:delay' | 'commit:delay=10' (delay in ticks)."""
    name, _, arg = spec.partition("=")
    cls = KINDS[SPECS[name]]
    if arg and cls is DelayCommitter:
        return cls(seed=seed, delay=int(arg))
    return cls(seed=seed)
