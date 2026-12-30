"""D255: the net is told how the enemy plays (--opp-style FILE), and switches between heads by it.

What it is told: STYLE_W numbers in the enemy slot that is empty in a duel: counts of his habits, scaled, and last a 1 that says "known". All 0 = nothing is known.
How it uses them: they go into the first layer of the trunk, and the move head has K more heads beside it:
    scores of the moves = head 0 + sum over k of tanh(gate_k . style) * head k
The gates have no constant and start at 0, so a net that is given this plays as before until it has learned, and with nothing known it is always its head 0 (and the trunk without the counts).

FILE (npz): v (bots, draws, STYLE_W), pool (bots,) as --pool-ckpts spells them, name (bots,) as quickexam calls them. Which draw a round gets is drawn new every round."""
from __future__ import annotations

import numpy as np

from allen_bot.features import OPP_FEAT_DIM, OPP_SLICE_END

STYLE_W = 17
STYLE_AT = OPP_SLICE_END - OPP_FEAT_DIM + 5  # behind the flag "he is there" (4), which stays 0
assert 5 + STYLE_W <= OPP_FEAT_DIM


def style_of(obs):
    return obs[:, STYLE_AT:STYLE_AT + STYLE_W]


def mix_heads(raw, style, gate, xp):
    """raw (B, (1 + K) W): the heads side by side; gate (K, STYLE_W) -> (B, W). xp: torch or numpy"""
    K = gate.shape[0]
    W = raw.shape[1] // (1 + K)
    g = xp.tanh(style @ gate.T)
    return raw[:, :W] + (raw[:, W:].reshape(-1, K, W) * g[:, :, None]).sum(1)


class Bank:
    """The playstyles of many bots, several draws of each."""

    def __init__(self, path: str) -> None:
        z = np.load(path)
        self.v, self.pool, self.name = z["v"].astype(np.float32), [str(x) for x in z["pool"]], [str(x) for x in z["name"]]
        if self.v.ndim != 3 or self.v.shape[2] != STYLE_W or not len(self.v) == len(self.pool) == len(self.name) or not np.isfinite(self.v).all():
            raise ValueError(f"{path}: not a file of playstyles {self.v.shape}")
        if not (self.v[:, :, -1] == 1).all():
            raise ValueError(f"{path}: the last number says that the style is known, it must be 1")
        self.at = {n.lower(): i for i, n in enumerate(self.name)}

    def rows(self, members: list[str]) -> "Bank":
        """in the order of the pool; every member must be there"""
        where = {p: i for i, p in enumerate(self.pool)}
        gone = [m for m in members if m not in where]
        if gone:
            raise ValueError(f"no playstyle for {', '.join(gone)}")
        i = [where[m] for m in members]
        self.v, self.pool, self.name = self.v[i], [self.pool[k] for k in i], [self.name[k] for k in i]
        self.at = {n.lower(): k for k, n in enumerate(self.name)}
        return self

    def draw(self, k: int, rng: np.random.Generator) -> np.ndarray:
        return self.v[k, rng.integers(self.v.shape[1])]
