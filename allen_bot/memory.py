"""D91: the last ~2 s of a duel as a short list of past frames, for the net's attention to look back over (--memory K).

Every MEM_EVERY-th decision one frame is stored: me, the nearest enemy, my disc and an enemy disc, as seen then. The net gets
the K latest ones, newest first, each with its age. The same class runs in training (M rows) and in the submission (1 row).
"""
from __future__ import annotations

import numpy as np

from allen_bot.aimbot import N_DISC, V2_DISC_OFF, V2_DISC_W, V2_ENEMY_OFF, V2_ENEMY_W

MEM_EVERY = 4  # decisions between frames: 133 ms, shorter than a slash or dash (200 ms), so neither can slip through
MEM_W = 2 + 13 + 14 + 10 + 10  # exists, age, me, enemy, my disc, enemy disc


def split_memory(obs_dim: int) -> tuple[int, int]:
    """Input width -> (width without memory, number of past frames)."""
    from allen_bot.features import TOTAL_FEAT_DIM_PATH

    extra = obs_dim - TOTAL_FEAT_DIM_PATH
    return (TOTAL_FEAT_DIM_PATH, extra // MEM_W) if extra > 0 and extra % MEM_W == 0 else (obs_dim, 0)


def _first(disc: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """The nearest disc slot where `ok`, (M, 10), zeros if there is none."""
    d = disc[np.arange(len(disc)), ok.argmax(1)] * ok.any(1)[:, None]
    return np.concatenate([d[:, :8], d[:, 9:11]], -1)


class FrameMemory:
    def __init__(self, n: int, k: int) -> None:
        self.n, self.k = int(n), int(k)
        self.buf = np.zeros((self.n, self.k, MEM_W), np.float32)
        self.t = np.zeros(self.n, np.int64)

    def reset(self, mask: np.ndarray | None = None) -> None:
        m = slice(None) if mask is None else np.asarray(mask, bool)
        self.buf[m], self.t[m] = 0.0, 0

    def update(self, raw: np.ndarray, alive: np.ndarray | None = None) -> np.ndarray:
        """Call once per decision with the raw obs (M, 269). Returns the frames from before this decision (M, k * MEM_W)."""
        live = np.ones(self.n, bool) if alive is None else np.asarray(alive, bool)
        self.buf[live, :, 1] += self.buf[live, :, 0] / (self.k * MEM_EVERY)
        out = self.buf.reshape(self.n, -1) * live[:, None]
        w = np.nonzero(live & (self.t % MEM_EVERY == 0))[0]
        if len(w):
            o = raw[w]
            foe = o[:, V2_ENEMY_OFF:V2_ENEMY_OFF + 14] * (o[:, V2_ENEMY_OFF + 4] > 0.5)[:, None]
            disc = o[:, V2_DISC_OFF:V2_DISC_OFF + N_DISC * V2_DISC_W].reshape(len(w), N_DISC, V2_DISC_W)
            here, mine = disc[:, :, 6] > 0.5, disc[:, :, 7] > 0.5
            self.buf[w, 1:] = self.buf[w, :-1].copy()
            self.buf[w, 0] = np.concatenate([np.tile(np.float32([1.0, 0.0]), (len(w), 1)), o[:, :13], foe,
                                             _first(disc, here & mine), _first(disc, here & ~mine)], -1)
        self.t[live] += 1
        return out
