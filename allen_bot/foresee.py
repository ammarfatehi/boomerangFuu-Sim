"""D159: what happens next, as questions the net has to answer during training only (--foresee). Duels.

`facts` cuts the few numbers the answers come from out of a rollout (training-only state included); `answers` turns them into, for each
decision, what the enemy does and where things are up to half a second later. Nothing here is needed in a match.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from allen_bot.features import DISC_FEAT_DIM, DISC_SLICE_START, OPP_SLICE_START
from allen_bot.privileged import PRIV_OPP_START

H = 15  # decisions, half a second
NEAR = 8  # decisions, a quarter of a second
YES_NO = ("he slashes", "he dashes", "he throws", "I die", "I kill")
WHERE = ("he, 1/4 s", "he, 1/2 s", "his disc, 1/4 s", "his disc, 1/2 s")  # x and y each: how far it moves until then, in SCALE units
SCALE = 4.0
N_YES, N_XY = len(YES_NO), 2 * len(WHERE)
N_FACTS = 13
_ARENA, _HE = 7 + 3 + 5, PRIV_OPP_START  # places in the critic's extra inputs (privileged.py)
_DASH_CD, _SLASH_CD, _THROWS = _HE + 6, _HE + 7, _HE + 21


def facts(obs: np.ndarray, priv: np.ndarray, rew: np.ndarray, died: np.ndarray, mask: np.ndarray, fresh: np.ndarray) -> np.ndarray:
    """(T, B, ..) -> (T, B, N_FACTS): he_x, he_y, disc_x, disc_y, has a disc out, dash_cd, slash_cd, throws, I die, I kill, I live, round starts, he is there."""
    T, B = mask.shape
    wh = priv[..., _ARENA:_ARENA + 2] * 50.0
    me = obs[..., 0:2] * wh * 0.5
    he = me + obs[..., OPP_SLICE_START:OPP_SLICE_START + 2] * wh
    d = obs[..., DISC_SLICE_START:DISC_SLICE_START + 4 * DISC_FEAT_DIM].reshape(T, B, 4, DISC_FEAT_DIM)
    his = (d[..., 6] > 0.5) & (d[..., 7] < 0.5)
    k = his.argmax(-1)
    disc = me + np.take_along_axis(d, k[..., None, None], 2)[..., 0, :2] * wh
    return np.concatenate([he, disc, np.stack([his.any(-1), priv[..., _DASH_CD], priv[..., _SLASH_CD], priv[..., _THROWS], died, rew >= 0.5,
                                               mask, fresh, obs[..., OPP_SLICE_START + 4] > 0.5], -1)], -1).astype(np.float32)


def answers(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """facts of T + H rows -> for the first T: yes/no (T, B, N_YES) and which count, moves (T, B, N_XY) and which count."""
    T, B = f.shape[0] - H, f.shape[1]
    if T < 1:
        raise ValueError(f"needs more than {H} rows")
    live, rnd = (f[..., 10] > 0.5) & (f[..., 12] > 0.5), np.cumsum(f[..., 11] > 0.5, 0)
    up = lambda c, by: np.concatenate([np.zeros((1, B), bool), (f[1:, :, c] > f[:-1, :, c] + by)]) & live & (f[..., 11] < 0.5)
    did = np.stack([up(6, 0.2), up(5, 0.2), up(7, 0.01)], -1)  # a cooldown that jumps up = he just did it
    end = np.stack([f[..., 8] > 0.5, f[..., 9] > 0.5], -1)  # these happen in the step that starts at their row
    yes, ok = np.zeros((T, B, N_YES), np.float32), np.zeros((T, B, N_YES), bool)
    whole = rnd[H:] == rnd[:T]  # the round lasts until then
    for j in range(H + 1):
        same = (rnd[j:j + T] == rnd[:T])[..., None]
        if j:
            yes[..., :3] = np.maximum(yes[..., :3], did[j:j + T] & same)
        if j < H:
            yes[..., 3:] = np.maximum(yes[..., 3:], end[j:j + T] & same)
    ok[..., :3] = whole[..., None] & live[H:, :, None] | (yes[..., :3] > 0)  # cut off before he could = no answer
    ok[..., 3:] = True
    ok &= live[:T, :, None]
    xy, oxy = np.zeros((T, B, len(WHERE), 2), np.float32), np.zeros((T, B, len(WHERE), 2), bool)
    for i, (c, h) in enumerate(((0, NEAR), (0, H), (2, NEAR), (2, H))):
        a, b = f[:T], f[h:h + T]
        xy[:, :, i] = (b[..., c:c + 2] - a[..., c:c + 2]) / SCALE
        good = live[:T] & live[h:h + T] & (rnd[h:h + T] == rnd[:T])
        if c == 2:  # out the whole time, not thrown again in between
            good = good & (a[..., 4] > 0.5) & (b[..., 4] > 0.5) & (a[..., 7] == b[..., 7])
        oxy[:, :, i] = good[..., None]
    xy = np.clip(np.where(oxy, xy, 0.0), -4.0, 4.0)
    return yes, ok, xy.reshape(T, B, -1), oxy.reshape(T, B, -1)


# What always giving the average answer costs, measured against the seven practice opponents (foresee_check.py): puts all questions on one scale.
# Fixed, because in one batch a question may have only a handful of rows (a disc is out 5% of the time).
AVERAGE = (0.39, 0.51, 0.18, 0.04, 0.29, 0.3, 0.7, 0.6, 1.2)
FEW = 32


def loss(out: torch.Tensor, yes: torch.Tensor, ok: torch.Tensor, xy: torch.Tensor, oxy: torch.Tensor) -> torch.Tensor:
    """One number per question (N_YES + len(WHERE),): about 1 = no better than the average answer, 0 = always right."""
    b = (F.binary_cross_entropy_with_logits(out[:, :N_YES], yes, reduction="none") * ok).sum(0) / ok.sum(0).clamp(min=FEW)
    d = (((out[:, N_YES:] - xy) * oxy) ** 2).sum(0) / oxy.sum(0).clamp(min=FEW)
    return torch.cat([b, d.reshape(-1, 2).sum(1)]) / torch.tensor(AVERAGE, device=out.device)
