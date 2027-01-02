"""D159: what happens next, as questions the net has to answer during training only (--foresee). Duels.

`facts` cuts the few numbers the answers come from out of a rollout (training-only state included); `answers` turns them into, for each
decision, what the enemy does and where things are up to half a second later. Nothing here is needed in a match.
"""
from __future__ import annotations

import functools

import numpy as np
import torch
import torch.nn.functional as F

from allen_bot.features import DISC_FEAT_DIM, DISC_SLICE_START, OPP_SLICE_START
from allen_bot.menu import KIND, SLASH
from allen_bot.privileged import PRIV_OPP_START

H = 15  # decisions, half a second
NEAR = 8  # decisions, a quarter of a second
YES_NO = ("he slashes", "he dashes", "he throws", "I die", "I kill")
WHERE = ("he, 1/4 s", "he, 1/2 s", "his disc, 1/4 s", "his disc, 1/2 s")  # x and y each: how far it moves until then, in SCALE units
SCALE = 4.0
JUMP = 5.0  # a disc at 90 a second flies 3 in a decision
N_YES, N_XY = len(YES_NO), 2 * len(WHERE)
N_FACTS = 13
# D161 (--foresee-more): what outcome_check.py found our nets do not know yet. The last question has one output per slash angle; only the slash he made is graded.
MORE = ("he has a disc in 1/2 s", "I have a disc in 1/2 s", "if I slash now, I kill within 1/4 s")
SLASHES = np.nonzero(KIND == SLASH)[0]
N_MORE = 2 + len(SLASHES)
_ARENA, _HE = 7 + 3 + 5, PRIV_OPP_START  # places in the critic's extra inputs (privileged.py)
_DASH_CD, _SLASH_CD, _THROWS = _HE + 6, _HE + 7, _HE + 21


def facts(obs: np.ndarray, priv: np.ndarray, rew: np.ndarray, died: np.ndarray, mask: np.ndarray, fresh: np.ndarray, death: float = 0.0) -> np.ndarray:
    """(T, B, ..) -> (T, B, N_FACTS): he_x, he_y, disc_x, disc_y, has a disc out, dash_cd, slash_cd, throws, I die, I kill, I live, round starts, he is there.
    death: what a death pays; a kill in the same decision counts all the same."""
    T, B = mask.shape
    wh = priv[..., _ARENA:_ARENA + 2] * 50.0
    me = obs[..., 0:2] * wh * 0.5
    he = me + obs[..., OPP_SLICE_START:OPP_SLICE_START + 2] * wh
    lost = (np.abs(obs[..., 0:2]) >= 1.4999).any(-1)  # far outside: my own place stops there (V2 clips it), and his is told from mine
    d = obs[..., DISC_SLICE_START:DISC_SLICE_START + 4 * DISC_FEAT_DIM].reshape(T, B, 4, DISC_FEAT_DIM)
    his = (d[..., 6] > 0.5) & (d[..., 7] < 0.5) & ~lost[..., None]
    k = his.argmax(-1)
    disc = me + np.take_along_axis(d, k[..., None, None], 2)[..., 0, :2] * wh
    return np.concatenate([he, disc, np.stack([his.any(-1), priv[..., _DASH_CD], priv[..., _SLASH_CD], priv[..., _THROWS], died, rew - death * died >= 0.5,
                                               mask, fresh, (obs[..., OPP_SLICE_START + 4] > 0.5) & ~lost], -1)], -1).astype(np.float32)


def more_facts(f: np.ndarray, obs: np.ndarray, move: np.ndarray) -> np.ndarray:
    """facts plus: he has a disc, I have a disc, the angle of the slash I make in this row (0 to 7, -1 = no slash). move (T, B): the menu's choice."""
    angle = np.where(KIND[move] == SLASH, move - SLASHES[0], -1)
    return np.concatenate([f, np.stack([obs[..., OPP_SLICE_START + 7] > 0.5, obs[..., 6] > 0.5, angle], -1).astype(np.float32)], -1)


def more_answers(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """more_facts of T + H rows -> for the first T: (T, B, N_MORE) yes/no and which count."""
    T, B = f.shape[0] - H, f.shape[1]
    live, rnd = (f[..., 10] > 0.5) & (f[..., 12] > 0.5), np.cumsum(f[..., 11] > 0.5, 0)
    yes, ok = np.zeros((T, B, N_MORE), np.float32), np.zeros((T, B, N_MORE), bool)
    yes[..., :2] = f[H:, :, N_FACTS:N_FACTS + 2] > 0.5
    ok[..., :2] = (live[:T] & live[H:] & (rnd[H:] == rnd[:T]))[..., None]
    kill = np.zeros((T, B), bool)
    for j in range(NEAR):  # a slash that kills does it within 2 decisions (87%), at most 8
        kill |= (f[j:j + T, :, 9] > 0.5) & (rnd[j:j + T] == rnd[:T])
    mine = f[:T, :, N_FACTS + 2][..., None] == np.arange(len(SLASHES))
    ok[..., 2:] = mine & live[:T, :, None]
    yes[..., 2:] = ok[..., 2:] & kill[..., None]
    return yes, ok


def answers(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """facts of T + H rows -> for the first T: yes/no (T, B, N_YES) and which count, moves (T, B, N_XY) and which count."""
    T, B = f.shape[0] - H, f.shape[1]
    if T < 1:
        raise ValueError(f"needs more than {H} rows")
    live, rnd = (f[..., 10] > 0.5) & (f[..., 12] > 0.5), np.cumsum(f[..., 11] > 0.5, 0)
    up = lambda c, by: np.concatenate([np.zeros((1, B), bool), (f[1:, :, c] > f[:-1, :, c] + by)]) & live & (f[..., 11] < 0.5)
    # a cooldown that jumps up = he just did it. The slash's to 1.2 (--true-critic) is a parry: with a swing in the same decision if he could swing before it (in the middle of a swing it is still over .69)
    ready = np.concatenate([np.zeros((1, B), bool), f[:-1, :, 6] < 0.65])
    did = np.stack([up(6, 0.2) & ((f[..., 6] < 1.001) | ready), up(5, 0.2), up(7, 0.01)], -1)
    end = np.stack([f[..., 8] > 0.5, f[..., 9] > 0.5], -1)  # these happen in the step that starts at their row
    yes, ok = np.zeros((T, B, N_YES), np.float32), np.zeros((T, B, N_YES), bool)
    def jumps(c, there):
        """How often this place has jumped until a row: further in one decision than anything flies. Somebody went through a portal, or is seen through one now (beyond.py)"""
        j = (np.abs(f[1:, :, c:c + 2] - f[:-1, :, c:c + 2]).max(-1) > JUMP) & there[1:] & there[:-1]
        return np.concatenate([np.zeros((1, B), np.int64), np.cumsum(j, 0)])
    leaps = {0: jumps(0, f[..., 12] > 0.5), 2: jumps(2, f[..., 4] > 0.5)}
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
        good = live[:T] & live[h:h + T] & (rnd[h:h + T] == rnd[:T]) & (leaps[c][h:h + T] == leaps[c][:T])
        if c == 2:  # out the whole time, not thrown again in between
            good = good & (a[..., 4] > 0.5) & (b[..., 4] > 0.5) & (a[..., 7] == b[..., 7])
        oxy[:, :, i] = good[..., None]
    xy = np.clip(np.where(oxy, xy, 0.0), -4.0, 4.0)
    return yes, ok, xy.reshape(T, B, -1), oxy.reshape(T, B, -1)


# What always giving the average answer costs, measured against the seven practice opponents (foresee_check.py): puts all questions on one scale.
# Fixed, because in one batch a question may have only a handful of rows (a disc is out 5% of the time).
AVERAGE = (0.39, 0.51, 0.18, 0.04, 0.29, 0.3, 0.7, 0.6, 1.2)
AVERAGE_MORE = (0.57, 0.55, 0.65)
FEW = 32


@functools.lru_cache(maxsize=None)
def _fixed(numbers: tuple, device) -> torch.Tensor:
    """Sent to the card once: a recorded step (graphed.py) cannot fetch them."""
    return torch.tensor(numbers, device=device)


def loss(out: torch.Tensor, yes: torch.Tensor, ok: torch.Tensor, xy: torch.Tensor, oxy: torch.Tensor, yes2: torch.Tensor | None = None, ok2: torch.Tensor | None = None) -> torch.Tensor:
    """One number per question (N_YES + len(WHERE), + len(MORE) with the last two): about 1 = no better than the average answer, 0 = always right."""
    if yes2 is not None:
        m = N_YES + N_XY
        c = F.binary_cross_entropy_with_logits(out[:, m:], yes2, reduction="none") * ok2
        c = torch.stack([c[:, 0].sum(), c[:, 1].sum(), c[:, 2:].sum()]) / torch.stack([ok2[:, 0].sum(), ok2[:, 1].sum(), ok2[:, 2:].sum()]).clamp(min=FEW)
        return torch.cat([loss(out[:, :m], yes, ok, xy, oxy), c / _fixed(tuple(AVERAGE_MORE), out.device)])
    b = (F.binary_cross_entropy_with_logits(out[:, :N_YES], yes, reduction="none") * ok).sum(0) / ok.sum(0).clamp(min=FEW)
    d = (((out[:, N_YES:] - xy) * oxy) ** 2).sum(0) / oxy.sum(0).clamp(min=FEW)
    return torch.cat([b, d.reshape(-1, 2).sum(1)]) / _fixed(tuple(AVERAGE), out.device)
