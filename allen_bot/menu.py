"""D140: the net picks one whole move, seen from the enemy, instead of a compass direction and three buttons (--menu).

One output with 53 choices. Angles are relative to the straight line to the nearest enemy, counter-clockwise; the net picks the
move, the angle and the moment. Nothing is aimed or dodged for it.
  walk (16 ways) | stand | dash (8) | slash (8) | throw (18 aims) | charge: keep holding | recall: hold without a disc
A throw is one choice: hold on the first tick of the decision, let go on the second, charged or not. A slash or a dash points first, then goes.
Choices that cannot work now are blocked: on cooldown, stunned, no disc, a dead button. While charging only charge, throw and dash are open,
because anything else would let the disc go by accident. A dash while charging calls the charge off and keeps the disc (D170).

HOLD (--hold, D168): once he is charging or recalling, the first question is "keep holding, or stop?"; only if he stops, what comes next.
Two outputs of their own, which start at 95% keep: 0.7 s on average, 1 in 5 reaches a full charge. Without it "keep" is one choice among up to 34, 30 times a second.

REL (--rel-inputs): the main inputs once more, turned so that the enemy is straight ahead.
Everything is worked out from the net's own input vector, so training and the numpy bot cannot disagree. numpy and torch use the same code.
"""
from __future__ import annotations

import functools
import os

import numpy as np

from allen_bot.features import DASH_CD_S, DISC_FEAT_DIM, DISC_SLICE_START, OPP_SLICE_START, SELF_RAW_W, PATH_START, SLASH_CD_S, TOTAL_FEAT_DIM_PATH

THROW_AIMS = [0.0] + [s * a for a in (0.07, 0.14, 0.25, 0.39, 0.79, 1.18, 1.57, 2.36) for s in (1, -1)] + [np.pi]
MOVES = ([("walk", i * np.pi / 8) for i in range(16)] + [("stand", 0.0)] + [("dash", i * np.pi / 4) for i in range(8)]
         + [("slash", i * np.pi / 4) for i in range(8)] + [("throw", a) for a in THROW_AIMS] + [("charge", 0.0), ("recall", 0.0)])
N_MOVES = len(MOVES); STAND_I = 16
MENU_NVEC = (N_MOVES, 1, 1, 1)  # the three other outputs stay, with nothing to choose, so the trainer needs no change
KIND = np.array([("walk", "stand", "dash", "slash", "throw", "charge", "recall").index(k) for k, _ in MOVES])
WALK, STAND, DASH, SLASH, THROW, CHARGE, RECALL = range(7)
COS, SIN = np.cos([a for _, a in MOVES]).astype(np.float32), np.sin([a for _, a in MOVES]).astype(np.float32)
READY = 0.07  # cooldown inputs run from 1 to 0

_CD, _O, _D, _R = 52 + 36 + 7, OPP_SLICE_START, DISC_SLICE_START, TOTAL_FEAT_DIM_PATH
_RAYS = 52
N_REL_DISC = 3
NO_BLOCK = os.environ.get("ALLEN_MENU_OPEN") == "1"  # measurement only (D141): nothing is blocked, in training and in the match bot
REL_W = 12 + 4 * N_REL_DISC + 32


def stuck(f):
    """(B, inputs) -> the stick does nothing for the whole of this decision (D179): from a dash until it is ready again, in the first part of a
    slash, in a stun and in a fall he can neither walk nor turn (Actor.canWalk, canRotate). Checked against the simulator, all four directions tried.
    One exception: at the last look of a swing (1.8% of all looks) he could walk in the second of the two ticks, in a quarter of the cases. Left as it is: every net with the switch learned with it."""
    left = f[:, _CD + 1] * SLASH_CD_S * 30.0; swing = (f[:, 10] > 0.5) & ((left > 6.01) | (left <= 0))
    return (f[:, _CD] * DASH_CD_S * 30.0 > 1.01) | swing | (left > 8.01) | (f[:, 11] > 0.5) | (f[:, 12] > 0.5)


def open_kinds(f, lock: bool = False) -> list:
    """(B, inputs) -> 7 columns of bool: is this kind of move open now. lock (D179): no walks while the stick does nothing, and no recall from a dash
    until the next one is ready (it does not start; D180)."""
    on = lambda i: f[:, i] > 0.5
    armed, dashing, slashing, stun, fall, held, dead = on(6), on(9), on(10), on(11), on(12), on(_R), on(_R + 4)
    every = lambda i: f[:, _D + i:_D + 12 * DISC_FEAT_DIM:DISC_FEAT_DIM] > 0.5  # one input of all 12 discs
    out = (every(6) & every(7)).any(1)  # is a disc of ours lying or flying somewhere
    # The game queues attacks made too early: they would come late, aimed at the past. So no attack before the cooldown is
    # over, nor in the first 3 decisions with a new disc (0.1 s) or the first one after a throw: our last 4 frames show both.
    # Not covered: a disc that bounced straight back after one decision can block attacks for up to 7 decisions.
    calm = (f[:, _CD + 1] <= 0) & ((armed & on(3 * SELF_RAW_W + 6)) | (~armed & ~on(SELF_RAW_W + 6)))
    throw = armed & calm & ~dashing & ~slashing & ~stun & ~fall & ~dead
    busy = held & armed & ~dead & ~dashing & ~stun & ~fall  # charging: letting go would throw
    dash = (f[:, _CD] < READY) & ~dashing & ~slashing & ~stun
    slash = calm & ~slashing & ~stun & ~fall & ~busy
    recall = out & ~armed & ~dashing & ~slashing & ~stun & ~fall & ~dead
    if lock:
        recall = recall & ~(f[:, _CD] * DASH_CD_S * 30.0 > 1.01)
    return [~busy & ~stuck(f) if lock else ~busy, ~busy, dash, slash, throw | busy, throw | busy, recall]


KEEP = 3.0  # sigmoid(3) = 95%
CHARGE_I, RECALL_I = (next(i for i, (k, _) in enumerate(MOVES) if k == x) for x in ("charge", "recall"))


def holding(f) -> tuple:
    """(charging now, recalling now): the button is down and doing its work, so the next decision is to go on or not."""
    on = lambda i: f[:, i] > 0.5
    return on(_R) & on(6) & ~on(_R + 4) & ~on(9) & ~on(11) & ~on(12), on(_R + 3)


def keep_or_stop(logits, f, charge, recall, xp):
    """Blocked logits (B, 53) -> the same odds among the other moves, and P(keep holding) = sigmoid(KEEP + charge or recall output)."""
    c, r = holding(f)
    for now, i, more in ((c, CHARGE_I, charge), (r, RECALL_I, recall)):
        rest = xp.concatenate([logits[:, :i], logits[:, i + 1:]], -1)
        top = rest.max(-1) if xp is np else rest.max(-1).values
        lse = top + xp.log(xp.exp(rest - top[:, None]).sum(-1))
        new = xp.where(now & (logits[:, i] > -1e6), KEEP + more + lse, logits[:, i])
        logits = xp.concatenate([logits[:, :i], new[:, None], logits[:, i + 1:]], -1)
    return logits


def _turn(x, y, c, s):
    """(x, y) seen by someone who looks along (c, s)."""
    return [c * x + s * y, c * y - s * x]


def _plain(f):
    """A torch input on the CPU that needs no gradient -> the same memory as a numpy array, else None. The menu is some 200 tiny steps on a few rows, and torch
    needs several times as long as numpy to start one: that was most of what a small batch cost. Same bits: +, *, comparisons and % are exact in both."""
    return f.detach().numpy() if f.device.type == "cpu" and not f.requires_grad else None


def _torch_atan2(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The one function here that numpy and torch round differently. No copies: torch takes another path (last bit) when both inputs lie closely packed."""
    import torch
    return torch.atan2(torch.from_numpy(y), torch.from_numpy(x)).numpy()


def rel_columns(f, xp, atan2=None) -> list:
    c, s = f[:, _O + 15], f[:, _O + 16]
    none = (c == 0) & (s == 0)
    c = xp.where(none, xp.ones_like(c), c)
    out = [c, s]
    out += _turn(f[:, 2], f[:, 3], c, s) + _turn(f[:, 4], f[:, 5], c, s)
    out += _turn(f[:, _O + 2], f[:, _O + 3], c, s) + _turn(f[:, _O + 5], f[:, _O + 6], c, s)
    out += _turn(f[:, PATH_START + 1], f[:, PATH_START + 2], c, s)
    for k in range(N_REL_DISC):
        o = _D + k * DISC_FEAT_DIM
        d = f[:, o + 10]
        x, y = _turn(f[:, o + 11], f[:, o + 12], c, s)
        out += [d * x, d * y] + _turn(f[:, o + 2], f[:, o + 3], c, s)
    ang = ((atan2 or xp.arctan2)(s, c) * (8.0 / np.pi)) % 16.0
    lo = xp.floor(ang)
    fr = ang - lo
    return out, lo, fr


def rel_inputs_np(f: np.ndarray, atan2=None) -> np.ndarray:
    cols, lo, fr = rel_columns(f, np, atan2)
    B = len(f)
    rays = f[:, _RAYS:_RAYS + 32].reshape(B, 16, 2)
    i = (lo.astype(np.int64)[:, None] + np.arange(16)) % 16
    r = np.arange(B)[:, None]
    fr = fr[:, None, None]
    return np.concatenate([np.stack(cols, -1), ((1 - fr) * rays[r, i] + fr * rays[r, (i + 1) % 16]).reshape(B, 32)], -1).astype(np.float32)


def rel_inputs(f):
    import torch
    if (n := _plain(f)) is not None:
        return torch.from_numpy(rel_inputs_np(n, _torch_atan2))
    if f.device.type == "cpu":
        cols, lo, fr = rel_columns(f, torch)
        cols = torch.stack(cols, -1)
    else:
        cols, lo, fr = _rel_at_once(f)
    B = f.shape[0]
    rays = f[:, _RAYS:_RAYS + 32].reshape(B, 16, 2)
    i = (lo.long()[:, None] + torch.arange(16, device=f.device)) % 16
    r = torch.arange(B, device=f.device)[:, None]
    fr = fr[:, None, None]
    return torch.cat([cols, ((1 - fr) * rays[r, i] + fr * rays[r, (i + 1) % 16]).reshape(B, 32)], -1)


def _rel_at_once(f):
    """`rel_columns` for a graphics card, the same numbers. Every step there has to be started, 2.5 millionths of a second whatever its size, and column by column these were
    100 of the 325 steps of an opponent's net (Speed 18)."""
    import torch
    x, y, d, by_one = (_sent(k, f.device) for k in ("rel x", "rel y", "rel d", "rel by one"))
    c, s = f[:, _O + 15], f[:, _O + 16]
    c = c.masked_fill((c == 0) & (s == 0), 1.0)
    a, b, c_, s_ = f[:, x], f[:, y], c[:, None], s[:, None]
    turned = torch.stack([c_ * a + s_ * b, c_ * b - s_ * a], -1) * f[:, d].masked_fill(by_one, 1.0)[:, :, None]
    ang = (torch.arctan2(s, c) * (8.0 / np.pi)) % 16.0
    lo = torch.floor(ang)
    return torch.cat([c_, s_, turned.flatten(1)], -1), lo, ang - lo


def _rel_places() -> dict[str, list]:
    """Where `rel_columns` reads: pairs (x, y) that are turned, and for the ways to the discs their length"""
    x = [2, 4, _O + 2, _O + 5, PATH_START + 1]
    d, by_one = [0] * len(x), [True] * len(x)
    for o in range(_D, _D + N_REL_DISC * DISC_FEAT_DIM, DISC_FEAT_DIM):
        x, d, by_one = x + [o + 11, o + 2], d + [o + 10, 0], by_one + [False, True]
    return {"rel x": x, "rel y": [i + 1 for i in x], "rel d": d, "rel by one": by_one}


# `open_kinds` for a graphics card: 15 yes-or-no questions about the inputs, and a table with the answer to every combination, which `open_kinds` itself has filled in.
# (column, times, times, above) in the order of the bits; the sixteenth, a disc of ours is out, comes first
_ASKS = [(i, 1.0, 1.0, 0.5) for i in (6, 9, 10, 11, 12, _R, _R + 4, 3 * SELF_RAW_W + 6, SELF_RAW_W + 6)] + [
    (_CD, 1.0, 1.0, float(np.nextafter(np.float32(READY), np.float32(-1)))), (_CD, DASH_CD_S, 30.0, 1.01),
    (_CD + 1, 1.0, 1.0, 0.0), (_CD + 1, SLASH_CD_S, 30.0, 6.01), (_CD + 1, SLASH_CD_S, 30.0, 8.01)]


def _asked(f: np.ndarray) -> np.ndarray:
    """(B, inputs) -> (B, 14) bool, the questions without the discs"""
    col, m1, m2, above = (np.array(v, t) for v, t in zip(zip(*_ASKS), (np.int64, np.float32, np.float32, np.float32)))
    return f[:, col] * m1 * m2 > above


@functools.lru_cache(maxsize=None)
def _open_table(lock: bool) -> np.ndarray:
    """(2^15, 53) bool. Combinations that cannot be (a cooldown over 8 and not over 6) stay False: nobody asks for them."""
    n, out = len(_ASKS), np.zeros((1 << (len(_ASKS) + 1), len(KIND)), bool)
    cds = [(d, s) for d in (0.0, float(np.nextafter(np.float32(READY), np.float32(-1))), READY, 1.0 / (DASH_CD_S * 30.0), 1.5 / (DASH_CD_S * 30.0), 1.0)
           for s in (0.0, 3.0 / (SLASH_CD_S * 30.0), 7.0 / (SLASH_CD_S * 30.0), 9.0 / (SLASH_CD_S * 30.0))]
    f = np.zeros((1 << 10, max(_D + 12 * DISC_FEAT_DIM, _R + 5)), np.float32)
    for b in range(9):
        f[:, _ASKS[b][0]] = np.arange(len(f)) >> b & 1
    f[:, _D + 6] = f[:, _D + 7] = np.arange(len(f)) >> 9 & 1
    for d, s in cds:
        f[:, _CD], f[:, _CD + 1] = d, s
        code = _asked(f) @ (1 << np.arange(n)) + ((f[:, _D + 6] > 0.5).astype(np.int64) << n)
        out[code] = np.stack(open_kinds(f, lock), -1)[:, KIND]
    return out


def _open_at_once(f, lock: bool):
    import torch
    col, m1, m2, above, bit = (_sent(k, f.device) for k in ("ask col", "ask m1", "ask m2", "ask above", "ask bit"))
    every = lambda i: f[:, _D + i:_D + 12 * DISC_FEAT_DIM:DISC_FEAT_DIM] > 0.5
    asked = torch.cat([f[:, col] * m1 * m2 > above, (every(6) & every(7)).any(1, keepdim=True)], -1)
    return _sent("open lock" if lock else "open", f.device)[(asked.to(bit.dtype) * bit).sum(-1).long()]


AIM_W = 3


def aim_inputs(f, xp):
    """D197 (Allen: "a flag ... so that the model knows whether the joystick changes throwing direction at all"): (B, 3): he cannot turn now; and then where a
    throw or a slash goes, seen from the line to the enemy (cos, sin; 1, 0 = straight at him). All 0 while the stick aims."""
    c, s = f[:, _O + 15], f[:, _O + 16]
    c = xp.where((c == 0) & (s == 0), xp.ones_like(c), c)
    x, y = _turn(f[:, 4], f[:, 5], c, s); w = stuck(f); w = w.astype(np.float32) if xp is np else w.to(f.dtype)
    return xp.stack([w, w * x, w * y], -1)


def _aims(a: int, b: int) -> np.ndarray:
    return np.array([v for _, v in MOVES[a:b]], np.float32)


@functools.lru_cache(maxsize=None)
def _sent(what, device):
    """Numbers that never change, on the card once and for all: a recorded step (graphed.py) cannot fetch them."""
    import torch
    if isinstance(what, str) and what.startswith("rel "):
        v = np.array(_rel_places()[what])
    elif isinstance(what, str) and what.startswith("open"):
        v = _open_table(what == "open lock")
    elif isinstance(what, str) and what.startswith("ask "):
        col, m1, m2, above = zip(*_ASKS)
        v = np.array(col) if what == "ask col" else np.array({"ask m1": m1, "ask m2": m2, "ask above": above, "ask bit": [1 << i for i in range(len(_ASKS) + 1)]}[what], np.float32)
    else:
        v = KIND if what == "kind" else KIND != SLASH if what == "no slash" else _aims(*what)
    return torch.tensor(v, device=device)


def open_moves(f, lock: bool, aim: bool, xp, atan2=None):
    """(B, inputs) -> (B, 53): is this move open now. aim (D197): while he cannot turn (`stuck`, most of all the third of a second after a dash) a throw and a
    slash go where he faces, whatever the aim. Then only the aim nearest to where he faces is open: the one that says what will happen."""
    if xp is np or f.device.type == "cpu":
        ok = xp.stack(open_kinds(f, lock), -1)[:, KIND if xp is np else _sent("kind", f.device)]
    else:
        ok = _open_at_once(f, lock)
    if not aim:
        return ok
    c, s = f[:, _O + 15], f[:, _O + 16]
    c = xp.where((c == 0) & (s == 0), xp.ones_like(c), c)
    x, y = _turn(f[:, 4], f[:, 5], c, s); face = (atan2 or xp.arctan2)(y, x)[:, None]; free = ~stuck(f)[:, None]
    for a, b in ((25, 33), (33, 51)):
        ang = _aims(a, b) if xp is np else _sent((a, b), f.device)
        off = xp.abs((face - ang + np.pi) % (2 * np.pi) - np.pi); near = off.argmin(-1)[:, None] == (np.arange(b - a) if xp is np else xp.arange(b - a, device=f.device))
        ok[:, a:b] = ok[:, a:b] & (free | near)
    return ok


def block_np(logits: np.ndarray, f: np.ndarray, lock: bool = False, no_slash: bool = False, aim: bool = False) -> np.ndarray:
    """no_slash (D191): a specialist that never slashes, in training, as an opponent and in a match."""
    if NO_BLOCK:
        return logits
    ok = open_moves(f, lock, aim, np)
    return np.where(ok & (KIND != SLASH) if no_slash else ok, logits, np.float32(-1e8))


def block(logits, f, lock: bool = False, no_slash: bool = False, aim: bool = False):
    if NO_BLOCK:
        return logits
    import torch
    n = _plain(f)
    ok = open_moves(f, lock, aim, torch) if n is None else torch.from_numpy(open_moves(n, lock, aim, np, _torch_atan2))
    if no_slash:
        ok = ok & _sent("no slash", f.device)
    return logits.masked_fill(~ok, -1e8)


GO = STAND_I + 1  # the walks: 16 directions and standing still


def walk_on(move, logits, kept, left, hold: int):
    """--menu with --move-hold N: a chosen walk goes on for N decisions. The net picks from the whole menu all the same: another walk means "go on", anything else
    goes through at once and ends it. It also ends where he cannot walk (a stun, a fall, the third of a second after a dash), standing too, and none starts there.
    move (M,) as drawn, logits (M, 53) blocked, kept (M,) the walk under way, left (M,) its decisions to come, hold N
    -> the move to make, its walk, decisions to come, and whether this decision was free to pick a walk (False: `walked_on` has its log-prob)."""
    is_open, go = logits > -1e6, move < GO
    can = is_open[:, :STAND_I].any(-1)
    going = (left > 0) & can & is_open[np.arange(len(move)), kept]
    out = np.where(going & go, kept, move)
    left = np.where(going & go, left - 1, np.where(~going & go & can, hold - 1, 0))
    return out, np.where(go, out, kept), left, ~going


def walked_on(logits, move, free, logp, entropy):
    """Log-prob and entropy of the 53 where a walk may be under way: with free False all walks are one choice, "go on". logits: normalized (Categorical.logits).
    The entropy stays that of all 53 (D253): it is only the bonus for staying random. Counted as one choice, the direction earned it in one decision of eight, and held nets stopped trying anything (.05 to .15 against .6)."""
    import torch
    g = logits[:, :GO]
    go = torch.logsumexp(g, -1)
    return torch.where(free | (move >= GO), logp, go), entropy


GROUPS = [(0, 17), (17, 25), (25, 33), (33, 51), (51, 52), (52, 53)]  # D192: go (16 directions or stand), dash, slash, throw, charge, recall


def two_step(logits, xp):
    """D192 (--two-step): (B, 53 + 6), the 53 blocked -> (B, 53). First what to do, one of 6, then its direction or aim: P(move) = P(kind) x P(direction | kind).
    A kind with nothing open is closed. Recall starts as one of 6 and not one of 53, and learning a direction leaves the choice of the kind alone."""
    out = []
    for g, (a, b) in enumerate(GROUPS):
        x = logits[:, a:b]
        top = x.max(-1) if xp is np else x.max(-1).values
        lse = top + xp.log(xp.exp(x - top[:, None]).sum(-1))
        out.append(xp.where(x > -1e6, x - lse[:, None] + logits[:, N_MOVES + g:N_MOVES + g + 1], xp.full_like(x, -1e8)))
    return xp.concatenate(out, -1) if xp is np else xp.cat(out, -1)


def decode(move: np.ndarray, to_enemy: np.ndarray, ticks: int = 2, charging: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """move (M,), to_enemy (M, 2) in metres (0 = nobody there)
    charging (M,), D170: who is charging now. Their dash keeps the button down, which calls the charge off and keeps the disc (Player.Dash
    -> StopAiming). Without it the button goes up first and the disc flies off where he dashes.
    -> buttons (ticks, M, 5) and whether the throw button is down afterwards (M,)."""
    if ticks < 2:
        raise ValueError("a throw needs two ticks: press and let go")
    move = np.asarray(move, np.int64)
    k = KIND[move]
    n = np.linalg.norm(to_enemy, axis=-1, keepdims=True)
    u = np.where(n > 1e-5, to_enemy / np.maximum(n, 1e-5), np.array([1.0, 0.0], np.float32))
    a = np.zeros((ticks, len(move), 5), np.float32)
    x, y = u[:, 0] * COS[move] - u[:, 1] * SIN[move], u[:, 1] * COS[move] + u[:, 0] * SIN[move]
    a[:, :, 0], a[:, :, 1] = np.where(k == STAND, 0.0, x), np.where(k == STAND, 0.0, y)
    hold = (k == CHARGE) | (k == RECALL)
    if charging is not None:
        hold = hold | ((k == DASH) & charging)
    a[:, :, 2] = hold
    a[0, :, 2] = hold | (k == THROW)
    # a slash and (since main's Dec 21-23 simulator, D145) a dash go where the stick pointed the tick before, so point first
    a[1:, :, 3] = k == DASH
    a[1:, :, 4] = k == SLASH
    return a, hold


def ckpt_has_menu(sd: dict) -> bool:
    return "actor_enc.menu" in sd


def ckpt_has_rel(sd: dict) -> bool:
    return "actor_enc.rel" in sd
