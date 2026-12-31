"""D262 (Allen: "can it generalize which way to push an opponent into the nearest hazard", "what if there's a wall behind them", "edge of map or out of bounds", "out of the deathmatch zone",
"multiple distances, one for like left, one for center, one for right"): if we both dash and clash halfway between us, who is thrown into what? Eight numbers, 0 = nothing in reach .. 1 = right there:
  water or cliff for him when he flies off to the left / straight away from me / to the right; the same for me (dead at once); then the border for him, for me (3 s to come back), all directions in one:
  the border of the map, or of the zone once it shrinks. Left = counterclockwise from the line on which we are thrown apart, so his left and mine lie on opposite sides.
How a clash throws (sim.rs apply_single_player_collision; within 10 degrees in half of 18,572 clashes): both dash: along the mirrored difference of our speeds, .75 of it, both stunned .66 s, 3.5 units (2 to 4.4), a hit off
the middle goes sideways; only one dashes: the other flies the way the dash went, who dashed just stops. Before the clash that is not known: half fly more than 17 degrees off the line between us, one in four more than 37.
So nine directions are looked along, weighted by how often one flies there (FLY), each counting less the further away it is, down to nothing at NONE. Checked on 10,712 clashes on rooms and square (water): how well it tells
who falls (.5 = guessing, 1 = always right) .94, on four unseen maps .97; the line alone up to 4 units .62, .81. Where one side is worse: 118 of 224 who flew there fell, 3 of 149 on the other side.
A wall in between: 0. On maps without a deadly border (square: a cliff) that one stays 0 until the zone shrinks.
They sit where "I aim" and "I charge" of all four looks were: a net whose menu has no charging never has anything but 0 there (RW_42: 96,000 looks), so it can be taught them (widen.py push)."""
from __future__ import annotations

import numpy as np

from allen_bot.features import N_ENEMY, SELF_RAW_W, V2_ENEMY_OFF, V2_ENEMY_W

PUSH_AT = [k * SELF_RAW_W + i for k in range(4) for i in (7, 8)]  # the last but one is also READY_AT[1]: not with --ready-inputs
THE_OTHER = [3, 4, 5, 0, 1, 2, 7, 6]  # the same numbers as my enemy hears them
NONE, BODY = 6.0, 0.45
STEPS = np.arange(0.5, NONE + 0.01, 0.5, dtype=np.float32)  # and then once more half a step back
TURN = np.deg2rad(np.arange(-90, 91, 22.5)).astype(np.float32)
FLY = np.array([.02, .035, .075, .15, .39, .15, .075, .035, .02], np.float32); FLY /= FLY.sum()
SIDES = np.stack([FLY * (TURN > 0.1), FLY * (np.abs(TURN) < 0.1), FLY * (TURN < -0.1)], -1); SIDES /= SIDES.sum(0)  # left, center, right: about a third of the flights each


def free_border(infos) -> np.ndarray:
    """Per map: may one stay outside the border until the zone shrinks?"""
    return np.array([bool(mi.get("allow_oob")) for mi in infos])


def danger(d: np.ndarray) -> np.ndarray:
    return np.clip(1.0 - d / NONE, 0.0, 1.0).astype(np.float32)


def push_numbers(walls, rows, me, foe, there, lo, hi, border) -> np.ndarray:
    """walls: LiveMap, rows (R,) of it; me, foe (R, 2) in the world; there (R,): is there an enemy; lo, hi (R, 2): the live rectangle; border (R,): does it kill now -> (R, 8)"""
    R = len(rows); out = np.zeros((R, 8), np.float32); q = np.nonzero(there)[0]
    if q.size == 0:
        return out
    g = foe[q] - me[q]; at = np.arctan2(g[:, 1], g[:, 0]); t = np.stack([(at[:, None] + TURN[None] + np.pi * j).reshape(-1) for j in (0, 1)])  # he flies away from me, I from him
    U = np.stack([np.cos(t), np.sin(t)], -1).astype(np.float32); mid = 0.5 * (me[q] + foe[q])
    fast = getattr(walls, "fast", None); X = fast.flights(rows[q], mid, U, lo[q], hi[q], border[q]) if fast is not None and fast.falls else _flights(walls, rows[q], mid, U, lo[q], hi[q], border[q])
    for j in (0, 1):
        x = X[j]; out[q[:, None], np.arange(3 * j, 3 * j + 3)[None]] = x[:, :, 0] @ SIDES; out[q, 6 + j] = x[:, :, 1] @ FLY
    return out


def _flights(walls, rows, mid, U, lo, hi, border) -> np.ndarray:
    """Directions U (2, Q * D, 2) from the middle between them (Q, 2) -> (2, Q, D, 2): water or cliff, border. The same in Rust: allen_edge.rs"""
    n, D, X = len(STEPS), len(TURN), []; mid = np.repeat(mid, D, 0); r = np.repeat(rows, D); wet = walls.has_hazard[walls.ai[r]]; low, high, on = np.repeat(lo, D, 0), np.repeat(hi, D, 0), np.repeat(border, D)
    for u in U:
        s = (mid + 0.5 * u).astype(np.float32); K = len(s)
        h, far, *_ = walls.cast(r, s[:, 0], s[:, 1], u[:, 0], u[:, 1], np.full(K, NONE, np.float32), BODY); far = np.where(h, far, NONE)
        x = np.zeros((K, 2), np.float32); i = np.nonzero(wet)[0]
        if i.size:
            over = walls.over_hazard(np.repeat(r[i], n), (s[i, None] + u[i, None] * STEPS[None, :, None]).reshape(-1, 2).astype(np.float32)).reshape(-1, n) & (STEPS[None] <= far[i, None])
            i, d = i[over.any(1)], STEPS[over.argmax(1)][over.any(1)]
            if i.size:
                x[i, 0] = danger(d - 0.25 * walls.over_hazard(r[i], s[i] + u[i] * (d[:, None] - np.float32(0.25))))
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(u > 1e-6, (high - s) / u, np.where(u < -1e-6, (low - s) / u, np.inf))
        d = np.where((s <= low).any(-1) | (s >= high).any(-1), 0.0, d.min(-1)); x[:, 1] = np.where(on & (d < far - 0.05), danger(d), 0.0)  # a wall that stands on the border is a wall
        X.append(x.reshape(-1, D, 2))
    return np.stack(X)


def put_push(feat, obs, side, walls, rows, wh, center, free, alive=None) -> np.ndarray:
    """The eight numbers into the features feat (R, ..), in place, from obs (R, 269), side (oob_side_277), arena size and centre (R, 2), free (R,): free_border of its map.
    walls: LiveMap, of which these are the rows. Training, pool and match bot all call this."""
    half = wh * np.float32(0.5); me = (center + obs[:, :2] * half).astype(np.float32); e = obs[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(len(obs), N_ENEMY, V2_ENEMY_W)[:, 0]
    begun = (side[:, 4] > 0.5) | (np.abs(np.abs(side[:, :4]) - 1.0) > 1e-3).any(-1)  # the zone shrinks, or has shrunk
    there = e[:, 4] > 0.5 if alive is None else (e[:, 4] > 0.5) & alive
    feat[:, PUSH_AT] = push_numbers(walls, np.asarray(rows), me, (me + e[:, :2] * wh).astype(np.float32), there, center + side[:, 0:2] * half, center + side[:, 2:4] * half, ~free | begun)
    return feat
