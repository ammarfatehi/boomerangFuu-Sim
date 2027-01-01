"""D264 (Allen: "am I gonna die if I dash right now?"): for each of the 8 dashes of the menu two numbers, EDGE_W = 16:
    where it lands   1 = in the water, over a cliff; else .8 * how near the next drop is there. In play (1,666 dashes) all 99 falls after a dash of his own said over .6, none of the 887 others fell
    on the way       how near a drop he comes at most, 1 = he flies over one: whoever hits him there throws him in (Rooms: a dash over the pool lands safely and still lost 3 of 3 rounds)
near: 1 at the drop, 0 from REACH on, measured around walls (a drop behind a wall is far). The border of the map counts like a drop where it kills now, as in pushes.py.
The path is the one of D175 (dashahead.quick): walls, the shore stop. 0 while he cannot dash. An input, nothing forbids anything. For the actor only.
Place: the last but one enemy slot, empty in a duel, behind its flag "he is there", which stays 0 (as stylein.py uses the last one). Not for matches of 5 and more."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from allen_bot.features import N_ENEMY, OPP_FEAT_DIM, OPP_SLICE_END, V2_ENEMY_OFF, V2_ENEMY_W

EDGE_W = 16
EDGE_AT = OPP_SLICE_END - 2 * OPP_FEAT_DIM + 5
REACH, CELL, MARGIN = 4.0, 0.25, 3.0  # a clash throws 3 to 3.5
LOOK = np.arange(1, 16, 2)  # ticks of the dash at which the way is looked at


def edges_of(obs):
    return obs[:, EDGE_AT:EDGE_AT + EDGE_W]


def _spread(d: np.ndarray, shut: np.ndarray) -> np.ndarray:
    """Way to the nearest 0 of d, not through shut cells, up to REACH."""
    d = np.where(shut & (d > 0), np.inf, d); H, W = d.shape; steps = [(a, b) for a in range(-2, 3) for b in range(-2, 3) if np.gcd(a, b) == 1]
    for _ in range(int(REACH / CELL) + 2):
        p = np.pad(d, 2, constant_values=np.inf); new = np.minimum.reduce([d] + [p[2 + a:2 + a + H, 2 + b:2 + b + W] + CELL * np.hypot(a, b) for a, b in steps])
        new[shut & (d > 0)] = np.inf
        if np.array_equal(new, d): break
        d = new
    return np.minimum(d, REACH)


def drops(mi: dict, floor: tuple | None) -> tuple:
    """One map: the corner of its picture, its size, how far the next drop is and how far the outside of its border. floor: of LiveMap"""
    from allen_bot.livemap import LiveMap, PLAYER_R, _pts_in_shape
    c, h = np.array(mi["center"], float), np.array(mi["size"], float) / 2; o = c - h - MARGIN; n = np.ceil((2 * h + 2 * MARGIN) / CELL).astype(int)
    gx, gy = np.meshgrid(o[0] + CELL * (np.arange(n[0]) + .5), o[1] + CELL * (np.arange(n[1]) + .5)); at = np.stack([gx.ravel(), gy.ravel()], -1).astype(np.float32)
    gates = {int(w["wall_index"]) for w in mi.get("moving_walls", [])}  # they move: taken as open
    solid = np.any([_pts_in_shape(gx, gy, s) for i, s in enumerate(mi.get("solid_walls", [])) if i not in gates] + [np.zeros(gx.shape, bool)], 0)
    p = np.pad(solid, 1); shut = np.any([p[1 + a:p.shape[0] - 1 + a, 1 + b:p.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)  # no way through where two walls touch
    wet = np.zeros(gx.shape, bool)
    if floor is not None:
        off, wall = LiveMap._around(SimpleNamespace(ai=np.array([0]), floors=[floor]), np.zeros(len(at), np.int64), at, PLAYER_R * 1.15); wet = (off.sum(1) + (off[:, :1] & wall)[:, 1:].sum(1) > 8).reshape(gx.shape) & ~solid
    out = (np.abs(gx - c[0]) > h[0]) | (np.abs(gy - c[1]) > h[1])
    return o, n, [_spread(np.where(z, 0.0, np.inf), shut) for z in (wet, out & ~solid)]


class Field:
    """Per map: how far the next drop is, and how far the outside of its border, from every place."""

    def __init__(self, walls) -> None:
        made = []
        for m, mi in enumerate(walls.infos):
            made.append(drops(mi, walls.floors[m] if walls.has_hazard[m] else None))
        n = np.max([x[1] for x in made], 0); self.o = np.array([x[0] for x in made], np.float32); self.n = np.array([x[1] for x in made]); self.d = np.full((2, len(made), n[1], n[0]), REACH, np.float32)
        for m, (_, k, two) in enumerate(made):
            for j in (0, 1): self.d[j, m, :k[1], :k[0]] = two[j]

    def at(self, j: int, m: np.ndarray, p: np.ndarray) -> np.ndarray:
        """j: 0 drops, 1 the border; map m (K,), places p (K, 2)"""
        i = np.clip(((p - self.o[m]) / CELL).astype(np.int64), 0, self.n[m] - 1)
        return self.d[j, m, i[:, 1], i[:, 0]]


def field(walls) -> Field:
    """The Field of a LiveMap, made when somebody first asks (a tenth of a second or two)"""
    if getattr(walls, "edge_field", None) is None: walls.edge_field = Field(walls)
    return walls.edge_field


def near(walls, rows, p, lo, hi, border, begun) -> np.ndarray:
    """(K,) 1 = at the drop or the border that kills now, 0 = REACH or more away"""
    f, m = field(walls), walls.ai[rows]; d = f.at(0, m, p)
    d = np.minimum(d, np.where(begun, np.clip(np.minimum(p - lo, hi - p).min(-1), 0, REACH), np.where(border, f.at(1, m, p), REACH)))
    return (1.0 - d / REACH).astype(np.float32)


def edge_numbers(walls, rows, me, foe, there, lo, hi, border, begun) -> np.ndarray:
    """rows (R,) of the LiveMap, places (R, 2) in the world, the live rectangle, does its border kill now, has it begun to shrink -> (R, 16): 8 landings, 8 ways"""
    from allen_bot.dashahead import paths
    R = len(rows)
    if R == 0: return np.zeros((0, EDGE_W), np.float32)
    if getattr(walls, "fast", None) is not None and walls.fast.falls: return walls.fast.edges(walls, rows, me, foe, there, lo, hi, border, begun)
    line, wet = paths(walls, rows, me, foe, there); x = np.concatenate([line[:, LOOK], line[:, -1:]], 1).astype(np.float32); n = x.shape[1]; q = np.repeat(np.arange(R), 8 * n)
    v = near(walls, rows[q], x.reshape(-1, 2), lo[q], hi[q], border[q], begun[q]).reshape(-1, n)
    return np.concatenate([np.where(wet, 1.0, 0.8 * v[:, -1]).reshape(R, 8), v.max(1).reshape(R, 8)], 1).astype(np.float32)


def put_edges(feat, obs, side, walls, rows, wh, center, free, alive=None) -> np.ndarray:
    """The 16 numbers into the features feat (R, ..), in place; the arguments are those of pushes.put_push. Training, pool, quick exam and match bot all call this."""
    from allen_bot.menu import _CD, READY
    half = wh * np.float32(0.5); me = (center + obs[:, :2] * half).astype(np.float32); e = obs[:, V2_ENEMY_OFF:V2_ENEMY_OFF + N_ENEMY * V2_ENEMY_W].reshape(len(obs), N_ENEMY, V2_ENEMY_W)[:, 0]
    begun = (side[:, 4] > 0.5) | (np.abs(np.abs(side[:, :4]) - 1.0) > 1e-3).any(-1); out = np.zeros((len(obs), EDGE_W), np.float32)
    can = (feat[:, _CD] < READY) & ~(feat[:, 9:13] > 0.5).any(1)  # as menu.open_kinds, and not falling
    i = np.nonzero(can if alive is None else can & alive)[0]
    if i.size:
        c, h = np.broadcast_to(center, me.shape)[i], np.broadcast_to(half, me.shape)[i]; on = np.broadcast_to(~np.asarray(free), len(obs))[i] | begun[i]
        out[i] = edge_numbers(walls, np.asarray(rows)[i], me[i], (me + e[:, :2] * wh).astype(np.float32)[i], e[i, 4] > 0.5, c + side[i, 0:2] * h, c + side[i, 2:4] * h, on, begun[i])
    edges_of(feat)[:] = out
    return feat
