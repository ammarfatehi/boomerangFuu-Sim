"""D318 (Allen: "The portal should not matter. It's just array." and "the bot doesn't even need to know that it's a portal"): Maze's portal as a step of the way.

Who walks into one mouth stands in front of the other one in the same tick and keeps his speed (sim.rs, teleport_target). So the cell in front of a mouth is next to the one in front of the other.
The arrow to the enemy (bodyroute.py on ways.py; zonenav.py for older nets), the way to its own disc (discway.py), the navigator with its places and its pay (routes.py, goals.py) and every "how far is it" of
theirs count that; the bot is told nothing new. MickBot, a script, has rules of its own for portals and keeps them. ALLEN_PORTAL=0: as before, to compare with."""
from __future__ import annotations

import math
import os
from typing import NamedTuple

import numpy as np

from allen_bot.nav import _inside_shape, _obb_verts, _point_seg_dist
from allen_bot.physics import WORLD_SCALE

ON = os.environ.get("ALLEN_PORTAL") != "0"
OLD = os.environ.get("ALLEN_PORTAL_OLD", "1" if ON else "0") != "0"  # the arrow of the older nets (zonenav.py) by itself: so two nets can be compared, with and without, against the same opponents
STEP = 0.5  # what going through counts, in walking units: so nobody is "there" on the other side already
BODY = 0.5  # his radius
LEAN = 0.49  # where the way in ends: he is through just before (at BODY + .006), and a line of ways.BODY gets there. Further in, the step from the cell beside it would be longer than the tables say, and he would stop in between


class Door(NamedTuple):
    front: np.ndarray  # where his middle is when he goes in
    out: np.ndarray  # where it is then
    to: int  # the number of the door he comes out of


def doors(mi: dict, old: bool = False) -> list[Door]:
    """One for each mouth, in the order of the map; [] where there is none. old: for the arrow of the older nets"""
    T = mi.get("teleportals") or [] if (OLD if old else ON) else []
    face = {int(t["exit"]): np.array([t["exit_up_x"], t["exit_up_y"]], np.float64) for t in T}  # which way a mouth looks is told by the one that leads to it
    if len(face) != len(T) or sorted(face) != list(range(len(T))):
        return []  # not in pairs
    out = []
    for k, t in enumerate(T):
        s, e = t["shape"], int(t["exit"])
        deep = float(s["half_h"]) + LEAN
        out.append(Door((np.array([s["cx"], s["cy"]]) + face[k] * deep).astype(np.float32), (np.array([t["exit_x"], t["exit_y"]]) + face[e] * (BODY + float(t["exit_thickness"]) / WORLD_SCALE)).astype(np.float32), e))
    return out


def touches(mi: dict, xy: np.ndarray) -> np.ndarray:
    """(..., 2) places -> does a body that stands there touch a mouth (and is gone)"""
    hit = np.zeros(xy.shape[:-1], bool)
    if mi.get("teleportals"):
        x, y = xy[..., 0].astype(np.float64), xy[..., 1].astype(np.float64)
        for t in mi["teleportals"]:
            v = _obb_verts(t["shape"])
            hit |= _inside_shape(x, y, t["shape"])
            for a, b in zip(v, v[1:] + v[:1]):
                hit |= _point_seg_dist(x, y, *a, *b) < BODY + 0.01
    return hit


def cells(mi: dict, org, shape, xy: np.ndarray, old: bool = False) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """For a grid of cells of 1, xy (nx, ny, 2) their middles -> (nx, ny) which of them nobody can stand in, for he would be gone; and the cell in front of each door, which stays"""
    D = doors(mi, old)
    shut, at = touches(mi, xy) if D else np.zeros(shape, bool), []
    for d in D:
        i, j = (int(math.floor(float(d.front[k]) - float(org[k]))) for k in (0, 1))
        if not (0 <= i < shape[0] and 0 <= j < shape[1]):
            return np.zeros(shape, bool), []
        at.append((i, j))
        shut[i, j] = False
    return shut, at


def least(maps: list[list[Door]], ai: np.ndarray, me: np.ndarray, q: np.ndarray, n: np.ndarray) -> np.ndarray:
    """(K,) No way is shorter than this, through a portal or not. maps: the doors of each map, of which these rows are on ai (K,); me (K, 2) to q (K, 2), or to an area q (K, 4) = x0, y0, x1, y1, which is n (K,) away in a straight line"""
    out = np.array(n, np.float32)
    for a in np.unique(ai) if any(maps) else ():
        k = np.nonzero(ai == a)[0]; p, b = me[k].astype(np.float64), q[k].astype(np.float64); lo, hi = b[:, :2], b[:, -2:]
        for d in maps[a]:
            o, f = maps[a][d.to].front.astype(np.float64), d.front.astype(np.float64); v, w = p - f, o - np.minimum(np.maximum(o, lo), hi)
            out[k] = np.minimum(out[k], (np.sqrt(v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1]) + STEP + np.sqrt(w[:, 0] * w[:, 0] + w[:, 1] * w[:, 1])).astype(np.float32))
    return out
