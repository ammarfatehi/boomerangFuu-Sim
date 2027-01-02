"""D318 (Allen: "The portal should not matter. It's just array." and "the bot doesn't even need to know that it's a portal"): a portal as a step of the way. Maze has one pair, other maps up to three.

Who walks into one mouth stands in front of the other one in the same tick and keeps his speed (sim.rs, teleport_target). So the point in front of a mouth is next to the one in front of the other.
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
LEAN = 0.49  # where the way in ends: he is through just before (at BODY + .006), and a line of ways.BODY gets there
NEAR = 1.75  # the middle of the cell before a door is at most this far from its front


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


class Cells(NamedTuple):
    """The portals of a map on a grid of cells of 1. A mouth is a point he can walk to like the middle of a cell, `front`; it takes the place of a cell that nobody can stand in, `mouth`"""
    shut: np.ndarray  # (nx, ny) cells that lie in a portal: whoever stands there is gone
    at: list[tuple[int, int]]  # of each door: the cell from which he walks into it, the nearest to its front he can stand in
    mouth: list[tuple[int, int]]  # the cell whose place the front takes
    near: list[float]  # from the middle of `at` to the front
    doors: list[Door]


def cells(mi: dict, org, shape, xy: np.ndarray, ok: np.ndarray, old: bool = False) -> Cells:
    """xy (nx, ny, 2): the middles of the cells, ok (nx, ny): where his body fits. A pair is left out, and only that pair, if one of the two can't be reached"""
    D, at, mouth, near = doors(mi, old), {}, {}, {}
    lies = touches(mi, xy) if D else np.zeros(shape, bool)
    for k, d in enumerate(D):
        far = np.linalg.norm(xy - d.front, axis=-1)
        for got, may in ((at, ok & ~lies), (mouth, ok & lies if old else lies)):  # the older nets' arrow knows cells only, no points: into one that touches the mouth and that he could stand in
            f = np.where(may & (far < NEAR), far, np.inf)
            for c in got.values():
                f[c] = np.inf
            if np.isfinite(f.min()):
                got[k] = tuple(int(x) for x in np.unravel_index(f.argmin(), f.shape))
        if k in at:
            near[k] = round(float(far[at[k]]), 3)
    some = [k for k, d in enumerate(D) if all(x in got for x in (k, d.to) for got in (at, mouth))]
    return Cells(lies if some else np.zeros(shape, bool), [at[k] for k in some], [mouth[k] for k in some], [near[k] for k in some], [D[k]._replace(to=some.index(D[k].to)) for k in some])


def legs(D: list[Door]) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Every way in and every way out, and what lies between them at the least, as the crow flies: (front of the door he goes into first, front of the one he comes out of last, how far). With one pair these are
    the two doors themselves; with more he may go through several"""
    F, n = [d.front.astype(np.float64) for d in D], len(D)
    far = np.full((n, n), np.inf)
    far[np.arange(n), np.arange(n)] = STEP
    for _ in range(n // 2 - 1):
        for k, j in np.ndindex(n, n):
            far[k, j] = min([far[k, j]] + [STEP + float(np.hypot(*(F[D[k].to] - F[i]))) + far[i, j] for i in range(n) if i not in (k, D[k].to)])
    return [(F[k], F[D[j].to], float(far[k, j])) for k in range(n) for j in range(n) if np.isfinite(far[k, j]) and j != D[k].to]


def least(maps: list[list[tuple]], ai: np.ndarray, me: np.ndarray, q: np.ndarray, n: np.ndarray) -> np.ndarray:
    """(K,) No way is shorter than this, through a portal or not. maps: the `legs` of each map, of which these rows are on ai (K,); me (K, 2) to q (K, 2), or to an area q (K, 4) = x0, y0, x1, y1, which is n (K,) away in a straight line"""
    out = np.array(n, np.float32)
    for a in np.unique(ai) if any(maps) else ():
        k = np.nonzero(ai == a)[0]; p, b = me[k].astype(np.float64), q[k].astype(np.float64); lo, hi = b[:, :2], b[:, -2:]
        for f, o, far in maps[a]:
            v, w = p - f, o - np.minimum(np.maximum(o, lo), hi)
            out[k] = np.minimum(out[k], (np.sqrt(v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1]) + far + np.sqrt(w[:, 0] * w[:, 0] + w[:, 1] * w[:, 1])).astype(np.float32))
    return out
