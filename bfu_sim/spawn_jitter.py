"""Random spawn offsets for sim matches (opt-in).

Why: a sim round is fully deterministic given its spawn points, and with 2 players the game
only has 2 spawn pairings, so a duel replays the same 1-2 rounds over and over. Nudging each
player a short random distance from their spawn point makes every round different while
keeping the real game's spawn layout. The real game itself never does this; it is off unless
asked for (`env.reset(options={"spawn_jitter": 1.5})`, units: arena units, same as positions).

A candidate is accepted only if the player's circle is clear of solid walls, breakable props
and lethal hazards, its centre is on a floor shape (when the map has any), and the straight
path from the spawn point is clear; otherwise the player stays on the spawn point.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _shape(s: dict[str, Any]) -> dict[str, Any]:
    return s.get("shape", s)


def _dist_to_shape(x: float, y: float, sh: dict[str, Any]) -> float:
    """Signed-ish distance from a point to a shape: <= 0 inside, else distance to the boundary."""
    t = sh.get("type")
    if t == "circle":
        return math.hypot(x - sh["cx"], y - sh["cy"]) - sh["radius"]
    if t == "obb":
        a = -float(sh.get("angle_rad", 0.0))
        dx, dy = x - sh["cx"], y - sh["cy"]
        lx = dx * math.cos(a) - dy * math.sin(a)
        ly = dx * math.sin(a) + dy * math.cos(a)
        qx, qy = abs(lx) - sh["half_w"], abs(ly) - sh["half_h"]
        outside = math.hypot(max(qx, 0.0), max(qy, 0.0))
        return outside if outside > 0 else max(qx, qy)
    if t == "polygon":
        v = [(p["x"], p["y"]) for p in sh["vertices"]]
        inside = False
        best = float("inf")
        for i in range(len(v)):
            (x1, y1), (x2, y2) = v[i], v[(i + 1) % len(v)]
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-12) + x1:
                inside = not inside
            ex, ey = x2 - x1, y2 - y1
            L = ex * ex + ey * ey or 1e-12
            u = max(0.0, min(1.0, ((x - x1) * ex + (y - y1) * ey) / L))
            best = min(best, math.hypot(x - (x1 + u * ex), y - (y1 + u * ey)))
        return -best if inside else best
    return float("inf")


class SpawnChecker:
    def __init__(self, map_info: dict[str, Any]) -> None:
        self.r = float(map_info.get("player_radius", 0.5))
        self.blockers = [_shape(s) for s in map_info.get("solid_walls", [])]
        self.blockers += [_shape(p) for p in map_info.get("breakable_props", []) if p.get("blocks_movement", True)]
        self.hazards = [_shape(h) for h in map_info.get("lethal_hazards", []) if h.get("kills_player", True)]
        self.floors = [_shape(f) for f in map_info.get("floor_shapes", [])]
        b = map_info.get("bounds") or {}
        self.bounds = (b.get("min_x", -1e9), b.get("max_x", 1e9), b.get("min_y", -1e9), b.get("max_y", 1e9))

    def point_ok(self, x: float, y: float, margin: float = 0.05) -> bool:
        x0, x1, y0, y1 = self.bounds
        if not (x0 + self.r <= x <= x1 - self.r and y0 + self.r <= y <= y1 - self.r):
            return False
        if any(_dist_to_shape(x, y, s) < self.r + margin for s in self.blockers):
            return False
        if any(_dist_to_shape(x, y, s) < self.r + 0.3 for s in self.hazards):
            return False
        if self.floors and not any(_dist_to_shape(x, y, s) <= 0 for s in self.floors):
            return False
        return True

    def path_ok(self, sx: float, sy: float, x: float, y: float, step: float = 0.15) -> bool:
        n = max(1, int(math.hypot(x - sx, y - sy) / step))
        return all(self.point_ok(sx + (x - sx) * k / n, sy + (y - sy) * k / n) for k in range(1, n + 1))


def jitter_spawns(spawns: list[tuple[float, float]], map_info: dict[str, Any], radius: float,
                  rng: np.random.Generator, tries: int = 12) -> list[tuple[float, float]]:
    """New (x, y) per player: a random point within `radius` of its spawn that passes the checks."""
    chk = SpawnChecker(map_info)
    out = []
    for sx, sy in spawns:
        pos = (sx, sy)
        for _ in range(tries):
            ang = rng.uniform(0, 2 * math.pi)
            d = radius * math.sqrt(rng.uniform(0.0, 1.0))
            x, y = sx + d * math.cos(ang), sy + d * math.sin(ang)
            if chk.path_ok(sx, sy, x, y):
                pos = (x, y)
                break
        out.append(pos)
    return out
