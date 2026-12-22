"""Where an arena's moving parts are right now, from a live bridge tick: spinning walls, moving floors,
fallen floor tiles. (Sliding walls have their own path in bridge_obs / map_info.)

The mod lists `moving_obstacles`, `moving_floors` and `falling_floors` in the level's own component order;
arena entries carry their index in `moving_obstacles` as "mo", the other two lists line up one to one.
"""

from __future__ import annotations

import math
from typing import Any, Callable

Pos = Callable[[float, float], tuple[float, float]]
FAR = 1.0e6


def posed(shape: dict[str, Any], px: float, py: float, x: float, y: float, turn: float) -> dict[str, Any]:
    """`shape` after its pivot (px, py) moves to (x, y) and it turns by `turn` radians about it."""
    c, s = math.cos(turn), math.sin(turn)

    def tf(ax: float, ay: float) -> tuple[float, float]:
        dx, dy = ax - px, ay - py
        return x + dx * c - dy * s, y + dx * s + dy * c

    out = dict(shape)
    if "vertices" in shape:
        out["vertices"] = [dict(zip("xy", tf(float(v["x"]), float(v["y"])))) for v in shape["vertices"]]
    else:
        out["cx"], out["cy"] = tf(float(shape["cx"]), float(shape["cy"]))
        if "angle_rad" in shape:
            out["angle_rad"] = float(shape["angle_rad"]) + turn
    return out


def wall_center(arena: dict[str, Any], k: int, x: float, y: float) -> tuple[float, float]:
    """Collider centre of `moving_obstacles[k]` at arena position (x, y): LevelMist's wall hangs 0.1 wu
    off its transform, and the arena's stops are collider centres."""
    for j, m in enumerate(arena.get("moving_walls") or []):
        if "pivot_off" in m and int(m.get("mo", j)) == k:
            return x + m["pivot_off"][0], y + m["pivot_off"][1]
    return x, y


def rest_pos(arena: dict[str, Any], item: dict[str, Any], to_pos: Pos) -> tuple[float, float]:
    """Arena position a `broken_props` entry has in the stored map. Its `pos` was taken at round start, when a
    crate on a moving floor had already drifted: `floor` is that floor, `floor_at` its [x, y, rot_z] then."""
    x, y = to_pos(float(item["pos"][0]), float(item["pos"][1]))
    k, floors = item.get("floor", -1), arena.get("moving_floors") or []
    if not 0 <= k < len(floors):
        return x, y
    f = floors[k]
    ax, ay = to_pos(float(item["floor_at"][0]), float(item["floor_at"][1]))
    back = -math.radians(float(item["floor_at"][2]) - float(f["rot_deg"]))
    c, s, dx, dy = math.cos(back), math.sin(back), x - ax, y - ay
    return float(f["x"]) + dx * c - dy * s, float(f["y"]) + dx * s + dy * c


class BrokenCrates:
    """Says which moving floor each broken crate stood on, for ticks from a mod that doesn't (no `floor`).

    The mod reports a broken crate where it was when the round loaded. The floors are where they were then
    on the round's first tick (0), so remember that pose and take the floor that puts the crate back in its
    place. When the first tick seen is a later one, go back from it at the floors' speed."""

    def __init__(self, arena: dict[str, Any]) -> None:
        self.arena = arena
        self._round: Any = None
        self._tick = -1
        self._first = 0
        self._start: list[list[float]] = []
        self._known: dict[tuple[float, float], int] = {}

    def see(self, tick: dict[str, Any]) -> None:
        """Remember the floors' pose on the first tick of each round."""
        live, now = tick.get("moving_floors"), int(tick.get("tick") or 0)
        if not self.arena.get("moving_floors") or not live:
            return
        pose = [[float(m["pos"][0]), float(m["pos"][1]), float(m.get("rot_z", 0.0))] for m in live]
        if not self._start or tick.get("round") != self._round or now < self._tick:
            self._start, self._round, self._first, self._known = pose, tick.get("round"), now, {}
        elif self._first > 0 and now > self._first:
            back = self._first / (now - self._first)
            self._start = [[a[0] - (b[0] - a[0]) * back, a[1] - (b[1] - a[1]) * back,
                            a[2] - math.remainder(b[2] - a[2], 360.0) * back] for a, b in zip(self._start, pose, strict=True)]
            self._first, self._known = 0, {}
        self._tick = now

    def place(self, tick: dict[str, Any], items: list[Any] | None, to_pos: Pos) -> list[Any] | None:
        """`items` (the tick's `broken_props`) with `floor` and `floor_at` filled in where they are missing."""
        self.see(tick)
        if not items or not self._start:
            return items
        out = []
        for item in items:
            if isinstance(item, dict) and "floor" not in item and item.get("id") is None and item.get("pos"):
                key = (float(item["pos"][0]), float(item["pos"][1]))
                if key not in self._known:
                    self._known[key] = self._floor_of(item, to_pos)
                k = self._known[key]
                if k >= 0:
                    item = {**item, "floor": k, "floor_at": self._start[k]}
            out.append(item)
        return out

    def _floor_of(self, item: dict[str, Any], to_pos: Pos) -> int:
        props = self.arena.get("breakable_props", [])
        floors = self.arena["moving_floors"]
        riding = {i for f in floors for i in f["props"]}

        def off(i: int, at: tuple[float, float]) -> float:
            shape = props[i].get("shape", {})
            return math.hypot(shape["cx"] - at[0], shape["cy"] - at[1]) if "cx" in shape else FAR

        here = rest_pos(self.arena, {"pos": item["pos"]}, to_pos)
        best = min([(0.5, -1), *((off(i, here), -1) for i in range(len(props)) if i not in riding)])
        for k in range(min(len(floors), len(self._start))):
            at = rest_pos(self.arena, {**item, "floor": k, "floor_at": self._start[k]}, to_pos)
            best = min([best, *((off(i, at), k) for i in floors[k]["props"])])
        return best[1]


def rotators(tick: dict[str, Any], arena: dict[str, Any]) -> list[dict[str, Any]]:
    """[{wall_index, x, y, angle}] with `angle` = radians turned since the arena's stored pose."""
    live = tick.get("moving_obstacles") or []
    out = []
    for i, r in enumerate(arena.get("rotators") or []):
        k = int(r.get("mo", i))
        if k < len(live):
            d = math.radians(float(live[k].get("rot_z", 0.0)) - float(r.get("rot_deg", 0.0)))
            out.append({"wall_index": int(r["wall_index"]), "x": float(r["cx"]), "y": float(r["cy"]),
                        "angle": math.atan2(math.sin(d), math.cos(d))})
    return out


def moving_floors(tick: dict[str, Any], arena: dict[str, Any], to_pos: Pos) -> list[dict[str, Any]]:
    """[{x, y, angle}] per arena moving floor, `angle` since the stored pose."""
    out = []
    for f, m in zip(arena.get("moving_floors") or [], tick.get("moving_floors") or [], strict=False):
        x, y = to_pos(float(m["pos"][0]), float(m["pos"][1]))
        d = math.radians(float(m.get("rot_z", 0.0)) - float(f["rot_deg"]))
        out.append({"x": x, "y": y, "angle": math.atan2(math.sin(d), math.cos(d))})
    return out


def overrides(tick: dict[str, Any], arena: dict[str, Any], to_pos: Pos) -> tuple[dict[int, dict], dict[int, dict], dict[str, dict]]:
    """(solid_walls index -> live shape, floor_shapes index -> live shape, prop id -> live shape)
    for everything off its stored pose."""
    walls: dict[int, dict] = {}
    floors: dict[int, dict] = {}
    props: dict[str, dict] = {}
    ws, fs, ps = arena.get("solid_walls", []), arena.get("floor_shapes", []), arena.get("breakable_props", [])
    for r in rotators(tick, arena):
        walls[r["wall_index"]] = posed(ws[r["wall_index"]], r["x"], r["y"], r["x"], r["y"], r["angle"])
    for f, m in zip(arena.get("moving_floors") or [], moving_floors(tick, arena, to_pos), strict=False):
        for i in f["walls"]:
            walls[i] = posed(ws[i], f["x"], f["y"], m["x"], m["y"], m["angle"])
        for i in f["floors"]:
            floors[i] = posed(fs[i], f["x"], f["y"], m["x"], m["y"], m["angle"])
        for i in f["props"]:
            props[str(ps[i]["id"])] = posed(ps[i]["shape"], f["x"], f["y"], m["x"], m["y"], m["angle"])
    tiles = (arena.get("falling") or {}).get("tiles", [])
    for t, state in zip(tiles, tick.get("falling_floors") or [], strict=False):
        if int(state) >= 2:  # Falling: no longer floor
            for i in t["floors"]:
                floors[i] = posed(fs[i], 0.0, 0.0, FAR, FAR, 0.0)
        if int(state) >= 3:  # Fallen: what stood on it is gone too
            for i in t["walls"]:
                walls[i] = posed(ws[i], 0.0, 0.0, FAR, FAR, 0.0)
            for i in t["props"]:
                props[str(ps[i]["id"])] = posed(ps[i]["shape"], 0.0, 0.0, FAR, FAR, 0.0)
    return walls, floors, props
