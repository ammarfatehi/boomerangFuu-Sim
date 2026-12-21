import json
import math
from functools import lru_cache

import numpy as np

from .kite import stick
from .skills import CLOSE, RUSH, Pilot

Point = tuple[float, float]
CELL = 0.25
NEARBY = sorted(
    ((x, y) for x in range(-5, 6) for y in range(-5, 6)),
    key=lambda offset: offset[0] ** 2 + offset[1] ** 2,
)


def obstacle(x: np.ndarray, y: np.ndarray, shape: dict, margin: float) -> np.ndarray:
    if shape["type"] == "circle":
        return (x - shape["cx"]) ** 2 + (y - shape["cy"]) ** 2 <= (shape["radius"] + margin) ** 2
    if shape["type"] == "obb":
        c, s = math.cos(shape["angle_rad"]), math.sin(shape["angle_rad"])
        dx, dy = x - shape["cx"], y - shape["cy"]
        ax = np.maximum(0, np.abs(c * dx + s * dy) - shape["half_w"])
        ay = np.maximum(0, np.abs(c * dy - s * dx) - shape["half_h"])
        return ax * ax + ay * ay <= margin * margin
    points = [(v["x"], v["y"]) for v in shape["vertices"]]
    inside = np.zeros((y.size, x.size), dtype=bool)
    near_edge = np.zeros_like(inside)
    a, b = points[-1]
    for u, v in points:
        dx, dy = u - a, v - b
        if dy:
            inside ^= ((b > y) != (v > y)) & (x < a + dx * (y - b) / dy)
        length2 = dx * dx + dy * dy
        if length2:
            t = np.clip(((x - a) * dx + (y - b) * dy) / length2, 0, 1)
            near_edge |= (x - a - t * dx) ** 2 + (y - b - t * dy) ** 2 <= margin * margin
        a, b = u, v
    return inside | near_edge


@lru_cache(maxsize=8)
def terrain(geometry: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    info = json.loads(geometry)
    width, height = info["size"]
    cx, cy = info["center"]
    x = (
        cx
        + np.arange(-math.ceil(width / (2 * CELL)), math.ceil(width / (2 * CELL)) + 1)[None, :]
        * CELL
    )
    y = (
        cy
        + np.arange(-math.ceil(height / (2 * CELL)), math.ceil(height / (2 * CELL)) + 1)[:, None]
        * CELL
    )
    margin = info["player_radius"] + 0.12
    free = (abs(x - cx) < width / 2 - margin) & (abs(y - cy) < height / 2 - margin)
    moving = {wall["wall_index"] for wall in info.get("moving_walls", [])}
    for i, wall in enumerate(info["solid_walls"]):
        if i not in moving:
            free &= ~obstacle(x, y, wall, margin)
    for hazard in info["lethal_hazards"]:
        if hazard.get("kills_player", True):
            free &= ~obstacle(x, y, hazard["shape"], margin)
    return x, y, free


class Grid:
    def __init__(self, info: dict) -> None:
        self.x, self.y, self.static = terrain(json.dumps(info))
        self.cols = self.x.size
        self.origin = float(self.x[0, 0]), float(self.y[0, 0])
        self.info = info
        self.movers = {
            w["wall_index"]: info["solid_walls"][w["wall_index"]]
            for w in info.get("moving_walls", [])
        }
        self.bounds = (-1.0, -1.0, 1.0, 1.0)
        self.version = None
        self.update({})

    def update(self, state: dict) -> None:
        broken = tuple(state.get("broken_prop_ids", ()))
        positions = {w["wall_index"]: (w["x"], w["y"]) for w in state.get("moving_walls", ())}
        version = broken, positions, self.bounds
        if self.version == version:
            return
        self.version = version
        free = self.static.copy()
        margin = self.info["player_radius"] + 0.12
        for i, wall in self.movers.items():
            x, y = positions.get(i, (wall["cx"], wall["cy"]))
            free &= ~obstacle(self.x, self.y, dict(wall, cx=x, cy=y), margin)
        for prop in self.info.get("breakable_props", ()):
            if prop["blocks_movement"] and prop["id"] not in broken:
                free &= ~obstacle(self.x, self.y, prop["shape"], margin)
        left, bottom, right, top = self.bounds
        cx, cy = self.info["center"]
        width, height = self.info["size"]
        free &= (self.x > cx + left * width / 2) & (self.x < cx + right * width / 2)
        free &= (self.y > cy + bottom * height / 2) & (self.y < cy + top * height / 2)
        self.free = free.ravel().tobytes()
        self.walkable = int.from_bytes(np.packbits(free, bitorder="little").tobytes(), "little")

    def cell(self, pos: Point) -> int | None:
        col = round((pos[0] - self.origin[0]) / CELL)
        row = round((pos[1] - self.origin[1]) / CELL)
        for dx, dy in NEARBY:
            if 0 <= col + dx < self.cols and 0 <= row + dy < self.y.size:
                index = (row + dy) * self.cols + col + dx
                if self.free[index]:
                    return index
        return None

    def point(self, cell: int) -> Point:
        row, col = divmod(cell, self.cols)
        return self.origin[0] + col * CELL, self.origin[1] + row * CELL

    def clear(self, source: int, target: int) -> bool:
        y, x = divmod(source, self.cols)
        v, u = divmod(target, self.cols)
        steps = 2 * max(abs(u - x), abs(v - y))
        for i in range(1, steps):
            col = x + round((u - x) * i / steps)
            row = y + round((v - y) * i / steps)
            if not self.free[row * self.cols + col]:
                return False
        return True

    def waypoint(self, source: int, target: int) -> Point | None:
        width = self.cols
        visited = 1 << target
        start = 1 << source
        layers = []
        while not visited & start:
            layers.append(visited)
            adjacent = (visited >> width) | (visited << width) | (visited >> 1) | (visited << 1)
            visited |= adjacent & self.walkable
            if visited == layers[-1]:
                return None
        cell = source
        ty, tx = divmod(target, width)
        for layer in reversed(layers):
            y, x = divmod(cell, width)
            across = 1 if x < tx else -1
            along = width if y < ty else -width
            if abs(x - tx) < abs(y - ty):
                across, along = along, across
            for step in (across, along, -along, -across):
                if layer & (1 << (cell + step)):
                    neighbor = cell + step
                    break
            if not self.clear(source, neighbor):
                break
            cell = neighbor
        return self.point(cell)


class RoutePilot(Pilot):
    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self.route = None
        self.map_state = {}
        self.waypoint = None
        self.last_query = None

    def on_round_start(self, map_info: dict) -> None:
        super().on_round_start(map_info)
        self.route = Grid(map_info)

    def observe_map(self, map_state: dict) -> None:
        self.map_state = map_state

    def execute(
        self, skill: int, obs: np.ndarray, x: float, y: float, distance: float
    ) -> np.ndarray:
        grid = self.route
        if grid is None or skill not in (CLOSE, RUSH) or not obs[19] or self.pending is not None:
            return super().execute(skill, obs, x, y, distance)
        cx, cy = grid.info["center"]
        px = cx + float(obs[0]) * self.width / 2
        py = cy + float(obs[1]) * self.height / 2
        grid.bounds = tuple(obs[271:275].tolist())
        grid.update(self.map_state)
        source = grid.cell((px, py))
        target = grid.cell((px + x, py + y))
        query = grid.version, source, target
        if self.last_query != query:
            self.last_query = query
            self.waypoint = None
            if source is not None and target is not None and not grid.clear(source, target):
                self.waypoint = grid.waypoint(source, target)
        if self.waypoint is None:
            return super().execute(skill, obs, x, y, distance)
        dx, dy = self.waypoint[0] - px, self.waypoint[1] - py
        return stick(dx, dy, dash=skill == RUSH and math.hypot(dx, dy) > 6)
