"""Observation, action, and replay converters between BfuBridge (live Steam game) and sim_core.

Aligns 1:1 with `sim_core/src/sim.rs::write_observations` and `sim_core/src/geom.rs`:
- Coordinate system: 2D XY, Y-up, origin at arena center (0, 0)
- Scale factor:      1.0 player-diameter (pd) = 1.7556 Unity world units (wu)
- Observation:       np.ndarray, shape (179,), dtype float32
- Action:            np.ndarray, shape (5,),   dtype float32
                     [move_x, move_y, throw_hold, dash, slash]
                     mapped to BfuBridge `{"cmd": "action", "slot", "tick", "move", "dash", "attack", "throw_held"}`
"""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from training.agents import ACTION_DIM, OBS_DIM, OBS_DIM_V2, obs_dim_for_version
from training import live_geometry
from training.map_info import bridge_moving_walls

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
PLAYER_DIAMETER_WU: float = 1.7556
NUM_PLAYERS: int = 6
MAX_BOOMERANGS: int = 12
MAX_BOOKS: int = 4
RAY_COUNT: int = 16

_RAY_ANGLES_64 = np.arange(RAY_COUNT, dtype=np.float64) * (2.0 * math.pi / RAY_COUNT)
_RAY_DX_64 = np.cos(_RAY_ANGLES_64)
_RAY_DY_64 = np.sin(_RAY_ANGLES_64)
_RAY_DX_64[np.abs(_RAY_DX_64) < 1e-12] = 0.0
_RAY_DY_64[np.abs(_RAY_DY_64) < 1e-12] = 0.0
RAY_DX: np.ndarray = _RAY_DX_64.astype(np.float32)
RAY_DY: np.ndarray = _RAY_DY_64.astype(np.float32)

_POWERUP_INDEX: dict[str, int] = {
    "shield": 0,
    "caffeinated": 1,
    "extra_boomerang": 2,
    "explosive": 3,
    "dash_through_walls": 4,
}

_POWERUP_NORM: dict[str, float] = {
    "shield": 0.2,
    "caffeinated": 0.4,
    "extra_boomerang": 0.6,
    "explosive": 0.8,
    "dash_through_walls": 1.0,
}

_DEAD_STATES: frozenset[str] = frozenset(
    {"dead", "dying", "sliced", "eliminated", "inactive", "destroyed", "none"}
)

_INACTIVE_BOOK_STATES: frozenset[str] = frozenset(
    {"spawning", "collected", "inactive", "destroyed", "despawning"}
)


def load_game_constants(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Load `data/game_constants.json`."""
    base = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    path = base / "game_constants.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _scan_arena_registry(data_dir: str | Path | None = None) -> tuple[dict[str, Path], dict[str, str]]:
    """Return `(arena_id -> path, lowercase_scene_or_id -> arena_id)` from `data/arenas/*.json`."""
    base = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    arenas_dir = base / "arenas"
    by_id: dict[str, Path] = {}
    alias_to_id: dict[str, str] = {}
    if not arenas_dir.is_dir():
        return by_id, alias_to_id

    for path in sorted(arenas_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        aid = str(data.get("id") or path.stem)
        by_id[aid] = path
        alias_to_id[aid.lower()] = aid
        alias_to_id[path.stem.lower()] = aid
        source_scene = str(data.get("source_scene") or "")
        if source_scene:
            scene_stem = Path(source_scene).stem
            alias_to_id[scene_stem.lower()] = aid
            alias_to_id[source_scene.lower()] = aid
    return by_id, alias_to_id


def resolve_arena_id(scene_or_id: str, data_dir: str | Path | None = None) -> str:
    """Resolve a Unity scene name (e.g. `LevelRooms`) or arena id (`rooms`) to a local arena id."""
    _, alias_to_id = _scan_arena_registry(data_dir)
    key = scene_or_id.strip().lower()
    if key in alias_to_id:
        return alias_to_id[key]
    if key.startswith("level") and key[5:] in alias_to_id:
        return alias_to_id[key[5:]]
    raise ValueError(
        f"Cannot map scene/arena {scene_or_id!r} to any file in data/arenas/. "
        f"Known aliases: {sorted(alias_to_id)}"
    )


def resolve_scene_name(arena_or_scene: str, data_dir: str | Path | None = None) -> str:
    """Resolve an arena id (`rooms`) to its Unity scene name (`LevelRooms`), or pass through."""
    by_id, alias_to_id = _scan_arena_registry(data_dir)
    key = arena_or_scene.strip().lower()
    aid = alias_to_id.get(key)
    if aid is not None and aid in by_id:
        data = json.loads(by_id[aid].read_text(encoding="utf-8"))
        src = str(data.get("source_scene") or "")
        if src:
            return Path(src).stem
    return arena_or_scene.strip()


def load_arena_dict(scene_or_id: str, data_dir: str | Path | None = None) -> dict[str, Any]:
    """Load an arena JSON dictionary by arena id (`rooms`) or Unity scene name (`LevelRooms`)."""
    by_id, _ = _scan_arena_registry(data_dir)
    aid = resolve_arena_id(scene_or_id, data_dir=data_dir)
    return json.loads(by_id[aid].read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=4)
def _arena_spawn_signature(data_dir: str | None = None) -> dict[str, tuple[list[tuple[float, float]], tuple[float, float]]]:
    """arena_id -> (spawn points in Unity wu, sorted (w, h) of the arena bounds in wu)."""
    by_id, _ = _scan_arena_registry(data_dir)
    out: dict[str, tuple[list[tuple[float, float]], tuple[float, float]]] = {}
    for aid, path in by_id.items():
        a = json.loads(path.read_text(encoding="utf-8"))
        sp = [arena_pos_to_unity_wu(float(s["x"]), float(s["y"]), a) for s in a.get("player_spawns", [])]
        b = a.get("bounds") or {}
        w = (float(b.get("max_x", 0.0)) - float(b.get("min_x", 0.0))) * PLAYER_DIAMETER_WU
        h = (float(b.get("max_y", 0.0)) - float(b.get("min_y", 0.0))) * PLAYER_DIAMETER_WU
        out[aid] = (sp, (min(w, h), max(w, h)))
    return out


def identify_arena_from_tick(
    tick_msg: dict[str, Any],
    hint: str | None = None,
    *,
    data_dir: str | Path | None = None,
    tol_wu: float = 1.5,
) -> str | None:
    """Which arena a round-start BfuBridge tick is really on, from where the players spawned.

    The tick's `scene` is not trustworthy: the mod names the level after the playlist entry it locked,
    but the game can load a different level (seen live: asked for LevelRooms/LevelTemple, played the
    square geometry; asked for LevelSquare, played rooms). Bots then raycast against the wrong walls.
    At round start every player stands on a spawn point, so match those positions (and the bounds box
    size when sent) against each arena's spawns. Returns the hint's id when it fits, else the best fit
    within `tol_wu` mean distance, else None (positions don't look like spawns, e.g. mid-round).
    """
    pos = [p.get("pos") for p in tick_msg.get("players", []) if p.get("pos") is not None]
    if not pos:
        return None
    bs = tick_msg.get("boundary_size")
    live_wh = sorted((float(bs[0]), float(bs[1]))) if bs is not None and len(bs) >= 2 else None

    def score(sp: list[tuple[float, float]], wh: tuple[float, float]) -> float:
        if not sp:
            return float("inf")
        err = sum(min(math.dist((float(p[0]), float(p[1])), q) for q in sp) for p in pos) / len(pos)
        if live_wh is not None and not tick_msg.get("is_shrinking"):
            err += 0.25 * (abs(live_wh[0] - wh[0]) + abs(live_wh[1] - wh[1]))
        return err

    sig = _arena_spawn_signature(None if data_dir is None else str(data_dir))
    hint_id = None
    if hint:
        try:
            hint_id = resolve_arena_id(hint, data_dir=data_dir)
        except ValueError:
            hint_id = None
    if hint_id in sig and score(*sig[hint_id]) <= tol_wu:
        return hint_id
    best = min(((score(*v), aid) for aid, v in sig.items()), default=(float("inf"), None))
    return best[1] if best[0] <= tol_wu else None


class _ShapeBatch:
    """Contiguous NumPy arrays for fast analytical 16-ray intersection against OBB/Circle/Polygon sets."""

    def __init__(self, shapes: list[dict[str, Any]]) -> None:
        obbs: list[tuple[float, float, float, float, float, float]] = []
        circles: list[tuple[float, float, float]] = []
        edges: list[tuple[float, float, float, float]] = []
        polys: list[tuple[float, float, float, float, list[tuple[float, float]]]] = []

        for shape in shapes:
            stype = str(shape.get("type", "")).lower()
            if stype == "obb":
                angle = float(shape.get("angle_rad", 0.0))
                obbs.append(
                    (
                        float(shape["cx"]),
                        float(shape["cy"]),
                        float(shape["half_w"]),
                        float(shape["half_h"]),
                        math.cos(angle),
                        math.sin(angle),
                    )
                )
            elif stype == "circle":
                circles.append(
                    (
                        float(shape["cx"]),
                        float(shape["cy"]),
                        float(shape["radius"]),
                    )
                )
            elif stype == "polygon":
                raw_verts = shape.get("vertices", [])
                verts = [(float(v["x"]), float(v["y"])) for v in raw_verts]
                if len(verts) >= 3:
                    xs = [p[0] for p in verts]
                    ys = [p[1] for p in verts]
                    polys.append((min(xs), max(xs), min(ys), max(ys), verts))
                    n = len(verts)
                    for i in range(n):
                        ax, ay = verts[i]
                        bx, by = verts[(i + 1) % n]
                        edges.append((ax, ay, bx - ax, by - ay))

        if obbs:
            arr = np.asarray(obbs, dtype=np.float32)
            self.obb_cx = arr[:, 0]
            self.obb_cy = arr[:, 1]
            self.obb_hw = arr[:, 2]
            self.obb_hh = arr[:, 3]
            self.obb_cos = arr[:, 4]
            self.obb_sin = arr[:, 5]
        else:
            self.obb_cx = None

        if circles:
            arr = np.asarray(circles, dtype=np.float32)
            self.cir_cx = arr[:, 0]
            self.cir_cy = arr[:, 1]
            self.cir_r2 = np.square(arr[:, 2])
        else:
            self.cir_cx = None

        if edges:
            arr = np.asarray(edges, dtype=np.float32)
            self.edge_ax = arr[:, 0]
            self.edge_ay = arr[:, 1]
            self.edge_ex = arr[:, 2]
            self.edge_ey = arr[:, 3]
        else:
            self.edge_ax = None

        self.polys = polys

    def _point_in_any_polygon(self, ox: float, oy: float) -> bool:
        for min_x, max_x, min_y, max_y, verts in self.polys:
            if ox < min_x or ox > max_x or oy < min_y or oy > max_y:
                continue
            inside = False
            n = len(verts)
            j = n - 1
            for i in range(n):
                xi, yi = verts[i]
                xj, yj = verts[j]
                if ((yi > oy) != (yj > oy)) and (
                    ox < (xj - xi) * (oy - yi) / ((yj - yi) + 1e-12) + xi
                ):
                    inside = not inside
                j = i
            if inside:
                return True
        return False

    def intersect_16_rays(
        self,
        ox: float,
        oy: float,
        best_dist: np.ndarray,
    ) -> np.ndarray:
        """Update `best_dist` (shape (16,), float32) with minimum hit distances in-place."""
        if self.polys and self._point_in_any_polygon(ox, oy):
            best_dist.fill(0.0)
            return best_dist

        inf = np.float32(1e30)
        ox32 = np.float32(ox)
        oy32 = np.float32(oy)

        # 1. OBB slab intersections (16, M)
        if self.obb_cx is not None:
            rx = ox32 - self.obb_cx  # (M,)
            ry = oy32 - self.obb_cy
            cos_a = self.obb_cos
            sin_a = self.obb_sin
            lox = (rx * cos_a + ry * sin_a)[None, :]  # (1, M)
            loy = (-rx * sin_a + ry * cos_a)[None, :]

            ldx = RAY_DX[:, None] * cos_a[None, :] + RAY_DY[:, None] * sin_a[None, :]  # (16, M)
            ldy = -RAY_DX[:, None] * sin_a[None, :] + RAY_DY[:, None] * cos_a[None, :]

            hw = self.obb_hw[None, :]
            hh = self.obb_hh[None, :]

            # X slab
            par_x = np.abs(ldx) < 1e-8
            safe_ldx = np.where(par_x, np.float32(1.0), ldx)
            inv_x = np.float32(1.0) / safe_ldx
            tx1 = (-hw - lox) * inv_x
            tx2 = (hw - lox) * inv_x
            t_min_x = np.where(par_x, np.where(np.abs(lox) <= hw, np.float32(0.0), inf), np.minimum(tx1, tx2))
            t_max_x = np.where(par_x, np.where(np.abs(lox) <= hw, inf, np.float32(-1.0)), np.maximum(tx1, tx2))

            # Y slab
            par_y = np.abs(ldy) < 1e-8
            safe_ldy = np.where(par_y, np.float32(1.0), ldy)
            inv_y = np.float32(1.0) / safe_ldy
            ty1 = (-hh - loy) * inv_y
            ty2 = (hh - loy) * inv_y
            t_min_y = np.where(par_y, np.where(np.abs(loy) <= hh, np.float32(0.0), inf), np.minimum(ty1, ty2))
            t_max_y = np.where(par_y, np.where(np.abs(loy) <= hh, inf, np.float32(-1.0)), np.maximum(ty1, ty2))

            t_min = np.maximum(np.float32(0.0), np.maximum(t_min_x, t_min_y))
            t_max = np.minimum(best_dist[:, None], np.minimum(t_max_x, t_max_y))
            valid = (t_min <= t_max) & (t_min >= 0.0)
            hit_t = np.where(valid, t_min, inf)
            np.minimum(best_dist, np.min(hit_t, axis=1), out=best_dist)

        # 2. Circle intersections (16, C)
        if self.cir_cx is not None:
            fx = (ox32 - self.cir_cx)[None, :]  # (1, C)
            fy = (oy32 - self.cir_cy)[None, :]
            c = fx * fx + fy * fy - self.cir_r2[None, :]
            if np.any(c <= 0.0):
                best_dist.fill(0.0)
                return best_dist
            b = fx * RAY_DX[:, None] + fy * RAY_DY[:, None]  # (16, C)
            disc = b * b - c
            valid = (b <= 0.0) & (disc >= 0.0)
            safe_disc = np.where(valid, disc, np.float32(0.0))
            t = -b - np.sqrt(safe_disc)
            valid &= (t >= 0.0) & (t <= best_dist[:, None])
            hit_t = np.where(valid, t, inf)
            np.minimum(best_dist, np.min(hit_t, axis=1), out=best_dist)

        # 3. Polygon edge intersections (16, E)
        if self.edge_ax is not None:
            ex = self.edge_ex[None, :]  # (1, E)
            ey = self.edge_ey[None, :]
            qpx = (self.edge_ax - ox32)[None, :]
            qpy = (self.edge_ay - oy32)[None, :]

            denom = RAY_DX[:, None] * ey - RAY_DY[:, None] * ex  # (16, E)
            non_par = np.abs(denom) >= 1e-8
            safe_denom = np.where(non_par, denom, np.float32(1.0))
            inv_d = np.float32(1.0) / safe_denom

            t = (qpx * ey - qpy * ex) * inv_d
            u = (qpx * RAY_DY[:, None] - qpy * RAY_DX[:, None]) * inv_d
            valid = non_par & (t >= 0.0) & (t <= best_dist[:, None]) & (u >= 0.0) & (u <= 1.0)
            hit_t = np.where(valid, t, inf)
            np.minimum(best_dist, np.min(hit_t, axis=1), out=best_dist)

        return best_dist


def get_arena_unity_transform(arena_dict: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """Return `(box_cx_wu, box_cy_wu, box_rot_deg, cos_neg, sin_neg)` for Unity -> canonical arena."""
    bc = arena_dict.get("box_center_wu")
    if isinstance(bc, (list, tuple)) and len(bc) >= 2:
        bcx, bcy = float(bc[0]), float(bc[1])
    else:
        bcx, bcy = 0.0, 0.0
    rot_deg = float(arena_dict.get("box_rot_deg", 0.0))
    rad = math.radians(-rot_deg)
    return bcx, bcy, rot_deg, math.cos(rad), math.sin(rad)


def unity_pos_to_arena_pd(
    wx: float,
    wy: float,
    arena_dict: dict[str, Any],
    *,
    wu_per_pd: float = PLAYER_DIAMETER_WU,
    coords_in_pd: bool = False,
) -> tuple[float, float]:
    """Convert Unity world XY (`wu`) to canonical arena `pd` coords (subtract `box_center_wu`, rotate `-box_rot_deg`, divide by `wu_per_pd`)."""
    if coords_in_pd:
        return float(wx), float(wy)
    bcx, bcy, _, cos_n, sin_n = get_arena_unity_transform(arena_dict)
    dx = float(wx) - bcx
    dy = float(wy) - bcy
    inv = 1.0 / max(wu_per_pd, 1e-6)
    return (dx * cos_n - dy * sin_n) * inv, (dx * sin_n + dy * cos_n) * inv


def unity_vec_to_arena(
    vx: float,
    vy: float,
    arena_dict: dict[str, Any],
    *,
    scale: float = 1.0,
    coords_in_pd: bool = False,
) -> tuple[float, float]:
    """Rotate a Unity world vector (velocity/direction) into canonical arena frame and apply `scale`."""
    if coords_in_pd:
        return float(vx), float(vy)
    _, _, _, cos_n, sin_n = get_arena_unity_transform(arena_dict)
    return (float(vx) * cos_n - float(vy) * sin_n) * scale, (float(vx) * sin_n + float(vy) * cos_n) * scale


def arena_vec_to_unity(vx: float, vy: float, box_rot_deg: float = 0.0) -> tuple[float, float]:
    """Rotate a canonical arena direction vector back into Unity world XY frame (`+box_rot_deg`)."""
    if abs(box_rot_deg) < 1e-6:
        return float(vx), float(vy)
    rad = math.radians(box_rot_deg)
    c, s = math.cos(rad), math.sin(rad)
    return float(vx) * c - float(vy) * s, float(vx) * s + float(vy) * c


def arena_pos_to_unity_wu(
    ax: float,
    ay: float,
    arena_dict: dict[str, Any],
    *,
    wu_per_pd: float = PLAYER_DIAMETER_WU,
) -> tuple[float, float]:
    """Convert canonical arena `pd` coords to Unity world XY (`wu`): scale, rotate `+box_rot_deg`, add `box_center_wu`."""
    bcx, bcy, rot_deg, _, _ = get_arena_unity_transform(arena_dict)
    sx = float(ax) * wu_per_pd
    sy = float(ay) * wu_per_pd
    rx, ry = arena_vec_to_unity(sx, sy, rot_deg)
    return rx + bcx, ry + bcy


def _shape_center(shape: dict[str, Any]) -> tuple[float, float]:
    st = str(shape.get("type", "")).lower()
    if st in ("obb", "circle"):
        return float(shape["cx"]), float(shape["cy"])
    verts = shape.get("vertices", [])
    if not verts:
        return 0.0, 0.0
    n = len(verts)
    return sum(float(v["x"]) for v in verts) / n, sum(float(v["y"]) for v in verts) / n


def _rasterize_shapes_f32(
    gx: np.ndarray,
    gy: np.ndarray,
    shapes: list[dict[str, Any]],
) -> np.ndarray:
    """Vectorized float32 point-in-shape rasterization matching `sim_core/src/geom.rs::point_in_shape`."""
    mask = np.zeros(gx.shape, dtype=bool)
    for shape in shapes:
        st = str(shape.get("type", "")).lower()
        if st == "obb":
            cx = np.float32(shape["cx"])
            cy = np.float32(shape["cy"])
            hw = np.float32(shape["half_w"])
            hh = np.float32(shape["half_h"])
            ang = float(shape.get("angle_rad", 0.0))
            cos_a = np.float32(math.cos(ang))
            sin_a = np.float32(math.sin(ang))
            dx = gx - cx
            dy = gy - cy
            lx = dx * cos_a + dy * sin_a
            ly = -dx * sin_a + dy * cos_a
            mask |= (np.abs(lx) <= hw) & (np.abs(ly) <= hh)
        elif st == "circle":
            cx = np.float32(shape["cx"])
            cy = np.float32(shape["cy"])
            r2 = np.float32(float(shape["radius"]) ** 2)
            dx = gx - cx
            dy = gy - cy
            mask |= (dx * dx + dy * dy) <= r2
        elif st == "polygon":
            raw_verts = shape.get("vertices", [])
            n = len(raw_verts)
            if n < 3:
                continue
            verts = [(np.float32(v["x"]), np.float32(v["y"])) for v in raw_verts]
            min_x = min(v[0] for v in verts)
            max_x = max(v[0] for v in verts)
            min_y = min(v[1] for v in verts)
            max_y = max(v[1] for v in verts)
            bb = (gx >= min_x) & (gx <= max_x) & (gy >= min_y) & (gy <= max_y)
            if not np.any(bb):
                continue
            px = gx[bb]
            py = gy[bb]
            inside = np.zeros(px.shape, dtype=bool)
            j = n - 1
            eps = np.float32(1e-12)
            for i in range(n):
                xi, yi = verts[i]
                xj, yj = verts[j]
                cond = (yi > py) != (yj > py)
                if np.any(cond):
                    x_int = (xj - xi) * (py - yi) / ((yj - yi) + eps) + xi
                    inside ^= cond & (px < x_int)
                j = i
            mask[bb] |= inside
    return mask


HAZARD_GRID_CELL_PD: float = 0.5


class ArenaRaycaster:
    """Precomputed 16-ray analytical raycaster matching `sim_core/src/sim.rs` 1:1."""

    def __init__(self, arena_dict: dict[str, Any]) -> None:
        self.arena_dict = arena_dict
        bounds = arena_dict["bounds"]
        self.min_x = float(bounds["min_x"])
        self.max_x = float(bounds["max_x"])
        self.min_y = float(bounds["min_y"])
        self.max_y = float(bounds["max_y"])
        self.width = self.max_x - self.min_x
        self.height = self.max_y - self.min_y
        self.half_w = self.width * 0.5
        self.half_h = self.height * 0.5
        self.cx = (self.min_x + self.max_x) * 0.5
        self.cy = (self.min_y + self.max_y) * 0.5
        self.diag = math.hypot(self.width, self.height)
        self.zone_initial_radius = math.hypot(self.half_w, self.half_h) + 1.0

        self._solid_wall_shapes: list[dict[str, Any]] = list(arena_dict.get("solid_walls", []))
        self._prop_entries: list[tuple[str, float, float, dict[str, Any]]] = []
        self._all_prop_entries: list[tuple[str, float, float]] = []
        for prop in arena_dict.get("breakable_props", []):
            if "shape" not in prop:
                continue
            pid = str(prop.get("id", ""))
            pcx, pcy = _shape_center(prop["shape"])
            self._all_prop_entries.append((pid, pcx, pcy))
            if prop.get("blocks_movement", True):
                self._prop_entries.append((pid, pcx, pcy, prop["shape"]))

        wall_shapes: list[dict[str, Any]] = list(self._solid_wall_shapes) + [
            entry[3] for entry in self._prop_entries
        ]

        hazard_shapes: list[dict[str, Any]] = []
        for haz in arena_dict.get("lethal_hazards", []):
            if haz.get("kills_player", True) and "shape" in haz:
                hazard_shapes.append(haz["shape"])

        self._walls = _ShapeBatch(wall_shapes)
        self._walls_cache: dict[Any, _ShapeBatch] = {frozenset(): self._walls}
        self._hazards = _ShapeBatch(hazard_shapes)

        # Precompute 0.5 pd uniform `!is_point_on_floor` hazard grid matching `sim_core`
        # (uses `floor_shapes` complement when present, else `lethal_hazards`).
        self._haz_cell = HAZARD_GRID_CELL_PD
        self._haz_nx = max(1, int(math.ceil(self.width / self._haz_cell)))
        self._haz_ny = max(1, int(math.ceil(self.height / self._haz_cell)))
        cxs = (self.min_x + (np.arange(self._haz_nx, dtype=np.float32) + np.float32(0.5)) * np.float32(self._haz_cell))
        cys = (self.min_y + (np.arange(self._haz_ny, dtype=np.float32) + np.float32(0.5)) * np.float32(self._haz_cell))
        gx, gy = np.meshgrid(cxs, cys)  # shape (ny, nx)
        floor_shapes = list(arena_dict.get("floor_shapes", []))
        if floor_shapes:
            on_floor = _rasterize_shapes_f32(gx, gy, floor_shapes)
            self._hazard_grid: np.ndarray = ~on_floor
        elif hazard_shapes:
            self._hazard_grid = _rasterize_shapes_f32(gx, gy, hazard_shapes)
        else:
            self._hazard_grid = np.zeros((self._haz_ny, self._haz_nx), dtype=bool)
        self._has_any_hazard: bool = bool(np.any(self._hazard_grid))
        self._floor_shapes = floor_shapes
        self._haz_gx, self._haz_gy = gx, gy
        self._live_walls: dict[int, dict[str, Any]] = {}
        self._live_props: dict[str, dict[str, Any]] = {}
        self._live_floors: dict[int, dict[str, Any]] = {}

    def set_live_shapes(self, walls: dict[int, dict[str, Any]], floors: dict[int, dict[str, Any]], props: dict[str, dict[str, Any]]) -> None:
        """Walls and floors that are away from the map's pose this tick (spinning, moving, fallen)."""
        if walls != self._live_walls or props != self._live_props:
            self._live_walls, self._live_props = walls, props
            self._walls_cache.clear()
            self._walls = _ShapeBatch([walls.get(i, w) for i, w in enumerate(self._solid_wall_shapes)] + [props.get(e[0], e[3]) for e in self._prop_entries])
            self._walls_cache[frozenset()] = self._walls
        if floors != self._live_floors:
            self._live_floors = floors
            self._hazard_grid = ~_rasterize_shapes_f32(self._haz_gx, self._haz_gy, [floors.get(i, f) for i, f in enumerate(self._floor_shapes)])
            self._has_any_hazard = bool(np.any(self._hazard_grid))

    def resolve_broken_indices(
        self,
        broken_props: list[Any] | None,
        *,
        wu_per_pd: float = PLAYER_DIAMETER_WU,
        coords_in_pd: bool = False,
    ) -> frozenset[int]:
        """Map `broken_props` (prop IDs or `{\"pos\": [x, y]}` dicts) to `_prop_entries` indices."""
        if not broken_props or not self._prop_entries:
            return frozenset()
        broken: set[int] = set()
        for item in broken_props:
            if isinstance(item, str):
                for idx, (pid, _, _, _) in enumerate(self._prop_entries):
                    if pid == item:
                        broken.add(idx)
            elif isinstance(item, dict):
                pid_q = item.get("id")
                if pid_q is not None:
                    pid_s = str(pid_q)
                    for idx, (pid, _, _, _) in enumerate(self._prop_entries):
                        if pid == pid_s:
                            broken.add(idx)
                            break
                    continue
                pos = item.get("pos")
                if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                    to_pos = lambda x, y: unity_pos_to_arena_pd(x, y, self.arena_dict, wu_per_pd=wu_per_pd, coords_in_pd=coords_in_pd)  # noqa: E731
                    px, py = live_geometry.rest_pos(self.arena_dict, item, to_pos)
                    best_i = -1
                    best_d2 = 0.25  # within 0.5 pd tolerance
                    for idx, (_, pcx, pcy, _) in enumerate(self._prop_entries):
                        if idx in broken:
                            continue
                        d2 = (pcx - px) ** 2 + (pcy - py) ** 2
                        if d2 <= best_d2:
                            best_d2 = d2
                            best_i = idx
                    if best_i >= 0:
                        broken.add(best_i)
        return frozenset(broken)

    def resolve_broken_prop_ids(
        self,
        broken_props: list[Any] | None,
        *,
        wu_per_pd: float = PLAYER_DIAMETER_WU,
        coords_in_pd: bool = False,
    ) -> list[str]:
        """Resolve `broken_props` (IDs or `{\"id\"|\"name\", \"pos\": [x, y]}` dicts) to canonical arena prop IDs."""
        if not broken_props:
            return []
        resolved: list[str] = []
        seen: set[str] = set()
        used_indices: set[int] = set()
        for item in broken_props:
            if isinstance(item, str):
                if item not in seen:
                    seen.add(item)
                    resolved.append(item)
            elif isinstance(item, dict):
                pid_q = item.get("id")
                if pid_q is not None:
                    pid_s = str(pid_q)
                    if pid_s not in seen:
                        seen.add(pid_s)
                        resolved.append(pid_s)
                    for idx, (pid, _, _) in enumerate(self._all_prop_entries):
                        if pid == pid_s:
                            used_indices.add(idx)
                            break
                    continue
                pos = item.get("pos")
                if isinstance(pos, (list, tuple)) and len(pos) >= 2 and self._all_prop_entries:
                    to_pos = lambda x, y: unity_pos_to_arena_pd(x, y, self.arena_dict, wu_per_pd=wu_per_pd, coords_in_pd=coords_in_pd)  # noqa: E731
                    px, py = live_geometry.rest_pos(self.arena_dict, item, to_pos)
                    best_i = -1
                    best_d2 = 0.25  # within 0.5 pd tolerance
                    for idx, (_, pcx, pcy) in enumerate(self._all_prop_entries):
                        if idx in used_indices:
                            continue
                        d2 = (pcx - px) ** 2 + (pcy - py) ** 2
                        if d2 <= best_d2:
                            best_d2 = d2
                            best_i = idx
                    if best_i >= 0:
                        used_indices.add(best_i)
                        pid_s = self._all_prop_entries[best_i][0]
                        if pid_s and pid_s not in seen:
                            seen.add(pid_s)
                            resolved.append(pid_s)
        return resolved

    def _get_wall_batch(
        self, broken_indices: frozenset[int], moved: tuple[tuple[int, float, float], ...] = ()
    ) -> _ShapeBatch:
        key: Any = broken_indices if not moved else (broken_indices, moved)
        batch = self._walls_cache.get(key)
        if batch is None:
            walls = [self._live_walls.get(i, w) for i, w in enumerate(self._solid_wall_shapes)]
            for idx, mx, my in moved:
                # a moving wall (square/island/maze switch walls) at its live centre
                if 0 <= idx < len(walls) and "cx" in walls[idx]:
                    walls[idx] = {**walls[idx], "cx": mx, "cy": my}
            shapes = walls + [
                self._live_props.get(entry[0], entry[3])
                for idx, entry in enumerate(self._prop_entries)
                if idx not in broken_indices
            ]
            batch = _ShapeBatch(shapes)
            if len(self._walls_cache) > 64:
                self._walls_cache.clear()
                self._walls_cache[frozenset()] = self._walls
            self._walls_cache[key] = batch
        return batch

    def _ray_bounds_dists(self, ox: float, oy: float) -> np.ndarray:
        best = np.full(RAY_COUNT, self.diag, dtype=np.float32)
        pos_x = RAY_DX > 1e-8
        neg_x = RAY_DX < -1e-8
        if np.any(pos_x):
            t = (self.max_x - ox) / RAY_DX[pos_x]
            best[pos_x] = np.where((t >= 0.0) & (t < best[pos_x]), t, best[pos_x])
        if np.any(neg_x):
            t = (self.min_x - ox) / RAY_DX[neg_x]
            best[neg_x] = np.where((t >= 0.0) & (t < best[neg_x]), t, best[neg_x])

        pos_y = RAY_DY > 1e-8
        neg_y = RAY_DY < -1e-8
        if np.any(pos_y):
            t = (self.max_y - oy) / RAY_DY[pos_y]
            best[pos_y] = np.where((t >= 0.0) & (t < best[pos_y]), t, best[pos_y])
        if np.any(neg_y):
            t = (self.min_y - oy) / RAY_DY[neg_y]
            best[neg_y] = np.where((t >= 0.0) & (t < best[neg_y]), t, best[neg_y])

        np.maximum(best, 0.0, out=best)
        return best

    def _cast_16_hazard_rays_dda(self, ox: float, oy: float) -> np.ndarray:
        """2D DDA over the 0.5 pd uniform `!is_point_on_floor` hazard grid matching `sim_core`."""
        haz_d = np.full(RAY_COUNT, self.diag, dtype=np.float32)
        if not self._has_any_hazard:
            return haz_d
        if ox < self.min_x or ox > self.max_x or oy < self.min_y or oy > self.max_y:
            haz_d.fill(0.0)
            return haz_d

        cell = self._haz_cell
        inv_cell = 1.0 / cell
        nx = self._haz_nx
        ny = self._haz_ny
        min_x = self.min_x
        min_y = self.min_y
        diag = self.diag
        grid = self._hazard_grid

        ix0 = int(math.floor((ox - min_x) * inv_cell))
        iy0 = int(math.floor((oy - min_y) * inv_cell))
        if ix0 < 0:
            ix0 = 0
        elif ix0 >= nx:
            ix0 = nx - 1
        if iy0 < 0:
            iy0 = 0
        elif iy0 >= ny:
            iy0 = ny - 1

        if grid[iy0, ix0]:
            haz_d.fill(0.0)
            return haz_d

        for k in range(RAY_COUNT):
            rdx = float(RAY_DX[k])
            rdy = float(RAY_DY[k])
            ix = ix0
            iy = iy0

            if rdx > 1e-8:
                step_x = 1
                inv_dx = 1.0 / rdx
                t_delta_x = cell * inv_dx
                t_max_x = max(0.0, (min_x + (ix + 1) * cell - ox) * inv_dx)
            elif rdx < -1e-8:
                step_x = -1
                inv_dx = 1.0 / rdx
                t_delta_x = -cell * inv_dx
                t_max_x = max(0.0, (min_x + ix * cell - ox) * inv_dx)
            else:
                step_x = 0
                t_delta_x = 1e30
                t_max_x = 1e30

            if rdy > 1e-8:
                step_y = 1
                inv_dy = 1.0 / rdy
                t_delta_y = cell * inv_dy
                t_max_y = max(0.0, (min_y + (iy + 1) * cell - oy) * inv_dy)
            elif rdy < -1e-8:
                step_y = -1
                inv_dy = 1.0 / rdy
                t_delta_y = -cell * inv_dy
                t_max_y = max(0.0, (min_y + iy * cell - oy) * inv_dy)
            else:
                step_y = 0
                t_delta_y = 1e30
                t_max_y = 1e30

            while True:
                if t_max_x < t_max_y:
                    t_cur = t_max_x
                    t_max_x += t_delta_x
                    ix += step_x
                    if ix < 0 or ix >= nx:
                        break
                else:
                    t_cur = t_max_y
                    t_max_y += t_delta_y
                    iy += step_y
                    if iy < 0 or iy >= ny:
                        break
                if t_cur >= diag:
                    break
                if grid[iy, ix]:
                    haz_d[k] = np.float32(t_cur)
                    break

        return haz_d

    def cast_16_rays(
        self,
        ox: float,
        oy: float,
        *,
        broken_indices: frozenset[int] = frozenset(),
        moved_walls: tuple[tuple[int, float, float], ...] = (),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cast 16 rays from `(ox, oy)` in pd and return `(wall_norm, hazard_norm)` float32(16,).

        `moved_walls`: (solid_walls index, live cx, live cy) for moving walls away from their start."""
        wall_d = self._ray_bounds_dists(ox, oy)
        self._get_wall_batch(broken_indices, moved_walls).intersect_16_rays(ox, oy, wall_d)

        haz_d = self._cast_16_hazard_rays_dda(ox, oy)

        inv_diag = np.float32(1.0 / max(self.diag, 1e-6))
        wall_norm = np.clip(wall_d * inv_diag, 0.0, 1.0)
        haz_norm = np.clip(haz_d * inv_diag, 0.0, 1.0)
        return wall_norm, haz_norm


def _is_player_alive(player: dict[str, Any]) -> bool:
    if "alive" in player:
        return bool(player["alive"])
    state = str(player.get("state", "Alive")).strip().lower()
    return state not in _DEAD_STATES


def _is_book_collectable(book: dict[str, Any]) -> bool:
    """Return True if a power-up book is collectable (filters `Spawning`/`Collected` Unity states)."""
    state = str(book.get("state", "Active")).strip().lower()
    return state not in _INACTIVE_BOOK_STATES


def _extract_facing_vec(player: dict[str, Any]) -> tuple[float, float]:
    up = player.get("up")
    if isinstance(up, (list, tuple)) and len(up) >= 2:
        ux, uy = float(up[0]), float(up[1])
        norm = math.hypot(ux, uy)
        if norm > 1e-6:
            return ux / norm, uy / norm
    if "facing" in player:
        ang = float(player["facing"])
        return math.cos(ang), math.sin(ang)
    rot_z_deg = float(player.get("rot_z", 0.0))
    # Unity 2D default `transform.up` at rot_z=0 points along +Y (+90 deg).
    ang = math.radians(rot_z_deg + 90.0)
    return math.cos(ang), math.sin(ang)


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


class BridgeObsConverter:
    """Fast stateful converter from BfuBridge `tick` snapshots to `sim_core` 179-float obs."""

    def __init__(
        self,
        arena_dict: dict[str, Any],
        constants_dict: dict[str, Any] | None = None,
    ) -> None:
        self.arena_dict = arena_dict
        self.constants = constants_dict if constants_dict is not None else load_game_constants()
        self.raycaster = ArenaRaycaster(arena_dict)
        self._crates = live_geometry.BrokenCrates(arena_dict)

        meta = self.constants.get("meta", {})
        self.wu_per_pd = float(meta.get("player_diameter_world_units", PLAYER_DIAMETER_WU))
        self.inv_wu_per_pd = 1.0 / max(self.wu_per_pd, 1e-6)
        self.box_cx_wu, self.box_cy_wu, self.box_rot_deg, self._cos_neg, self._sin_neg = (
            get_arena_unity_transform(arena_dict)
        )

        self.p_vel_scale = max(float(self.constants["dash"]["speed"]), 1.0)
        self.b_vel_scale = max(float(self.constants["boomerang"]["max_charge_throw_speed"]), 1.0)
        self.dash_cd_max = max(float(self.constants["dash"]["cooldown_s"]), 1e-4)
        self.slash_cd_max = max(float(self.constants["slash"]["cooldown_s"]), 1e-4)
        self.charge_max = max(float(self.constants["boomerang"]["max_charge_time_s"]), 1e-4)
        self._half_diag_pd = math.hypot(self.raycaster.half_w, self.raycaster.half_h)
        self._zone_ref_pd: float | None = None
        self.last_zone_radius_norm: float = 1.0

    def _moved_walls(self, tick_msg: dict[str, Any], coords_in_pd: bool) -> tuple[tuple[int, float, float], ...]:
        """Live positions of the arena's moving walls from the tick's `moving_obstacles`.

        The mod lists them in level.allMovingObstacles order, the same order the map dump has and
        add_dynamic_geometry.py keeps in `moving_walls` (rotating ones are not modelled: skipped).
        A wall within 0.02 pd of its map position counts as unmoved (exact map geometry, cached batch)."""
        live = tick_msg.get("moving_obstacles")
        defs = self.arena_dict.get("moving_walls") or []
        if not live or not defs:
            return ()
        out = []
        for j, mw in enumerate(defs):
            k = int(mw.get("mo", j))  # the list also holds the spinning ones
            if k >= len(live):
                continue
            pos = live[k].get("pos")
            if pos is None:
                continue
            x, y = live_geometry.wall_center(self.arena_dict, k, *self._to_arena_pos(float(pos[0]), float(pos[1]), coords_in_pd))
            wi = int(mw["wall_index"])
            base = self.raycaster._solid_wall_shapes[wi] if wi < len(self.raycaster._solid_wall_shapes) else {}
            if "cx" in base and math.hypot(x - float(base["cx"]), y - float(base["cy"])) < 0.02:
                continue  # at rest where the map has it: keep the exact map geometry
            out.append((wi, round(x, 3), round(y, 3)))
        return tuple(out)

    def broken_props(self, tick_msg: dict[str, Any], coords_in_pd: bool = False) -> list[Any] | None:
        """The tick's broken crates, each with the moving floor it stood on. Call it on every tick of a round:
        the first one tells where the floors were when the mod noted the crates' positions."""
        raw = tick_msg.get("broken_props")
        if raw is None:
            raw = tick_msg.get("broken_prop_ids")
        return self._crates.place(tick_msg, raw, lambda x, y: self._to_arena_pos(x, y, coords_in_pd))

    def _to_arena_pos(self, x: float, y: float, coords_in_pd: bool) -> tuple[float, float]:
        if coords_in_pd:
            return float(x), float(y)
        dx = float(x) - self.box_cx_wu
        dy = float(y) - self.box_cy_wu
        return (
            (dx * self._cos_neg - dy * self._sin_neg) * self.inv_wu_per_pd,
            (dx * self._sin_neg + dy * self._cos_neg) * self.inv_wu_per_pd,
        )

    def _to_arena_vec(self, vx: float, vy: float, scale: float, coords_in_pd: bool) -> tuple[float, float]:
        if coords_in_pd:
            return float(vx), float(vy)
        return (
            (float(vx) * self._cos_neg - float(vy) * self._sin_neg) * scale,
            (float(vx) * self._sin_neg + float(vy) * self._cos_neg) * scale,
        )

    def build_obs(
        self,
        tick_msg: dict[str, Any],
        slot: int,
        *,
        coords_in_pd: bool = False,
        obs_version: int = 1,
    ) -> np.ndarray:
        """Convert a BfuBridge `tick` JSON payload into a `float32(179,)` (v1) or `(277,)` (v2) obs."""
        obs_dim_for_version(obs_version)
        if obs_version == 2:
            return self._build_obs_v2(tick_msg, slot, coords_in_pd=coords_in_pd)
        return self._build_obs_v1(tick_msg, slot, coords_in_pd=coords_in_pd)

    def _build_obs_v1(
        self,
        tick_msg: dict[str, Any],
        slot: int,
        *,
        coords_in_pd: bool = False,
        ctx: dict[str, Any] | None = None,
    ) -> np.ndarray:
        scale = 1.0 if coords_in_pd else self.inv_wu_per_pd
        rc = self.raycaster
        arena_w = rc.width
        arena_h = rc.height
        half_w = rc.half_w
        half_h = rc.half_h
        cx = rc.cx
        cy = rc.cy

        obs = np.zeros(OBS_DIM, dtype=np.float32)

        raw_players: list[dict[str, Any]] = list(tick_msg.get("players", []))
        if not raw_players:
            return obs

        me: dict[str, Any] | None = None
        for idx, p in enumerate(raw_players):
            p_slot = int(p.get("slot", idx))
            if p_slot == slot:
                me = p
                break
        if me is None:
            return obs

        me_pos = me.get("pos", (0.0, 0.0))
        me_vel = me.get("vel", (0.0, 0.0))
        me_x, me_y = self._to_arena_pos(float(me_pos[0]), float(me_pos[1]), coords_in_pd)
        me_vx, me_vy = self._to_arena_vec(float(me_vel[0]), float(me_vel[1]), scale, coords_in_pd)
        fc_raw, fs_raw = _extract_facing_vec(me)
        fc, fs = self._to_arena_vec(fc_raw, fs_raw, 1.0, coords_in_pd)

        # 1. Self state (indices 0..15)
        obs[0] = _clamp((me_x - cx) / half_w, -1.5, 1.5)
        obs[1] = _clamp((me_y - cy) / half_h, -1.5, 1.5)
        obs[2] = _clamp(me_vx / self.p_vel_scale, -2.0, 2.0)
        obs[3] = _clamp(me_vy / self.p_vel_scale, -2.0, 2.0)
        obs[4] = fc
        obs[5] = fs
        has_boom = bool(me.get("has_discs", me.get("boomerangs_held", 0)))
        obs[6] = 1.0 if has_boom else 0.0
        obs[7] = _clamp(float(me.get("dash_cd", 0.0)) / self.dash_cd_max, 0.0, 1.0)
        obs[8] = _clamp(float(me.get("attack_cd", me.get("slash_cd", 0.0))) / self.slash_cd_max, 0.0, 1.0)

        # Match sim_core/src/sim.rs::write_observations (`me.charge_timer / charge_max`) linearly.
        if "aim_timer" in me:
            charge_val = float(me["aim_timer"]) / self.charge_max
        elif "charge_level" in me:
            charge_val = float(me["charge_level"])
        elif "aim_power" in me and me.get("is_aiming", False):
            charge_val = float(me["aim_power"])
        else:
            charge_val = 0.0
        obs[9] = _clamp(charge_val, 0.0, 1.0)

        if me.get("is_shielded", me.get("shield", False)):
            obs[10] = 1.0
        me_powerups = me.get("active_powerups", me.get("powerups", [])) or []
        for pname in me_powerups:
            p_idx = _POWERUP_INDEX.get(str(pname).lower())
            if p_idx is not None:
                obs[10 + p_idx] = 1.0

        # 2. Other 5 players: alive opponents first (sorted by squared distance), then dead/inactive
        #    zero-padded slots (matching sim_core/src/sim.rs::write_observations).
        others: list[tuple[int, float, int, float, float, dict[str, Any] | None]] = []
        present_slots: set[int] = set()
        for idx, p in enumerate(raw_players):
            p_slot = int(p.get("slot", idx))
            present_slots.add(p_slot)
            if p_slot == slot:
                continue
            alive = _is_player_alive(p)
            if alive:
                pos = p.get("pos", (0.0, 0.0))
                ox, oy = self._to_arena_pos(float(pos[0]), float(pos[1]), coords_in_pd)
                dx = ox - me_x
                dy = oy - me_y
                others.append((0, dx * dx + dy * dy, p_slot, ox, oy, p))
            else:
                others.append((1, float("inf"), p_slot, 0.0, 0.0, None))
        for pad_slot in range(NUM_PLAYERS):
            if pad_slot == slot or pad_slot in present_slots:
                continue
            others.append((1, float("inf"), pad_slot, 0.0, 0.0, None))
        others.sort(key=lambda item: (item[0], item[1], item[2]))
        if ctx is not None:
            ctx.update(me=me, me_x=me_x, me_y=me_y, me_vx=me_vx, me_vy=me_vy, fc=fc, fs=fs, others=others)

        for i, (dead_flag, _, _, ox, oy, o) in enumerate(others[: NUM_PLAYERS - 1]):
            if dead_flag != 0 or o is None:
                continue
            off = 15 + i * 7
            obs[off] = _clamp((ox - me_x) / arena_w, -2.0, 2.0)
            obs[off + 1] = _clamp((oy - me_y) / arena_h, -2.0, 2.0)
            ovel = o.get("vel", (0.0, 0.0))
            ovx, ovy = self._to_arena_vec(float(ovel[0]), float(ovel[1]), scale, coords_in_pd)
            obs[off + 2] = _clamp(ovx / self.p_vel_scale, -2.0, 2.0)
            obs[off + 3] = _clamp(ovy / self.p_vel_scale, -2.0, 2.0)
            obs[off + 4] = 1.0
            obs[off + 5] = 1.0 if bool(o.get("has_discs", o.get("boomerangs_held", 0))) else 0.0
            o_powerups = o.get("active_powerups", o.get("powerups", [])) or []
            has_shield = bool(o.get("is_shielded", o.get("shield", False))) or (
                "shield" in [str(x).lower() for x in o_powerups]
            )
            obs[off + 6] = 1.0 if has_shield else 0.0

        # 3. Active boomerangs up to 12 slots sorted by distance (indices 50..134)
        me_player_id = me.get("id", slot)
        raw_discs = tick_msg.get("discs", tick_msg.get("boomerangs", [])) or []
        active_discs: list[tuple[float, int, float, float, dict[str, Any]]] = []
        for idx, d in enumerate(raw_discs):
            dpos = d.get("pos")
            if dpos is not None:
                bx, by = self._to_arena_pos(float(dpos[0]), float(dpos[1]), coords_in_pd)
            else:
                bx, by = self._to_arena_pos(float(d.get("x", 0.0)), float(d.get("y", 0.0)), coords_in_pd)
            dx = bx - me_x
            dy = by - me_y
            active_discs.append((dx * dx + dy * dy, int(d.get("id", idx)), bx, by, d))
        active_discs.sort(key=lambda item: (item[0], item[1]))
        if ctx is not None:
            ctx["discs"] = active_discs
            ctx["me_player_id"] = me_player_id

        for i, (_, _, bx, by, d) in enumerate(active_discs[:MAX_BOOMERANGS]):
            off = 50 + i * 7
            dvel = d.get("vel")
            raw_bvx = float(dvel[0]) if dvel is not None else float(d.get("vx", 0.0))
            raw_bvy = float(dvel[1]) if dvel is not None else float(d.get("vy", 0.0))
            bvx, bvy = self._to_arena_vec(raw_bvx, raw_bvy, scale, coords_in_pd)
            movement = str(d.get("movement", d.get("state", ""))).strip().lower()
            is_ret = bool(d.get("returning", False)) or movement in {"returning", "retrieve", "retrieving"}
            is_exp = bool(d.get("explosive", d.get("is_explosive", False)))

            obs[off] = _clamp((bx - me_x) / arena_w, -2.0, 2.0)
            obs[off + 1] = _clamp((by - me_y) / arena_h, -2.0, 2.0)
            obs[off + 2] = _clamp(bvx / self.b_vel_scale, -2.0, 2.0)
            obs[off + 3] = _clamp(bvy / self.b_vel_scale, -2.0, 2.0)
            obs[off + 4] = 1.0 if d.get("owner_id") == me_player_id else 0.0
            obs[off + 5] = 1.0 if is_ret else 0.0
            obs[off + 6] = 1.0 if is_exp else 0.0

        # 4. Power-up books up to 4 slots sorted by distance (indices 134..146)
        raw_books = tick_msg.get("books")
        if raw_books is None:
            raw_books = tick_msg.get("powerups", [])
        raw_books = raw_books or []
        active_books: list[tuple[float, int, float, float, dict[str, Any]]] = []
        for idx, bk in enumerate(raw_books):
            if not _is_book_collectable(bk):
                continue
            bpos = bk.get("pos")
            if bpos is not None:
                kx, ky = self._to_arena_pos(float(bpos[0]), float(bpos[1]), coords_in_pd)
            else:
                kx, ky = self._to_arena_pos(float(bk.get("x", 0.0)), float(bk.get("y", 0.0)), coords_in_pd)
            dx = kx - me_x
            dy = ky - me_y
            active_books.append((dx * dx + dy * dy, int(bk.get("id", idx)), kx, ky, bk))
        active_books.sort(key=lambda item: (item[0], item[1]))

        for i, (_, _, kx, ky, bk) in enumerate(active_books[:MAX_BOOKS]):
            off = 134 + i * 3
            kind = str(bk.get("kind", "")).strip().lower()
            obs[off] = _clamp((kx - me_x) / arena_w, -2.0, 2.0)
            obs[off + 1] = _clamp((ky - me_y) / arena_h, -2.0, 2.0)
            obs[off + 2] = _POWERUP_NORM.get(kind, 0.0)

        # 5. Environment: 16 rays * (wall_dist_norm, hazard_dist_norm) + zone_radius_norm (146..179)
        broken_indices = rc.resolve_broken_indices(
            self.broken_props(tick_msg, coords_in_pd),
            wu_per_pd=self.wu_per_pd,
            coords_in_pd=coords_in_pd,
        )
        moved = self._moved_walls(tick_msg, coords_in_pd)
        if any(self.arena_dict.get(k) for k in ("rotators", "moving_floors", "falling")):
            rc.set_live_shapes(*live_geometry.overrides(tick_msg, self.arena_dict, lambda x, y: self._to_arena_pos(x, y, coords_in_pd)))
        wall_norm, haz_norm = rc.cast_16_rays(me_x, me_y, broken_indices=broken_indices, moved_walls=moved)
        obs[146:178:2] = wall_norm
        obs[147:178:2] = haz_norm

        zr_raw = tick_msg.get("zone_radius")
        if zr_raw is not None:
            zr = float(zr_raw) * scale
            is_shrinking = bool(tick_msg.get("is_shrinking", False))
            tick_num = tick_msg.get("tick")
            if tick_num == 0 or (self._zone_ref_pd is not None and zr > self._zone_ref_pd + 1e-4):
                self._zone_ref_pd = None
            if tick_msg.get("boundary_size") is not None:
                # Unity StateSnapshot reports rectangular BoxCollider2D half-diagonal without +1.0 margin.
                # Normalize against the pre-shrink boundary radius so `is_shrinking` transitions smoothly.
                if not is_shrinking and zr > 0.5 * self._half_diag_pd:
                    self._zone_ref_pd = zr
                denom = max(self._zone_ref_pd if self._zone_ref_pd is not None else self._half_diag_pd, 1e-4)
            else:
                if not is_shrinking and 0.5 * self._half_diag_pd < zr < rc.zone_initial_radius - 0.05:
                    self._zone_ref_pd = zr
                denom = max(
                    self._zone_ref_pd if self._zone_ref_pd is not None else rc.zone_initial_radius,
                    1e-4,
                )
            obs[178] = _clamp(zr / denom, 0.0, 1.0)
        else:
            obs[178] = 1.0
        self.last_zone_radius_norm = float(obs[178])

        return obs


    # ---- obs v2 (human-visible layout; mirrors sim_core/src/sim.rs::write_observations_v2) ----

    def _visible_state(self, p: dict[str, Any], fc: float, fs: float, out: np.ndarray, off: int) -> None:
        """(cos, sin, has_boom, is_charging, charge, dashing, slashing, stunned, falling, out_of_bounds) at `out[off:off+10]`."""
        out[off] = fc
        out[off + 1] = fs
        out[off + 2] = 1.0 if bool(p.get("has_discs", p.get("boomerangs_held", 0))) else 0.0
        out[off + 3] = 1.0 if bool(p.get("is_aiming", False)) else 0.0
        if "aim_timer" in p:
            charge = float(p["aim_timer"]) / self.charge_max
        else:
            charge = float(p.get("charge_level", 0.0))
        out[off + 4] = _clamp(charge, 0.0, 1.0)
        out[off + 5] = 1.0 if bool(p.get("is_dashing", p.get("dashing", False))) else 0.0
        slashing = p.get("is_attacking", p.get("slashing", False)) or p.get("is_lunging", False)
        out[off + 6] = 1.0 if bool(slashing) else 0.0
        out[off + 7] = 1.0 if bool(p.get("is_stunned", False)) else 0.0
        out[off + 8] = 1.0 if str(p.get("state", "")).strip().lower() == "falling" else 0.0
        out[off + 9] = 1.0 if bool(p.get("is_out_of_bounds", False)) else 0.0

    def _disc_tag(self, disc_id: int) -> float:
        """Stable per-round disc tag: first-seen order mod 256, / 256 (only equality is meaningful)."""
        tags = self.__dict__.setdefault("_disc_tags", {})
        if disc_id not in tags:
            tags[disc_id] = len(tags) % 256
        return tags[disc_id] / 256.0

    def _disc_prev_vel(self, tick: Any) -> dict[int, tuple[float, float]]:
        """Disc velocities (arena frame) seen on the previous tick; empty after a gap or reset."""
        if not isinstance(tick, int):
            # A sample without a timestamp cannot establish consecutive frames.
            self._disc_vel_cur = (None, {})
            self._disc_vel_prev = {}
            return {}
        cur_tick, cur = self.__dict__.get("_disc_vel_cur", (None, {}))
        if tick != cur_tick:
            if isinstance(tick, int) and isinstance(cur_tick, int) and tick < cur_tick:
                self.__dict__.pop("_disc_tags", None)  # new round
            prev_tick = cur_tick
            prev = cur
            self._disc_vel_prev = prev if (isinstance(tick, int) and prev_tick == tick - 1) else {}
            self._disc_vel_cur = (tick, {})
        return self.__dict__.get("_disc_vel_prev", {})

    def _build_obs_v2(self, tick_msg: dict[str, Any], slot: int, *, coords_in_pd: bool = False) -> np.ndarray:
        scale = 1.0 if coords_in_pd else self.inv_wu_per_pd
        tick = tick_msg.get("tick")
        prev_vel = self._disc_prev_vel(tick)
        cur_vel = self._disc_vel_cur[1]
        ctx: dict[str, Any] = {}
        v1 = self._build_obs_v1(tick_msg, slot, coords_in_pd=coords_in_pd, ctx=ctx)
        obs = np.zeros(OBS_DIM_V2, dtype=np.float32)
        # Record every disc's velocity this tick (all agents share it) for next tick's acceleration.
        for idx, d in enumerate(tick_msg.get("discs", tick_msg.get("boomerangs", [])) or []):
            dvel = d.get("vel", (d.get("vx", 0.0), d.get("vy", 0.0)))
            did = int(d.get("id", idx))
            cur_vel[did] = self._to_arena_vec(float(dvel[0]), float(dvel[1]), scale, coords_in_pd)
            self._disc_tag(did)
        if "me" not in ctx:
            return obs
        rc = self.raycaster
        me = ctx["me"]
        me_x, me_y = ctx["me_x"], ctx["me_y"]

        obs[0:4] = v1[0:4]
        self._visible_state(me, ctx["fc"], ctx["fs"], obs, 4)
        obs[14] = float(slot)  # the sim's own index is the seat (the game's playerID is 1-based)

        for i, (dead_flag, _, p_slot, ox, oy, o) in enumerate(ctx["others"][: NUM_PLAYERS - 1]):
            off = 15 + i * 16
            if dead_flag != 0 or o is None:
                obs[off + 15] = -1.0
                continue
            obs[off] = _clamp((ox - me_x) / rc.width, -2.0, 2.0)
            obs[off + 1] = _clamp((oy - me_y) / rc.height, -2.0, 2.0)
            obs[off + 2 : off + 4] = v1[15 + i * 7 + 2 : 15 + i * 7 + 4]
            obs[off + 4] = 1.0
            ofc_raw, ofs_raw = _extract_facing_vec(o)
            ofc, ofs = self._to_arena_vec(ofc_raw, ofs_raw, 1.0, coords_in_pd)
            self._visible_state(o, ofc, ofs, obs, off + 5)
            obs[off + 15] = float(p_slot)  # seat, as in the sim (game ids are 1-based)

        me_pid = ctx["me_player_id"]
        pid_to_slot = {
            p.get("id", i): int(p.get("slot", i)) for i, p in enumerate(tick_msg.get("players", []))
        }
        discs = ctx["discs"][:MAX_BOOMERANGS]
        for i in range(MAX_BOOMERANGS):
            off = 95 + i * 12
            if i >= len(discs):
                obs[off + 8] = -1.0
                continue
            _, did, bx, by, d = discs[i]
            vo = 50 + i * 7
            obs[off : off + 4] = v1[vo : vo + 4]
            bvx, bvy = cur_vel.get(did, (0.0, 0.0))
            if did in prev_vel:
                pvx, pvy = prev_vel[did]
                obs[off + 4] = _clamp((bvx - pvx) / self.b_vel_scale, -2.0, 2.0)
                obs[off + 5] = _clamp((bvy - pvy) / self.b_vel_scale, -2.0, 2.0)
            obs[off + 6] = 1.0
            owner = d.get("owner_id", -1)
            obs[off + 7] = 1.0 if owner == me_pid else 0.0
            # the sim's owner is a seat (0..5); the game's playerID is 1-based: map it through the
            # tick's players (an unknown owner keeps its raw id, -1 stays -1)
            owner_slot = pid_to_slot.get(owner, owner) if owner is not None else -1
            obs[off + 8] = float(owner_slot if owner_slot is not None else -1)
            obs[off + 9] = v1[vo + 5]
            movement = str(d.get("movement", d.get("state", ""))).strip().lower()
            obs[off + 10] = 1.0 if movement == "dropped" else 0.0
            obs[off + 11] = self._disc_tag(did)

        obs[239:271] = v1[146:178]
        # Live (sudden-death) bounds: BfuBridge sends the level boundary BoxCollider2D center + size (wu).
        # The rectangle is assumed axis-aligned in the canonical arena frame.
        bc = tick_msg.get("boundary_center")
        bs = tick_msg.get("boundary_size")
        if bc is not None and bs is not None:
            zx, zy = self._to_arena_pos(float(bc[0]), float(bc[1]), coords_in_pd)
            hw, hh = 0.5 * float(bs[0]) * scale, 0.5 * float(bs[1]) * scale
            rect = (zx - hw, zy - hh, zx + hw, zy + hh)
        else:
            rect = (rc.min_x, rc.min_y, rc.max_x, rc.max_y)
        obs[271] = _clamp((rect[0] - rc.cx) / rc.half_w, -1.5, 1.5)
        obs[272] = _clamp((rect[1] - rc.cy) / rc.half_h, -1.5, 1.5)
        obs[273] = _clamp((rect[2] - rc.cx) / rc.half_w, -1.5, 1.5)
        obs[274] = _clamp((rect[3] - rc.cy) / rc.half_h, -1.5, 1.5)
        obs[275] = 1.0 if bool(tick_msg.get("is_shrinking", False)) else 0.0
        obs[276] = float(sum(1 for p in tick_msg.get("players", []) if _is_player_alive(p)))
        return obs

def bridge_tick_to_obs(
    tick_msg: dict[str, Any],
    slot: int,
    arena_or_converter: dict[str, Any] | BridgeObsConverter,
    constants_dict: dict[str, Any] | None = None,
    *,
    coords_in_pd: bool = False,
    obs_version: int = 1,
) -> np.ndarray:
    """Functional wrapper around `BridgeObsConverter.build_obs`."""
    converter = (
        arena_or_converter
        if isinstance(arena_or_converter, BridgeObsConverter)
        else BridgeObsConverter(arena_or_converter, constants_dict=constants_dict)
    )
    return converter.build_obs(tick_msg, slot, coords_in_pd=coords_in_pd, obs_version=obs_version)


def sim_action_to_bridge_cmd(
    action: np.ndarray,
    slot: int,
    tick: int,
    prev_state: dict[str, Any] | None = None,
    *,
    delay_ticks: int | None = None,
    box_rot_deg: float = 0.0,
    edge_trigger: bool = True,
) -> dict[str, Any]:
    """Map canonical `float32(5,)` sim action to a `BfuBridge` JSON `action` command.

    Input edge semantics:
    - Live Unity (`BfuBridge/Plugin.cs`) resets `_dashConsumed` and `_attackConsumed` whenever a
      new `action` packet is dequeued, while computing `throwRelease = prevHeld && !act.throwHeld`.
    - Rust `sim_core` treats `dash >= 0.5` and `slash >= 0.5` as level triggers (firing as soon as
      cooldown expires if held).
    - With `edge_trigger=True` (default, for live Unity play), rising-edge detection via
      `prev_state` sends a single pulse per press so holding a button does not immediately re-fire
      on cooldown expiry. Set `edge_trigger=False` for level-triggered parity with `sim_core`.
    - `throw_held` is always passed directly as a level signal.
    - When `box_rot_deg != 0` (e.g. `LevelPinball` 180 deg), rotates `[mx, my]` back into Unity
      world XY (`+box_rot_deg`).
    """
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    if arr.shape[0] != ACTION_DIM:
        raise ValueError(f"Expected action of length {ACTION_DIM}, got shape {action.shape}")

    mx = float(arr[0]) if math.isfinite(float(arr[0])) else 0.0
    my = float(arr[1]) if math.isfinite(float(arr[1])) else 0.0
    mag = math.hypot(mx, my)
    if mag > 1.0:
        mx /= mag
        my /= mag
    if abs(box_rot_deg) > 1e-6:
        mx, my = arena_vec_to_unity(mx, my, box_rot_deg)

    throw_held = bool(arr[2] >= 0.5)
    raw_dash = bool(arr[3] >= 0.5)
    raw_attack = bool(arr[4] >= 0.5)

    if prev_state is not None:
        prev_dash = bool(prev_state.get("dash", False))
        prev_attack = bool(prev_state.get("attack", False))
        dash_out = (raw_dash and not prev_dash) if edge_trigger else raw_dash
        attack_out = (raw_attack and not prev_attack) if edge_trigger else raw_attack
        prev_state["dash"] = raw_dash
        prev_state["attack"] = raw_attack
        prev_state["throw_held"] = throw_held
    else:
        dash_out = raw_dash
        attack_out = raw_attack

    cmd: dict[str, Any] = {
        "cmd": "action",
        "slot": int(slot),
        "tick": int(tick),
        "move": [round(mx, 4), round(my, 4)],
        "dash": bool(dash_out),
        "attack": bool(attack_out),
        "throw_held": bool(throw_held),
    }
    if delay_ticks is not None:
        cmd["delay_ticks"] = int(delay_ticks)
    return cmd


def bridge_tick_to_replay_frame(
    tick_msg: dict[str, Any],
    arena_or_converter: dict[str, Any] | BridgeObsConverter,
    *,
    coords_in_pd: bool = False,
) -> dict[str, Any]:
    """Convert a `BfuBridge` `tick` JSON message into a Replay JSON v1 frame dict."""
    if isinstance(arena_or_converter, BridgeObsConverter):
        arena_dict = arena_or_converter.arena_dict
        raycaster: ArenaRaycaster | None = arena_or_converter.raycaster
        wu_per_pd = arena_or_converter.wu_per_pd
        scale = 1.0 if coords_in_pd else arena_or_converter.inv_wu_per_pd
        zone_default = arena_or_converter.raycaster.zone_initial_radius
        charge_max = arena_or_converter.charge_max
    else:
        arena_dict = arena_or_converter
        raycaster = None
        wu_per_pd = PLAYER_DIAMETER_WU
        scale = 1.0 if coords_in_pd else (1.0 / PLAYER_DIAMETER_WU)
        b = arena_or_converter["bounds"]
        hw = (float(b["max_x"]) - float(b["min_x"])) * 0.5
        hh = (float(b["max_y"]) - float(b["min_y"])) * 0.5
        zone_default = math.hypot(hw, hh) + 1.0
        charge_max = 0.0

    tick = int(tick_msg.get("tick", 0))
    zr_raw = tick_msg.get("zone_radius")
    zone_radius = float(zr_raw) * scale if zr_raw is not None else zone_default

    players_by_slot: dict[int, dict[str, Any]] = {}
    for idx, p in enumerate(tick_msg.get("players", [])):
        s = int(p.get("slot", idx))
        if 0 <= s < NUM_PLAYERS:
            players_by_slot[s] = p

    players_out: list[dict[str, Any]] = []
    for s in range(NUM_PLAYERS):
        p = players_by_slot.get(s)
        if p is None:
            players_out.append(
                {
                    "id": s,
                    "x": 0.0,
                    "y": 0.0,
                    "vx": 0.0,
                    "vy": 0.0,
                    "facing": 0.0,
                    "alive": False,
                    "dashing": False,
                    "slashing": False,
                    "slash_timer": 0.0,
                    "charging": False,
                    "charge_level": 0.0,
                    "boomerangs_held": 0,
                    "shield": False,
                    "powerups": [],
                    "kills": 0,
                }
            )
            continue

        pos = p.get("pos", (0.0, 0.0))
        vel = p.get("vel", (0.0, 0.0))
        px, py = unity_pos_to_arena_pd(
            float(pos[0]), float(pos[1]), arena_dict, wu_per_pd=wu_per_pd, coords_in_pd=coords_in_pd
        )
        pvx, pvy = unity_vec_to_arena(
            float(vel[0]), float(vel[1]), arena_dict, scale=scale, coords_in_pd=coords_in_pd
        )
        fc_raw, fs_raw = _extract_facing_vec(p)
        fc, fs = unity_vec_to_arena(fc_raw, fs_raw, arena_dict, scale=1.0, coords_in_pd=coords_in_pd)
        facing = math.atan2(fs, fc)
        shield = bool(p.get("is_shielded", p.get("shield", False)))
        powerups = [str(x) for x in (p.get("active_powerups", p.get("powerups", [])) or [])]
        if shield and "shield" not in powerups:
            powerups.append("shield")
        held_raw = p.get("boomerangs_held")
        if held_raw is None:
            held = int(p.get("has_discs", 0))
        else:
            held = int(held_raw)

        if "aim_timer" in p and charge_max > 0.0:
            charge_level = _clamp(float(p["aim_timer"]) / charge_max, 0.0, 1.0)
        else:
            charge_level = _clamp(float(p.get("aim_power", p.get("charge_level", 0.0))), 0.0, 1.0)

        players_out.append(
            {
                "id": s,
                "x": round(px, 5),
                "y": round(py, 5),
                "vx": round(pvx, 5),
                "vy": round(pvy, 5),
                "facing": round(facing, 5),
                "alive": _is_player_alive(p),
                "dashing": bool(p.get("is_dashing", p.get("dashing", False))),
                "slashing": bool(p.get("is_attacking", p.get("slashing", False))),
                "slash_timer": round(float(p.get("melee_timer", p.get("slash_timer", 0.0))), 5),
                "charging": bool(p.get("is_aiming", p.get("charging", False))),
                "charge_level": round(charge_level, 5),
                "boomerangs_held": held,
                "shield": shield,
                "powerups": powerups,
                "kills": int(p.get("kills", 0)),
            }
        )

    # Map Unity playerID -> slot index (0..5) for replay boomerang owner_id
    pid_to_slot = {int(p.get("id", s)): s for s, p in players_by_slot.items()}
    boomerangs_out: list[dict[str, Any]] = []
    for idx, d in enumerate(tick_msg.get("discs", tick_msg.get("boomerangs", [])) or []):
        dpos = d.get("pos")
        dvel = d.get("vel")
        raw_bx = float(dpos[0]) if dpos is not None else float(d.get("x", 0.0))
        raw_by = float(dpos[1]) if dpos is not None else float(d.get("y", 0.0))
        raw_bvx = float(dvel[0]) if dvel is not None else float(d.get("vx", 0.0))
        raw_bvy = float(dvel[1]) if dvel is not None else float(d.get("vy", 0.0))
        bx, by = unity_pos_to_arena_pd(raw_bx, raw_by, arena_dict, wu_per_pd=wu_per_pd, coords_in_pd=coords_in_pd)
        bvx, bvy = unity_vec_to_arena(raw_bvx, raw_bvy, arena_dict, scale=scale, coords_in_pd=coords_in_pd)

        mov = str(d.get("movement", d.get("state", "flying"))).strip().lower()
        if mov in {"returning", "retrieve", "retrieving"} or d.get("returning", False):
            state_str = "returning"
            returning = True
        elif mov in {"dropped", "idle", "stopped", "free"} and math.hypot(bvx, bvy) < 1.0:
            state_str = "dropped"
            returning = False
        else:
            state_str = "flying"
            returning = False

        raw_owner = int(d.get("owner_id", -1))
        if raw_owner < 0:
            owner_slot = -1
        else:
            owner_slot = pid_to_slot.get(raw_owner, raw_owner if 0 <= raw_owner < NUM_PLAYERS else -1)
        boomerangs_out.append(
            {
                "id": int(d.get("id", idx)),
                "owner_id": owner_slot,
                "x": round(bx, 5),
                "y": round(by, 5),
                "vx": round(bvx, 5),
                "vy": round(bvy, 5),
                "spin_angle": round(float(d.get("spin_angle", 0.0)), 5),
                "state": state_str,
                "explosive": bool(d.get("explosive", d.get("is_explosive", False))),
                "returning": returning,
            }
        )

    powerups_out: list[dict[str, Any]] = []
    raw_books = tick_msg.get("books")
    if raw_books is None:
        raw_books = tick_msg.get("powerups", [])
    for idx, bk in enumerate(raw_books or []):
        if not _is_book_collectable(bk):
            continue
        bpos = bk.get("pos")
        raw_kx = float(bpos[0]) if bpos is not None else float(bk.get("x", 0.0))
        raw_ky = float(bpos[1]) if bpos is not None else float(bk.get("y", 0.0))
        kx, ky = unity_pos_to_arena_pd(raw_kx, raw_ky, arena_dict, wu_per_pd=wu_per_pd, coords_in_pd=coords_in_pd)
        powerups_out.append(
            {
                "id": int(bk.get("id", idx)),
                "x": round(kx, 5),
                "y": round(ky, 5),
                "kind": str(bk.get("kind", "shield")),
            }
        )

    if isinstance(arena_or_converter, BridgeObsConverter):
        broken_raw = arena_or_converter.broken_props(tick_msg, coords_in_pd)
    else:
        broken_raw = tick_msg.get("broken_props")
        if broken_raw is None:
            broken_raw = tick_msg.get("broken_prop_ids")
    if broken_raw:
        rc_for_props = raycaster if raycaster is not None else ArenaRaycaster(arena_dict)
        broken_prop_ids = rc_for_props.resolve_broken_prop_ids(
            broken_raw,
            wu_per_pd=wu_per_pd,
            coords_in_pd=coords_in_pd,
        )
    else:
        broken_prop_ids = []

    frame: dict[str, Any] = {
        "tick": tick,
        "zone_radius": round(zone_radius, 5),
        "players": players_out,
        "boomerangs": boomerangs_out,
        "powerups": powerups_out,
        "broken_prop_ids": broken_prop_ids,
        "events": list(tick_msg.get("events", [])),
    }

    # Sliding walls and switches, as the sim's snapshot carries them, so a live mirror shows the
    # walls where the game has them (the game sends them in arena moving_walls order).
    arena_mw = arena_dict.get("moving_walls") or []
    mos = tick_msg.get("moving_obstacles") or []
    if arena_mw and mos:
        walls = []
        for j, mw in enumerate(arena_mw):
            k = int(mw.get("mo", j))
            if k >= len(mos):
                continue
            mo = mos[k]
            pos = mo.get("pos") or (0.0, 0.0)
            x, y = unity_pos_to_arena_pd(float(pos[0]), float(pos[1]), arena_dict, wu_per_pd=wu_per_pd,
                                         coords_in_pd=coords_in_pd)
            x, y = live_geometry.wall_center(arena_dict, k, x, y)
            walls.append({"wall_index": int(mw["wall_index"]), "x": round(x, 5), "y": round(y, 5),
                          "state": str(mo.get("state", "Static"))})
        frame["moving_walls"] = walls
    to_pos = lambda x, y: unity_pos_to_arena_pd(x, y, arena_dict, wu_per_pd=wu_per_pd, coords_in_pd=coords_in_pd)  # noqa: E731
    if arena_dict.get("rotators"):
        frame["rotators"] = live_geometry.rotators(tick_msg, arena_dict)
    if arena_dict.get("moving_floors"):
        frame["moving_floors"] = live_geometry.moving_floors(tick_msg, arena_dict, to_pos)
    if arena_dict.get("falling"):
        frame["falling_tiles"] = [[int(s), 0.0] for s in tick_msg.get("falling_floors") or []]
    if tick_msg.get("switches"):
        frame["switch_cooldowns"] = [round(float(sw.get("cooldown", 0.0)), 4) for sw in tick_msg["switches"]]

    # Sudden death: the game's zone is the shrinking levelBoundary rectangle, not a circle.
    bs, bc = tick_msg.get("boundary_size"), tick_msg.get("boundary_center")
    if bs is not None and len(bs) >= 2:
        cx, cy = (float(bc[0]), float(bc[1])) if bc is not None and len(bc) >= 2 else (0.0, 0.0)
        # the size is in the level box's own axes, which are the arena's axes (the box can be rotated)
        ax, ay = unity_pos_to_arena_pd(cx, cy, arena_dict, wu_per_pd=wu_per_pd, coords_in_pd=coords_in_pd)
        hx, hy = float(bs[0]) * 0.5 * scale, float(bs[1]) * 0.5 * scale
        frame["live_bounds"] = [round(ax - hx, 5), round(ay - hy, 5), round(ax + hx, 5), round(ay + hy, 5)]
        frame["is_shrinking"] = bool(tick_msg.get("is_shrinking", False))
    return frame
