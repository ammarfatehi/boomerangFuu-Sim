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

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from training.agents import ACTION_DIM, OBS_DIM

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data"
PLAYER_DIAMETER_WU: float = 1.7556
NUM_PLAYERS: int = 6
MAX_BOOMERANGS: int = 12
MAX_BOOKS: int = 4
RAY_COUNT: int = 16

_RAY_ANGLES = np.arange(RAY_COUNT, dtype=np.float32) * np.float32(2.0 * math.pi / RAY_COUNT)
RAY_DX: np.ndarray = np.cos(_RAY_ANGLES).astype(np.float32)
RAY_DY: np.ndarray = np.sin(_RAY_ANGLES).astype(np.float32)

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


class ArenaRaycaster:
    """Precomputed 16-ray analytical raycaster matching `sim_core/src/sim.rs` 1:1."""

    def __init__(self, arena_dict: dict[str, Any]) -> None:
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

        wall_shapes: list[dict[str, Any]] = list(arena_dict.get("solid_walls", []))
        for prop in arena_dict.get("breakable_props", []):
            if prop.get("blocks_movement", True) and "shape" in prop:
                wall_shapes.append(prop["shape"])

        hazard_shapes: list[dict[str, Any]] = []
        for haz in arena_dict.get("lethal_hazards", []):
            if haz.get("kills_player", True) and "shape" in haz:
                hazard_shapes.append(haz["shape"])

        self._walls = _ShapeBatch(wall_shapes)
        self._hazards = _ShapeBatch(hazard_shapes)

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

    def cast_16_rays(self, ox: float, oy: float) -> tuple[np.ndarray, np.ndarray]:
        """Cast 16 rays from `(ox, oy)` in pd and return `(wall_norm, hazard_norm)` float32(16,)."""
        wall_d = self._ray_bounds_dists(ox, oy)
        self._walls.intersect_16_rays(ox, oy, wall_d)

        haz_d = np.full(RAY_COUNT, self.diag, dtype=np.float32)
        self._hazards.intersect_16_rays(ox, oy, haz_d)

        inv_diag = np.float32(1.0 / max(self.diag, 1e-6))
        wall_norm = np.clip(wall_d * inv_diag, 0.0, 1.0)
        haz_norm = np.clip(haz_d * inv_diag, 0.0, 1.0)
        return wall_norm, haz_norm


def _is_player_alive(player: dict[str, Any]) -> bool:
    if "alive" in player:
        return bool(player["alive"])
    state = str(player.get("state", "Alive")).strip().lower()
    return state not in _DEAD_STATES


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

        meta = self.constants.get("meta", {})
        self.wu_per_pd = float(meta.get("player_diameter_world_units", PLAYER_DIAMETER_WU))
        self.inv_wu_per_pd = 1.0 / max(self.wu_per_pd, 1e-6)

        self.p_vel_scale = max(float(self.constants["dash"]["speed"]), 1.0)
        self.b_vel_scale = max(float(self.constants["boomerang"]["max_charge_throw_speed"]), 1.0)
        self.dash_cd_max = max(float(self.constants["dash"]["cooldown_s"]), 1e-4)
        self.slash_cd_max = max(float(self.constants["slash"]["cooldown_s"]), 1e-4)
        self.charge_max = max(float(self.constants["boomerang"]["max_charge_time_s"]), 1e-4)

    def build_obs(
        self,
        tick_msg: dict[str, Any],
        slot: int,
        *,
        coords_in_pd: bool = False,
    ) -> np.ndarray:
        """Convert a BfuBridge `tick` JSON payload into a `float32(179,)` obs for `slot`."""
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
            obs[178] = 1.0
            return obs

        me: dict[str, Any] | None = None
        for idx, p in enumerate(raw_players):
            p_slot = int(p.get("slot", idx))
            if p_slot == slot:
                me = p
                break
        if me is None:
            obs[178] = 1.0
            return obs

        me_pos = me.get("pos", (0.0, 0.0))
        me_vel = me.get("vel", (0.0, 0.0))
        me_x = float(me_pos[0]) * scale
        me_y = float(me_pos[1]) * scale
        me_vx = float(me_vel[0]) * scale
        me_vy = float(me_vel[1]) * scale
        fc, fs = _extract_facing_vec(me)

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

        if "aim_power" in me and me.get("is_aiming", False):
            charge_val = float(me["aim_power"])
        elif "charge_level" in me:
            charge_val = float(me["charge_level"])
        else:
            charge_val = float(me.get("aim_timer", 0.0)) / self.charge_max
        obs[9] = _clamp(charge_val, 0.0, 1.0)

        if me.get("is_shielded", me.get("shield", False)):
            obs[10] = 1.0
        for pname in me.get("powerups", []):
            p_idx = _POWERUP_INDEX.get(str(pname).lower())
            if p_idx is not None:
                obs[10 + p_idx] = 1.0

        # 2. Other 5 players sorted by squared distance (indices 15..50)
        others: list[tuple[float, int, dict[str, Any]]] = []
        for idx, p in enumerate(raw_players):
            p_slot = int(p.get("slot", idx))
            if p_slot == slot:
                continue
            pos = p.get("pos", (0.0, 0.0))
            ox = float(pos[0]) * scale
            oy = float(pos[1]) * scale
            dx = ox - me_x
            dy = oy - me_y
            others.append((dx * dx + dy * dy, p_slot, p))
        others.sort(key=lambda item: (item[0], item[1]))

        for i, (_, _, o) in enumerate(others[: NUM_PLAYERS - 1]):
            off = 15 + i * 7
            opos = o.get("pos", (0.0, 0.0))
            ovel = o.get("vel", (0.0, 0.0))
            ox = float(opos[0]) * scale
            oy = float(opos[1]) * scale
            ovx = float(ovel[0]) * scale
            ovy = float(ovel[1]) * scale
            obs[off] = _clamp((ox - me_x) / arena_w, -2.0, 2.0)
            obs[off + 1] = _clamp((oy - me_y) / arena_h, -2.0, 2.0)
            obs[off + 2] = _clamp(ovx / self.p_vel_scale, -2.0, 2.0)
            obs[off + 3] = _clamp(ovy / self.p_vel_scale, -2.0, 2.0)
            obs[off + 4] = 1.0 if _is_player_alive(o) else 0.0
            obs[off + 5] = 1.0 if bool(o.get("has_discs", o.get("boomerangs_held", 0))) else 0.0
            has_shield = bool(o.get("is_shielded", o.get("shield", False))) or (
                "shield" in [str(x).lower() for x in o.get("powerups", [])]
            )
            obs[off + 6] = 1.0 if has_shield else 0.0

        # 3. Active boomerangs up to 12 slots sorted by distance (indices 50..134)
        me_player_id = me.get("id", slot)
        raw_discs = tick_msg.get("discs", tick_msg.get("boomerangs", []))
        active_discs: list[tuple[float, int, dict[str, Any]]] = []
        for idx, d in enumerate(raw_discs):
            dpos = d.get("pos")
            if dpos is not None:
                bx = float(dpos[0]) * scale
                by = float(dpos[1]) * scale
            else:
                bx = float(d.get("x", 0.0)) * scale
                by = float(d.get("y", 0.0)) * scale
            dx = bx - me_x
            dy = by - me_y
            active_discs.append((dx * dx + dy * dy, int(d.get("id", idx)), d))
        active_discs.sort(key=lambda item: (item[0], item[1]))

        for i, (_, _, d) in enumerate(active_discs[:MAX_BOOMERANGS]):
            off = 50 + i * 7
            dpos = d.get("pos")
            dvel = d.get("vel")
            bx = (float(dpos[0]) if dpos is not None else float(d.get("x", 0.0))) * scale
            by = (float(dpos[1]) if dpos is not None else float(d.get("y", 0.0))) * scale
            bvx = (float(dvel[0]) if dvel is not None else float(d.get("vx", 0.0))) * scale
            bvy = (float(dvel[1]) if dvel is not None else float(d.get("vy", 0.0))) * scale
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
        raw_books = tick_msg.get("powerups", tick_msg.get("books", []))
        active_books: list[tuple[float, int, dict[str, Any]]] = []
        for idx, bk in enumerate(raw_books):
            bpos = bk.get("pos")
            kx = (float(bpos[0]) if bpos is not None else float(bk.get("x", 0.0))) * scale
            ky = (float(bpos[1]) if bpos is not None else float(bk.get("y", 0.0))) * scale
            dx = kx - me_x
            dy = ky - me_y
            active_books.append((dx * dx + dy * dy, int(bk.get("id", idx)), bk))
        active_books.sort(key=lambda item: (item[0], item[1]))

        for i, (_, _, bk) in enumerate(active_books[:MAX_BOOKS]):
            off = 134 + i * 3
            bpos = bk.get("pos")
            kx = (float(bpos[0]) if bpos is not None else float(bk.get("x", 0.0))) * scale
            ky = (float(bpos[1]) if bpos is not None else float(bk.get("y", 0.0))) * scale
            kind = str(bk.get("kind", "")).strip().lower()
            obs[off] = _clamp((kx - me_x) / arena_w, -2.0, 2.0)
            obs[off + 1] = _clamp((ky - me_y) / arena_h, -2.0, 2.0)
            obs[off + 2] = _POWERUP_NORM.get(kind, 0.0)

        # 5. Environment: 16 rays * (wall_dist_norm, hazard_dist_norm) + zone_radius_norm (146..179)
        wall_norm, haz_norm = rc.cast_16_rays(me_x, me_y)
        obs[146:178:2] = wall_norm
        obs[147:178:2] = haz_norm

        if "zone_radius" in tick_msg:
            zr = float(tick_msg["zone_radius"]) * scale
            obs[178] = _clamp(zr / max(rc.zone_initial_radius, 1e-4), 0.0, 1.0)
        else:
            obs[178] = 1.0

        return obs


def bridge_tick_to_obs(
    tick_msg: dict[str, Any],
    slot: int,
    arena_or_converter: dict[str, Any] | BridgeObsConverter,
    constants_dict: dict[str, Any] | None = None,
    *,
    coords_in_pd: bool = False,
) -> np.ndarray:
    """Functional wrapper around `BridgeObsConverter.build_obs`."""
    converter = (
        arena_or_converter
        if isinstance(arena_or_converter, BridgeObsConverter)
        else BridgeObsConverter(arena_or_converter, constants_dict=constants_dict)
    )
    return converter.build_obs(tick_msg, slot, coords_in_pd=coords_in_pd)


def sim_action_to_bridge_cmd(
    action: np.ndarray,
    slot: int,
    tick: int,
    prev_state: dict[str, Any] | None = None,
    *,
    delay_ticks: int | None = None,
) -> dict[str, Any]:
    """Map canonical `float32(5,)` sim action to a `BfuBridge` JSON `action` command.

    `BfuBridge/Plugin.cs` resets `_dashConsumed` and `_attackConsumed` whenever a new
    `action` packet is dequeued, while computing `throwRelease = prevHeld && !act.throwHeld`.
    Therefore we apply clean rising-edge detection for `dash` and `attack` via `prev_state`,
    and pass `throw_held` directly as a level signal.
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

    throw_held = bool(arr[2] >= 0.5)
    raw_dash = bool(arr[3] >= 0.5)
    raw_attack = bool(arr[4] >= 0.5)

    if prev_state is not None:
        prev_dash = bool(prev_state.get("dash", False))
        prev_attack = bool(prev_state.get("attack", False))
        dash_edge = raw_dash and not prev_dash
        attack_edge = raw_attack and not prev_attack
        prev_state["dash"] = raw_dash
        prev_state["attack"] = raw_attack
        prev_state["throw_held"] = throw_held
    else:
        dash_edge = raw_dash
        attack_edge = raw_attack

    cmd: dict[str, Any] = {
        "cmd": "action",
        "slot": int(slot),
        "tick": int(tick),
        "move": [round(mx, 4), round(my, 4)],
        "dash": bool(dash_edge),
        "attack": bool(attack_edge),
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
        scale = 1.0 if coords_in_pd else arena_or_converter.inv_wu_per_pd
        zone_default = arena_or_converter.raycaster.zone_initial_radius
    else:
        scale = 1.0 if coords_in_pd else (1.0 / PLAYER_DIAMETER_WU)
        b = arena_or_converter["bounds"]
        hw = (float(b["max_x"]) - float(b["min_x"])) * 0.5
        hh = (float(b["max_y"]) - float(b["min_y"])) * 0.5
        zone_default = math.hypot(hw, hh) + 1.0

    tick = int(tick_msg.get("tick", 0))
    zone_radius = (
        float(tick_msg["zone_radius"]) * scale if "zone_radius" in tick_msg else zone_default
    )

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
        fc, fs = _extract_facing_vec(p)
        facing = math.atan2(fs, fc)
        shield = bool(p.get("is_shielded", p.get("shield", False)))
        powerups = [str(x) for x in p.get("powerups", [])]
        if shield and "shield" not in powerups:
            powerups.append("shield")
        held_raw = p.get("boomerangs_held")
        if held_raw is None:
            held = 1 if p.get("has_discs", False) else 0
        else:
            held = int(held_raw)

        players_out.append(
            {
                "id": s,
                "x": round(float(pos[0]) * scale, 5),
                "y": round(float(pos[1]) * scale, 5),
                "vx": round(float(vel[0]) * scale, 5),
                "vy": round(float(vel[1]) * scale, 5),
                "facing": round(facing, 5),
                "alive": _is_player_alive(p),
                "dashing": bool(p.get("is_dashing", p.get("dashing", False))),
                "slashing": bool(p.get("is_attacking", p.get("slashing", False))),
                "slash_timer": round(float(p.get("melee_timer", p.get("slash_timer", 0.0))), 5),
                "charging": bool(p.get("is_aiming", p.get("charging", False))),
                "charge_level": round(
                    _clamp(float(p.get("aim_power", p.get("charge_level", 0.0))), 0.0, 1.0), 5
                ),
                "boomerangs_held": held,
                "shield": shield,
                "powerups": powerups,
                "kills": int(p.get("kills", 0)),
            }
        )

    # Map Unity playerID -> slot index (0..5) for replay boomerang owner_id
    pid_to_slot = {int(p.get("id", s)): s for s, p in players_by_slot.items()}
    boomerangs_out: list[dict[str, Any]] = []
    for idx, d in enumerate(tick_msg.get("discs", tick_msg.get("boomerangs", []))):
        dpos = d.get("pos")
        dvel = d.get("vel")
        bx = (float(dpos[0]) if dpos is not None else float(d.get("x", 0.0))) * scale
        by = (float(dpos[1]) if dpos is not None else float(d.get("y", 0.0))) * scale
        bvx = (float(dvel[0]) if dvel is not None else float(d.get("vx", 0.0))) * scale
        bvy = (float(dvel[1]) if dvel is not None else float(d.get("vy", 0.0))) * scale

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
        owner_slot = pid_to_slot.get(raw_owner, raw_owner if 0 <= raw_owner < NUM_PLAYERS else 0)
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
    for idx, bk in enumerate(tick_msg.get("powerups", tick_msg.get("books", []))):
        bpos = bk.get("pos")
        kx = (float(bpos[0]) if bpos is not None else float(bk.get("x", 0.0))) * scale
        ky = (float(bpos[1]) if bpos is not None else float(bk.get("y", 0.0))) * scale
        powerups_out.append(
            {
                "id": int(bk.get("id", idx)),
                "x": round(kx, 5),
                "y": round(ky, 5),
                "kind": str(bk.get("kind", "shield")),
            }
        )

    return {
        "tick": tick,
        "zone_radius": round(zone_radius, 5),
        "players": players_out,
        "boomerangs": boomerangs_out,
        "powerups": powerups_out,
        "broken_prop_ids": list(tick_msg.get("broken_prop_ids", [])),
        "events": list(tick_msg.get("events", [])),
    }
