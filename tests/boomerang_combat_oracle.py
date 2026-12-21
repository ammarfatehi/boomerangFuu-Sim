"""Exact float32 Unity C# reference oracle for Boomerang Fu boomerang flight, combat, & world mechanics.

Transcribed line-by-line from Assembly-CSharp.dll + AssetRipper prefabs:
  - Disc.cs, Projectile.cs, Player.cs, Actor.cs, Grenade.cs, Explosion.cs, DestructableObstacle.cs
  - Disc.prefab, Player.prefab, Grenade.prefab, Explosion.prefab, Powerup.prefab

All core physics equations run in native Unity world units (wu) with numpy.float32 arithmetic
and Unity's exact Fixed Timestep DT = 0.016666f (TimeManager.asset). Convenience conversion
constants/helpers to normalized player-diameter units (pd = wu / 1.7556) are included.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Exact Unity Engine & Prefab Constants (float32)
# ---------------------------------------------------------------------------
f32 = np.float32

DT: np.float32 = f32(0.016666)  # TimeManager.asset m_FixedTimestep = 0.0166660007
PLAYER_DIAMETER_WU: np.float32 = f32(1.7556)  # 2 * 0.66 * 1.33
PLAYER_SCALE: np.float32 = f32(1.33)

# Actor / Player collider radii (world units)
PLAYER_PHYSICS_RADIUS_WU: np.float32 = f32(0.66 * 1.33)  # 0.8778 wu = 0.5000 pd
PLAYER_DAMAGE_RADIUS_WU: np.float32 = f32(0.75 * 1.33)  # 0.9975 wu = 0.5682 pd
PLAYER_PICKUP_RADIUS_WU: np.float32 = f32(1.10 * 1.33)  # 1.4630 wu = 0.8333 pd
PLAYER_SHIELD_RADIUS_WU: np.float32 = f32(1.40 * 1.33)  # 1.8620 wu = 1.0606 pd
POWERUP_RADIUS_WU: np.float32 = f32(0.666 * 1.75)  # 1.1655 wu = 0.6639 pd

# Disc / Projectile constants (Disc.prefab, Projectile.cs, Disc.cs, Player.cs)
DISC_TRIGGER_RADIUS_WU: np.float32 = f32(0.7125)  # Disc.prefab CircleCollider2D.m_Radius
DISC_CAST_RADIUS_WU: np.float32 = f32(0.5)  # Projectile.projectileColliderRadius
DISC_SPAWN_DISTANCE_WU: np.float32 = f32(0.75)  # Player.discSpawnDistance
DISC_MIN_OWNER_DIST_WU: np.float32 = f32(4.5)  # Projectile.OnEnable minDistanceFromOwner
DISC_MASS: np.float32 = f32(0.6)  # Projectile.mass
DISC_DRAG: np.float32 = f32(2.8)  # Projectile.drag
DISC_BOUNCINESS: np.float32 = f32(0.8)  # Disc.OnEnable bounciness
DISC_THROW_SPEED: np.float32 = f32(190.0)  # Projectile.throwSpeed
DISC_BASE_SPEED_LIMIT_WU: np.float32 = f32(45.0)  # Projectile.OnEnable speedLimit
DISC_BASE_THROW_DURATION: np.float32 = f32(0.45)  # Disc.StartThrow throwDuration
DISC_DROP_SPEED_WU: np.float32 = f32(10.0)  # Disc.FixedUpdate Free->Dropped threshold
DISC_RELIFT_SPEED_WU: np.float32 = f32(22.5)  # Disc.FixedUpdate Dropped->Returning threshold
DISC_INTERACTIVE_DAMP_SPEED_WU: np.float32 = f32(15.0)  # Projectile.CollisionEnter2D InteractiveObstacle threshold
DISC_DEFLECTED_DUR: np.float32 = f32(0.15)  # Projectile.wasJustDeflectedDuration

# Aim / Retrieve constants (Actor.cs, Player.cs)
AIM_START_TIME: np.float32 = f32(0.1)
AIM_DURATION: np.float32 = f32(0.9)
AIM_MAX_POWER: np.float32 = f32(1.0)
RETRIEVE_CHARGE_DURATION: np.float32 = f32(4.0)
RETRIEVE_CHARGE_MAX: np.float32 = f32(1.4)

# Combat / Grenade / Explosion constants (Grenade.prefab, Explosion.prefab, Player.cs, Actor.cs)
GRENADE_FUSE_S: np.float32 = f32(1.33)
EXPLOSIVE_RESPAWN_S: np.float32 = f32(1.75)
EXPLOSION_RADIUS_FINAL_WU: np.float32 = f32(12.0)
EXPLOSION_DURATION_S: np.float32 = f32(0.8)
EXPLOSION_FADE_DURATION_S: np.float32 = f32(0.1)
EXPLOSION_LETHAL_S: np.float32 = f32(0.7)  # explosionDuration - fadeDuration
SHIELD_BREAK_INVULN_S: np.float32 = f32(0.85)
DEFLECT_PHYSICS_FRAMES: int = 10

# Normalized (pd) radii helpers
PLAYER_PHYSICS_RADIUS_PD: np.float32 = f32(PLAYER_PHYSICS_RADIUS_WU / PLAYER_DIAMETER_WU)
PLAYER_DAMAGE_RADIUS_PD: np.float32 = f32(PLAYER_DAMAGE_RADIUS_WU / PLAYER_DIAMETER_WU)
PLAYER_PICKUP_RADIUS_PD: np.float32 = f32(PLAYER_PICKUP_RADIUS_WU / PLAYER_DIAMETER_WU)
PLAYER_SHIELD_RADIUS_PD: np.float32 = f32(PLAYER_SHIELD_RADIUS_WU / PLAYER_DIAMETER_WU)
DISC_TRIGGER_RADIUS_PD: np.float32 = f32(DISC_TRIGGER_RADIUS_WU / PLAYER_DIAMETER_WU)
DISC_CAST_RADIUS_PD: np.float32 = f32(DISC_CAST_RADIUS_WU / PLAYER_DIAMETER_WU)
DISC_SPAWN_DISTANCE_PD: np.float32 = f32(DISC_SPAWN_DISTANCE_WU / PLAYER_DIAMETER_WU)

# Raw PolygonCollider2D vertices from Player.prefab (local coordinates)
_RAW_MELEE_VERTS: Tuple[Tuple[float, float], ...] = (
    (-1.0281132, 0.65424764),
    (-0.5614553, 1.0644764),
    (0.02671758, 1.204608),
    (0.6079602, 1.0797237),
    (1.0266707, 0.70296764),
    (1.1867019, 0.19184022),
    (1.1008831, -0.08461853),
    (-1.1031315, -0.0864089),
    (-1.1599835, 0.15738079),
)

# MeleeCollider: localPos=(0, 0.24), localScale=(1.5, 1.9), parent Player localScale=1.33
# Note: Unity Player faces +Y (transform.up). Here tuple is (right_x, forward_y) in wu / pd.
MELEE_POLYGON_LOCAL_WU: Tuple[Tuple[np.float32, np.float32], ...] = tuple(
    (f32(x * 1.5 * 1.33), f32((0.24 + y * 1.9) * 1.33)) for x, y in _RAW_MELEE_VERTS
)
MELEE_POLYGON_LOCAL_PD: Tuple[Tuple[np.float32, np.float32], ...] = tuple(
    (f32(wx / PLAYER_DIAMETER_WU), f32(wy / PLAYER_DIAMETER_WU))
    for wx, wy in MELEE_POLYGON_LOCAL_WU
)

# DisarmCollider: localPos=(0, 0.19000053), localScale=(1.15, 1.15), parent Player localScale=1.33
DISARM_POLYGON_LOCAL_WU: Tuple[Tuple[np.float32, np.float32], ...] = tuple(
    (f32(x * 1.15 * 1.33), f32((0.19000053 + y * 1.15) * 1.33)) for x, y in _RAW_MELEE_VERTS
)
DISARM_POLYGON_LOCAL_PD: Tuple[Tuple[np.float32, np.float32], ...] = tuple(
    (f32(wx / PLAYER_DIAMETER_WU), f32(wy / PLAYER_DIAMETER_WU))
    for wx, wy in DISARM_POLYGON_LOCAL_WU
)


# ---------------------------------------------------------------------------
# float32 Math & Easing Helpers (Easing.cs, VectorExt.cs, UnityEngine.Mathf)
# ---------------------------------------------------------------------------
def clamp01(x: np.float32) -> np.float32:
    if x < f32(0.0):
        return f32(0.0)
    if x > f32(1.0):
        return f32(1.0)
    return f32(x)


def clamp(x: np.float32, lo: np.float32, hi: np.float32) -> np.float32:
    if x < lo:
        return f32(lo)
    if x > hi:
        return f32(hi)
    return f32(x)


def lerp(a: np.float32, b: np.float32, t: np.float32) -> np.float32:
    tc = clamp01(f32(t))
    return f32(a + f32(b - a) * tc)


def ease_in(t: np.float32) -> np.float32:
    """Easing.EaseIn: 1 - cos(pi/2 * t)."""
    return f32(f32(1.0) - f32(math.cos(float(f32(math.pi / 2.0) * f32(t)))))


def ease_out(t: np.float32) -> np.float32:
    """Easing.EaseOut: sin(pi/2 * t)."""
    return f32(math.sin(float(f32(math.pi / 2.0) * f32(t))))


def cubic_in(t: np.float32) -> np.float32:
    tt = f32(t)
    return f32(tt * tt * tt)


def cubic_out(t: np.float32) -> np.float32:
    """Easing.CubicOut: 1 + (t - 1)^3."""
    u = f32(f32(t) - f32(1.0))
    return f32(f32(1.0) + u * u * u)


def quart_out(t: np.float32) -> np.float32:
    """Easing.QuartOut: 1 - (t - 1)^4."""
    u = f32(f32(t) - f32(1.0))
    return f32(f32(1.0) - u * u * u * u)


def vec2(x: float, y: float) -> np.ndarray:
    return np.array([f32(x), f32(y)], dtype=np.float32)


def v_mag(v: np.ndarray) -> np.float32:
    return f32(math.sqrt(float(f32(v[0] * v[0] + v[1] * v[1]))))


def v_norm(v: np.ndarray) -> np.ndarray:
    m = v_mag(v)
    if m > f32(1e-5):
        return np.array([f32(v[0] / m), f32(v[1] / m)], dtype=np.float32)
    return vec2(0.0, 0.0)


def v_dot(a: np.ndarray, b: np.ndarray) -> np.float32:
    return f32(a[0] * b[0] + a[1] * b[1])


def v_clamp_mag(v: np.ndarray, max_len: np.float32) -> np.ndarray:
    sq = f32(v[0] * v[0] + v[1] * v[1])
    ml = f32(max_len)
    if sq > f32(ml * ml) and sq > f32(0.0):
        m = f32(math.sqrt(float(sq)))
        s = f32(ml / m)
        return np.array([f32(v[0] * s), f32(v[1] * s)], dtype=np.float32)
    return v.astype(np.float32, copy=True)


def v_reflect(in_dir: np.ndarray, in_normal: np.ndarray) -> np.ndarray:
    """Unity Vector2.Reflect(inDirection, inNormal) = inDirection - 2 * dot(inNormal, inDirection) * inNormal."""
    factor = f32(f32(-2.0) * v_dot(in_normal, in_dir))
    return np.array(
        [f32(factor * in_normal[0] + in_dir[0]), f32(factor * in_normal[1] + in_dir[1])],
        dtype=np.float32,
    )


def v_rotate_deg(v: np.ndarray, deg: np.float32) -> np.ndarray:
    """Quaternion.AngleAxis(deg, Vector3.forward) * v (CCW in XY)."""
    rad = float(f32(deg)) * (math.pi / 180.0)
    c = f32(math.cos(rad))
    s = f32(math.sin(rad))
    return np.array([f32(v[0] * c - v[1] * s), f32(v[0] * s + v[1] * c)], dtype=np.float32)


def v_lerp(a: np.ndarray, b: np.ndarray, t: np.float32) -> np.ndarray:
    tc = clamp01(f32(t))
    return np.array(
        [f32(a[0] + f32(b[0] - a[0]) * tc), f32(a[1] + f32(b[1] - a[1]) * tc)],
        dtype=np.float32,
    )


def add_force(amount: np.ndarray, impulse: bool = False, mass: np.float32 = f32(1.0), dt: np.float32 = DT) -> np.ndarray:
    """VectorExt.AddForce(amount, forceMode, mass)."""
    inv_m = f32(f32(1.0) / f32(mass))
    if impulse:
        return np.array([f32(amount[0] * inv_m), f32(amount[1] * inv_m)], dtype=np.float32)
    scale = f32(inv_m * f32(dt))
    return np.array([f32(amount[0] * scale), f32(amount[1] * scale)], dtype=np.float32)


def wu_to_pd(val_wu: float) -> np.float32:
    return f32(f32(val_wu) / PLAYER_DIAMETER_WU)


def pd_to_wu(val_pd: float) -> np.float32:
    return f32(f32(val_pd) * PLAYER_DIAMETER_WU)


# ---------------------------------------------------------------------------
# 2D Obstacle Geometry & Exact Unity Physics2D Sweeps (wu)
# ---------------------------------------------------------------------------
@dataclass
class OracleObstacle:
    """Static or breakable obstacle collider in world units (wu)."""

    shape_type: str  # "obb" | "circle" | "polygon"
    cx: np.float32 = f32(0.0)
    cy: np.float32 = f32(0.0)
    half_w: np.float32 = f32(0.0)
    half_h: np.float32 = f32(0.0)
    angle_rad: np.float32 = f32(0.0)
    radius: np.float32 = f32(0.0)
    vertices: Tuple[Tuple[np.float32, np.float32], ...] = ()
    is_interactive: bool = False  # Tag == "InteractiveObstacle" (includes Wobbly & Destructable)
    is_destructable: bool = False  # DestructableObstacle component
    hits_left: int = 1
    active: bool = True
    obstacle_id: int = 0


@dataclass
class CircleCastHit:
    distance: np.float32
    centroid: np.ndarray
    point: np.ndarray
    normal: np.ndarray
    obstacle_idx: int = -1


def _point_in_polygon(px: float, py: float, verts: Sequence[Tuple[float, float]]) -> bool:
    n = len(verts)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(verts[i][0]), float(verts[i][1])
        xj, yj = float(verts[j][0]), float(verts[j][1])
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _closest_pt_segment(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> Tuple[float, float]:
    abx, aby = bx - ax, by - ay
    l2 = abx * abx + aby * aby
    if l2 <= 1e-12:
        return ax, ay
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / l2))
    return ax + abx * t, ay + aby * t


def circle_overlaps_obstacle(pos: np.ndarray, radius: np.float32, obs: OracleObstacle) -> bool:
    px, py, r = float(pos[0]), float(pos[1]), float(radius)
    if obs.shape_type == "circle":
        dx, dy = px - float(obs.cx), py - float(obs.cy)
        rr = r + float(obs.radius)
        return dx * dx + dy * dy < rr * rr
    if obs.shape_type == "obb":
        c, s = math.cos(float(obs.angle_rad)), math.sin(float(obs.angle_rad))
        dx, dy = px - float(obs.cx), py - float(obs.cy)
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        cx = max(-float(obs.half_w), min(float(obs.half_w), lx))
        cy = max(-float(obs.half_h), min(float(obs.half_h), ly))
        return (lx - cx) ** 2 + (ly - cy) ** 2 < r * r
    if obs.shape_type == "polygon":
        if _point_in_polygon(px, py, obs.vertices):
            return True
        n = len(obs.vertices)
        for i in range(n):
            ax, ay = float(obs.vertices[i][0]), float(obs.vertices[i][1])
            bx, by = float(obs.vertices[(i + 1) % n][0]), float(obs.vertices[(i + 1) % n][1])
            qx, qy = _closest_pt_segment(px, py, ax, ay, bx, by)
            if (px - qx) ** 2 + (py - qy) ** 2 < r * r:
                return True
        return False
    return False


def _ray_vs_circle(ox: float, oy: float, dx: float, dy: float, max_d: float, cx: float, cy: float, r: float) -> Optional[float]:
    fx, fy = ox - cx, oy - cy
    c = fx * fx + fy * fy - r * r
    if c <= 0.0:
        return None  # starts inside (queriesStartInColliders = false)
    b = fx * dx + fy * dy
    if b > 0.0:
        return None
    disc = b * b - c
    if disc < 0.0:
        return None
    t = -b - math.sqrt(disc)
    if 0.0 <= t <= max_d:
        return t
    return None


def _ray_vs_segment(
    ox: float, oy: float, dx: float, dy: float, max_d: float,
    ax: float, ay: float, bx: float, by: float
) -> Optional[float]:
    ex, ey = bx - ax, by - ay
    denom = dx * ey - dy * ex
    if abs(denom) < 1e-10:
        return None
    qpx, qpy = ax - ox, ay - oy
    t = (qpx * ey - qpy * ex) / denom
    u = (qpx * dy - qpy * dx) / denom
    if 0.0 <= t <= max_d and 0.0 <= u <= 1.0:
        return t
    return None


def _circle_cast_polygon_verts(
    origin: np.ndarray,
    radius: float,
    direction: np.ndarray,
    max_dist: float,
    verts: Sequence[Tuple[float, float]],
) -> Optional[Tuple[float, Tuple[float, float], Tuple[float, float]]]:
    """Exact swept circle vs polygon (edges offset by radius + vertex circles).

    Returns (t, hit_point, normal) or None. Assumes circle does not start overlapping.
    """
    ox, oy = float(origin[0]), float(origin[1])
    dx, dy = float(direction[0]), float(direction[1])
    n = len(verts)
    if n < 3:
        return None

    # Compute signed area to orient outward normals consistently
    area2 = 0.0
    for i in range(n):
        x1, y1 = float(verts[i][0]), float(verts[i][1])
        x2, y2 = float(verts[(i + 1) % n][0]), float(verts[(i + 1) % n][1])
        area2 += x1 * y2 - x2 * y1
    ccw = area2 >= 0.0

    best_t = max_dist + 1.0
    best_pt = (0.0, 0.0)
    best_n = (0.0, 0.0)

    for i in range(n):
        ax, ay = float(verts[i][0]), float(verts[i][1])
        bx, by = float(verts[(i + 1) % n][0]), float(verts[(i + 1) % n][1])
        ex, ey = bx - ax, by - ay
        elen = math.hypot(ex, ey)
        if elen > 1e-9:
            # Outward normal
            if ccw:
                nx, ny = ey / elen, -ex / elen
            else:
                nx, ny = -ey / elen, ex / elen
            # Only hit front-facing edge
            if dx * nx + dy * ny < -1e-9:
                # Offset segment outward by radius
                t = _ray_vs_segment(
                    ox, oy, dx, dy, min(max_dist, best_t),
                    ax + nx * radius, ay + ny * radius,
                    bx + nx * radius, by + ny * radius,
                )
                if t is not None and t < best_t:
                    best_t = t
                    cx, cy = ox + dx * t, oy + dy * t
                    best_pt = (cx - nx * radius, cy - ny * radius)
                    best_n = (nx, ny)
        # Vertex circle of radius `radius`
        tv = _ray_vs_circle(ox, oy, dx, dy, min(max_dist, best_t), ax, ay, radius)
        if tv is not None and tv < best_t:
            cx, cy = ox + dx * tv, oy + dy * tv
            vnx, vny = cx - ax, cy - ay
            vl = math.hypot(vnx, vny)
            if vl > 1e-9:
                best_t = tv
                best_pt = (ax, ay)
                best_n = (vnx / vl, vny / vl)

    if best_t <= max_dist:
        return best_t, best_pt, best_n
    return None


def circle_cast_obstacles(
    origin: np.ndarray,
    radius: np.float32,
    direction: np.ndarray,
    max_dist: np.float32,
    obstacles: Sequence[OracleObstacle],
) -> Optional[CircleCastHit]:
    """Unity Physics2D.CircleCast with queriesStartInColliders = false."""
    d_norm = v_norm(direction)
    if v_mag(d_norm) < f32(1e-5) or max_dist <= f32(0.0):
        return None

    ox, oy = float(origin[0]), float(origin[1])
    dx, dy = float(d_norm[0]), float(d_norm[1])
    r = float(radius)
    md = float(max_dist)

    best: Optional[CircleCastHit] = None
    best_t = md + 1.0

    for idx, obs in enumerate(obstacles):
        if not obs.active:
            continue
        # Physics2DSettings.m_QueriesStartInColliders = false
        if circle_overlaps_obstacle(origin, radius, obs):
            continue

        if obs.shape_type == "circle":
            t = _ray_vs_circle(ox, oy, dx, dy, min(md, best_t), float(obs.cx), float(obs.cy), r + float(obs.radius))
            if t is not None and t < best_t:
                best_t = t
                cx, cy = ox + dx * t, oy + dy * t
                nx, ny = cx - float(obs.cx), cy - float(obs.cy)
                nl = math.hypot(nx, ny)
                nx, ny = (nx / nl, ny / nl) if nl > 1e-9 else (1.0, 0.0)
                pt = vec2(float(obs.cx) + nx * float(obs.radius), float(obs.cy) + ny * float(obs.radius))
                best = CircleCastHit(f32(t), vec2(cx, cy), pt, vec2(nx, ny), idx)
        elif obs.shape_type == "obb":
            c, s = math.cos(float(obs.angle_rad)), math.sin(float(obs.angle_rad))
            hw, hh = float(obs.half_w), float(obs.half_h)
            ocx, ocy = float(obs.cx), float(obs.cy)
            local_corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
            world_verts = [(ocx + lx * c - ly * s, ocy + lx * s + ly * c) for lx, ly in local_corners]
            res = _circle_cast_polygon_verts(origin, r, d_norm, min(md, best_t), world_verts)
            if res is not None and res[0] < best_t:
                t, pt, nrm = res
                best_t = t
                best = CircleCastHit(f32(t), vec2(ox + dx * t, oy + dy * t), vec2(pt[0], pt[1]), vec2(nrm[0], nrm[1]), idx)
        elif obs.shape_type == "polygon":
            res = _circle_cast_polygon_verts(origin, r, d_norm, min(md, best_t), obs.vertices)
            if res is not None and res[0] < best_t:
                t, pt, nrm = res
                best_t = t
                best = CircleCastHit(f32(t), vec2(ox + dx * t, oy + dy * t), vec2(pt[0], pt[1]), vec2(nrm[0], nrm[1]), idx)

    return best


def raycast_obstacles(
    origin: np.ndarray,
    direction: np.ndarray,
    max_dist: np.float32,
    obstacles: Sequence[OracleObstacle],
) -> Optional[CircleCastHit]:
    """Unity Physics2D.Raycast(origin, dir, dist, obstacleLayer) with queriesStartInColliders=false."""
    return circle_cast_obstacles(origin, f32(0.0), direction, max_dist, obstacles)


def point_in_any_obstacle(pos: np.ndarray, obstacles: Sequence[OracleObstacle]) -> bool:
    for obs in obstacles:
        if obs.active and circle_overlaps_obstacle(pos, f32(1e-6), obs):
            return True
    return False


# ---------------------------------------------------------------------------
# Core Data Structures (Player, Disc, Explosion, Powerup)
# ---------------------------------------------------------------------------
class DiscMovement(Enum):
    Throwing = 0
    Returning = 1
    Free = 2
    Dropped = 3
    Squished = 4
    Controlled = 5


@dataclass
class OraclePlayer:
    player_id: int
    pos: np.ndarray  # wu
    vel: np.ndarray = field(default_factory=lambda: vec2(0.0, 0.0))  # wu/s
    vel_stored: np.ndarray = field(default_factory=lambda: vec2(0.0, 0.0))
    facing_rad: np.float32 = f32(0.0)  # 0 = +X, pi/2 = +Y (sim_core convention); transform.up = (cos, sin)
    alive: bool = True
    is_dashing: bool = False
    is_invulnerable: bool = False
    is_shielded: bool = False
    is_attacking: bool = False
    is_disarming: bool = False
    is_aiming: bool = False
    is_lunging: bool = False
    is_stunned: bool = False
    can_walk: bool = True
    has_discs: int = 1
    pending_discs: int = 0
    attacks_left: int = 1
    disarms_left: int = 1
    aim_timer: np.float32 = f32(0.0)
    aim_power: np.float32 = f32(0.0)
    retrieve_charge: np.float32 = f32(0.0)
    last_input_move: np.ndarray = field(default_factory=lambda: vec2(1.0, 0.0))
    rotation_queue: List[np.ndarray] = field(default_factory=list)  # max len 10
    melee_timer: np.float32 = f32(0.0)
    attack_cooldown_timer: np.float32 = f32(0.0)
    lunge_timer: np.float32 = f32(0.0)
    lunge_cooldown_timer: np.float32 = f32(0.0)
    is_cooling_attack: bool = False
    invuln_timer: np.float32 = f32(0.0)
    # Pushback / Stun state (Actor.StartPushback)
    push_dir: np.ndarray = field(default_factory=lambda: vec2(0.0, 0.0))
    push_strength: np.float32 = f32(0.0)
    push_timer: np.float32 = f32(0.0)
    push_duration: np.float32 = f32(0.0)
    stun_timer: np.float32 = f32(0.0)
    push_stun_duration: np.float32 = f32(0.0)
    slide_factor: np.float32 = f32(1.0)
    time_scaler: np.float32 = f32(1.0)
    # Per-collider deflect immunity: collider_key -> remaining physics frames
    deflected_colliders: dict = field(default_factory=dict)
    # Powerups (FIFO stack, max 3)
    powerup_history: List[str] = field(default_factory=list)
    active_powerups: set = field(default_factory=set)

    @property
    def forward(self) -> np.ndarray:
        return vec2(math.cos(float(self.facing_rad)), math.sin(float(self.facing_rad)))


@dataclass
class OracleDisc:
    disc_id: int
    owner_id: Optional[int]
    pos: np.ndarray  # wu
    vel: np.ndarray = field(default_factory=lambda: vec2(0.0, 0.0))  # wu/s
    vel_stored: np.ndarray = field(default_factory=lambda: vec2(0.0, 0.0))
    movement: DiscMovement = DiscMovement.Throwing
    throw_direction: np.ndarray = field(default_factory=lambda: vec2(1.0, 0.0))
    throw_timer: np.float32 = f32(0.0)
    throw_duration: np.float32 = DISC_BASE_THROW_DURATION
    throw_strength: np.float32 = DISC_THROW_SPEED
    return_timer: np.float32 = f32(0.0)
    return_direction: np.ndarray = field(default_factory=lambda: vec2(0.0, 0.0))
    return_strength: np.float32 = DISC_THROW_SPEED
    free_direction: np.ndarray = field(default_factory=lambda: vec2(0.0, 0.0))
    free_strength: np.float32 = f32(0.0)
    speed_limit: np.float32 = DISC_BASE_SPEED_LIMIT_WU
    bounciness: np.float32 = DISC_BOUNCINESS
    aim_power: np.float32 = f32(0.0)
    spin_angle_deg: np.float32 = f32(0.0)
    spin_timer: np.float32 = f32(0.0)
    spin_duration: np.float32 = f32(0.9)
    is_spinning: bool = True
    can_return: bool = True
    can_home: bool = True
    homing_radius: np.float32 = f32(7.0)
    can_collide_with_owner: bool = False
    can_be_picked_up: bool = True
    projectile_started_dropped: bool = False
    was_just_deflected: bool = False
    was_just_deflected_timer: np.float32 = f32(0.0)
    is_explosive: bool = False
    fuse_timer: np.float32 = GRENADE_FUSE_S
    time_scaler: np.float32 = f32(1.0)
    active: bool = True
    bounces: int = 0


@dataclass
class OraclePowerupBook:
    book_id: int
    pos: np.ndarray  # wu
    kind: str = "shield"
    active: bool = True


@dataclass
class OracleExplosion:
    pos: np.ndarray  # wu
    owner_id: Optional[int]
    elapsed: np.float32 = f32(0.0)
    duration: np.float32 = EXPLOSION_DURATION_S
    fade_duration: np.float32 = EXPLOSION_FADE_DURATION_S
    target_radius: np.float32 = EXPLOSION_RADIUS_FINAL_WU
    current_radius: np.float32 = f32(0.1)
    active: bool = True


# ---------------------------------------------------------------------------
# 1. Throw Charge, Flick Spin, Spawn, & Double StartThrow()
# ---------------------------------------------------------------------------
def compute_aim_power(aim_timer: np.float32) -> np.float32:
    """Actor.Aim() lines 2509-2518."""
    at = f32(aim_timer)
    if at < AIM_START_TIME:
        return f32(0.0)
    t = clamp01(f32(f32(at - AIM_START_TIME) / AIM_DURATION))
    return clamp01(lerp(f32(0.0), AIM_MAX_POWER, ease_in(t)))


def update_aim_rotation_queue(player: OraclePlayer) -> None:
    """Player.FixedUpdate() lines 1139-1146: unconditional enqueue when aimTimer > 0.05s."""
    if player.aim_timer > f32(AIM_START_TIME * f32(0.5)):
        if len(player.rotation_queue) >= 10:
            player.rotation_queue.pop(0)
        player.rotation_queue.append(v_norm(player.last_input_move))


def compute_flick_spin_deg(last_input_move: np.ndarray, oldest_queue_dir: Optional[np.ndarray]) -> np.float32:
    """Player.ThrowDisc() lines 1678-1688: Cross(lastInputMove.normalized, rotationQueue.Peek()).z."""
    if oldest_queue_dir is None:
        return f32(0.0)
    a = v_norm(last_input_move)
    b = v_norm(oldest_queue_dir)
    if v_mag(a) < f32(1e-5) or v_mag(b) < f32(1e-5):
        return f32(0.0)
    dot = clamp(v_dot(a, b), f32(-1.0), f32(1.0))
    angle_deg = f32(math.degrees(math.acos(float(dot))))
    # Unity Vector3.Cross(a, b).z = a.x * b.y - a.y * b.x
    cross_z = f32(a[0] * b[1] - a[1] * b[0])
    if cross_z < f32(0.0):
        angle_deg = f32(-angle_deg)
    return clamp(angle_deg, f32(-90.0), f32(90.0))


def compute_throw_spawn(
    player: OraclePlayer,
    obstacles: Sequence[OracleObstacle],
) -> Tuple[np.ndarray, np.ndarray]:
    """Player.ThrowDisc() lines 1663-1675: spawn pos (wu) + throwDirection."""
    up = player.forward
    spawn_pos = np.array(
        [f32(player.pos[0] + up[0] * DISC_SPAWN_DISTANCE_WU), f32(player.pos[1] + up[1] * DISC_SPAWN_DISTANCE_WU)],
        dtype=np.float32,
    )
    cast_origin = np.array(
        [f32(player.pos[0] - up[0] * f32(0.1)), f32(player.pos[1] - up[1] * f32(0.1))],
        dtype=np.float32,
    )
    hit = circle_cast_obstacles(
        cast_origin,
        DISC_TRIGGER_RADIUS_WU,
        up,
        f32(DISC_SPAWN_DISTANCE_WU * f32(2.0)),
        obstacles,
    )
    if hit is not None:
        to_pt = v_norm(hit.point - player.pos)
        spawn_pos = np.array(
            [f32(hit.centroid[0] - to_pt[0] * f32(0.1)), f32(hit.centroid[1] - to_pt[1] * f32(0.1))],
            dtype=np.float32,
        )

    if player.can_walk and v_mag(player.last_input_move) > f32(0.0):
        throw_dir = v_norm(player.last_input_move)
    else:
        throw_dir = up
    return spawn_pos, throw_dir


def start_throw_single(
    disc: OracleDisc,
    owner: Optional[OraclePlayer],
    reset: bool = False,
    inherit_owner_velocity: bool = False,
    keyboard: bool = False,
) -> None:
    """Single call to Disc.StartThrow(reset, inheritOwnerVelocity) (Disc.cs:869-914)."""
    disc.movement = DiscMovement.Throwing
    disc.throw_timer = f32(0.0)
    disc.throw_strength = f32(DISC_THROW_SPEED * f32(f32(1.0) + disc.aim_power))
    disc.homing_radius = f32(11.0 if keyboard else 7.0)
    disc.throw_duration = DISC_BASE_THROW_DURATION
    if not reset:
        disc.speed_limit = f32(disc.speed_limit + f32(disc.speed_limit * disc.aim_power * f32(0.5)))
        disc.throw_duration = f32(disc.throw_duration - f32(disc.aim_power * f32(0.15)))
        disc.homing_radius = f32(disc.homing_radius + f32(disc.homing_radius * disc.aim_power))
    disc.spin_duration = f32(disc.throw_duration * f32(2.0))
    vel = add_force(disc.throw_direction * disc.throw_strength, impulse=False, mass=DISC_MASS)
    vel = np.array([f32(vel[0] * f32(9.0) * disc.time_scaler), f32(vel[1] * f32(9.0) * disc.time_scaler)], dtype=np.float32)
    disc.vel = vel
    disc.vel_stored = vel.copy()
    if inherit_owner_velocity and owner is not None:
        disc.vel = np.array([f32(disc.vel[0] + owner.vel[0]), f32(disc.vel[1] + owner.vel[1])], dtype=np.float32)


def spawn_thrown_disc(
    disc_id: int,
    owner: OraclePlayer,
    obstacles: Sequence[OracleObstacle],
    homing_enabled: bool = True,
    keyboard: bool = False,
) -> Optional[OracleDisc]:
    """Full Player.ThrowDisc() + Disc.OnEnable() + Disc.Init() (including DOUBLE StartThrow!)."""
    if owner.attacks_left <= 0 or owner.is_stunned or owner.has_discs <= 0 or owner.retrieve_charge != f32(0.0):
        return None

    owner.attacks_left -= 1
    spawn_pos, throw_dir = compute_throw_spawn(owner, obstacles)
    oldest = owner.rotation_queue[0] if owner.rotation_queue else None
    spin_deg = compute_flick_spin_deg(owner.last_input_move, oldest)
    is_explosive = "explosive" in owner.active_powerups

    disc = OracleDisc(
        disc_id=disc_id,
        owner_id=owner.player_id,
        pos=spawn_pos,
        throw_direction=throw_dir,
        aim_power=owner.aim_power,
        spin_angle_deg=spin_deg,
        is_explosive=is_explosive,
        time_scaler=owner.time_scaler,
    )
    # Disc.OnEnable() -> Projectile.OnEnable()
    disc.speed_limit = DISC_BASE_SPEED_LIMIT_WU
    disc.bounciness = DISC_BOUNCINESS
    disc.return_strength = DISC_THROW_SPEED
    disc.can_return = not is_explosive
    disc.can_be_picked_up = not is_explosive
    disc.can_collide_with_owner = False
    disc.can_home = homing_enabled
    disc.is_spinning = True
    disc.spin_timer = f32(0.0)

    # Disc.Init() line 244: base.Init(false) -> virtual StartThrow(reset=False, inheritOwnerVelocity=False)
    start_throw_single(disc, owner, reset=False, inherit_owner_velocity=False, keyboard=keyboard)
    # Disc.Init() line 304: StartThrow(reset=False, inheritOwnerVelocity=True) -> SQUARES (1 + 0.5*aimPower)!
    start_throw_single(disc, owner, reset=False, inherit_owner_velocity=True, keyboard=keyboard)

    owner.has_discs -= 1
    return disc


# ---------------------------------------------------------------------------
# 2. Retrieve Charge Step (Player.Aim lines 1829-1848)
# ---------------------------------------------------------------------------
def step_retrieve_charge(player: OraclePlayer, holding_throw: bool, has_thrown_discs: bool, dt: np.float32 = DT) -> None:
    """Exact Player.Aim() retrieveCharge ramp: starts at 0, +dt/4.0 up to 1.4."""
    if (
        holding_throw
        and player.aim_timer == f32(0.0)
        and not player.is_dashing
        and not player.is_lunging
        and has_thrown_discs
        and (player.has_discs + player.pending_discs < 2)
    ):
        if float(player.retrieve_charge) < 1.4:
            player.retrieve_charge = f32(
                player.retrieve_charge + f32(dt / RETRIEVE_CHARGE_DURATION) * player.time_scaler
            )
    else:
        player.retrieve_charge = f32(0.0)


# ---------------------------------------------------------------------------
# 3. Disc Free-Flight, Return, Spin, Homing, Retrieve, Freeform, & Bounces
# ---------------------------------------------------------------------------
def start_freeform(disc: OracleDisc, speed_boost: np.float32 = f32(0.0), stay_dropped: bool = False) -> None:
    """Projectile.StartFreeform() lines 387-399."""
    disc.free_direction = v_norm(disc.vel)
    disc.free_strength = f32(v_mag(disc.vel) * disc.bounciness)
    if not stay_dropped:
        disc.movement = DiscMovement.Free
    if speed_boost > f32(0.0):
        imp = add_force(disc.free_direction * f32(speed_boost), impulse=True, mass=DISC_MASS)
        disc.vel = np.array(
            [f32(disc.vel[0] + imp[0] * disc.time_scaler), f32(disc.vel[1] + imp[1] * disc.time_scaler)],
            dtype=np.float32,
        )


def _calculate_freeform(disc: OracleDisc) -> np.ndarray:
    """Projectile.CalculateFreeform() lines 401-405."""
    disc.free_strength = lerp(disc.free_strength, f32(0.0), f32(DT * f32(20.0)))
    return v_norm(disc.vel) * disc.free_strength


def _to_owner_3d(disc: OracleDisc, owner: OraclePlayer) -> np.ndarray:
    """(owner - disc).normalized on the Vector3 positions, z dropped: the disc flies 0.5 wu below
    the player (z -0.75 vs -0.25), so the 2D part is shorter than 1 (Disc.cs:1016, 1034)."""
    d = owner.pos - disc.pos
    n = math.sqrt(float(d[0]) ** 2 + float(d[1]) ** 2 + 0.25)
    return np.array([f32(d[0] / n), f32(d[1] / n)], dtype=np.float32)


def _calculate_return(disc: OracleDisc, owner: OraclePlayer) -> np.ndarray:
    """Disc.CalculateReturn() lines 1014-1030: evaluates EaseIn BEFORE incrementing returnTimer!"""
    to_owner = _to_owner_3d(disc, owner)
    disc.return_direction = v_lerp(v_norm(disc.vel), to_owner, f32(DT * f32(60.0)))
    if disc.return_timer < disc.throw_duration:
        num = lerp(f32(0.0), disc.return_strength, ease_in(f32(disc.return_timer / disc.throw_duration)))
        disc.return_timer = f32(disc.return_timer + f32(DT * disc.time_scaler))
    else:
        disc.return_timer = disc.throw_duration
        num = DISC_THROW_SPEED
    return disc.return_direction * num


def _calculate_retrieve(disc: OracleDisc, owner: OraclePlayer) -> np.ndarray:
    """Disc.CalculateRetrieve() lines 1032-1042."""
    to_owner = _to_owner_3d(disc, owner)
    disc.return_direction = v_lerp(v_norm(disc.vel), to_owner, f32(DT * f32(60.0)))
    num = clamp01(f32(quart_out(owner.retrieve_charge) - f32(0.2)))
    return disc.return_direction * f32(disc.return_strength * num)


def _apply_homing(
    disc: OracleDisc,
    players: Sequence[OraclePlayer],
    obstacles: Sequence[OracleObstacle],
) -> None:
    """Disc.ApplyHoming() lines 942-979."""
    if not disc.can_home:
        return
    best_dist = float(disc.homing_radius)
    target: Optional[OraclePlayer] = None
    vel_dir = v_norm(disc.vel)
    for p in players:
        if not p.alive or p.player_id == disc.owner_id or p.is_dashing:
            continue
        diff = p.pos - disc.pos
        dist = float(v_mag(diff))
        if dist < best_dist and dist > 1e-5:
            if float(v_dot(v_norm(diff), vel_dir)) > 0.75:
                best_dist = dist
                target = p
    if target is None:
        return
    lhs = target.pos - disc.pos
    lhs_mag = v_mag(lhs)
    if lhs_mag <= disc.homing_radius and lhs_mag > f32(1e-5):
        lhs_dir = v_norm(lhs)
        num2 = v_dot(lhs, disc.throw_direction)
        if num2 < f32(0.75):
            scale = f32(f32(0.75) + clamp(f32(disc.aim_power * f32(0.8)), f32(0.0), f32(1.0)) * f32(0.25))
            lhs = lhs_dir * f32(lhs_mag * scale)
            lhs_mag = v_mag(lhs)
        if raycast_obstacles(disc.pos, lhs_dir, lhs_mag, obstacles) is None:
            cur_mag = v_mag(disc.vel)
            force_mag = f32(DISC_THROW_SPEED * f32(1.25) + DISC_THROW_SPEED * disc.aim_power * f32(3.0))
            dv = add_force(lhs_dir * force_mag, impulse=False, mass=DISC_MASS)
            disc.vel = np.array(
                [f32(disc.vel[0] + dv[0] * disc.time_scaler), f32(disc.vel[1] + dv[1] * disc.time_scaler)],
                dtype=np.float32,
            )
            disc.vel = v_clamp_mag(disc.vel, cur_mag)


def _apply_spin(disc: OracleDisc) -> None:
    """Disc.ApplySpin() lines 981-1005."""
    disc.spin_timer = f32(disc.spin_timer + f32(DT * disc.time_scaler))
    switch_t = f32(disc.throw_duration * f32(1.2))
    mag_force = f32(DISC_THROW_SPEED * f32(abs(float(disc.spin_angle_deg)) / 90.0))
    cur_mag = v_mag(disc.vel)
    sign = f32(1.0) if disc.spin_angle_deg >= f32(0.0) else f32(-1.0)
    if disc.spin_timer <= switch_t:
        perp = v_rotate_deg(v_norm(disc.throw_direction), f32(sign * f32(-90.0)))
    else:
        perp = v_rotate_deg(v_norm(disc.return_direction), f32(sign * f32(90.0)))
    vec = perp * mag_force
    if disc.spin_timer < switch_t:
        ramp = cubic_out(f32(disc.spin_timer / switch_t))
        dv = add_force(vec * ramp, impulse=False, mass=DISC_MASS)
    else:
        dv = add_force(vec, impulse=False, mass=DISC_MASS)
    disc.vel = np.array(
        [f32(disc.vel[0] + dv[0] * disc.time_scaler), f32(disc.vel[1] + dv[1] * disc.time_scaler)],
        dtype=np.float32,
    )
    disc.vel = v_clamp_mag(disc.vel, cur_mag)


def _disc_bounce(
    disc: OracleDisc,
    owner: Optional[OraclePlayer],
    collision_vel: np.ndarray,
    normal: np.ndarray,
    collided_with_obstacle: bool,
) -> None:
    """Disc.Bounce() -> Projectile.Bounce() (Projectile.cs:407-422, Disc.cs:1136-1152)."""
    cv = collision_vel.astype(np.float32, copy=True)
    min_floor = f32(disc.speed_limit * f32(0.05))
    if v_mag(cv) < min_floor:
        cv = v_norm(cv) * min_floor
    refl = v_reflect(cv, normal)
    disc.vel = np.array([f32(refl[0] * disc.bounciness), f32(refl[1] * disc.bounciness)], dtype=np.float32)
    if disc.movement == DiscMovement.Throwing:
        if disc.throw_timer > f32(disc.throw_duration * f32(0.1)):
            disc.throw_timer = f32(disc.throw_timer - f32(0.01))
        disc.throw_direction = v_norm(disc.vel)
    if disc.movement == DiscMovement.Returning and v_dot(disc.return_direction, v_norm(cv)) > f32(0.01):
        start_freeform(disc)
    disc.is_spinning = False
    if owner is not None and owner.retrieve_charge > f32(0.0):
        mult = f32(0.33) if disc.movement == DiscMovement.Dropped else f32(0.66)
        force = disc.return_direction * f32(disc.return_strength * quart_out(owner.retrieve_charge) * mult)
        dv = add_force(force, impulse=False, mass=DISC_MASS)
        disc.vel = np.array(
            [f32(disc.vel[0] - dv[0] * disc.time_scaler), f32(disc.vel[1] - dv[1] * disc.time_scaler)],
            dtype=np.float32,
        )
    disc.bounces += 1


def step_disc_fixed_update(
    disc: OracleDisc,
    players: Sequence[OraclePlayer],
    other_discs: Sequence[OracleDisc],
    obstacles: Sequence[OracleObstacle],
    books: Sequence[OraclePowerupBook] = (),
    homing_enabled: bool = True,
) -> List[str]:
    """Exact single 60Hz tick of Disc.FixedUpdate() + Projectile.FixedUpdate() + MoveProjectile().

    Returns a list of event tags fired during this tick (e.g. "wall_bounce", "prop_break", "disc_clash").
    """
    events: List[str] = []
    if not disc.active:
        return events

    owner: Optional[OraclePlayer] = None
    if disc.owner_id is not None:
        for p in players:
            if p.player_id == disc.owner_id:
                owner = p
                break

    # Update wasJustDeflectedTimer (normally in Update() with deltaTime)
    if disc.was_just_deflected:
        if disc.was_just_deflected_timer > f32(0.0):
            disc.was_just_deflected_timer = f32(disc.was_just_deflected_timer - DT)
        else:
            disc.was_just_deflected = False
            disc.was_just_deflected_timer = f32(0.0)

    # Owner dead -> Returning transitions to Free (Disc.Update lines 327-331)
    if disc.movement == DiscMovement.Returning and owner is not None and not owner.alive:
        start_freeform(disc, speed_boost=f32(-10.0))

    # --- Disc.FixedUpdate() switch (lines 574-682) ---
    if disc.movement == DiscMovement.Throwing:
        if homing_enabled:
            _apply_homing(disc, players, obstacles)
    elif disc.movement == DiscMovement.Returning:
        if owner is not None:
            dv = add_force(_calculate_return(disc, owner), impulse=False, mass=DISC_MASS)
            disc.vel = np.array(
                [f32(disc.vel[0] + dv[0] * disc.time_scaler), f32(disc.vel[1] + dv[1] * disc.time_scaler)],
                dtype=np.float32,
            )
    elif disc.movement == DiscMovement.Free:
        # FIRST CalculateFreeform() call (Disc.cs:587)
        dv = add_force(_calculate_freeform(disc), impulse=False, mass=DISC_MASS)
        disc.vel = np.array(
            [f32(disc.vel[0] + dv[0] * disc.time_scaler), f32(disc.vel[1] + dv[1] * disc.time_scaler)],
            dtype=np.float32,
        )
        if v_mag(disc.vel) < f32(DISC_DROP_SPEED_WU * disc.time_scaler):
            disc.aim_power = f32(0.0)
            disc.movement = DiscMovement.Dropped
            disc.can_collide_with_owner = True
            events.append("dropped")
    elif disc.movement == DiscMovement.Dropped:
        # Relift checks velocityStored (previous tick!) > 22.5 wu/s (Disc.cs:638)
        if owner is not None and v_mag(disc.vel_stored) > DISC_RELIFT_SPEED_WU and owner.retrieve_charge > f32(0.1):
            disc.movement = DiscMovement.Returning
            events.append("relift")

    # Disc.cs:684 ApplySpin BEFORE base.FixedUpdate() (CalculateThrow)
    if disc.is_spinning:
        _apply_spin(disc)

    # Disc.cs:688 CalculateRetrieve applies in ALL non-Squished states (including Throwing & Returning!)
    if (
        disc.movement != DiscMovement.Squished
        and owner is not None
        and owner.alive
        and owner.retrieve_charge > f32(0.0)
        and disc.movement != DiscMovement.Controlled
        and not disc.was_just_deflected
    ):
        dv = add_force(_calculate_retrieve(disc, owner), impulse=False, mass=DISC_MASS)
        disc.vel = np.array(
            [f32(disc.vel[0] + dv[0] * disc.time_scaler), f32(disc.vel[1] + dv[1] * disc.time_scaler)],
            dtype=np.float32,
        )

    # --- base.FixedUpdate() -> Projectile.FixedUpdate() (lines 170-196) ---
    if disc.movement == DiscMovement.Throwing:
        if disc.throw_timer < disc.throw_duration:
            disc.throw_timer = f32(disc.throw_timer + DT)
            num = lerp(disc.throw_strength, f32(0.0), ease_in(f32(disc.throw_timer / disc.throw_duration)))
            dv = add_force(disc.throw_direction * num, impulse=False, mass=DISC_MASS)
            disc.vel = np.array(
                [f32(disc.vel[0] + dv[0] * disc.time_scaler), f32(disc.vel[1] + dv[1] * disc.time_scaler)],
                dtype=np.float32,
            )
        else:
            # Disc.EndThrow() lines 916-940
            if disc.is_explosive:
                start_freeform(disc)
            elif disc.can_return:
                disc.can_collide_with_owner = True
                disc.movement = DiscMovement.Returning
                disc.return_timer = f32(0.0)
                events.append("start_return")
            else:
                disc.free_direction = v_norm(disc.vel)
                disc.free_strength = f32(v_mag(disc.vel) * f32(0.1))
                start_freeform(disc)
            disc.throw_timer = disc.throw_duration
            disc.throw_strength = f32(0.0)
    elif disc.movement == DiscMovement.Free:
        # SECOND CalculateFreeform() call in the same tick! (Projectile.cs:176)
        dv = add_force(_calculate_freeform(disc), impulse=False, mass=DISC_MASS)
        disc.vel = np.array([f32(disc.vel[0] + dv[0]), f32(disc.vel[1] + dv[1])], dtype=np.float32)
        if v_mag(disc.vel) < DISC_DROP_SPEED_WU:
            disc.movement = DiscMovement.Dropped
            disc.can_collide_with_owner = True
            events.append("dropped")

    # --- Projectile.MoveProjectile() (lines 199-218) ---
    if v_mag(disc.vel) > f32(0.0):
        drag_mult = clamp01(f32(f32(1.0) - DISC_DRAG * DT * clamp(disc.time_scaler, f32(1.0), f32(2.0))))
        disc.vel = np.array([f32(disc.vel[0] * drag_mult), f32(disc.vel[1] * drag_mult)], dtype=np.float32)
    if v_mag(disc.vel) > disc.speed_limit:
        disc.vel = v_clamp_mag(disc.vel, disc.speed_limit)

    vel_in = disc.vel.copy()
    move_amount = vel_in.copy()

    # Wall CircleCast (Projectile.cs:227-248)
    vel_mag = v_mag(vel_in)
    if vel_mag > f32(1e-5):
        vel_dir = v_norm(vel_in)
        hit = circle_cast_obstacles(disc.pos, DISC_CAST_RADIUS_WU, vel_dir, f32(vel_mag * DT), obstacles)
        if hit is not None:
            obs = obstacles[hit.obstacle_idx]
            collision_vel = disc.vel.copy()
            # Disc.CollisionEnter2D:1156 breaks DestructableObstacle at ANY speed when != Dropped!
            if obs.is_interactive and disc.movement != DiscMovement.Dropped:
                if obs.is_destructable:
                    obs.hits_left -= 1
                    if obs.hits_left == 0:
                        obs.active = False
                        events.append("prop_break")
            # Projectile.CollisionEnter2D:479-488 extra 0.8x dampening on InteractiveObstacle at vel > 15 wu/s!
            if obs.is_interactive and disc.movement != DiscMovement.Dropped and v_mag(disc.vel) > DISC_INTERACTIVE_DAMP_SPEED_WU:
                collision_vel = np.array([f32(collision_vel[0] * f32(0.8)), f32(collision_vel[1] * f32(0.8))], dtype=np.float32)
            if not disc.can_collide_with_owner and not disc.is_explosive and not disc.projectile_started_dropped:
                disc.can_collide_with_owner = True
            _disc_bounce(disc, owner, collision_vel, hit.normal, collided_with_obstacle=True)
            events.append("wall_bounce")
            # Projectile.cs:242: moveAmount is a displacement (centroid - pos), later scaled by DT on line 216!
            move_amount = np.array(
                [
                    f32(hit.centroid[0] - disc.pos[0] - vel_dir[0] * f32(0.001)),
                    f32(hit.centroid[1] - disc.pos[1] - vel_dir[1] * f32(0.001)),
                ],
                dtype=np.float32,
            )

    # Swept trigger check: Boomerang-vs-Boomerang clash & Powerup book bounce (Projectile.cs:249-275, 434-463, 633-636)
    if disc.movement != DiscMovement.Dropped and not disc.projectile_started_dropped:
        mv_mag = v_mag(move_amount)
        mv_dir = v_norm(move_amount)
        sweep_dist = f32(mv_mag * DT)
        # Boomerang-vs-Boomerang clash (r_cast=0.5 + r_trigger=0.7125 = 1.2125 wu)
        clash_r = f32(DISC_CAST_RADIUS_WU + DISC_TRIGGER_RADIUS_WU)
        for other in other_discs:
            if not other.active or other.disc_id == disc.disc_id or other.movement == DiscMovement.Dropped:
                continue
            diff = other.pos - disc.pos
            dist = v_mag(diff)
            hit_clash = dist <= clash_r
            if not hit_clash and sweep_dist > f32(1e-5):
                t_c = _ray_vs_circle(
                    float(disc.pos[0]), float(disc.pos[1]), float(mv_dir[0]), float(mv_dir[1]),
                    float(sweep_dist), float(other.pos[0]), float(other.pos[1]), float(clash_r),
                )
                hit_clash = t_c is not None
            if hit_clash:
                nrm = v_norm(other.pos - disc.pos)
                if v_mag(nrm) < f32(1e-5):
                    nrm = vec2(1.0, 0.0)
                rel_v = np.array(
                    [f32(disc.vel[0] - other.vel_stored[0]), f32(disc.vel[1] - other.vel_stored[1])],
                    dtype=np.float32,
                )
                disc.was_just_deflected = True
                disc.was_just_deflected_timer = DISC_DEFLECTED_DUR
                if not disc.can_collide_with_owner and not disc.is_explosive:
                    disc.can_collide_with_owner = True
                _disc_bounce(disc, owner, rel_v, nrm, collided_with_obstacle=False)
                # Close-owner deflect immunity (Projectile.cs:450-457)
                if owner is not None and other.owner_id != disc.owner_id:
                    d_self = v_mag(disc.pos - owner.pos)
                    d_other = v_mag(other.pos - owner.pos)
                    if d_self < f32(DISC_MIN_OWNER_DIST_WU * f32(2.0)) and d_self < d_other:
                        owner.deflected_colliders[("disc", other.disc_id)] = DEFLECT_PHYSICS_FRAMES
                events.append("disc_clash")
                break

        # Powerup book bounce (Projectile.cs:633-636)
        book_hit_r = f32(DISC_CAST_RADIUS_WU + POWERUP_RADIUS_WU)
        for bk in books:
            if not bk.active:
                continue
            if v_mag(disc.pos - bk.pos) <= book_hit_r:
                nrm = v_norm(disc.pos - bk.pos)
                _disc_bounce(disc, owner, disc.vel, nrm, collided_with_obstacle=False)
                events.append("powerup_bounce")
                break

    # Projectile.cs:216
    disc.pos = np.array(
        [f32(disc.pos[0] + move_amount[0] * DT), f32(disc.pos[1] + move_amount[1] * DT)],
        dtype=np.float32,
    )
    disc.vel_stored = disc.vel.copy()

    # Distance-based owner collision enable (Projectile.cs:193-196)
    if (
        not disc.can_collide_with_owner
        and owner is not None
        and v_mag(disc.pos - owner.pos) > DISC_MIN_OWNER_DIST_WU
        and not disc.is_explosive
    ):
        disc.can_collide_with_owner = True

    return events


# ---------------------------------------------------------------------------
# 4. Melee / Disarm Polygon, Parry, Shield, & Damage Oracles
# ---------------------------------------------------------------------------
def _transform_local_polygon(
    pos: np.ndarray,
    facing_rad: np.float32,
    local_verts: Sequence[Tuple[np.float32, np.float32]],
) -> List[Tuple[float, float]]:
    """Transform (right_x, forward_y) polygon into world space where facing_rad is +forward."""
    fx, fy = math.cos(float(facing_rad)), math.sin(float(facing_rad))
    # Right vector is +90 deg CW from forward: (fy, -fx)
    rx, ry = fy, -fx
    px, py = float(pos[0]), float(pos[1])
    return [(px + float(lx) * rx + float(ly) * fx, py + float(lx) * ry + float(ly) * fy) for lx, ly in local_verts]


def circle_intersects_polygon(
    center: np.ndarray,
    radius: np.float32,
    world_verts: Sequence[Tuple[float, float]],
) -> bool:
    cx, cy, r = float(center[0]), float(center[1]), float(radius)
    if _point_in_polygon(cx, cy, world_verts):
        return True
    n = len(world_verts)
    r2 = r * r
    for i in range(n):
        ax, ay = world_verts[i]
        bx, by = world_verts[(i + 1) % n]
        qx, qy = _closest_pt_segment(cx, cy, ax, ay, bx, by)
        if (cx - qx) ** 2 + (cy - qy) ** 2 <= r2:
            return True
    return False


def is_in_melee_polygon_wu(
    attacker_pos: np.ndarray,
    attacker_facing_rad: np.float32,
    target_pos: np.ndarray,
    target_radius_wu: np.float32,
    obstacles: Sequence[OracleObstacle] = (),
) -> bool:
    """Exact MeleeCollider PolygonCollider2D overlap + wall LOS raycast (MeleeCollider.cs:21)."""
    verts = _transform_local_polygon(attacker_pos, attacker_facing_rad, MELEE_POLYGON_LOCAL_WU)
    if not circle_intersects_polygon(target_pos, target_radius_wu, verts):
        return False
    diff = target_pos - attacker_pos
    dist = v_mag(diff)
    if dist > f32(1e-5) and raycast_obstacles(attacker_pos, v_norm(diff), dist, obstacles) is not None:
        return False
    return True


def is_in_disarm_polygon_wu(
    attacker_pos: np.ndarray,
    attacker_facing_rad: np.float32,
    target_pos: np.ndarray,
    target_radius_wu: np.float32,
    obstacles: Sequence[OracleObstacle] = (),
) -> bool:
    """Exact DisarmCollider PolygonCollider2D overlap + wall LOS raycast (Actor.cs:1724)."""
    verts = _transform_local_polygon(attacker_pos, attacker_facing_rad, DISARM_POLYGON_LOCAL_WU)
    if not circle_intersects_polygon(target_pos, target_radius_wu, verts):
        return False
    diff = target_pos - attacker_pos
    dist = v_mag(diff)
    if dist > f32(1e-5) and raycast_obstacles(attacker_pos, v_norm(diff), dist, obstacles) is not None:
        return False
    return True


def start_pushback(
    player: OraclePlayer,
    direction: np.ndarray,
    duration: np.float32,
    stun_duration: np.float32 = f32(0.0),
) -> None:
    """Exact Actor.StartPushback() lines 1451-1474."""
    if not player.alive:
        return
    dv = add_force(direction * f32(f32(2.5) * player.time_scaler), impulse=False, mass=f32(1.0))
    player.vel = np.array(
        [f32(player.vel[0] + dv[0] * player.slide_factor), f32(player.vel[1] + dv[1] * player.slide_factor)],
        dtype=np.float32,
    )
    player.push_duration = f32(duration)
    player.push_timer = f32(duration)
    player.push_dir = v_norm(direction)
    player.push_strength = f32(f32(500.0) * v_mag(direction))
    if stun_duration > f32(0.0):
        player.push_stun_duration = f32(stun_duration)
        player.is_stunned = True
        player.stun_timer = f32(0.0)


def resolve_melee_parry_disc(
    parrier: OraclePlayer,
    disc: OracleDisc,
    owner: Optional[OraclePlayer],
    obstacles: Sequence[OracleObstacle] = (),
) -> bool:
    """Exact Projectile.OnTriggerEnter2D(MeleeCollider) + Actor.OnMeleeColliderTriggered(Disc)."""
    key = ("disc", disc.disc_id)
    if key in parrier.deflected_colliders:
        return False
    if disc.owner_id == parrier.player_id and not disc.can_collide_with_owner:
        return False
    if not is_in_melee_polygon_wu(parrier.pos, parrier.facing_rad, disc.pos, DISC_TRIGGER_RADIUS_WU, obstacles):
        return False

    # Projectile.cs:570-597 deflection vector calculation
    if not disc.projectile_started_dropped and not disc.is_explosive:
        disc.can_collide_with_owner = True
    nrm = v_norm(disc.pos - parrier.pos)
    if v_mag(nrm) < f32(1e-5):
        nrm = parrier.forward
    v_in = disc.vel.copy()
    v_away = -nrm * v_mag(disc.vel)
    if v_dot(v_norm(v_in), nrm) > f32(0.0):
        v_in = v_away
    elif v_dot(v_norm(v_in), nrm) > f32(-0.5):
        v_in = np.array(
            [f32(v_in[0] * f32(0.25) + v_away[0] * f32(0.75)), f32(v_in[1] * f32(0.25) + v_away[1] * f32(0.75))],
            dtype=np.float32,
        )
    if v_mag(disc.vel) < f32(0.1):
        v_in = -nrm

    if owner is not None:
        if v_dot(v_norm(v_reflect(v_in, nrm)), v_norm(owner.pos - disc.pos)) > f32(0.9):
            v_in = v_rotate_deg(v_in, f32(-45.0))
    if v_dot(v_norm(v_reflect(v_in, nrm)), v_norm(parrier.pos - disc.pos)) > f32(0.9):
        nrm = -nrm

    was_full_charge = disc.aim_power >= f32(1.0)
    pre_disc_vel_stored = disc.vel_stored.copy()

    disc.can_home = False
    disc.was_just_deflected = True
    disc.was_just_deflected_timer = DISC_DEFLECTED_DUR

    if disc.movement != DiscMovement.Dropped and disc.owner_id == parrier.player_id:
        disc.aim_power = f32(1.0)

    _disc_bounce(disc, owner, v_in, nrm, collided_with_obstacle=False)

    if disc.movement != DiscMovement.Dropped:
        if disc.owner_id == parrier.player_id:
            disc.throw_direction = v_norm(disc.vel)
            start_throw_single(disc, owner, reset=True, inherit_owner_velocity=False)
        else:
            # Preserves original disc.owner_id!
            start_freeform(disc, speed_boost=f32(2000.0), stay_dropped=False)
    else:
        boost = f32(12.0) if disc.is_explosive else f32(24.0)
        start_freeform(disc, speed_boost=boost, stay_dropped=True)

    # Actor.OnMeleeColliderTriggered(Disc) lines 1857-1895
    parrier.deflected_colliders[key] = DEFLECT_PHYSICS_FRAMES
    if disc.movement == DiscMovement.Dropped or disc.projectile_started_dropped:
        return True

    parrier.melee_timer = f32(0.0)
    parrier.is_attacking = False
    parrier.attack_cooldown_timer = f32(0.66 * 1.2)
    if parrier.attacks_left > 0:
        parrier.attacks_left = 0
        parrier.is_cooling_attack = True
        parrier.attack_cooldown_timer = f32(0.15)
    # StopLunge
    if parrier.lunge_timer > f32(0.0):
        parrier.lunge_timer = f32(0.0)
        parrier.vel = v_clamp_mag(parrier.vel, f32(40.0 * parrier.time_scaler)) * f32(0.15)

    dir_to_disc = v_norm(disc.pos - parrier.pos)
    parrier.vel = v_reflect(parrier.vel_stored, dir_to_disc)
    if was_full_charge:
        rel_v = np.array(
            [f32(-(parrier.vel_stored[0] - pre_disc_vel_stored[0]) * f32(1.2)),
             f32(-(parrier.vel_stored[1] - pre_disc_vel_stored[1]) * f32(1.2))],
            dtype=np.float32,
        )
        if v_mag(rel_v) < f32(1.0):
            rel_v = v_norm(parrier.pos - disc.pos) * f32(80.0)
        start_pushback(parrier, rel_v, duration=f32(0.3), stun_duration=f32(0.8))
    return True


def resolve_disc_vs_player(
    disc: OracleDisc,
    target: OraclePlayer,
    owner: Optional[OraclePlayer],
    obstacles: Sequence[OracleObstacle] = (),
) -> str:
    """Resolve disc vs player: 'catch', 'shield_break', 'kill', or 'none'.

    Note: Hovering/apex Throwing/Returning discs at 0 wu/s ARE lethal!
    Only DiscMovement.Dropped is non-lethal (Collectables layer).
    """
    if not disc.active or not target.alive:
        return "none"

    dist = v_mag(target.pos - disc.pos)

    # 1. Owner pickup / catch (Player.OnPickupColliderTriggered:2481-2505)
    pickup_dist = f32(PLAYER_PICKUP_RADIUS_WU + DISC_TRIGGER_RADIUS_WU)  # 2.1755 wu = 1.2392 pd
    if disc.owner_id == target.player_id and disc.can_collide_with_owner and disc.can_be_picked_up:
        if (target.has_discs + target.pending_discs <= 1) and dist <= pickup_dist:
            disc.active = False
            target.is_cooling_attack = True
            target.attack_cooldown_timer = f32(0.05 if ("caffeinated" in target.active_powerups or target.has_discs > 0) else 0.10)
            if disc.was_just_deflected:
                d_vec = np.array(
                    [f32(-(target.vel_stored[0] - disc.vel_stored[0]) * f32(1.2)),
                     f32(-(target.vel_stored[1] - disc.vel_stored[1]) * f32(1.2))],
                    dtype=np.float32,
                )
                if v_mag(d_vec) < f32(1.0):
                    d_vec = v_norm(target.pos - disc.pos) * f32(50.0)
                start_pushback(target, d_vec, duration=f32(0.1), stun_duration=f32(0.15))
            elif disc.aim_power > f32(0.15):
                d_vec = np.array(
                    [f32(-(target.vel_stored[0] - disc.vel_stored[0])),
                     f32(-(target.vel_stored[1] - disc.vel_stored[1]))],
                    dtype=np.float32,
                )
                if v_mag(d_vec) < f32(1.0):
                    d_vec = v_norm(target.pos - disc.pos) * f32(50.0)
                start_pushback(target, d_vec, duration=f32(0.02), stun_duration=f32(0.0))
            if target.has_discs < 2:
                target.has_discs += 1
            return "catch"

    # Non-lethal if Dropped (Collectables layer) or own disc (Actor.cs:1632)
    if disc.movement == DiscMovement.Dropped or disc.owner_id == target.player_id:
        return "none"
    if target.is_dashing or target.is_invulnerable:
        return "none"
    if ("disc", disc.disc_id) in target.deflected_colliders:
        return "none"

    # Wall LOS check (DamageCollider.cs:29, ShieldCollider.cs:25)
    if dist > f32(1e-5) and raycast_obstacles(target.pos, v_norm(disc.pos - target.pos), dist, obstacles) is not None:
        return "none"

    # 2. ShieldCollider check (r = 1.8620 + 0.7125 = 2.5745 wu = 1.4664 pd)
    if target.is_shielded:
        shield_dist = f32(PLAYER_SHIELD_RADIUS_WU + DISC_TRIGGER_RADIUS_WU)
        if dist <= shield_dist:
            # Player.OnShieldColliderTriggered:2392: ignore if attacking toward disc (melee deflects)
            if target.is_attacking and v_dot(v_norm(disc.pos - target.pos), target.forward) > f32(0.0):
                return "none"
            target.is_shielded = False
            target.active_powerups.discard("shield")
            if "shield" in target.powerup_history:
                target.powerup_history.remove("shield")
            target.is_invulnerable = True
            target.invuln_timer = SHIELD_BREAK_INVULN_S
            target.vel = vec2(0.0, 0.0)
            if disc.aim_power >= f32(1.0):
                target.vel = v_reflect(target.vel_stored, v_norm(disc.pos - target.pos))
                kb = np.array(
                    [f32(-(target.vel_stored[0] - disc.vel_stored[0]) * f32(1.2)),
                     f32(-(target.vel_stored[1] - disc.vel_stored[1]) * f32(1.2))],
                    dtype=np.float32,
                )
                start_pushback(target, kb, duration=f32(0.2), stun_duration=f32(0.75))
            else:
                start_pushback(target, disc.vel_stored, duration=f32(0.4), stun_duration=f32(0.0 if target.is_stunned else 0.2))
            # Bounce disc off shield (Projectile.cs:627-630)
            _disc_bounce(disc, owner, disc.vel, v_norm(disc.pos - target.pos), collided_with_obstacle=False)
            return "shield_break"
        return "none"

    # 3. DamageCollider check (r = 0.9975 + 0.7125 = 1.7100 wu = 0.9740 pd)
    damage_dist = f32(PLAYER_DAMAGE_RADIUS_WU + DISC_TRIGGER_RADIUS_WU)
    if dist <= damage_dist:
        if target.is_attacking and v_dot(v_norm(disc.pos - target.pos), target.forward) > f32(0.0):
            return "none"
        target.alive = False
        target.vel = vec2(0.0, 0.0)
        return "kill"

    return "none"


# ---------------------------------------------------------------------------
# 5. Explosion Weighted Cubic Bezier Curve & Step (Explosion.prefab / Explosion.cs)
# ---------------------------------------------------------------------------
def _eval_weighted_bezier_segment(
    t: float,
    t0: float, v0: float, out_slope: float, w0: float,
    t1: float, v1: float, in_slope: float, w1: float,
) -> np.float32:
    """Exact Unity AnimationCurve weighted cubic Bezier evaluation."""
    dt_seg = t1 - t0
    if dt_seg <= 1e-12:
        return f32(v1)
    tau = max(0.0, min(1.0, (t - t0) / dt_seg))
    # Solve B_x(u) = 3*(1-u)^2*u*w0 + 3*(1-u)*u^2*(1-w1) + u^3 = tau on [0, 1]
    lo, hi = 0.0, 1.0
    u = tau
    for _ in range(32):
        om = 1.0 - u
        bx = 3.0 * om * om * u * w0 + 3.0 * om * u * u * (1.0 - w1) + u * u * u
        err = bx - tau
        if abs(err) < 1e-9:
            break
        if err < 0.0:
            lo = u
        else:
            hi = u
        u = 0.5 * (lo + hi)
    om = 1.0 - u
    p1 = v0 + w0 * dt_seg * out_slope
    p2 = v1 - w1 * dt_seg * in_slope
    val = om * om * om * v0 + 3.0 * om * om * u * p1 + 3.0 * om * u * u * p2 + u * u * u * v1
    return f32(val)


def evaluate_explosion_radius_curve(t_norm: np.float32) -> np.float32:
    """Exact Explosion.prefab radiusCurve AnimationCurve.Evaluate(Clamp01(t_norm)).

    Keyframes from Explosion.prefab:
      k0: t=0.0,        v=0.0,        outSlope=2.7154362, weightedMode=0 (None -> w=1/3)
      k1: t=0.25736424, v=0.6988562,  inSlope=2.7154362, outSlope=2.4896462, weightedMode=2 (Out -> outWeight=0.10501908)
      k2: t=0.9977722,  v=1.0,        inSlope=0.02862097, weightedMode=0 (None -> w=1/3)
    """
    t = float(clamp01(f32(t_norm)))
    t1 = 0.25736424
    v1 = 0.6988562
    t2 = 0.9977722
    if t <= t1:
        return _eval_weighted_bezier_segment(t, 0.0, 0.0, 2.7154362, 1.0 / 3.0, t1, v1, 2.7154362, 1.0 / 3.0)
    if t <= t2:
        return _eval_weighted_bezier_segment(t, t1, v1, 2.4896462, 0.10501908, t2, 1.0, 0.02862097, 1.0 / 3.0)
    return f32(1.0)


def step_explosion(
    ex: OracleExplosion,
    players: Sequence[OraclePlayer],
    obstacles: Sequence[OracleObstacle],
    books: Sequence[OraclePowerupBook] = (),
    dt: np.float32 = DT,
) -> List[Tuple[str, int]]:
    """Exact Explosion.RunTimers() + KillPlayersInRange() (continuous OnDamageColliderStay, no permanent immunity)."""
    events: List[Tuple[str, int]] = []
    if not ex.active:
        return events

    ex.elapsed = f32(ex.elapsed + f32(dt))
    # Explosion.cs:321 fizzles if center is inside obstacle
    if point_in_any_obstacle(ex.pos, obstacles) or ex.elapsed >= ex.duration:
        ex.active = False
        return events

    ex.current_radius = f32(evaluate_explosion_radius_curve(f32(ex.elapsed / ex.duration)) * ex.target_radius)

    if ex.elapsed >= f32(ex.duration - ex.fade_duration):
        return events

    # Destroy powerup books in unobstructed blast range (Explosion.cs:290-293)
    for bk in books:
        if not bk.active:
            continue
        diff = bk.pos - ex.pos
        dist = v_mag(diff)
        if dist <= f32(ex.current_radius + POWERUP_RADIUS_WU):
            if dist <= f32(1e-5) or raycast_obstacles(ex.pos, v_norm(diff), dist, obstacles) is None:
                bk.active = False
                events.append(("powerup_destroyed", bk.book_id))

    # Players: checked EVERY tick (OnDamageColliderStay / OnShieldColliderStay) -> dashing on tick 1 does NOT grant permanent immunity!
    for p in players:
        if not p.alive or p.is_dashing or p.is_invulnerable:
            continue
        diff = p.pos - ex.pos
        dist = v_mag(diff)
        col_r = PLAYER_SHIELD_RADIUS_WU if p.is_shielded else PLAYER_DAMAGE_RADIUS_WU
        if dist <= f32(ex.current_radius + col_r):
            if dist > f32(1e-5) and raycast_obstacles(ex.pos, v_norm(diff), dist, obstacles) is not None:
                continue
            if p.is_shielded:
                p.is_shielded = False
                p.active_powerups.discard("shield")
                if "shield" in p.powerup_history:
                    p.powerup_history.remove("shield")
                p.is_invulnerable = True
                p.invuln_timer = SHIELD_BREAK_INVULN_S
                p.vel = vec2(0.0, 0.0)
                start_pushback(p, v_norm(diff) * f32(40.0 * p.time_scaler), duration=f32(0.5), stun_duration=f32(0.6))
                events.append(("shield_break", p.player_id))
            else:
                p.alive = False
                p.vel = vec2(0.0, 0.0)
                events.append(("kill", p.player_id))

    return events


# ---------------------------------------------------------------------------
# 6. Powerup FIFO Stacking (Player.StartPowerup lines 2981-2985)
# ---------------------------------------------------------------------------
def grant_powerup_fifo(player: OraclePlayer, kind: str, max_active: int = 3) -> bool:
    """Exact Player.StartPowerup() FIFO eviction when picking up a 4th powerup."""
    already_has = kind in player.active_powerups
    if not already_has:
        player.active_powerups.add(kind)
        player.powerup_history.append(kind)
        if kind == "shield":
            player.is_shielded = True
        if kind == "extra_boomerang" and (player.has_discs + player.pending_discs < 2):
            player.has_discs += 1
        if len(player.powerup_history) > max_active:
            evicted = player.powerup_history.pop(0)
            player.active_powerups.discard(evicted)
            if evicted == "shield":
                player.is_shielded = False
        return True
    return False
