"""Exact float32 Unity C# reference oracle for Boomerang Fu player mechanics.

Transcribed line-by-line from `raw_extracted/cs/Assembly-CSharp/{Actor.cs, Player.cs, LevelManager.cs, VectorExt.cs, Easing.cs}`
and `raw_extracted/rip/ExportedProject/ProjectSettings/{TimeManager.asset, Physics2DSettings.asset}`.

All internal physics runs in Unity world units (`wu`) with `numpy.float32` arithmetic and
`DT = np.float32(0.016666)` (`TimeManager.asset:6`). Conversion to/from `sim_core` player-diameter
units (`pd`) uses `D = np.float32(1.7556)` (`0.66 * 1.33 * 2`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Exact Unity float32 constants
F32 = np.float32
DT = F32(0.016666)  # TimeManager.asset: Fixed Timestep = 0.016666
# Time.deltaTime of a 60 fps frame. Actor.Update timers (attack, lunge cooldown, stun, fall, aim) count in
# frames, not fixed steps: 0.2 s is 12 frames, as in the recordings.
FRAME_DT = F32(1.0 / 60.0)
D = F32(1.7556)  # Player diameter in Unity wu (0.66 * 1.33 * 2)
PLAYER_R_WU = F32(0.8778)  # physicsColliderRadius = 0.66 * 1.33
PI_F32 = F32(math.pi)
HALF_PI_F32 = F32(math.pi * 0.5)
RAD2DEG = F32(57.29578)  # Unity Mathf.Rad2Deg
DEG2RAD = F32(math.pi / 180.0)

# Actor.cs / Player.cs constants (Unity wu)
WALK_SPEED = F32(200.0)
WALK_SPEED_UNARMED = F32(230.0)
DRAG_DRY = F32(11.0)
DRAG_WET = F32(1.0)
SLIDE_FACTOR_MIN = F32(0.25)
SLIDE_RECOVERY_RATE = F32(7.0)
SPEED_LIMIT = F32(40.0)
TURNING_SPEED = F32(12.0)
BOUNCINESS = F32(1.0)
AIM_SPEED = F32(0.0)
RETRIEVE_SPEED = F32(0.0)
AIM_START_TIME = F32(0.1)
AIM_DURATION = F32(0.9)
AIM_MOVE_LAG_DUR = F32(0.5)
RETRIEVE_CHARGE_DUR = F32(4.0)
DASH_SPEED = F32(660.0)
DASH_DURATION = F32(0.2)
DASH_COOLDOWN = F32(0.55)
DASH_DISTANCE_INVULN = F32(9.45)
DASH_DISTANCE = F32(11.06)
LUNGE_SPEED = F32(800.0)
LUNGE_DURATION = F32(0.1125)
LUNGE_COOLDOWN_DURATION = F32(0.5)
ATTACK_DURATION = F32(0.2)
ATTACK_COOLDOWN_DURATION = F32(0.66)
ATTACK_DISTANCE = F32(4.4)
PUSH_SPEED = F32(500.0)
FALL_AFFORDANCE = F32(0.33)
FALL_DURATION_WATER = F32(0.66)
FALL_DURATION_CLIFF = F32(0.74)


def f32(x: float | np.floating) -> np.float32:
    return np.float32(x)


def clamp_f32(v: np.float32, lo: float, hi: float) -> np.float32:
    lo32, hi32 = f32(lo), f32(hi)
    if v < lo32:
        return lo32
    if v > hi32:
        return hi32
    return v


def clamp01(v: np.float32) -> np.float32:
    return clamp_f32(v, 0.0, 1.0)


def lerp_f32(a: np.float32, b: np.float32, t: np.float32) -> np.float32:
    t = clamp01(t)
    return f32(a + f32(b - a) * t)


def ease_in(t: np.float32) -> np.float32:
    # Easing.EaseIn: 1f - Mathf.Cos(t * PI * 0.5f)
    return f32(F32(1.0) - F32(math.cos(float(f32(t * HALF_PI_F32)))))


def ease_out(t: np.float32) -> np.float32:
    # Easing.EaseOut: Mathf.Sin(t * PI * 0.5f)
    return F32(math.sin(float(f32(t * HALF_PI_F32))))


def cubic_in(t: np.float32) -> np.float32:
    return f32(f32(t * t) * t)


@dataclass(slots=True)
class Vec2:
    x: np.float32 = F32(0.0)
    y: np.float32 = F32(0.0)

    def __post_init__(self) -> None:
        self.x = f32(self.x)
        self.y = f32(self.y)

    def copy(self) -> Vec2:
        return Vec2(self.x, self.y)

    def __add__(self, o: Vec2) -> Vec2:
        return Vec2(f32(self.x + o.x), f32(self.y + o.y))

    def __sub__(self, o: Vec2) -> Vec2:
        return Vec2(f32(self.x - o.x), f32(self.y - o.y))

    def __neg__(self) -> Vec2:
        return Vec2(f32(-self.x), f32(-self.y))

    def __mul__(self, s: float | np.floating) -> Vec2:
        s32 = f32(s)
        return Vec2(f32(self.x * s32), f32(self.y * s32))

    def __truediv__(self, s: float | np.floating) -> Vec2:
        s32 = f32(s)
        return Vec2(f32(self.x / s32), f32(self.y / s32))

    def sqr_mag(self) -> np.float32:
        return f32(f32(self.x * self.x) + f32(self.y * self.y))

    def mag(self) -> np.float32:
        return f32(math.sqrt(float(self.sqr_mag())))

    def normalized(self) -> Vec2:
        m = self.mag()
        if m > F32(1e-5):
            return Vec2(f32(self.x / m), f32(self.y / m))
        return Vec2(F32(0.0), F32(0.0))

    def dot(self, o: Vec2) -> np.float32:
        return f32(f32(self.x * o.x) + f32(self.y * o.y))

    def clamp_magnitude(self, max_len: np.float32) -> Vec2:
        sq = self.sqr_mag()
        ml = f32(max_len)
        if sq > f32(ml * ml):
            m = f32(math.sqrt(float(sq)))
            return Vec2(f32(f32(self.x / m) * ml), f32(f32(self.y / m) * ml))
        return self.copy()

    def reflect(self, normal: Vec2) -> Vec2:
        # Unity Vector2.Reflect: inDirection - 2 * Dot(inDirection, inNormal) * inNormal
        d = f32(F32(2.0) * self.dot(normal))
        return Vec2(f32(self.x - f32(d * normal.x)), f32(self.y - f32(d * normal.y)))


def add_force(amount: Vec2, dt: np.float32 = DT, mass: np.float32 = F32(1.0)) -> Vec2:
    # VectorExt.AddForce(amount, ForceMode2D.Force, mass): amount * (1f / mass) * dt
    inv_m = f32(F32(1.0) / mass)
    return Vec2(f32(f32(amount.x * inv_m) * dt), f32(f32(amount.y * inv_m) * dt))


def wrap_angle_rad(a: float) -> np.float32:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return f32(a)


def slerp_facing_rad(cur_rad: np.float32, target_dir: Vec2, t: np.float32) -> np.float32:
    """Exact 2D Z-axis Quaternion.Slerp matching Actor.RotateSmoothlyTo (`Actor.cs:1490-1495`)."""
    if target_dir.sqr_mag() <= F32(1e-12):
        return cur_rad
    target_rad = f32(math.atan2(float(target_dir.y), float(target_dir.x)))
    diff = wrap_angle_rad(float(target_rad) - float(cur_rad))
    t_clamped = clamp01(t)
    return wrap_angle_rad(float(cur_rad) + float(diff) * float(t_clamped))


# ---- Geometry primitives in Unity world units (wu) ----

@dataclass(slots=True)
class OracleShape:
    kind: str  # "obb" | "circle" | "polygon"
    cx: np.float32 = F32(0.0)
    cy: np.float32 = F32(0.0)
    half_w: np.float32 = F32(0.0)
    half_h: np.float32 = F32(0.0)
    cos_a: np.float32 = F32(1.0)
    sin_a: np.float32 = F32(0.0)
    radius: np.float32 = F32(0.0)
    verts: list[Vec2] = field(default_factory=list)
    is_perimeter: bool = False
    is_interactive: bool = False
    is_oob: bool = False
    is_destructable: bool = False
    broken: bool = False
    min_x: np.float32 = F32(-1e9)
    max_x: np.float32 = F32(1e9)
    min_y: np.float32 = F32(-1e9)
    max_y: np.float32 = F32(1e9)

    @classmethod
    def from_arena_shape_pd(
        cls,
        s: dict[str, Any],
        bounds_pd: dict[str, float] | None = None,
        *,
        is_destructable: bool = False,
    ) -> OracleShape:
        stype = str(s["type"]).lower()
        tag = str(s.get("tag", "") or "")
        is_interactive = bool(s.get("is_interactive", is_destructable))
        is_oob = bool(s.get("is_oob", tag.startswith("perimeter_") or tag.startswith("cliff_rail_")))
        if stype == "obb":
            cx, cy = f32(float(s["cx"]) * float(D)), f32(float(s["cy"]) * float(D))
            hw, hh = f32(float(s["half_w"]) * float(D)), f32(float(s["half_h"]) * float(D))
            ang = float(s.get("angle_rad", 0.0))
            ca, sa = f32(math.cos(ang)), f32(math.sin(ang))
            local = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
            verts = [
                Vec2(f32(cx + lx * ca - ly * sa), f32(cy + lx * sa + ly * ca))
                for lx, ly in local
            ]
            xs = [float(v.x) for v in verts]
            ys = [float(v.y) for v in verts]
            min_x, max_x, min_y, max_y = f32(min(xs)), f32(max(xs)), f32(min(ys)), f32(max(ys))
            is_perim = is_oob or _touches_bounds(min_x, max_x, min_y, max_y, bounds_pd)
            return cls(
                kind="obb",
                cx=cx, cy=cy, half_w=hw, half_h=hh, cos_a=ca, sin_a=sa,
                verts=verts, is_perimeter=is_perim, is_interactive=is_interactive,
                is_oob=is_oob, is_destructable=is_destructable,
                min_x=min_x, max_x=max_x, min_y=min_y, max_y=max_y,
            )
        if stype == "circle":
            cx, cy = f32(float(s["cx"]) * float(D)), f32(float(s["cy"]) * float(D))
            r = f32(float(s["radius"]) * float(D))
            min_x, max_x, min_y, max_y = f32(cx - r), f32(cx + r), f32(cy - r), f32(cy + r)
            is_perim = is_oob or _touches_bounds(min_x, max_x, min_y, max_y, bounds_pd)
            return cls(
                kind="circle", cx=cx, cy=cy, radius=r,
                is_perimeter=is_perim, is_interactive=is_interactive,
                is_oob=is_oob, is_destructable=is_destructable,
                min_x=min_x, max_x=max_x, min_y=min_y, max_y=max_y,
            )
        if stype == "polygon":
            verts = [Vec2(f32(float(v["x"]) * float(D)), f32(float(v["y"]) * float(D))) for v in s["vertices"]]
            xs = [float(v.x) for v in verts]
            ys = [float(v.y) for v in verts]
            min_x, max_x, min_y, max_y = f32(min(xs)), f32(max(xs)), f32(min(ys)), f32(max(ys))
            is_perim = is_oob or _touches_bounds(min_x, max_x, min_y, max_y, bounds_pd)
            return cls(
                kind="polygon", verts=verts,
                is_perimeter=is_perim, is_interactive=is_interactive,
                is_oob=is_oob, is_destructable=is_destructable,
                min_x=min_x, max_x=max_x, min_y=min_y, max_y=max_y,
            )
        raise ValueError(f"Unsupported shape type: {stype}")

    @classmethod
    def box_wu(
        cls,
        cx: float,
        cy: float,
        half_w: float,
        half_h: float,
        angle_rad: float = 0.0,
        *,
        is_oob: bool = False,
        is_interactive: bool = False,
        is_destructable: bool = False,
    ) -> OracleShape:
        cx32, cy32, hw, hh = f32(cx), f32(cy), f32(half_w), f32(half_h)
        ca, sa = f32(math.cos(angle_rad)), f32(math.sin(angle_rad))
        local = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        verts = [Vec2(f32(cx32 + lx * ca - ly * sa), f32(cy32 + lx * sa + ly * ca)) for lx, ly in local]
        xs = [float(v.x) for v in verts]
        ys = [float(v.y) for v in verts]
        return cls(
            kind="obb", cx=cx32, cy=cy32, half_w=hw, half_h=hh, cos_a=ca, sin_a=sa,
            verts=verts, is_perimeter=is_oob, is_oob=is_oob,
            is_interactive=is_interactive, is_destructable=is_destructable,
            min_x=f32(min(xs)), max_x=f32(max(xs)), min_y=f32(min(ys)), max_y=f32(max(ys)),
        )

    @classmethod
    def circle_wu(cls, cx: float, cy: float, radius: float) -> OracleShape:
        cx32, cy32, r = f32(cx), f32(cy), f32(radius)
        return cls(
            kind="circle", cx=cx32, cy=cy32, radius=r,
            min_x=f32(cx32 - r), max_x=f32(cx32 + r), min_y=f32(cy32 - r), max_y=f32(cy32 + r),
        )


def _touches_bounds(
    min_x: np.float32,
    max_x: np.float32,
    min_y: np.float32,
    max_y: np.float32,
    bounds_pd: dict[str, float] | None,
) -> bool:
    if not bounds_pd:
        return False
    eps = 0.25 * float(D)
    return (
        float(min_x) <= bounds_pd["min_x"] * float(D) + eps
        or float(max_x) >= bounds_pd["max_x"] * float(D) - eps
        or float(min_y) <= bounds_pd["min_y"] * float(D) + eps
        or float(max_y) >= bounds_pd["max_y"] * float(D) - eps
    )


def point_in_poly(p: Vec2, verts: list[Vec2]) -> bool:
    n = len(verts)
    if n < 3:
        return False
    inside = False
    j = n - 1
    px, py = float(p.x), float(p.y)
    for i in range(n):
        xi, yi = float(verts[i].x), float(verts[i].y)
        xj, yj = float(verts[j].x), float(verts[j].y)
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def point_in_shape(p: Vec2, shape: OracleShape) -> bool:
    if shape.broken:
        return False
    if p.x < shape.min_x or p.x > shape.max_x or p.y < shape.min_y or p.y > shape.max_y:
        return False
    if shape.kind == "circle":
        dx, dy = float(p.x - shape.cx), float(p.y - shape.cy)
        return dx * dx + dy * dy <= float(shape.radius) ** 2
    if shape.kind == "obb":
        dx, dy = float(p.x - shape.cx), float(p.y - shape.cy)
        ca, sa = float(shape.cos_a), float(shape.sin_a)
        lx = dx * ca + dy * sa
        ly = -dx * sa + dy * ca
        return abs(lx) <= float(shape.half_w) and abs(ly) <= float(shape.half_h)
    return point_in_poly(p, shape.verts)


def _closest_point_on_seg(p: Vec2, a: Vec2, b: Vec2) -> Vec2:
    ab = b - a
    sq = float(ab.sqr_mag())
    if sq < 1e-12:
        return a.copy()
    t = max(0.0, min(1.0, float((p - a).dot(ab)) / sq))
    return a + ab * t


def signed_distance_shape(p: Vec2, shape: OracleShape) -> tuple[np.float32, Vec2, Vec2]:
    """Returns (signed_dist, closest_point, outward_normal)."""
    if shape.kind == "circle":
        d = p - Vec2(shape.cx, shape.cy)
        dist = d.mag()
        n = d / dist if float(dist) > 1e-6 else Vec2(F32(0.0), F32(1.0))
        pt = Vec2(shape.cx, shape.cy) + n * shape.radius
        return f32(dist - shape.radius), pt, n
    if shape.kind == "obb":
        dx, dy = float(p.x - shape.cx), float(p.y - shape.cy)
        ca, sa = float(shape.cos_a), float(shape.sin_a)
        lx = dx * ca + dy * sa
        ly = -dx * sa + dy * ca
        hw, hh = float(shape.half_w), float(shape.half_h)
        cx = max(-hw, min(hw, lx))
        cy = max(-hh, min(hh, ly))
        inside = abs(lx) < hw and abs(ly) < hh
        if not inside:
            ddx, ddy = lx - cx, ly - cy
            dist = math.hypot(ddx, ddy)
            nlx, nly = (ddx / dist, ddy / dist) if dist > 1e-6 else (0.0, 1.0)
            pt = Vec2(f32(float(shape.cx) + cx * ca - cy * sa), f32(float(shape.cy) + cx * sa + cy * ca))
            n = Vec2(f32(nlx * ca - nly * sa), f32(nlx * sa + nly * ca))
            return f32(dist), pt, n
        d_px, d_nx = hw - lx, hw + lx
        d_py, d_ny = hh - ly, hh + ly
        md = min(d_px, d_nx, d_py, d_ny)
        if md == d_px:
            nlx, nly, blx, bly = 1.0, 0.0, hw, ly
        elif md == d_nx:
            nlx, nly, blx, bly = -1.0, 0.0, -hw, ly
        elif md == d_py:
            nlx, nly, blx, bly = 0.0, 1.0, lx, hh
        else:
            nlx, nly, blx, bly = 0.0, -1.0, lx, -hh
        pt = Vec2(f32(float(shape.cx) + blx * ca - bly * sa), f32(float(shape.cy) + blx * sa + bly * ca))
        n = Vec2(f32(nlx * ca - nly * sa), f32(nlx * sa + nly * ca))
        return f32(-md), pt, n
    # polygon
    best_sq = float("inf")
    best_pt = p
    n_v = len(shape.verts)
    for i in range(n_v):
        cp = _closest_point_on_seg(p, shape.verts[i], shape.verts[(i + 1) % n_v])
        sq = float((p - cp).sqr_mag())
        if sq < best_sq:
            best_sq = sq
            best_pt = cp
    dist = math.sqrt(best_sq)
    inside = point_in_poly(p, shape.verts)
    diff = p - best_pt
    n = diff / dist if dist > 1e-6 else Vec2(F32(0.0), F32(1.0))
    if inside:
        return f32(-dist), best_pt, -n
    return f32(dist), best_pt, n


def circle_overlaps_shape(p: Vec2, r: np.float32, shape: OracleShape) -> bool:
    if shape.broken:
        return False
    rf = float(r)
    if (
        float(p.x) + rf < float(shape.min_x)
        or float(p.x) - rf > float(shape.max_x)
        or float(p.y) + rf < float(shape.min_y)
        or float(p.y) - rf > float(shape.max_y)
    ):
        return False
    sdist, _, _ = signed_distance_shape(p, shape)
    return float(sdist) <= rf


@dataclass(slots=True)
class CastHit:
    dist: np.float32
    centroid: Vec2
    point: Vec2
    normal: Vec2
    kind: str  # "obstacle" | "player"
    index: int


def _circle_cast_circle(
    origin: Vec2,
    radius: np.float32,
    dir_u: Vec2,
    max_dist: np.float32,
    tc: Vec2,
    tr: np.float32,
    ignore_start_overlap: bool = True,
) -> tuple[np.float32, Vec2, Vec2] | None:
    r_sum = f32(radius + tr)
    oc = origin - tc
    c = float(oc.sqr_mag()) - float(r_sum) * float(r_sum)
    if c < -1e-4:
        if ignore_start_overlap:
            return None
        n = oc.normalized() if float(oc.sqr_mag()) > 1e-10 else -dir_u
        return F32(0.0), tc + n * tr, n
    b = float(oc.dot(dir_u))
    if b >= 0.0:
        return None
    if c <= 0.0:
        n = oc.normalized() if float(oc.sqr_mag()) > 1e-10 else -dir_u
        return F32(0.0), tc + n * tr, n
    disc = b * b - c
    if disc < 0.0:
        return None
    t = -b - math.sqrt(disc)
    if t < 0.0 or t > float(max_dist):
        return None
    t32 = f32(t)
    centroid = origin + dir_u * t32
    n = (centroid - tc).normalized()
    pt = tc + n * tr
    return t32, pt, n


def _circle_cast_segment(
    origin: Vec2,
    radius: np.float32,
    dir_u: Vec2,
    max_dist: np.float32,
    a: Vec2,
    b: Vec2,
    ignore_start_overlap: bool = True,
) -> tuple[np.float32, Vec2, Vec2] | None:
    ab = b - a
    ab_len = float(ab.mag())
    if ab_len < 1e-6:
        return _circle_cast_circle(origin, radius, dir_u, max_dist, a, F32(0.0), ignore_start_overlap)
    ab_dir = ab / ab_len
    best: tuple[np.float32, Vec2, Vec2] | None = None
    n_base = Vec2(f32(-ab_dir.y), ab_dir.x)
    rf = float(radius)
    for sign in (1.0, -1.0):
        n = n_base * sign
        denom = float(dir_u.dot(n))
        signed_d = float((origin - a).dot(n))
        if signed_d >= rf - 1e-4:
            if denom < -1e-6:
                t = max(0.0, (rf - signed_d) / denom)
                if t <= float(max_dist):
                    cent = origin + dir_u * t
                    proj = float((cent - a).dot(ab_dir))
                    if 0.0 <= proj <= ab_len:
                        pt = a + ab_dir * proj
                        if best is None or t < float(best[0]):
                            best = (f32(t), pt, n)
        elif not ignore_start_overlap and signed_d > -rf:
            proj = float((origin - a).dot(ab_dir))
            if 0.0 <= proj <= ab_len:
                pt = a + ab_dir * proj
                diff = origin - pt
                if float(diff.sqr_mag()) <= rf * rf:
                    normal = diff.normalized() if float(diff.sqr_mag()) > 1e-10 else n
                    return (F32(0.0), pt, normal)
    for ep in (a, b):
        h = _circle_cast_circle(origin, radius, dir_u, max_dist, ep, F32(0.0), ignore_start_overlap)
        if h is not None and (best is None or float(h[0]) < float(best[0])):
            best = h
    return best


def circle_cast_shape(
    origin: Vec2,
    radius: np.float32,
    dir_u: Vec2,
    max_dist: np.float32,
    shape: OracleShape,
    ignore_start_overlap: bool = True,
) -> tuple[np.float32, Vec2, Vec2] | None:
    if shape.broken:
        return None
    if ignore_start_overlap:
        sdist, _, _ = signed_distance_shape(origin, shape)
        if float(sdist) < float(radius) - 1e-4:
            return None
    if shape.kind == "circle":
        return _circle_cast_circle(
            origin, radius, dir_u, max_dist, Vec2(shape.cx, shape.cy), shape.radius, ignore_start_overlap
        )
    verts = shape.verts
    if not ignore_start_overlap and point_in_shape(origin, shape):
        _, pt, n = signed_distance_shape(origin, shape)
        return F32(0.0), pt, n
    best: tuple[np.float32, Vec2, Vec2] | None = None
    nv = len(verts)
    for i in range(nv):
        h = _circle_cast_segment(
            origin, radius, dir_u, max_dist, verts[i], verts[(i + 1) % nv], ignore_start_overlap
        )
        if h is not None and (best is None or float(h[0]) < float(best[0])):
            best = h
    return best


def raycast_shapes(
    origin: Vec2,
    dir_u: Vec2,
    max_dist: np.float32,
    shapes: list[OracleShape],
) -> tuple[np.float32, Vec2] | None:
    best_t: float | None = None
    best_pt: Vec2 | None = None
    for s in shapes:
        h = circle_cast_shape(origin, F32(0.0), dir_u, max_dist, s, ignore_start_overlap=True)
        if h is not None and (best_t is None or float(h[0]) < best_t):
            best_t = float(h[0])
            best_pt = h[1]
    if best_t is None or best_pt is None:
        return None
    return f32(best_t), best_pt


# ---- Oracle Player & World State ----

@dataclass
class OraclePlayer:
    slot: int
    pos: Vec2
    vel: Vec2 = field(default_factory=Vec2)
    vel_stored: Vec2 = field(default_factory=Vec2)
    facing: np.float32 = F32(0.0)  # radians, +X = 0
    alive: bool = True
    actor_state: str = "Alive"  # "Alive" | "Falling" | "Dead"

    # Locomotion & wet floor
    can_walk: bool = True
    can_dash: bool = True
    can_rotate: bool = True
    slide_factor: np.float32 = F32(1.0)
    drag: np.float32 = DRAG_DRY
    is_on_wet_floor: bool = False
    last_input_move: Vec2 = field(default_factory=lambda: Vec2(F32(1.0), F32(0.0)))
    last_rotation: Vec2 = field(default_factory=lambda: Vec2(F32(1.0), F32(0.0)))
    input_move: Vec2 = field(default_factory=Vec2)
    time_scaler: np.float32 = F32(1.0)
    edge_assist: np.float32 = F32(0.0)  # 0.0 for bots, 0.5 default for humans

    # Dash
    is_dashing: bool = False
    dash_timer: np.float32 = DASH_DURATION  # Actor.Init (Actor.cs:620): dashTimer = dashDuration
    dash_duration: np.float32 = DASH_DURATION
    dash_cooldown_timer: np.float32 = F32(0.0)
    dash_force: np.float32 = DASH_SPEED
    current_dash_amt: np.float32 = F32(0.0)
    dash_dir: Vec2 = field(default_factory=lambda: Vec2(F32(1.0), F32(0.0)))
    stop_dash_on_hazards: bool = False
    phasing_wall: bool = False

    # Lunge / Attack / Disarm
    is_attacking: bool = False
    is_disarming: bool = False
    is_lunging: bool = False
    attacks_left: int = 1
    disarms_left: int = 1
    attack_cooldown_timer: np.float32 = F32(0.0)
    melee_timer: np.float32 = F32(0.0)
    lunge_cooldown_timer: np.float32 = F32(0.0)
    lunge_timer: np.float32 = F32(0.0)
    lunge_dir: Vec2 = field(default_factory=lambda: Vec2(F32(1.0), F32(0.0)))
    stop_lunge_on_hazards: bool = False

    # Aim / Charge / Retrieve
    is_aiming: bool = False
    aim_timer: np.float32 = F32(0.0)
    aim_power: np.float32 = F32(0.0)
    aim_move_lag: np.float32 = F32(0.0)
    retrieve_charge: np.float32 = F32(0.0)
    prev_throw_hold: bool = False
    has_discs: int = 1
    is_disarmed: bool = False
    thrown_discs_count: int = 0

    # Pushback / Stun
    push_timer: np.float32 = F32(0.0)
    push_duration: np.float32 = F32(0.0)
    push_dir: Vec2 = field(default_factory=Vec2)
    push_strength: np.float32 = F32(0.0)
    is_stunned: bool = False
    stun_timer: np.float32 = F32(0.0)
    push_stun_duration: np.float32 = F32(0.0)
    stunned_dir: Vec2 = field(default_factory=lambda: Vec2(F32(1.0), F32(0.0)))

    # Fall / Hazard
    is_falling: bool = False
    fall_timer: np.float32 = F32(0.0)
    fall_duration: np.float32 = FALL_DURATION_WATER
    falls_saved: int = 0

    # Powerups
    caffeinated: bool = False
    dash_through_walls: bool = False


class PlayerOracleWorld:
    """Deterministic Unity `Actor.cs` + `Player.cs` + `LevelManager.cs` player physics oracle."""

    def __init__(
        self,
        obstacles: list[OracleShape],
        floor_shapes: list[OracleShape] | None = None,
        wet_floor_shapes: list[OracleShape] | None = None,
        lethal_hazards: list[OracleShape] | None = None,
        is_cliff_level: bool = False,
        players: list[OraclePlayer] | None = None,
    ) -> None:
        self.obstacles = obstacles
        self.floor_shapes = floor_shapes or []
        self.wet_floor_shapes = wet_floor_shapes or []
        self.lethal_hazards = lethal_hazards or []
        self.is_cliff_level = is_cliff_level
        self.players: list[OraclePlayer] = players or []
        self.tick = 0

    @classmethod
    def from_arena_json(cls, arena_path: Path | str, active_players: int = 1) -> PlayerOracleWorld:
        data = json.loads(Path(arena_path).read_text(encoding="utf-8"))
        bounds_pd = data.get("bounds")
        obs = [OracleShape.from_arena_shape_pd(s, bounds_pd) for s in data.get("solid_walls", [])]
        for bp in data.get("breakable_props", []):
            if bp.get("blocks_movement", True):
                obs.append(OracleShape.from_arena_shape_pd(bp["shape"], bounds_pd, is_destructable=True))
        floors = [OracleShape.from_arena_shape_pd(s) for s in data.get("floor_shapes", [])]
        wets = [OracleShape.from_arena_shape_pd(s) for s in data.get("wet_floor_shapes", [])]
        hazards = [
            OracleShape.from_arena_shape_pd(h["shape"])
            for h in data.get("lethal_hazards", [])
            if h.get("kills_player", True)
        ]
        is_cliff = any(h.get("kind") == "cliff" for h in data.get("lethal_hazards", []))
        spawns = data.get("player_spawns", [{"x": 0.0, "y": 0.0}])
        players: list[OraclePlayer] = []
        for i in range(active_players):
            sp = spawns[i % len(spawns)]
            players.append(OraclePlayer(slot=i, pos=Vec2(f32(sp["x"] * float(D)), f32(sp["y"] * float(D)))))
        return cls(
            obstacles=obs,
            floor_shapes=floors,
            wet_floor_shapes=wets,
            lethal_hazards=hazards,
            is_cliff_level=is_cliff,
            players=players,
        )

    # ---- LevelManager.cs exact hazard helpers ----

    def is_point_on_floor(self, pt: Vec2) -> bool:
        if self.floor_shapes:
            return any(point_in_shape(pt, f) for f in self.floor_shapes)
        # Fallback if floor_shapes absent: invert lethal_hazards
        return not any(point_in_shape(pt, h) for h in self.lethal_hazards)

    def is_point_on_obstacle(self, pt: Vec2) -> bool:
        return any(point_in_shape(pt, o) for o in self.obstacles if not o.broken)

    def is_point_on_wet_floor(self, pt: Vec2) -> bool:
        return any(point_in_shape(pt, w) for w in self.wet_floor_shapes)

    def hazard_contact_points(
        self,
        pos: Vec2,
        radius: np.float32,
        include_obstacles: bool = True,
    ) -> int:
        # LevelManager.HazardContactPoints (`LevelManager.cs:1393-1422`)
        inv_s2 = f32(1.0 / math.sqrt(2.0))
        pts = [
            pos,
            pos + Vec2(F32(0.0), f32(radius * F32(1.25))),
            pos + Vec2(f32(radius * inv_s2), f32(radius * inv_s2)),
            pos + Vec2(radius, F32(0.0)),
            pos + Vec2(f32(radius * inv_s2), f32(-radius * inv_s2)),
            pos + Vec2(F32(0.0), f32(-radius)),
            pos + Vec2(f32(-radius * inv_s2), f32(-radius * inv_s2)),
            pos + Vec2(f32(-radius), F32(0.0)),
            pos + Vec2(f32(-radius * inv_s2), f32(radius * inv_s2)),
        ]
        num = 0
        center_over_hazard = False
        for i, pt in enumerate(pts):
            if not self.is_point_on_floor(pt):
                num += 1
                if i == 0:
                    center_over_hazard = True
            if include_obstacles and center_over_hazard and i > 0 and self.is_point_on_obstacle(pt):
                num += 1
        return num

    def is_position_over_hazard(self, pos: Vec2) -> bool:
        return self.hazard_contact_points(pos, f32(PLAYER_R_WU * F32(1.15)), include_obstacles=True) > 8

    def actor_will_move_into_hazard(self, p: OraclePlayer) -> bool:
        # Actor.ActorWillMoveIntoHazard (`Actor.cs:1595-1602`)
        r95 = f32(PLAYER_R_WU * F32(0.95))
        next_pos = p.pos + p.vel * DT
        look_ahead = p.pos + p.vel.normalized() * f32(PLAYER_R_WU * F32(2.0))
        return (
            self.hazard_contact_points(next_pos, r95, include_obstacles=False) > 0
            and self.hazard_contact_points(p.pos, r95, include_obstacles=True) < 8
            and self.is_position_over_hazard(look_ahead)
        )

    def get_hazard_normal(
        self,
        pos: Vec2,
        radius: np.float32,
        circle_radius: np.float32,
    ) -> tuple[Vec2, int]:
        # Actor.GetHazardNormal (`Actor.cs:1561-1583`): note integer 360 / 16 = 22 deg!
        hits = 0
        zero = Vec2()
        for i in range(16):
            deg = f32(F32(-90.0) + F32(22.0) * f32(i))
            rad = float(f32(DEG2RAD * deg))
            pt = pos + Vec2(f32(math.cos(rad)), f32(math.sin(rad))) * radius
            on_floor = (
                any(circle_overlaps_shape(pt, circle_radius, f) for f in self.floor_shapes)
                if self.floor_shapes
                else not any(point_in_shape(pt, h) for h in self.lethal_hazards)
            )
            if not on_floor:
                zero = zero + (pos - pt)
                hits += 1
        if float(zero.sqr_mag()) <= 1e-12:
            return Vec2(), hits
        return zero.normalized(), hits

    def is_dash_safe(self, p: OraclePlayer, dash_dir: Vec2) -> bool:
        # Actor.IsDashSafeFromPosition (`Actor.cs:2275-2375`)
        dd = dash_dir.normalized()
        if p.slide_factor < F32(1.0):
            return False
        drag_k = clamp01(f32(F32(1.0) - p.drag * DT))
        steps = float(p.dash_duration) / float(DT)
        carry = p.vel * f32((float(drag_k) ** steps) * 0.8)
        v2 = p.pos + dd * DASH_DISTANCE_INVULN + carry
        v3 = p.pos + dd * DASH_DISTANCE + carry
        dist = (v3 - p.pos).mag()
        hit = self._circle_cast_obstacles(p.pos, PLAYER_R_WU, dd, dist, include_players_of=None, phasing=False)
        if hit is not None:
            if not p.dash_through_walls:
                if not self.is_point_on_floor(hit.point) or not self.is_point_on_floor(hit.point - dd):
                    return False
                v4 = v2 - p.pos
                vn = p.vel.normalized()
                lerped = Vec2(
                    lerp_f32(f32(-hit.normal.x), vn.x, F32(0.5)),
                    lerp_f32(f32(-hit.normal.y), vn.y, F32(0.5)),
                )
                v5 = hit.point - lerped * f32(PLAYER_R_WU * F32(1.05))
                v7 = v4 - (v5 - p.pos)
                v8 = v7 - hit.normal * v7.dot(hit.normal)
                v2 = v5 + v8
                v3 = v2 + v8.normalized() * f32(DASH_DISTANCE - DASH_DISTANCE_INVULN)
        mid = (v2 + v3) * F32(0.5)
        return (
            not self.is_position_over_hazard(v2)
            and not self.is_position_over_hazard(mid)
            and not self.is_position_over_hazard(v3)
        )

    def is_lunge_safe(self, p: OraclePlayer, atk_dir: Vec2) -> bool:
        # Actor.IsLungeSafe (`Actor.cs:2492-2505`)
        ad = atk_dir.normalized()
        pos = p.pos + ad * ATTACK_DISTANCE
        hit = raycast_shapes(p.pos, ad, ATTACK_DISTANCE, self.obstacles)
        if hit is not None:
            pos = hit[1]
        return not self.is_position_over_hazard(pos)

    # ---- Collision queries ----

    def _circle_cast_obstacles(
        self,
        origin: Vec2,
        radius: np.float32,
        dir_u: Vec2,
        max_dist: np.float32,
        include_players_of: int | None,
        phasing: bool,
    ) -> CastHit | None:
        if float(max_dist) <= 1e-6 or float(dir_u.sqr_mag()) < 1e-8:
            return None
        best: CastHit | None = None
        for idx, obs in enumerate(self.obstacles):
            if obs.broken:
                continue
            if phasing and not obs.is_perimeter:
                continue
            h = circle_cast_shape(origin, radius, dir_u, max_dist, obs, ignore_start_overlap=True)
            if h is not None and (best is None or float(h[0]) < float(best.dist)):
                best = CastHit(
                    dist=h[0],
                    centroid=origin + dir_u * h[0],
                    point=h[1],
                    normal=h[2],
                    kind="obstacle",
                    index=idx,
                )
        if include_players_of is not None:
            for other in self.players:
                if other.slot == include_players_of or other.actor_state != "Alive":
                    continue
                h = _circle_cast_circle(
                    origin, radius, dir_u, max_dist, other.pos, PLAYER_R_WU, ignore_start_overlap=True
                )
                if h is not None and (best is None or float(h[0]) < float(best.dist)):
                    best = CastHit(
                        dist=h[0],
                        centroid=origin + dir_u * h[0],
                        point=h[1],
                        normal=h[2],
                        kind="player",
                        index=other.slot,
                    )
        return best

    # ---- Actor.cs / Player.cs exact actions & physics ----

    def _rotate_snap_to(self, p: OraclePlayer, direction: Vec2) -> None:
        p.last_rotation = direction.copy()
        p.last_input_move = direction.copy()
        if float(direction.sqr_mag()) > 1e-12:
            p.facing = f32(math.atan2(float(direction.y), float(direction.x)))

    def _stop_aiming(self, p: OraclePlayer) -> None:
        if p.is_aiming and float(p.input_move.mag()) > 0.0:
            p.aim_move_lag = F32(1.0)
        p.is_aiming = False
        p.aim_timer = F32(0.0)
        p.aim_power = F32(0.0)
        p.retrieve_charge = F32(0.0)

    def _stop_dash(self, p: OraclePlayer, recharge: bool = False, reduce_vel: bool = False) -> None:
        if p.dash_timer < p.dash_duration:
            p.dash_cooldown_timer = f32(p.dash_cooldown_timer - f32(p.dash_duration - p.dash_timer))
            p.dash_timer = p.dash_duration
        p.is_dashing = False
        if reduce_vel:
            p.vel = p.vel.clamp_magnitude(f32(SPEED_LIMIT * F32(0.5))) * F32(-0.5)
        if recharge:
            p.dash_cooldown_timer = F32(0.0)
            if not p.is_lunging:
                p.can_walk = True
                p.can_rotate = True
                p.can_dash = True

    def _stop_lunge(self, p: OraclePlayer, reduce_vel: bool = True) -> None:
        if p.lunge_timer > F32(0.0):
            p.lunge_timer = F32(0.0)
            if reduce_vel:
                p.vel = p.vel.clamp_magnitude(f32(SPEED_LIMIT * p.time_scaler)) * F32(0.5)
                p.vel = p.vel * F32(0.3)

    def start_pushback(
        self,
        p: OraclePlayer,
        direction: Vec2,
        duration: np.float32,
        stun_duration: np.float32 = F32(0.0),
    ) -> None:
        if p.actor_state != "Alive":
            return
        p.vel = p.vel + add_force(direction * F32(2.5) * p.time_scaler, DT) * p.slide_factor
        p.push_duration = f32(duration)
        p.push_timer = f32(duration)
        p.push_dir = direction.normalized()
        p.push_strength = f32(PUSH_SPEED * direction.mag())
        if float(stun_duration) > 0.0:
            p.stunned_dir = -direction
            p.push_stun_duration = f32(stun_duration)
            p.is_stunned = True
            p.stun_timer = F32(0.0)

    def reverse_dash(self, p: OraclePlayer) -> None:
        # Actor.ReverseDash (`Actor.cs:2257-2268`)
        p.dash_dir = -p.dash_dir
        p.is_dashing = True
        p.vel = p.dash_dir * f32(SPEED_LIMIT * F32(1.5) * p.time_scaler)
        p.vel_stored = p.vel * clamp01(f32(F32(1.0) - p.drag * DT))
        self._rotate_snap_to(p, p.dash_dir)
        if p.dash_timer > f32(p.dash_duration * F32(0.5)):
            p.dash_timer = f32(p.dash_duration * F32(0.5))

    def _fall_saved(self, p: OraclePlayer) -> None:
        if p.falls_saved <= 0:
            p.actor_state = "Alive"
            p.is_falling = False
            p.falls_saved += 1

    def trigger_dash(self, p: OraclePlayer) -> bool:
        if p.actor_state == "Dead" or p.is_stunned or p.is_lunging or not p.can_dash:
            return False
        if p.actor_state == "Falling":
            if p.fall_timer > FALL_AFFORDANCE or p.falls_saved != 0:
                return False
            self._fall_saved(p)
        if float(p.input_move.mag()) > 0.0:
            p.dash_dir = p.input_move.normalized()
        else:
            p.dash_dir = p.last_rotation.normalized()
        p.can_walk = False
        p.can_rotate = False
        p.can_dash = False
        self._stop_aiming(p)
        p.dash_timer = F32(0.0)
        p.dash_cooldown_timer = DASH_COOLDOWN
        p.dash_force = DASH_SPEED
        p.stop_dash_on_hazards = not self.is_dash_safe(p, p.dash_dir)
        p.is_dashing = True
        p.vel = p.vel + p.dash_dir * f32(SPEED_LIMIT * F32(1.5) * p.time_scaler)
        p.vel_stored = p.vel * clamp01(f32(F32(1.0) - p.drag * DT))
        self._rotate_snap_to(p, p.dash_dir)
        if p.caffeinated:
            p.dash_force = f32(p.dash_force * F32(1.25))
            p.dash_timer = f32(p.dash_duration * F32(0.2))
            p.dash_cooldown_timer = f32(DASH_COOLDOWN * F32(0.6))
        if p.dash_through_walls:
            p.phasing_wall = True
        return True

    def trigger_attack(self, p: OraclePlayer) -> bool:
        if p.actor_state != "Alive" or p.is_stunned or p.is_aiming:
            return False
        has_weapon = p.has_discs > 0
        can_disarm = (not has_weapon) and p.disarms_left > 0
        if not ((has_weapon and p.attacks_left > 0) or can_disarm):
            return False
        if p.dash_through_walls and any(circle_overlaps_shape(p.pos, F32(0.3), o) for o in self.obstacles):
            return False
        if p.is_dashing:
            self._stop_dash(p)
            p.phasing_wall = False
        p.attack_cooldown_timer = ATTACK_COOLDOWN_DURATION
        p.melee_timer = ATTACK_DURATION
        p.is_lunging = True
        p.lunge_cooldown_timer = LUNGE_COOLDOWN_DURATION
        p.lunge_timer = LUNGE_DURATION
        p.lunge_dir = p.last_input_move.normalized() if p.can_walk else p.last_rotation.normalized()
        self._rotate_snap_to(p, p.lunge_dir)
        p.stop_lunge_on_hazards = not self.is_lunge_safe(p, p.lunge_dir)
        p.vel = p.vel + p.lunge_dir * f32(SPEED_LIMIT * F32(0.66) * p.time_scaler * p.slide_factor)
        p.vel_stored = p.vel * clamp01(f32(F32(1.0) - p.drag * DT))
        if has_weapon:
            p.is_attacking = True
            p.attacks_left -= 1
            p.disarms_left = 0
        else:
            p.lunge_cooldown_timer = f32(p.lunge_cooldown_timer * F32(0.85))  # 0.425s
            p.is_disarming = True
            p.disarms_left -= 1
            p.attacks_left = 0
        # Player.Update() calls Attack() before Actor.Update() runs CooldownAttack()
        # in the same Update frame (Actor.cs:486, 2060-2090).
        p.attack_cooldown_timer = f32(p.attack_cooldown_timer - FRAME_DT * p.time_scaler)
        p.lunge_cooldown_timer = f32(p.lunge_cooldown_timer - FRAME_DT * p.time_scaler)
        p.can_walk = False
        p.can_rotate = False
        return True

    def _update_timers(self, p: OraclePlayer) -> None:
        """Unity Actor.Update() timers, one 60 fps frame per fixed step."""
        if p.attack_cooldown_timer > F32(0.0):
            p.attack_cooldown_timer = f32(p.attack_cooldown_timer - FRAME_DT * p.time_scaler)
        else:
            p.attack_cooldown_timer = F32(0.0)
            p.attacks_left = p.has_discs
            p.disarms_left = 1 if p.has_discs == 0 else 0

        if p.melee_timer > F32(0.0):
            p.melee_timer = f32(p.melee_timer - FRAME_DT * p.time_scaler)
        else:
            p.melee_timer = F32(0.0)
            p.is_attacking = False
            p.is_disarming = False

        if p.lunge_cooldown_timer > F32(0.0):
            p.lunge_cooldown_timer = f32(p.lunge_cooldown_timer - FRAME_DT * p.time_scaler)
            p.can_walk = False
            p.can_rotate = False
        else:
            p.lunge_cooldown_timer = F32(0.0)
            if p.is_lunging:
                p.can_walk = True
                p.can_rotate = True
            p.is_lunging = False

        if p.is_stunned and p.stun_timer < p.push_stun_duration:
            p.stun_timer = f32(p.stun_timer + FRAME_DT * p.time_scaler)
        elif p.is_stunned:
            p.is_stunned = False

        if p.is_falling:
            if p.fall_timer < p.fall_duration:
                if (
                    p.time_scaler == F32(1.0)
                    and p.fall_timer < FALL_AFFORDANCE
                    and not self.is_position_over_hazard(p.pos)
                    and p.actor_state == "Falling"
                ):
                    self._fall_saved(p)
                p.fall_timer = f32(p.fall_timer + FRAME_DT * p.time_scaler)
            else:
                p.is_falling = False
                if p.actor_state == "Falling":
                    p.actor_state = "Dead"
                    p.alive = False

    def _update_aim(self, p: OraclePlayer, throw_hold: bool) -> None:
        if p.actor_state != "Alive":
            return
        if throw_hold:
            if p.has_discs > 0 and p.retrieve_charge == F32(0.0):
                p.aim_timer = f32(p.aim_timer + FRAME_DT * p.time_scaler)
                if p.aim_timer >= AIM_START_TIME:
                    p.is_aiming = True
                    t = clamp01(f32(f32(p.aim_timer - AIM_START_TIME) / AIM_DURATION))
                    p.aim_power = clamp01(ease_in(t))
            elif p.aim_timer == F32(0.0) and not p.is_dashing and not p.is_lunging and p.thrown_discs_count > 0:
                if float(p.retrieve_charge) < 1.4:
                    p.retrieve_charge = f32(p.retrieve_charge + f32(FRAME_DT / RETRIEVE_CHARGE_DUR) * p.time_scaler)
        elif p.prev_throw_hold:
            self._stop_aiming(p)
        p.prev_throw_hold = throw_hold

    def _get_move_speed(self, p: OraclePlayer) -> np.float32:
        # Player.GetMoveSpeed (`Player.cs:1335-1373`)
        num = WALK_SPEED_UNARMED if p.is_disarmed else WALK_SPEED
        if p.caffeinated:
            num = f32(num * F32(1.4))
        if p.is_aiming:
            num = AIM_SPEED
        elif p.aim_move_lag > F32(0.0):
            p.aim_move_lag = f32(p.aim_move_lag - f32(DT * p.time_scaler * f32(F32(1.0) / AIM_MOVE_LAG_DUR)))
            num = lerp_f32(num, AIM_SPEED, ease_out(p.aim_move_lag))
        if p.retrieve_charge > F32(0.0):
            num = RETRIEVE_SPEED
        return f32(num * clamp_f32(p.time_scaler, 1.0, 1.75))

    def _calculate_walk(self, p: OraclePlayer) -> Vec2:
        if p.can_rotate:
            if float(p.input_move.mag()) > 0.0:
                p.last_input_move = p.input_move.copy()
            else:
                p.aim_move_lag = F32(0.0)
        if not p.can_walk or p.is_stunned or p.is_lunging or p.actor_state != "Alive":
            return Vec2()
        return p.input_move * self._get_move_speed(p)

    def _calculate_dash(self, p: OraclePlayer) -> Vec2:
        if p.is_dashing and p.dash_timer >= p.dash_duration:
            if p.dash_through_walls:
                if any(
                    circle_overlaps_shape(p.pos, F32(0.3), o)
                    for o in self.obstacles
                    if not o.broken and not o.is_perimeter
                ):
                    p.dash_timer = f32(p.dash_duration * F32(0.4))
                    if p.dash_cooldown_timer < p.dash_timer:
                        p.dash_cooldown_timer = p.dash_duration
                    return p.dash_dir * p.current_dash_amt
                p.phasing_wall = False
        if p.dash_timer < p.dash_duration:
            p.current_dash_amt = lerp_f32(p.dash_force, F32(0.0), ease_in(f32(p.dash_timer / p.dash_duration)))
            p.dash_timer = f32(p.dash_timer + DT * p.time_scaler)
            return p.dash_dir * p.current_dash_amt
        if p.is_dashing:
            p.is_dashing = False
            p.dash_timer = p.dash_duration
            p.phasing_wall = False
            if p.falls_saved > 0 and not self.is_position_over_hazard(p.pos):
                p.falls_saved = 0
        return Vec2()

    def _cooldown_dash(self, p: OraclePlayer) -> None:
        if p.dash_cooldown_timer > F32(0.0):
            p.dash_cooldown_timer = f32(p.dash_cooldown_timer - DT * p.time_scaler)
            if p.dash_cooldown_timer > F32(0.0):  # dashCooldownMoveThreshold == 0f
                p.can_walk = False
                p.can_rotate = False
            elif p.dash_cooldown_timer < p.dash_duration:
                p.can_walk = True
                p.can_rotate = True
                p.can_dash = True
        else:
            p.dash_cooldown_timer = F32(0.0)

    def _calculate_lunge(self, p: OraclePlayer) -> Vec2:
        if p.lunge_timer > F32(0.0):
            num = lerp_f32(F32(0.0), LUNGE_SPEED, cubic_in(f32(p.lunge_timer / LUNGE_DURATION)))
            p.lunge_timer = f32(p.lunge_timer - DT * p.time_scaler)
            return p.lunge_dir * num
        return Vec2()

    def _calculate_pushback(self, p: OraclePlayer) -> Vec2:
        if p.push_timer > F32(0.0) and not p.is_falling:
            t = f32(p.push_timer / p.push_duration)
            num = lerp_f32(F32(0.0), p.push_strength, t)
            p.push_timer = f32(p.push_timer - DT * p.time_scaler)
            return p.push_dir * num * DT
        p.push_timer = F32(0.0)
        p.push_strength = F32(0.0)
        return Vec2()

    def _check_for_squishing(self, p: OraclePlayer, depth: int = 0) -> None:
        if (p.is_dashing and p.dash_through_walls) or depth > 5:
            return
        r_check = f32(PLAYER_R_WU - F32(0.01))
        for obs in self.obstacles:
            if obs.broken:
                continue
            sdist, _, normal = signed_distance_shape(p.pos, obs)
            if float(sdist) < float(r_check):
                pen = f32(PLAYER_R_WU - sdist)
                push = normal * pen
                push_mag = push.mag()
                if float(push_mag) > 1e-6:
                    hit = self._circle_cast_obstacles(
                        p.pos, r_check, push.normalized(), push_mag, include_players_of=None, phasing=False
                    )
                    if hit is not None:
                        push = push - hit.normal * push.dot(hit.normal)
                    p.pos = p.pos + push
                    self._check_for_squishing(p, depth + 1)
                break

    def _player_collision_enter(self, a: OraclePlayer, b: OraclePlayer, normal: Vec2) -> None:
        # Actor.CollisionEnter2D (`Actor.cs:1165-1219`)
        if a.actor_state == "Dead":
            return
        if not a.is_lunging:
            a.vel = a.vel_stored.reflect(normal) * BOUNCINESS * a.slide_factor
        rel_refl = (a.vel_stored - b.vel_stored).reflect(normal)
        num = F32(1.0)
        if not a.is_dashing:
            if b.is_dashing:
                self._stop_aiming(a)
                self._stop_lunge(a)
                self.start_pushback(a, b.vel_stored.normalized() * f32(num * DASH_SPEED * F32(0.5)), F32(0.19), F32(0.4))
            else:
                a.vel = a.vel + b.vel_stored * f32(num * a.slide_factor)
                self.start_pushback(a, rel_refl, F32(0.2), F32(0.0))
        elif b.is_dashing:
            self.start_pushback(a, rel_refl * F32(0.75), F32(0.2), F32(0.66))
        else:
            if a.dash_timer < f32(a.dash_duration * F32(0.66)):
                a.dash_timer = f32(a.dash_duration * F32(0.66))
            a.vel = Vec2()

    def _collide_with_obstacles(self, p: OraclePlayer, mv: Vec2, depth: int = 0) -> Vec2:
        depth += 1
        mv_mag = mv.mag()
        if float(mv_mag) <= 0.0:
            return Vec2()
        mv_dir = mv.normalized()
        include_p = p.slot if p.actor_state == "Alive" else None
        hit = self._circle_cast_obstacles(p.pos, PLAYER_R_WU, mv_dir, f32(mv_mag * DT), include_p, p.phasing_wall)
        if hit is None:
            return mv
        if hit.kind == "obstacle":
            obs = self.obstacles[hit.index]
            if p.phasing_wall and obs.is_oob:
                self.reverse_dash(p)
                return p.vel
            if depth < 2:
                slid = mv - hit.normal * mv.dot(hit.normal) - mv_dir * F32(0.01)
                out = self._collide_with_obstacles(p, slid, depth)
            else:
                out = Vec2()
            p.vel = out
            return out
        # Player hit (`Actor.cs:991-1005`)
        other = self.players[hit.index]
        self._player_collision_enter(p, other, hit.normal)
        other_n = (other.pos - p.pos).normalized()
        self._player_collision_enter(other, p, other_n)
        return hit.centroid - p.pos - mv_dir * F32(0.01)

    def _slow_down_for_hazards(self, p: OraclePlayer, mv: Vec2) -> Vec2:
        if p.is_dashing or p.is_stunned or float(p.edge_assist) <= 0.0:
            return mv
        vec = p.pos.copy()
        if float(p.edge_assist) < 0.95:
            vec = vec + mv * DT * F32(0.5)
        hn, hits = self.get_hazard_normal(vec, f32(PLAYER_R_WU * F32(1.5)), f32(PLAYER_R_WU * F32(0.4)))
        if float(hn.sqr_mag()) <= 1e-12 or float(hn.dot(mv)) >= 0.0:
            return mv
        v2 = mv.copy()
        if float(p.edge_assist) >= 0.95 and not self.is_point_on_floor(vec):
            v2 = v2 + hn * f32(self._get_move_speed(p) * DT * F32(0.25))
        num = p.edge_assist
        if float(p.edge_assist) <= 0.95:
            num = f32(p.edge_assist * f32(max(1, min(5, hits)) / 5.0))
        return v2 - hn * f32(hn.dot(mv) * num)

    def _start_fall(self, p: OraclePlayer) -> None:
        v_norm = p.vel_stored.normalized()
        if (
            not self.is_position_over_hazard(p.pos - v_norm)
            and self.is_position_over_hazard(p.pos + v_norm * F32(2.0))
        ):
            p.vel = p.vel.normalized() * f32(SPEED_LIMIT * F32(0.6))
        else:
            p.vel = p.vel.clamp_magnitude(f32(SPEED_LIMIT * F32(0.33)))
        p.fall_timer = F32(0.0)
        p.actor_state = "Falling"
        p.slide_factor = F32(1.0)
        p.is_falling = True
        p.fall_duration = FALL_DURATION_CLIFF if self.is_cliff_level else FALL_DURATION_WATER
        self._rotate_snap_to(p, Vec2(F32(0.0), F32(-1.0)))

    def step(self, actions: list[tuple[float, float, bool, bool, bool]]) -> None:
        """Advance all players by one 60Hz locked Unity Update+FixedUpdate cycle."""
        self.tick += 1
        for i, p in enumerate(self.players):
            if p.actor_state == "Dead":
                continue
            mx, my, throw_hold, dash_btn, atk_btn = actions[i]
            inp = Vec2(f32(mx), f32(my))
            if float(inp.sqr_mag()) > 1.0:
                inp = inp.normalized()
            p.input_move = inp

            # 1. Update() phase (timers + edge actions)
            self._update_timers(p)
            if p.actor_state == "Dead":
                continue
            if atk_btn:
                self.trigger_attack(p)
            if dash_btn:
                self.trigger_dash(p)
            self._update_aim(p, throw_hold)

            # 2. FixedUpdate() phase (`Actor.cs:670-897`)
            if not p.is_dashing and not p.is_falling and p.actor_state == "Alive":
                if self.is_position_over_hazard(p.pos) and p.vel.mag() < f32(SPEED_LIMIT * F32(0.8)):
                    self._start_fall(p)

            p.is_on_wet_floor = self.is_point_on_wet_floor(p.pos)
            if (not p.is_dashing or p.dash_timer > f32(p.dash_duration * F32(0.8))) and p.is_on_wet_floor:
                p.slide_factor = SLIDE_FACTOR_MIN
                p.drag = DRAG_WET
            elif f32(F32(1.0) - p.slide_factor) < F32(0.1):
                p.slide_factor = F32(1.0)
                p.drag = DRAG_DRY
            else:
                t = f32(DT * SLIDE_RECOVERY_RATE)
                p.slide_factor = lerp_f32(p.slide_factor, F32(1.0), t)
                p.drag = lerp_f32(p.drag, DRAG_DRY, t)

            # Pushback BEFORE ApplyForces (`Actor.cs:738`)
            p.vel = p.vel + add_force(self._calculate_pushback(p), DT) * p.slide_factor

            # ApplyForces (`Actor.cs:871-897`)
            p.vel = p.vel + add_force(self._calculate_walk(p), DT) * p.time_scaler * p.slide_factor
            p.vel = p.vel + add_force(self._calculate_dash(p), DT) * p.time_scaler * p.slide_factor
            # StopDashOnHazards
            if (
                p.stop_dash_on_hazards
                and not p.can_walk
                and not p.is_stunned
                and p.dash_timer > f32(p.dash_duration * F32(0.5))
                and not (p.dash_through_walls and any(circle_overlaps_shape(p.pos, F32(0.3), o) for o in self.obstacles))
                and self.actor_will_move_into_hazard(p)
            ):
                self._stop_dash(p, recharge=False, reduce_vel=True)
            self._cooldown_dash(p)
            p.vel = p.vel + add_force(self._calculate_lunge(p), DT) * p.time_scaler * p.slide_factor
            if p.is_lunging and p.stop_lunge_on_hazards and self.actor_will_move_into_hazard(p):
                self._stop_lunge(p, reduce_vel=True)

            if p.can_rotate and not p.is_lunging and p.actor_state == "Alive":
                target_dir = p.stunned_dir if p.is_stunned else p.last_input_move
                p.last_rotation = target_dir.copy()
                p.facing = slerp_facing_rad(p.facing, target_dir, f32(DT * p.time_scaler * TURNING_SPEED))

            # MoveActor (`Actor.cs:844-869`)
            p.vel = p.vel * p.time_scaler
            if float(p.vel.mag()) > 0.0:
                drag_k = clamp01(f32(F32(1.0) - p.drag * DT * clamp_f32(p.time_scaler, 1.0, 4.0)))
                p.vel = p.vel * drag_k
            else:
                p.vel = Vec2()
            self._check_for_squishing(p)
            cap = f32(SPEED_LIMIT * (F32(2.0) if p.is_dashing else F32(1.0)) * p.time_scaler)
            p.vel = p.vel.clamp_magnitude(cap)
            mv = p.vel.copy()
            if float(mv.mag()) > 0.0:
                mv = self._collide_with_obstacles(p, mv, 0)
                mv = self._slow_down_for_hazards(p, mv)
            p.pos = p.pos + mv * DT
            p.vel_stored = p.vel.copy()
            p.vel = p.vel / p.time_scaler
