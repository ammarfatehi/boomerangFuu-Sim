use crate::config::{Aabb, Bounds, Shape, ShapeKind};

/// Box2D polygon skin knob (wu). Set to 0.0 per Unity 2022.3 TOI + CheckForSquishing analysis;
/// kept as a named constant for easy 1-line tuning if live traces ever show a standoff bias.
#[allow(dead_code)]
pub const POLYGON_SKIN_WU: f32 = 0.0;

/// Minimum translation vector (dx, dy) and unit normal (nx, ny) to push a circle out of a shape.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct CollisionMtv {
    pub push_x: f32,
    pub push_y: f32,
    pub normal_x: f32,
    pub normal_y: f32,
}

/// Result of a swept 2D circle cast (mirrors Unity Physics2D.CircleCast / RaycastHit2D).
#[derive(Debug, Clone, Copy)]
pub struct CircleCastHit {
    pub dist: f32,
    pub centroid_x: f32,
    pub centroid_y: f32,
    pub point_x: f32,
    pub point_y: f32,
    pub normal_x: f32,
    pub normal_y: f32,
}

#[inline]
pub fn point_in_shape(px: f32, py: f32, shape: &Shape) -> bool {
    let a = shape.aabb;
    if px < a.min_x || px > a.max_x || py < a.min_y || py > a.max_y {
        return false;
    }
    if !shape.parts.is_empty() {
        return shape.parts.iter().any(|p| point_in_shape(px, py, p));
    }
    match &shape.kind {
        ShapeKind::Obb {
            cx,
            cy,
            half_w,
            half_h,
            cos_a,
            sin_a,
        } => {
            let dx = px - cx;
            let dy = py - cy;
            let lx = dx * cos_a + dy * sin_a;
            let ly = -dx * sin_a + dy * cos_a;
            lx.abs() <= *half_w && ly.abs() <= *half_h
        }
        ShapeKind::Circle { cx, cy, radius } => {
            let dx = px - cx;
            let dy = py - cy;
            dx * dx + dy * dy <= radius * radius
        }
        ShapeKind::Polygon { vertices, .. } => point_in_polygon(px, py, vertices),
    }
}

#[inline]
pub fn point_in_polygon(px: f32, py: f32, vertices: &[(f32, f32)]) -> bool {
    let n = vertices.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = vertices[i];
        let (xj, yj) = vertices[j];
        let intersects = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

#[inline]
fn closest_point_on_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> (f32, f32) {
    let abx = bx - ax;
    let aby = by - ay;
    let len_sq = abx * abx + aby * aby;
    if len_sq <= 1e-12 {
        return (ax, ay);
    }
    let t = (((px - ax) * abx + (py - ay) * aby) / len_sq).clamp(0.0, 1.0);
    (ax + abx * t, ay + aby * t)
}

/// Compute MTV to separate a circle (px, py, r) from a Shape. Returns None if not overlapping.
#[inline]
pub fn circle_shape_mtv(px: f32, py: f32, r: f32, shape: &Shape) -> Option<CollisionMtv> {
    let a = shape.aabb;
    if px + r < a.min_x || px - r > a.max_x || py + r < a.min_y || py - r > a.max_y {
        return None;
    }
    match &shape.kind {
        ShapeKind::Obb {
            cx,
            cy,
            half_w,
            half_h,
            cos_a,
            sin_a,
        } => {
            let dx = px - cx;
            let dy = py - cy;
            let lx = dx * cos_a + dy * sin_a;
            let ly = -dx * sin_a + dy * cos_a;

            let clamped_x = lx.clamp(-*half_w, *half_w);
            let clamped_y = ly.clamp(-*half_h, *half_h);
            let diff_x = lx - clamped_x;
            let diff_y = ly - clamped_y;
            let dist_sq = diff_x * diff_x + diff_y * diff_y;

            if dist_sq > 1e-12 {
                if dist_sq >= r * r {
                    return None;
                }
                let dist = dist_sq.sqrt();
                let lnx = diff_x / dist;
                let lny = diff_y / dist;
                let pen = r - dist;
                let nx = lnx * cos_a - lny * sin_a;
                let ny = lnx * sin_a + lny * cos_a;
                Some(CollisionMtv {
                    push_x: nx * pen,
                    push_y: ny * pen,
                    normal_x: nx,
                    normal_y: ny,
                })
            } else {
                let pen_x = half_w - lx.abs() + r;
                let pen_y = half_h - ly.abs() + r;
                let (lnx, lny, pen) = if pen_x < pen_y {
                    (if lx >= 0.0 { 1.0 } else { -1.0 }, 0.0, pen_x)
                } else {
                    (0.0, if ly >= 0.0 { 1.0 } else { -1.0 }, pen_y)
                };
                let nx = lnx * cos_a - lny * sin_a;
                let ny = lnx * sin_a + lny * cos_a;
                Some(CollisionMtv {
                    push_x: nx * pen,
                    push_y: ny * pen,
                    normal_x: nx,
                    normal_y: ny,
                })
            }
        }
        ShapeKind::Circle { cx, cy, radius } => {
            let dx = px - cx;
            let dy = py - cy;
            let min_d = r + radius;
            let dist_sq = dx * dx + dy * dy;
            if dist_sq >= min_d * min_d {
                return None;
            }
            let dist = dist_sq.sqrt();
            let (nx, ny) = if dist > 1e-6 {
                (dx / dist, dy / dist)
            } else {
                (1.0, 0.0)
            };
            let pen = min_d - dist;
            Some(CollisionMtv {
                push_x: nx * pen,
                push_y: ny * pen,
                normal_x: nx,
                normal_y: ny,
            })
        }
        ShapeKind::Polygon {
            vertices,
            cx,
            cy,
            bounding_radius,
        } => {
            let bdx = px - cx;
            let bdy = py - cy;
            let max_r = bounding_radius + r;
            if bdx * bdx + bdy * bdy > max_r * max_r {
                return None;
            }
            let n = vertices.len();
            if n < 3 {
                return None;
            }
            let mut best_dist_sq = f32::INFINITY;
            let mut best_qx = 0.0;
            let mut best_qy = 0.0;
            for i in 0..n {
                let (ax, ay) = vertices[i];
                let (bx, by) = vertices[(i + 1) % n];
                let (qx, qy) = closest_point_on_segment(px, py, ax, ay, bx, by);
                let dx = px - qx;
                let dy = py - qy;
                let d2 = dx * dx + dy * dy;
                if d2 < best_dist_sq {
                    best_dist_sq = d2;
                    best_qx = qx;
                    best_qy = qy;
                }
            }
            let inside = point_in_polygon(px, py, vertices);
            if !inside && best_dist_sq >= r * r {
                return None;
            }
            let dist = best_dist_sq.sqrt();
            let (nx, ny) = if dist > 1e-6 {
                if inside {
                    ((best_qx - px) / dist, (best_qy - py) / dist)
                } else {
                    ((px - best_qx) / dist, (py - best_qy) / dist)
                }
            } else {
                let ddx = px - cx;
                let ddy = py - cy;
                let dl = (ddx * ddx + ddy * ddy).sqrt();
                if dl > 1e-6 {
                    (ddx / dl, ddy / dl)
                } else {
                    (1.0, 0.0)
                }
            };
            let pen = if inside { dist + r } else { r - dist };
            Some(CollisionMtv {
                push_x: nx * pen,
                push_y: ny * pen,
                normal_x: nx,
                normal_y: ny,
            })
        }
    }
}

/// Fast ray-vs-AABB slab rejection test with precomputed reciprocals.
#[inline]
pub fn ray_hits_aabb_inv(
    ox: f32,
    oy: f32,
    dx: f32,
    dy: f32,
    inv_dx: f32,
    inv_dy: f32,
    max_dist: f32,
    a: Aabb,
) -> bool {
    let mut t_min = 0.0f32;
    let mut t_max = max_dist;
    if dx.abs() < 1e-8 {
        if ox < a.min_x || ox > a.max_x {
            return false;
        }
    } else {
        let mut t1 = (a.min_x - ox) * inv_dx;
        let mut t2 = (a.max_x - ox) * inv_dx;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        t_min = t_min.max(t1);
        t_max = t_max.min(t2);
        if t_min > t_max {
            return false;
        }
    }
    if dy.abs() < 1e-8 {
        if oy < a.min_y || oy > a.max_y {
            return false;
        }
    } else {
        let mut t1 = (a.min_y - oy) * inv_dy;
        let mut t2 = (a.max_y - oy) * inv_dy;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        t_min = t_min.max(t1);
        t_max = t_max.min(t2);
        if t_min > t_max {
            return false;
        }
    }
    t_max >= 0.0 && t_min <= max_dist
}

/// Raycast from origin (ox, oy) in unit direction (dx, dy) against a shape using precomputed reciprocals.
/// Returns distance t in [0, max_dist] if hit.
#[inline]
pub fn ray_shape_dist_inv(
    ox: f32,
    oy: f32,
    dx: f32,
    dy: f32,
    inv_dx: f32,
    inv_dy: f32,
    max_dist: f32,
    shape: &Shape,
) -> Option<f32> {
    let a = shape.aabb;
    if !ray_hits_aabb_inv(ox, oy, dx, dy, inv_dx, inv_dy, max_dist, a) {
        return None;
    }
    match &shape.kind {
        ShapeKind::Obb {
            cx,
            cy,
            half_w,
            half_h,
            cos_a,
            sin_a,
        } => {
            let rx = ox - cx;
            let ry = oy - cy;
            let lox = rx * cos_a + ry * sin_a;
            let loy = -rx * sin_a + ry * cos_a;
            let ldx = dx * cos_a + dy * sin_a;
            let ldy = -dx * sin_a + dy * cos_a;

            let mut t_min = 0.0f32;
            let mut t_max = max_dist;

            if ldx.abs() < 1e-8 {
                if lox.abs() > *half_w {
                    return None;
                }
            } else {
                let inv = 1.0 / ldx;
                let mut t1 = (-half_w - lox) * inv;
                let mut t2 = (half_w - lox) * inv;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                t_min = t_min.max(t1);
                t_max = t_max.min(t2);
                if t_min > t_max {
                    return None;
                }
            }

            if ldy.abs() < 1e-8 {
                if loy.abs() > *half_h {
                    return None;
                }
            } else {
                let inv = 1.0 / ldy;
                let mut t1 = (-half_h - loy) * inv;
                let mut t2 = (half_h - loy) * inv;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                t_min = t_min.max(t1);
                t_max = t_max.min(t2);
                if t_min > t_max {
                    return None;
                }
            }

            if t_min >= 0.0 && t_min <= max_dist {
                Some(t_min)
            } else {
                None
            }
        }
        ShapeKind::Circle { cx, cy, radius } => {
            let fx = ox - cx;
            let fy = oy - cy;
            let c = fx * fx + fy * fy - radius * radius;
            if c <= 0.0 {
                return Some(0.0);
            }
            let b = fx * dx + fy * dy;
            if b > 0.0 {
                return None;
            }
            let disc = b * b - c;
            if disc < 0.0 {
                return None;
            }
            let t = -b - disc.sqrt();
            if t >= 0.0 && t <= max_dist {
                Some(t)
            } else {
                None
            }
        }
        ShapeKind::Polygon { vertices, .. } => {
            if ox >= a.min_x
                && ox <= a.max_x
                && oy >= a.min_y
                && oy <= a.max_y
                && point_in_polygon(ox, oy, vertices)
            {
                return Some(0.0);
            }
            let n = vertices.len();
            if n < 3 {
                return None;
            }
            let mut best = max_dist;
            let mut hit = false;
            for i in 0..n {
                let (ax, ay) = vertices[i];
                let (bx, by) = vertices[(i + 1) % n];
                let ex = bx - ax;
                let ey = by - ay;
                let denom = dx * ey - dy * ex;
                if denom.abs() < 1e-8 {
                    continue;
                }
                let qpx = ax - ox;
                let qpy = ay - oy;
                let inv_denom = 1.0 / denom;
                let t = (qpx * ey - qpy * ex) * inv_denom;
                if t < 0.0 || t > best {
                    continue;
                }
                let u = (qpx * dy - qpy * dx) * inv_denom;
                if (0.0..=1.0).contains(&u) {
                    best = t;
                    hit = true;
                }
            }
            if hit {
                Some(best)
            } else {
                None
            }
        }
    }
}

/// Raycast from origin (ox, oy) in unit direction (dx, dy) against a shape.
/// Returns distance t in [0, max_dist] if hit.
#[inline]
pub fn ray_shape_dist(ox: f32, oy: f32, dx: f32, dy: f32, max_dist: f32, shape: &Shape) -> Option<f32> {
    let inv_dx = if dx.abs() < 1e-8 { 0.0 } else { 1.0 / dx };
    let inv_dy = if dy.abs() < 1e-8 { 0.0 } else { 1.0 / dy };
    ray_shape_dist_inv(ox, oy, dx, dy, inv_dx, inv_dy, max_dist, shape)
}

/// Raycast from inside bounds to the boundary box using precomputed reciprocals.
#[inline]
pub fn ray_bounds_dist_inv(
    ox: f32,
    oy: f32,
    dx: f32,
    dy: f32,
    inv_dx: f32,
    inv_dy: f32,
    max_dist: f32,
    bounds: &Bounds,
) -> f32 {
    let mut best = max_dist;
    if dx > 1e-8 {
        let t = (bounds.max_x - ox) * inv_dx;
        if t >= 0.0 && t < best {
            best = t;
        }
    } else if dx < -1e-8 {
        let t = (bounds.min_x - ox) * inv_dx;
        if t >= 0.0 && t < best {
            best = t;
        }
    }
    if dy > 1e-8 {
        let t = (bounds.max_y - oy) * inv_dy;
        if t >= 0.0 && t < best {
            best = t;
        }
    } else if dy < -1e-8 {
        let t = (bounds.min_y - oy) * inv_dy;
        if t >= 0.0 && t < best {
            best = t;
        }
    }
    best.max(0.0)
}

/// Raycast from inside bounds to the boundary box.
#[allow(dead_code)]
#[inline]
pub fn ray_bounds_dist(ox: f32, oy: f32, dx: f32, dy: f32, max_dist: f32, bounds: &Bounds) -> f32 {
    let inv_dx = if dx.abs() < 1e-8 { 0.0 } else { 1.0 / dx };
    let inv_dy = if dy.abs() < 1e-8 { 0.0 } else { 1.0 / dy };
    ray_bounds_dist_inv(ox, oy, dx, dy, inv_dx, inv_dy, max_dist, bounds)
}

#[inline]
pub fn wrap_angle(mut a: f32) -> f32 {
    const PI: f32 = std::f32::consts::PI;
    const TWO_PI: f32 = std::f32::consts::TAU;
    while a > PI {
        a -= TWO_PI;
    }
    while a < -PI {
        a += TWO_PI;
    }
    a
}

#[inline]
pub fn clamp_magnitude(vx: &mut f32, vy: &mut f32, max_len: f32) {
    let len_sq = (*vx) * (*vx) + (*vy) * (*vy);
    if len_sq > max_len * max_len && len_sq > 1e-12 {
        let scale = max_len / len_sq.sqrt();
        *vx *= scale;
        *vy *= scale;
    }
}

/// Fast AABB overlap test against a swept circle segment from `(ox, oy)` to `(ex, ey)` padded by `pad`.
#[inline]
fn aabb_overlaps_swept_segment(a: Aabb, ox: f32, oy: f32, ex: f32, ey: f32, pad: f32) -> bool {
    let min_x = ox.min(ex) - pad;
    let max_x = ox.max(ex) + pad;
    let min_y = oy.min(ey) - pad;
    let max_y = oy.max(ey) + pad;
    !(max_x < a.min_x || min_x > a.max_x || max_y < a.min_y || min_y > a.max_y)
}

/// Signed distance from point `(px, py)` to a `Shape`.
/// Returns `(signed_dist, closest_x, closest_y, outward_nx, outward_ny)`.
/// `signed_dist < 0` when `(px, py)` is strictly inside the shape.
#[inline]
pub fn signed_distance_shape(px: f32, py: f32, shape: &Shape) -> (f32, f32, f32, f32, f32) {
    if !shape.parts.is_empty() {
        let mut best = (f32::INFINITY, px, py, 0.0, 1.0);
        for p in &shape.parts {
            let d = signed_distance_shape(px, py, p);
            if d.0 < best.0 {
                best = d;
            }
        }
        return best;
    }
    match &shape.kind {
        ShapeKind::Circle { cx, cy, radius } => {
            let dx = px - cx;
            let dy = py - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let (nx, ny) = if dist > 1e-6 {
                (dx / dist, dy / dist)
            } else {
                (0.0, 1.0)
            };
            (dist - *radius, cx + nx * *radius, cy + ny * *radius, nx, ny)
        }
        ShapeKind::Obb {
            cx,
            cy,
            half_w,
            half_h,
            cos_a,
            sin_a,
        } => {
            let dx = px - cx;
            let dy = py - cy;
            let lx = dx * cos_a + dy * sin_a;
            let ly = -dx * sin_a + dy * cos_a;
            let clx = lx.clamp(-*half_w, *half_w);
            let cly = ly.clamp(-*half_h, *half_h);
            let inside = lx.abs() < *half_w && ly.abs() < *half_h;
            if !inside {
                let ddx = lx - clx;
                let ddy = ly - cly;
                let dist = (ddx * ddx + ddy * ddy).sqrt();
                let (lnx, lny) = if dist > 1e-6 {
                    (ddx / dist, ddy / dist)
                } else {
                    // On boundary: pick nearest face normal
                    let dx_e = (*half_w - lx.abs()).abs();
                    let dy_e = (*half_h - ly.abs()).abs();
                    if dx_e <= dy_e {
                        (if lx >= 0.0 { 1.0 } else { -1.0 }, 0.0)
                    } else {
                        (0.0, if ly >= 0.0 { 1.0 } else { -1.0 })
                    }
                };
                let wx = cx + clx * cos_a - cly * sin_a;
                let wy = cy + clx * sin_a + cly * cos_a;
                let nx = lnx * cos_a - lny * sin_a;
                let ny = lnx * sin_a + lny * cos_a;
                (dist, wx, wy, nx, ny)
            } else {
                let dx_pos = *half_w - lx;
                let dx_neg = *half_w + lx;
                let dy_pos = *half_h - ly;
                let dy_neg = *half_h + ly;
                let min_d = dx_pos.min(dx_neg).min(dy_pos).min(dy_neg);
                let (lnx, lny, blx, bly) = if min_d == dx_pos {
                    (1.0, 0.0, *half_w, ly)
                } else if min_d == dx_neg {
                    (-1.0, 0.0, -*half_w, ly)
                } else if min_d == dy_pos {
                    (0.0, 1.0, lx, *half_h)
                } else {
                    (0.0, -1.0, lx, -*half_h)
                };
                let wx = cx + blx * cos_a - bly * sin_a;
                let wy = cy + blx * sin_a + bly * cos_a;
                let nx = lnx * cos_a - lny * sin_a;
                let ny = lnx * sin_a + lny * cos_a;
                (-min_d, wx, wy, nx, ny)
            }
        }
        ShapeKind::Polygon { vertices, cx, cy, .. } => {
            let n = vertices.len();
            if n < 3 {
                return (f32::INFINITY, px, py, 0.0, 1.0);
            }
            let mut best_sq = f32::INFINITY;
            let mut best_qx = px;
            let mut best_qy = py;
            for i in 0..n {
                let (ax, ay) = vertices[i];
                let (bx, by) = vertices[(i + 1) % n];
                let (qx, qy) = closest_point_on_segment(px, py, ax, ay, bx, by);
                let dx = px - qx;
                let dy = py - qy;
                let sq = dx * dx + dy * dy;
                if sq < best_sq {
                    best_sq = sq;
                    best_qx = qx;
                    best_qy = qy;
                }
            }
            let dist = best_sq.sqrt();
            let inside = point_in_polygon(px, py, vertices);
            let (nx, ny) = if dist > 1e-6 {
                if inside {
                    ((best_qx - px) / dist, (best_qy - py) / dist)
                } else {
                    ((px - best_qx) / dist, (py - best_qy) / dist)
                }
            } else {
                let ddx = px - cx;
                let ddy = py - cy;
                let dl = (ddx * ddx + ddy * ddy).sqrt();
                if dl > 1e-6 {
                    (ddx / dl, ddy / dl)
                } else {
                    (0.0, 1.0)
                }
            };
            let sdist = if inside { -dist } else { dist };
            (sdist, best_qx, best_qy, nx, ny)
        }
    }
}

/// Cut a simple polygon into convex pieces of at most 8 corners (b2_maxPolygonVertices): ears, then
/// merge neighbours while the result stays convex. A convex polygon comes back as one piece.
pub fn convex_pieces(poly: &[(f32, f32)]) -> Vec<Vec<(f32, f32)>> {
    let cross = |a: (f32, f32), b: (f32, f32), c: (f32, f32)| {
        (b.0 as f64 - a.0 as f64) * (c.1 as f64 - b.1 as f64) - (b.1 as f64 - a.1 as f64) * (c.0 as f64 - b.0 as f64)
    };
    let n = poly.len();
    if n < 4 {
        return vec![poly.to_vec()];
    }
    let area: f64 = (0..n).map(|i| {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        a.0 as f64 * b.1 as f64 - b.0 as f64 * a.1 as f64
    }).sum();
    let mut idx: Vec<usize> = if area >= 0.0 { (0..n).collect() } else { (0..n).rev().collect() };
    let convex = |p: &[usize]| (0..p.len()).all(|i| cross(poly[p[i]], poly[p[(i + 1) % p.len()]], poly[p[(i + 2) % p.len()]]) >= -1e-7);
    if convex(&idx) {
        return vec![poly.to_vec()];
    }
    let mut pieces: Vec<Vec<usize>> = Vec::new();
    while idx.len() > 3 {
        let m = idx.len();
        let ear = (0..m).find(|&i| {
            let (a, b, c) = (idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]);
            cross(poly[a], poly[b], poly[c]) > 1e-9
                && !idx.iter().any(|&k| {
                    k != a && k != b && k != c
                        && cross(poly[a], poly[b], poly[k]) >= 0.0
                        && cross(poly[b], poly[c], poly[k]) >= 0.0
                        && cross(poly[c], poly[a], poly[k]) >= 0.0
                })
        });
        // no proper ear left: drop a corner that adds no area
        let i = ear.unwrap_or_else(|| {
            let turn = |i: usize| cross(poly[idx[(i + m - 1) % m]], poly[idx[i]], poly[idx[(i + 1) % m]]).abs();
            (0..m).min_by(|&p, &q| turn(p).total_cmp(&turn(q))).unwrap()
        });
        if ear.is_some() {
            pieces.push(vec![idx[(i + m - 1) % m], idx[i], idx[(i + 1) % m]]);
        }
        idx.remove(i);
    }
    pieces.push(idx);
    'merge: loop {
        for p in 0..pieces.len() {
            for q in p + 1..pieces.len() {
                let (a, b) = (&pieces[p], &pieces[q]);
                if a.len() + b.len() - 2 > 8 {
                    continue;
                }
                for i in 0..a.len() {
                    let (u, v) = (a[i], a[(i + 1) % a.len()]);
                    let Some(j) = (0..b.len()).find(|&j| b[j] == v && b[(j + 1) % b.len()] == u) else { continue };
                    let mut joined: Vec<usize> = (0..a.len()).map(|k| a[(i + 1 + k) % a.len()]).collect(); // v .. u
                    joined.extend((2..b.len()).map(|k| b[(j + k) % b.len()]));
                    if convex(&joined) {
                        pieces[p] = joined;
                        pieces.remove(q);
                        continue 'merge;
                    }
                }
            }
        }
        break;
    }
    pieces.into_iter().map(|p| p.into_iter().map(|i| poly[i]).collect()).collect()
}

/// Fast circle-vs-shape overlap check (Unity `Physics2D.OverlapCircle`).
#[inline]
pub fn overlap_circle_shape(px: f32, py: f32, r: f32, shape: &Shape) -> bool {
    let a = shape.aabb;
    if px + r < a.min_x || px - r > a.max_x || py + r < a.min_y || py - r > a.max_y {
        return false;
    }
    let (sdist, _, _, _, _) = signed_distance_shape(px, py, shape);
    sdist < r
}

/// Swept circle cast against a target circle `(cx, cy, cr)`.
/// `dx, dy` MUST be unit length.
#[inline]
pub fn circle_cast_circle(
    ox: f32,
    oy: f32,
    r: f32,
    dx: f32,
    dy: f32,
    max_dist: f32,
    cx: f32,
    cy: f32,
    cr: f32,
    start_in_colliders: bool,
) -> Option<CircleCastHit> {
    let r_sum = r + cr;
    let ocx = ox - cx;
    let ocy = oy - cy;
    let oc_sq = ocx * ocx + ocy * ocy;
    let r_sum_sq = r_sum * r_sum;
    let b = ocx * dx + ocy * dy;
    let eps = 1e-4;

    if oc_sq < (r_sum - eps).max(0.0).powi(2) {
        if !start_in_colliders {
            return None;
        }
        let dist_c = oc_sq.sqrt();
        let (nx, ny) = if dist_c > 1e-6 {
            (ocx / dist_c, ocy / dist_c)
        } else {
            (-dx, -dy)
        };
        return Some(CircleCastHit {
            dist: 0.0,
            centroid_x: ox,
            centroid_y: oy,
            point_x: cx + nx * cr,
            point_y: cy + ny * cr,
            normal_x: nx,
            normal_y: ny,
        });
    }

    if b >= 0.0 {
        return None; // Moving away or parallel
    }

    if oc_sq <= r_sum_sq {
        // Flush contact moving inward
        let dist_c = oc_sq.sqrt();
        let (nx, ny) = if dist_c > 1e-6 {
            (ocx / dist_c, ocy / dist_c)
        } else {
            (-dx, -dy)
        };
        return Some(CircleCastHit {
            dist: 0.0,
            centroid_x: ox,
            centroid_y: oy,
            point_x: cx + nx * cr,
            point_y: cy + ny * cr,
            normal_x: nx,
            normal_y: ny,
        });
    }

    let c = oc_sq - r_sum_sq;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    if t < 0.0 || t > max_dist {
        return None;
    }
    let cent_x = ox + dx * t;
    let cent_y = oy + dy * t;
    let n_dx = cent_x - cx;
    let n_dy = cent_y - cy;
    let n_len = (n_dx * n_dx + n_dy * n_dy).sqrt().max(1e-6);
    let nx = n_dx / n_len;
    let ny = n_dy / n_len;
    Some(CircleCastHit {
        dist: t,
        centroid_x: cent_x,
        centroid_y: cent_y,
        point_x: cx + nx * cr,
        point_y: cy + ny * cr,
        normal_x: nx,
        normal_y: ny,
    })
}

/// Swept circle cast against a 2D line segment `(ax, ay) -> (bx, by)`.
/// `dx, dy` MUST be unit length.
#[inline]
fn circle_cast_segment(
    ox: f32,
    oy: f32,
    r: f32,
    dx: f32,
    dy: f32,
    max_dist: f32,
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    start_in_colliders: bool,
) -> Option<CircleCastHit> {
    let abx = bx - ax;
    let aby = by - ay;
    let ab_len = (abx * abx + aby * aby).sqrt();
    if ab_len < 1e-6 {
        return circle_cast_circle(ox, oy, r, dx, dy, max_dist, ax, ay, 0.0, start_in_colliders);
    }
    let ab_dx = abx / ab_len;
    let ab_dy = aby / ab_len;
    let mut best: Option<CircleCastHit> = None;

    let n_base_x = -ab_dy;
    let n_base_y = ab_dx;
    let eps = 1e-4;

    for sign in [1.0f32, -1.0f32] {
        let nx = n_base_x * sign;
        let ny = n_base_y * sign;
        let denom = dx * nx + dy * ny;
        let signed_d = (ox - ax) * nx + (oy - ay) * ny;
        if signed_d >= r - eps {
            if denom < -1e-6 {
                let t = ((r - signed_d) / denom).max(0.0);
                if t <= max_dist {
                    let cent_x = ox + dx * t;
                    let cent_y = oy + dy * t;
                    let proj = (cent_x - ax) * ab_dx + (cent_y - ay) * ab_dy;
                    if proj >= 0.0 && proj <= ab_len {
                        let pt_x = ax + ab_dx * proj;
                        let pt_y = ay + ab_dy * proj;
                        if best.map_or(true, |b| t < b.dist) {
                            best = Some(CircleCastHit {
                                dist: t,
                                centroid_x: cent_x,
                                centroid_y: cent_y,
                                point_x: pt_x,
                                point_y: pt_y,
                                normal_x: nx,
                                normal_y: ny,
                            });
                        }
                    }
                }
            }
        } else if start_in_colliders && signed_d > -r {
            let proj = (ox - ax) * ab_dx + (oy - ay) * ab_dy;
            if proj >= 0.0 && proj <= ab_len {
                let pt_x = ax + ab_dx * proj;
                let pt_y = ay + ab_dy * proj;
                let diff_x = ox - pt_x;
                let diff_y = oy - pt_y;
                let d2 = diff_x * diff_x + diff_y * diff_y;
                if d2 <= r * r {
                    let dl = d2.sqrt();
                    let (hnx, hny) = if dl > 1e-6 {
                        (diff_x / dl, diff_y / dl)
                    } else {
                        (nx, ny)
                    };
                    return Some(CircleCastHit {
                        dist: 0.0,
                        centroid_x: ox,
                        centroid_y: oy,
                        point_x: pt_x,
                        point_y: pt_y,
                        normal_x: hnx,
                        normal_y: hny,
                    });
                }
            }
        }
    }

    for (epx, epy) in [(ax, ay), (bx, by)] {
        if let Some(h) =
            circle_cast_circle(ox, oy, r, dx, dy, max_dist, epx, epy, 0.0, start_in_colliders)
        {
            if best.map_or(true, |b| h.dist < b.dist) {
                best = Some(h);
            }
        }
    }

    best
}

/// Swept 2D circle cast against a `Shape` (mirrors Unity `Physics2D.CircleCast` with
/// `queriesStartInColliders = start_in_colliders`, which is `false` in Boomerang Fu).
/// `dx, dy` MUST be unit length.
#[inline]
pub fn circle_cast_shape(
    ox: f32,
    oy: f32,
    r: f32,
    dx: f32,
    dy: f32,
    max_dist: f32,
    shape: &Shape,
    start_in_colliders: bool,
) -> Option<CircleCastHit> {
    if max_dist <= 1e-7 {
        return None;
    }
    let ex = ox + dx * max_dist;
    let ey = oy + dy * max_dist;
    if !aabb_overlaps_swept_segment(shape.aabb, ox, oy, ex, ey, r + 1e-3) {
        return None;
    }
    if !shape.parts.is_empty() {
        let hits = shape.parts.iter().filter_map(|p| circle_cast_shape(ox, oy, r, dx, dy, max_dist, p, start_in_colliders));
        return hits.min_by(|a, b| a.dist.total_cmp(&b.dist));
    }

    // Check starting overlap (`queriesStartInColliders = false` ignores colliders already
    // deeply penetrated by > 1e-4, while preserving flush-wall hits at `sdist ≈ r`).
    let (sdist, pt_x, pt_y, nx, ny) = signed_distance_shape(ox, oy, shape);
    // Box2D counts shapes within twice the contact offset (Physics2DSettings 0.01 wu each) as
    // touching, not overlapping: a cast moving into them hits at distance 0 even with
    // queriesStartInColliders off (real players pinned against bamboo don't move when dashing).
    const CONTACT_SKIN_PD: f32 = 0.02 / 1.7556;
    if !start_in_colliders
        && sdist < r - 1e-4
        && sdist >= r - CONTACT_SKIN_PD
        && dx * nx + dy * ny < 0.0
    {
        return Some(CircleCastHit {
            dist: 0.0,
            centroid_x: ox,
            centroid_y: oy,
            point_x: pt_x,
            point_y: pt_y,
            normal_x: nx,
            normal_y: ny,
        });
    }
    if sdist < r - 1e-4 {
        if !start_in_colliders {
            return None;
        }
        return Some(CircleCastHit {
            dist: 0.0,
            centroid_x: ox,
            centroid_y: oy,
            point_x: pt_x,
            point_y: pt_y,
            normal_x: nx,
            normal_y: ny,
        });
    }

    match &shape.kind {
        ShapeKind::Circle { cx, cy, radius } => {
            circle_cast_circle(ox, oy, r, dx, dy, max_dist, *cx, *cy, *radius, start_in_colliders)
        }
        ShapeKind::Obb {
            cx,
            cy,
            half_w,
            half_h,
            cos_a,
            sin_a,
        } => {
            let ux = half_w * cos_a;
            let uy = half_w * sin_a;
            let vx = -half_h * sin_a;
            let vy = half_h * cos_a;
            let verts = [
                (cx - ux - vx, cy - uy - vy),
                (cx + ux - vx, cy + uy - vy),
                (cx + ux + vx, cy + uy + vy),
                (cx - ux + vx, cy - uy + vy),
            ];
            let mut best: Option<CircleCastHit> = None;
            for i in 0..4 {
                let (ax, ay) = verts[i];
                let (bx, by) = verts[(i + 1) % 4];
                if let Some(h) = circle_cast_segment(
                    ox,
                    oy,
                    r,
                    dx,
                    dy,
                    max_dist,
                    ax,
                    ay,
                    bx,
                    by,
                    start_in_colliders,
                ) {
                    if best.map_or(true, |b| h.dist < b.dist) {
                        best = Some(h);
                    }
                }
            }
            best
        }
        ShapeKind::Polygon { vertices, .. } => {
            let n = vertices.len();
            if n < 3 {
                return None;
            }
            let mut best: Option<CircleCastHit> = None;
            for i in 0..n {
                let (ax, ay) = vertices[i];
                let (bx, by) = vertices[(i + 1) % n];
                if let Some(h) = circle_cast_segment(
                    ox,
                    oy,
                    r,
                    dx,
                    dy,
                    max_dist,
                    ax,
                    ay,
                    bx,
                    by,
                    start_in_colliders,
                ) {
                    if best.map_or(true, |b| h.dist < b.dist) {
                        best = Some(h);
                    }
                }
            }
            best
        }
    }
}

/// Exact circle vs arbitrary polygon overlap check (for MeleeCollider & DisarmCollider PolygonCollider2D).
#[inline]
pub fn circle_intersects_polygon(cx: f32, cy: f32, r: f32, vertices: &[(f32, f32)]) -> bool {
    let n = vertices.len();
    if n < 3 {
        return false;
    }
    if point_in_polygon(cx, cy, vertices) {
        return true;
    }
    let r2 = r * r;
    for i in 0..n {
        let (ax, ay) = vertices[i];
        let (bx, by) = vertices[(i + 1) % n];
        let (qx, qy) = closest_point_on_segment(cx, cy, ax, ay, bx, by);
        let dx = cx - qx;
        let dy = cy - qy;
        if dx * dx + dy * dy <= r2 {
            return true;
        }
    }
    false
}

/// Separating-axis overlap test for two convex polygons (vertex order either way).
pub fn convex_polygons_overlap(a: &[(f32, f32)], b: &[(f32, f32)]) -> bool {
    for poly in [a, b] {
        let n = poly.len();
        for i in 0..n {
            let (ax, ay) = poly[i];
            let (bx, by) = poly[(i + 1) % n];
            let (nx, ny) = (ay - by, bx - ax);
            let (mut amin, mut amax) = (f32::MAX, f32::MIN);
            for &(x, y) in a {
                let d = x * nx + y * ny;
                amin = amin.min(d);
                amax = amax.max(d);
            }
            let (mut bmin, mut bmax) = (f32::MAX, f32::MIN);
            for &(x, y) in b {
                let d = x * nx + y * ny;
                bmin = bmin.min(d);
                bmax = bmax.max(d);
            }
            if amax < bmin || bmax < amin {
                return false;
            }
        }
    }
    true
}

/// Corners of a box or polygon; None for a circle.
pub fn shape_vertices(s: &Shape) -> Option<Vec<(f32, f32)>> {
    match &s.kind {
        ShapeKind::Obb { cx, cy, half_w, half_h, cos_a, sin_a } => Some(
            [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                .iter()
                .map(|(sx, sy)| {
                    let (dx, dy) = (sx * half_w, sy * half_h);
                    (cx + cos_a * dx - sin_a * dy, cy + sin_a * dx + cos_a * dy)
                })
                .collect(),
        ),
        ShapeKind::Polygon { vertices, .. } => Some(vertices.clone()),
        ShapeKind::Circle { .. } => None,
    }
}

/// Whether two shapes overlap or come within `margin` (concave polygons piece by piece).
pub fn shapes_overlap(a: &Shape, b: &Shape, margin: f32) -> bool {
    let (p, q) = (a.aabb, b.aabb);
    if p.min_x > q.max_x + margin || q.min_x > p.max_x + margin || p.min_y > q.max_y + margin || q.min_y > p.max_y + margin {
        return false;
    }
    if !a.parts.is_empty() {
        return a.parts.iter().any(|p| shapes_overlap(p, b, margin));
    }
    if !b.parts.is_empty() {
        return b.parts.iter().any(|p| shapes_overlap(a, p, margin));
    }
    match (&a.kind, &b.kind) {
        (_, ShapeKind::Circle { cx, cy, radius }) => signed_distance_shape(*cx, *cy, a).0 < radius + margin,
        (ShapeKind::Circle { cx, cy, radius }, _) => signed_distance_shape(*cx, *cy, b).0 < radius + margin,
        _ => match (shape_vertices(a), shape_vertices(b)) {
            (Some(va), Some(vb)) => convex_polygons_within(&va, &vb, margin),
            _ => false,
        },
    }
}

/// True if two convex polygons overlap or come within Euclidean distance `margin`
/// (matching Box2D `b2PolygonShape` skin radius `2 * b2_polygonRadius = 0.02 wu`).
pub fn convex_polygons_within(a: &[(f32, f32)], b: &[(f32, f32)], margin: f32) -> bool {
    if convex_polygons_overlap(a, b) {
        return true;
    }
    if margin <= 0.0 || a.len() < 2 || b.len() < 2 {
        return false;
    }
    let m2 = margin * margin;
    let na = a.len();
    let nb = b.len();
    for &(px, py) in a {
        for i in 0..nb {
            let (ax, ay) = b[i];
            let (bx, by) = b[(i + 1) % nb];
            let (qx, qy) = closest_point_on_segment(px, py, ax, ay, bx, by);
            let dx = px - qx;
            let dy = py - qy;
            if dx * dx + dy * dy <= m2 {
                return true;
            }
        }
    }
    for &(px, py) in b {
        for i in 0..na {
            let (ax, ay) = a[i];
            let (bx, by) = a[(i + 1) % na];
            let (qx, qy) = closest_point_on_segment(px, py, ax, ay, bx, by);
            let dx = px - qx;
            let dy = py - qy;
            if dx * dx + dy * dy <= m2 {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------------------------
// Box2D b2TimeOfImpact (as used by Unity Physics2D.CircleCast) for a moving circle vs a static
// shape. Port of recorder/validate/emu.py (fits 12998/13006 real near-wall player ticks):
// target = max(slop, rA + rB - 3*slop), tolerance = 0.25*slop; conservative advancement with a
// separating axis from the closest feature (vertex axis or edge normal), bisection/secant root
// finding. An already-overlapping start (core distance 0) is not a hit (CheckForSquishing runs
// first). Polygons/OBBs carry the 0.01 wu polygon radius; circles their own radius.
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Feat {
    Vert,
    Edge(usize, usize),
}

fn toi_proxy(shape: &Shape, poly_r: f64) -> (Vec<(f64, f64)>, f64) {
    match &shape.kind {
        ShapeKind::Circle { cx, cy, radius } => (vec![(*cx as f64, *cy as f64)], *radius as f64),
        ShapeKind::Obb { cx, cy, half_w, half_h, cos_a, sin_a } => {
            let (cx, cy, hw, hh, c, s) =
                (*cx as f64, *cy as f64, *half_w as f64, *half_h as f64, *cos_a as f64, *sin_a as f64);
            let v = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
                .iter()
                .map(|&(lx, ly)| (cx + lx * c - ly * s, cy + lx * s + ly * c))
                .collect();
            (v, poly_r)
        }
        ShapeKind::Polygon { vertices, .. } => {
            (vertices.iter().map(|&(x, y)| (x as f64, y as f64)).collect(), poly_r)
        }
    }
}

/// Core distance from P to the convex proxy (0 inside), closest point, feature.
fn toi_closest(px: f64, py: f64, v: &[(f64, f64)]) -> (f64, (f64, f64), Feat) {
    let n = v.len();
    if n == 1 {
        return (((px - v[0].0).powi(2) + (py - v[0].1).powi(2)).sqrt(), v[0], Feat::Vert);
    }
    let mut best = (f64::INFINITY, (0.0, 0.0), Feat::Vert);
    let mut area = 0.0;
    for j in 0..n {
        let a = v[j];
        let b = v[(j + 1) % n];
        area += a.0 * b.1 - b.0 * a.1;
        let (ex, ey) = (b.0 - a.0, b.1 - a.1);
        let tt = ((px - a.0) * ex + (py - a.1) * ey) / (ex * ex + ey * ey);
        let (q, f) = if tt <= 0.0 {
            (a, Feat::Vert)
        } else if tt >= 1.0 {
            (b, Feat::Vert)
        } else {
            ((a.0 + ex * tt, a.1 + ey * tt), Feat::Edge(j, (j + 1) % n))
        };
        let d = ((px - q.0).powi(2) + (py - q.1).powi(2)).sqrt();
        if d < best.0 {
            best = (d, q, f);
        }
    }
    let orient = if area > 0.0 { 1.0 } else { -1.0 };
    let inside = (0..n).all(|j| {
        let a = v[j];
        let b = v[(j + 1) % n];
        orient * ((b.0 - a.0) * (py - a.1) - (b.1 - a.1) * (px - a.0)) >= 0.0
    });
    if inside {
        return (0.0, (px, py), best.2);
    }
    best
}

/// Returns the hit fraction t in [0, 1] of the translation (tx, ty), or None.
fn b2_toi(px: f64, py: f64, r_a: f64, tx: f64, ty: f64, v: &[(f64, f64)], r_b: f64, slop: f64) -> Option<f64> {
    let total = r_a + r_b;
    let target = slop.max(total - 3.0 * slop);
    let tol = 0.25 * slop;
    let pos = |t: f64| (px + tx * t, py + ty * t);
    let mut t1 = 0.0f64;
    for _iter in 0..20 {
        let a = pos(t1);
        let (dist, q, f) = toi_closest(a.0, a.1, v);
        if dist <= 0.0 {
            return None; // overlapped
        }
        if dist < target + tol {
            return Some(t1);
        }
        // Separation function: (kind, axis, point)
        enum Sep {
            Pts(f64, f64),
            Face(f64, f64, f64, f64),
        }
        let sep = match f {
            Feat::Vert => Sep::Pts((q.0 - a.0) / dist, (q.1 - a.1) / dist),
            Feat::Edge(i, j) => {
                let (b1, b2) = (v[i], v[j]);
                let (ex, ey) = (b2.0 - b1.0, b2.1 - b1.1);
                let l = (ex * ex + ey * ey).sqrt();
                let (mut nx, mut ny) = (ey / l, -ex / l);
                let mid = ((b1.0 + b2.0) * 0.5, (b1.1 + b2.1) * 0.5);
                if (a.0 - mid.0) * nx + (a.1 - mid.1) * ny < 0.0 {
                    nx = -nx;
                    ny = -ny;
                }
                Sep::Face(nx, ny, mid.0, mid.1)
            }
        };
        let find_min = |t: f64| -> (f64, usize) {
            let x = pos(t);
            match sep {
                Sep::Pts(ax, ay) => {
                    let mut k = 0;
                    let mut best = f64::INFINITY;
                    for (j, p) in v.iter().enumerate() {
                        let s = p.0 * ax + p.1 * ay;
                        if s < best {
                            best = s;
                            k = j;
                        }
                    }
                    ((v[k].0 - x.0) * ax + (v[k].1 - x.1) * ay, k)
                }
                Sep::Face(nx, ny, mx, my) => ((x.0 - mx) * nx + (x.1 - my) * ny, 0),
            }
        };
        let eval = |k: usize, t: f64| -> f64 {
            let x = pos(t);
            match sep {
                Sep::Pts(ax, ay) => (v[k].0 - x.0) * ax + (v[k].1 - x.1) * ay,
                Sep::Face(nx, ny, mx, my) => (x.0 - mx) * nx + (x.1 - my) * ny,
            }
        };
        let mut t2 = 1.0f64;
        let mut push_back = 0;
        loop {
            let (mut s2, k) = find_min(t2);
            if s2 > target + tol {
                return None; // separated
            }
            if s2 > target - tol {
                t1 = t2;
                break;
            }
            let mut s1 = eval(k, t1);
            if s1 < target - tol {
                return None; // failed
            }
            if s1 <= target + tol {
                return Some(t1);
            }
            let (mut a1, mut a2) = (t1, t2);
            for rc in 0..50 {
                let t = if rc & 1 == 1 { a1 + (target - s1) * (a2 - a1) / (s2 - s1) } else { 0.5 * (a1 + a2) };
                let sv = eval(k, t);
                if (sv - target).abs() < tol {
                    t2 = t;
                    break;
                }
                if sv > target {
                    a1 = t;
                    s1 = sv;
                } else {
                    a2 = t;
                    s2 = sv;
                }
            }
            push_back += 1;
            if push_back == 8 {
                break;
            }
        }
    }
    None
}

/// Unity Physics2D.CircleCast vs a circle collider via b2TimeOfImpact: the root finder stops
/// anywhere inside target +- tolerance (total radius - 3 slop +- slop / 4), so the contact
/// distance, and with it the hit normal, depends on its iterations. Positions in `scale` wu per
/// unit. None when the cast misses or starts touching.
#[allow(clippy::too_many_arguments)]
pub fn toi_cast_circle(
    ox: f32,
    oy: f32,
    r: f32,
    dx: f32,
    dy: f32,
    max_dist: f32,
    cx: f32,
    cy: f32,
    cr: f32,
    scale: f32,
) -> Option<CircleCastHit> {
    if max_dist <= 1e-7 {
        return None;
    }
    let s = scale as f64;
    let verts = [(cx as f64 * s, cy as f64 * s)];
    let (px, py) = (ox as f64 * s, oy as f64 * s);
    let (tx, ty) = (dx as f64 * max_dist as f64 * s, dy as f64 * max_dist as f64 * s);
    let t = b2_toi(px, py, r as f64 * s, tx, ty, &verts, cr as f64 * s, 0.005)?;
    if t <= 0.0 {
        return None;
    }
    let c = (px + tx * t, py + ty * t);
    let (ddx, ddy) = (c.0 - verts[0].0, c.1 - verts[0].1);
    let dd = (ddx * ddx + ddy * ddy).sqrt();
    if dd <= 1e-12 {
        return None;
    }
    let (nx, ny) = (ddx / dd, ddy / dd);
    Some(CircleCastHit {
        dist: (t * max_dist as f64) as f32,
        centroid_x: (c.0 / s) as f32,
        centroid_y: (c.1 / s) as f32,
        point_x: ((verts[0].0 + nx * cr as f64 * s) / s) as f32,
        point_y: ((verts[0].1 + ny * cr as f64 * s) / s) as f32,
        normal_x: nx as f32,
        normal_y: ny as f32,
    })
}

/// Unity Physics2D.CircleCast vs one static shape via b2TimeOfImpact. `scale` = wu per unit of
/// the coordinates (1.7556 for pd); the Box2D constants are in wu.
pub fn toi_cast_shape(
    ox: f32,
    oy: f32,
    r: f32,
    dx: f32,
    dy: f32,
    max_dist: f32,
    shape: &Shape,
    scale: f32,
) -> Option<CircleCastHit> {
    if max_dist <= 1e-7 {
        return None;
    }
    let s = scale as f64;
    let ex = ox + dx * max_dist;
    let ey = oy + dy * max_dist;
    if !aabb_overlaps_swept_segment(shape.aabb, ox, oy, ex, ey, r + 0.05 / scale) {
        return None;
    }
    if !shape.parts.is_empty() {
        let hits = shape.parts.iter().filter_map(|p| toi_cast_shape(ox, oy, r, dx, dy, max_dist, p, scale));
        return hits.min_by(|a, b| a.dist.total_cmp(&b.dist));
    }
    // work in wu so the Box2D constants apply directly
    let (verts, rb) = toi_proxy(shape, 0.01 / s);
    let verts: Vec<(f64, f64)> = verts.iter().map(|&(x, y)| (x * s, y * s)).collect();
    let (px, py) = (ox as f64 * s, oy as f64 * s);
    let (tx, ty) = (dx as f64 * max_dist as f64 * s, dy as f64 * max_dist as f64 * s);
    let t = b2_toi(px, py, r as f64 * s, tx, ty, &verts, rb * s, 0.005)?;
    if t <= 0.0 {
        // queriesStartInColliders = false: a shape the cast starts in (touching at fraction 0) is
        // ignored. Matters for CheckForSquishing's push cast out of a MovingObstacle (it would
        // otherwise zero the push and squish the player); move casts never start that deep.
        return None;
    }
    let c = (px + tx * t, py + ty * t);
    let (dd, q, _) = toi_closest(c.0, c.1, &verts);
    let (nx, ny) = if dd > 1e-12 { ((c.0 - q.0) / dd, (c.1 - q.1) / dd) } else { (0.0, 0.0) };
    Some(CircleCastHit {
        dist: (t * max_dist as f64) as f32,
        centroid_x: (c.0 / s) as f32,
        centroid_y: (c.1 / s) as f32,
        point_x: (q.0 / s) as f32,
        point_y: (q.1 / s) as f32,
        normal_x: nx as f32,
        normal_y: ny as f32,
    })
}
