use crate::config::{Aabb, Bounds, Shape, ShapeKind};

/// Minimum translation vector (dx, dy) and unit normal (nx, ny) to push a circle out of a shape.
#[derive(Debug, Clone, Copy)]
pub struct CollisionMtv {
    pub push_x: f32,
    pub push_y: f32,
    pub normal_x: f32,
    pub normal_y: f32,
}

#[inline]
pub fn point_in_shape(px: f32, py: f32, shape: &Shape) -> bool {
    let a = shape.aabb;
    if px < a.min_x || px > a.max_x || py < a.min_y || py > a.max_y {
        return false;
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

/// Fast ray-vs-AABB slab rejection test.
#[inline]
fn ray_hits_aabb(ox: f32, oy: f32, dx: f32, dy: f32, max_dist: f32, a: Aabb) -> bool {
    let mut t_min = 0.0f32;
    let mut t_max = max_dist;
    if dx.abs() < 1e-8 {
        if ox < a.min_x || ox > a.max_x {
            return false;
        }
    } else {
        let inv = 1.0 / dx;
        let mut t1 = (a.min_x - ox) * inv;
        let mut t2 = (a.max_x - ox) * inv;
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
        let inv = 1.0 / dy;
        let mut t1 = (a.min_y - oy) * inv;
        let mut t2 = (a.max_y - oy) * inv;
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

/// Raycast from origin (ox, oy) in unit direction (dx, dy) against a shape.
/// Returns distance t in [0, max_dist] if hit.
#[inline]
pub fn ray_shape_dist(ox: f32, oy: f32, dx: f32, dy: f32, max_dist: f32, shape: &Shape) -> Option<f32> {
    if !ray_hits_aabb(ox, oy, dx, dy, max_dist, shape.aabb) {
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
            if point_in_polygon(ox, oy, vertices) {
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
                let t = (qpx * ey - qpy * ex) / denom;
                let u = (qpx * dy - qpy * dx) / denom;
                if t >= 0.0 && t <= best && (0.0..=1.0).contains(&u) {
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

/// Raycast from inside bounds to the boundary box.
#[inline]
pub fn ray_bounds_dist(ox: f32, oy: f32, dx: f32, dy: f32, max_dist: f32, bounds: &Bounds) -> f32 {
    let mut best = max_dist;
    if dx > 1e-8 {
        let t = (bounds.max_x - ox) / dx;
        if t >= 0.0 && t < best {
            best = t;
        }
    } else if dx < -1e-8 {
        let t = (bounds.min_x - ox) / dx;
        if t >= 0.0 && t < best {
            best = t;
        }
    }
    if dy > 1e-8 {
        let t = (bounds.max_y - oy) / dy;
        if t >= 0.0 && t < best {
            best = t;
        }
    } else if dy < -1e-8 {
        let t = (bounds.min_y - oy) / dy;
        if t >= 0.0 && t < best {
            best = t;
        }
    }
    best.max(0.0)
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
