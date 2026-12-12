use crate::map::{ArenaMap, Obstacle, Shape};
use crate::math::Vec2;

#[derive(Debug, Clone, Copy)]
pub struct CastHit {
    /// Distance along `dir` from `origin` to hit centroid [0, max_dist].
    pub dist: f32,
    pub centroid: Vec2,
    pub point: Vec2,
    pub normal: Vec2,
    pub obstacle_idx: usize,
}

/// Swept circle cast against a single static circle of radius `target_r` at `target_c`.
#[inline]
pub fn circle_cast_circle(
    origin: Vec2,
    radius: f32,
    dir: Vec2,
    max_dist: f32,
    target_c: Vec2,
    target_r: f32,
) -> Option<(f32, Vec2, Vec2)> {
    let r_sum = radius + target_r;
    let oc = origin - target_c;
    let c = oc.sqr_mag() - r_sum * r_sum;
    if c <= 0.0 {
        // Already overlapping
        let n = if oc.sqr_mag() > 1e-10 {
            oc.normalized()
        } else {
            -dir
        };
        let pt = target_c + n * target_r;
        return Some((0.0, pt, n));
    }
    let b = oc.dot(dir);
    if b >= 0.0 {
        return None; // Moving away
    }
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    if t < 0.0 || t > max_dist {
        return None;
    }
    let centroid = origin + dir * t;
    let n = (centroid - target_c).normalized();
    let pt = target_c + n * target_r;
    Some((t, pt, n))
}

/// Swept circle cast against a 2D line segment (a -> b), treating it as a capsule of radius `radius`.
#[inline]
fn circle_cast_segment(
    origin: Vec2,
    radius: f32,
    dir: Vec2,
    max_dist: f32,
    a: Vec2,
    b: Vec2,
) -> Option<(f32, Vec2, Vec2)> {
    let ab = b - a;
    let ab_len = ab.mag();
    if ab_len < 1e-6 {
        return circle_cast_circle(origin, radius, dir, max_dist, a, 0.0);
    }
    let ab_dir = ab / ab_len;
    let mut best: Option<(f32, Vec2, Vec2)> = None;

    // 1. Test infinite slab faces (+n and -n)
    let n_base = Vec2::new(-ab_dir.y, ab_dir.x);
    for sign in [1.0f32, -1.0f32] {
        let n = n_base * sign;
        let denom = dir.dot(n);
        let signed_d = (origin - a).dot(n);
        if signed_d >= radius {
            if denom < -1e-6 {
                let t = (radius - signed_d) / denom;
                if t >= 0.0 && t <= max_dist {
                    let centroid = origin + dir * t;
                    let proj = (centroid - a).dot(ab_dir);
                    if proj >= 0.0 && proj <= ab_len {
                        let pt = a + ab_dir * proj;
                        if best.map_or(true, |b| t < b.0) {
                            best = Some((t, pt, n));
                        }
                    }
                }
            }
        } else if signed_d > -radius {
            // Check immediate overlap with segment interior
            let proj = (origin - a).dot(ab_dir);
            if proj >= 0.0 && proj <= ab_len {
                let pt = a + ab_dir * proj;
                let diff = origin - pt;
                if diff.sqr_mag() <= radius * radius {
                    let normal = if diff.sqr_mag() > 1e-10 {
                        diff.normalized()
                    } else {
                        n
                    };
                    return Some((0.0, pt, normal));
                }
            }
        }
    }

    // 2. Test endpoints as circles of radius 0
    for ep in [a, b] {
        if let Some(h) = circle_cast_circle(origin, radius, dir, max_dist, ep, 0.0) {
            if best.map_or(true, |b| h.0 < b.0) {
                best = Some(h);
            }
        }
    }

    best
}

/// Raycast (radius = 0) against a line segment (a -> b).
#[inline]
fn ray_segment(origin: Vec2, dir: Vec2, max_dist: f32, a: Vec2, b: Vec2) -> Option<f32> {
    let v1 = origin - a;
    let v2 = b - a;
    let v3 = Vec2::new(-dir.y, dir.x);
    let dot = v2.dot(v3);
    if dot.abs() < 1e-8 {
        return None;
    }
    let t1 = v2.cross(v1) / dot;
    let t2 = v1.dot(v3) / dot;
    if t1 >= 0.0 && t1 <= max_dist && t2 >= 0.0 && t2 <= 1.0 {
        Some(t1)
    } else {
        None
    }
}

/// Point-in-polygon using even-odd ray rule.
#[inline]
pub fn point_in_loop(p: Vec2, poly: &[Vec2]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        if ((pi.y > p.y) != (pj.y > p.y))
            && (p.x < (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y + 1e-12) + pi.x)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Closest point on segment ab to p.
#[inline]
fn closest_point_on_segment(p: Vec2, a: Vec2, b: Vec2) -> Vec2 {
    let ab = b - a;
    let sq = ab.sqr_mag();
    if sq < 1e-10 {
        return a;
    }
    let t = ((p - a).dot(ab) / sq).clamp(0.0, 1.0);
    a + ab * t
}

/// Check if point `p` is inside an obstacle shape.
fn point_in_shape(p: Vec2, shape: &Shape) -> bool {
    match shape {
        Shape::Circle { center, radius } => (p - *center).sqr_mag() <= radius * radius,
        Shape::Box { center, half_w, half_h, cos, sin, .. } => {
            let d = p - *center;
            let lx = d.x * *cos + d.y * *sin;
            let ly = -d.x * *sin + d.y * *cos;
            lx.abs() <= *half_w && ly.abs() <= *half_h
        }
        Shape::Polygon { loops } => loops.iter().any(|l| point_in_loop(p, l)),
    }
}

/// Closest point on obstacle boundary & outward normal (when `p` is outside or inside).
pub fn signed_distance_obstacle(p: Vec2, obs: &Obstacle) -> (f32, Vec2, Vec2) {
    match &obs.shape {
        Shape::Circle { center, radius } => {
            let d = p - *center;
            let dist = d.mag();
            let n = if dist > 1e-6 { d / dist } else { Vec2::UP };
            let pt = *center + n * *radius;
            (dist - *radius, pt, n)
        }
        Shape::Box { center, half_w, half_h, cos, sin, .. } => {
            let d = p - *center;
            let lx = d.x * *cos + d.y * *sin;
            let ly = -d.x * *sin + d.y * *cos;
            let cx = lx.clamp(-*half_w, *half_w);
            let cy = ly.clamp(-*half_h, *half_h);
            let inside = lx.abs() < *half_w && ly.abs() < *half_h;
            if !inside {
                let dx = lx - cx;
                let dy = ly - cy;
                let dist = (dx * dx + dy * dy).sqrt();
                let (nlx, nly) = if dist > 1e-6 { (dx / dist, dy / dist) } else { (0.0, 1.0) };
                let pt = Vec2::new(
                    center.x + cx * *cos - cy * *sin,
                    center.y + cx * *sin + cy * *cos,
                );
                let n = Vec2::new(nlx * *cos - nly * *sin, nlx * *sin + nly * *cos);
                (dist, pt, n)
            } else {
                let dx_pos = *half_w - lx;
                let dx_neg = *half_w + lx;
                let dy_pos = *half_h - ly;
                let dy_neg = *half_h + ly;
                let min_d = dx_pos.min(dx_neg).min(dy_pos).min(dy_neg);
                let (nlx, nly, blx, bly) = if min_d == dx_pos {
                    (1.0, 0.0, *half_w, ly)
                } else if min_d == dx_neg {
                    (-1.0, 0.0, -*half_w, ly)
                } else if min_d == dy_pos {
                    (0.0, 1.0, lx, *half_h)
                } else {
                    (0.0, -1.0, lx, -*half_h)
                };
                let pt = Vec2::new(
                    center.x + blx * *cos - bly * *sin,
                    center.y + blx * *sin + bly * *cos,
                );
                let n = Vec2::new(nlx * *cos - nly * *sin, nlx * *sin + nly * *cos);
                (-min_d, pt, n)
            }
        }
        Shape::Polygon { loops } => {
            let mut best_sq = f32::INFINITY;
            let mut best_pt = p;
            for poly in loops {
                let n = poly.len();
                for i in 0..n {
                    let a = poly[i];
                    let b = poly[(i + 1) % n];
                    let cp = closest_point_on_segment(p, a, b);
                    let sq = (p - cp).sqr_mag();
                    if sq < best_sq {
                        best_sq = sq;
                        best_pt = cp;
                    }
                }
            }
            let dist = best_sq.sqrt();
            let inside = loops.iter().any(|l| point_in_loop(p, l));
            let diff = p - best_pt;
            let mut n = if dist > 1e-6 { diff / dist } else { Vec2::UP };
            if inside {
                n = -n;
                (-dist, best_pt, n)
            } else {
                (dist, best_pt, n)
            }
        }
    }
}

/// CircleCast against all static obstacles in `map`.
pub fn circle_cast_obstacles(
    map: &ArenaMap,
    origin: Vec2,
    radius: f32,
    dir: Vec2,
    max_dist: f32,
) -> Option<CastHit> {
    if max_dist <= 1e-6 || dir.sqr_mag() < 1e-8 {
        return None;
    }
    let dir = dir.normalized();
    let end = origin + dir * max_dist;
    let mut best: Option<CastHit> = None;

    for (idx, obs) in map.obstacles.iter().enumerate() {
        if !obs.aabb.overlaps_segment(origin, end, radius + 0.01) {
            continue;
        }
        let hit = match &obs.shape {
            Shape::Circle { center, radius: cr } => {
                circle_cast_circle(origin, radius, dir, max_dist, *center, *cr)
            }
            Shape::Box { verts, .. } => {
                if point_in_shape(origin, &obs.shape) {
                    let (_, pt, n) = signed_distance_obstacle(origin, obs);
                    Some((0.0, pt, n))
                } else {
                    let mut bh: Option<(f32, Vec2, Vec2)> = None;
                    for i in 0..4 {
                        let a = verts[i];
                        let b = verts[(i + 1) % 4];
                        if let Some(h) = circle_cast_segment(origin, radius, dir, max_dist, a, b) {
                            if bh.map_or(true, |cur| h.0 < cur.0) {
                                bh = Some(h);
                            }
                        }
                    }
                    bh
                }
            }
            Shape::Polygon { loops } => {
                if point_in_shape(origin, &obs.shape) {
                    let (_, pt, n) = signed_distance_obstacle(origin, obs);
                    Some((0.0, pt, n))
                } else {
                    let mut bh: Option<(f32, Vec2, Vec2)> = None;
                    for poly in loops {
                        let n = poly.len();
                        for i in 0..n {
                            let a = poly[i];
                            let b = poly[(i + 1) % n];
                            if let Some(h) = circle_cast_segment(origin, radius, dir, max_dist, a, b) {
                                if bh.map_or(true, |cur| h.0 < cur.0) {
                                    bh = Some(h);
                                }
                            }
                        }
                    }
                    bh
                }
            }
        };

        if let Some((dist, point, normal)) = hit {
            if best.map_or(true, |b| dist < b.dist) {
                best = Some(CastHit {
                    dist,
                    centroid: origin + dir * dist,
                    point,
                    normal,
                    obstacle_idx: idx,
                });
            }
        }
    }

    best
}

/// Raycast (line-of-sight) against static obstacles in `map`. Returns true if blocked.
pub fn raycast_obstacles(map: &ArenaMap, origin: Vec2, dir: Vec2, max_dist: f32) -> bool {
    if max_dist <= 1e-6 || dir.sqr_mag() < 1e-8 {
        return false;
    }
    let dir = dir.normalized();
    let end = origin + dir * max_dist;

    for obs in &map.obstacles {
        if !obs.aabb.overlaps_segment(origin, end, 0.01) {
            continue;
        }
        let blocked = match &obs.shape {
            Shape::Circle { center, radius } => {
                circle_cast_circle(origin, 0.0, dir, max_dist, *center, *radius).is_some()
            }
            Shape::Box { verts, .. } => {
                point_in_shape(origin, &obs.shape)
                    || (0..4).any(|i| ray_segment(origin, dir, max_dist, verts[i], verts[(i + 1) % 4]).is_some())
            }
            Shape::Polygon { loops } => {
                point_in_shape(origin, &obs.shape)
                    || loops.iter().any(|poly| {
                        let n = poly.len();
                        (0..n).any(|i| ray_segment(origin, dir, max_dist, poly[i], poly[(i + 1) % n]).is_some())
                    })
            }
        };
        if blocked {
            return true;
        }
    }
    false
}

/// OverlapCircle against static obstacles, returning push-out vector if overlapping.
pub fn resolve_obstacle_overlap(map: &ArenaMap, mut pos: Vec2, radius: f32) -> Vec2 {
    for _ in 0..4 {
        let mut moved = false;
        for obs in &map.obstacles {
            if !obs.aabb.contains_point_pad(pos, radius) {
                continue;
            }
            let (sdist, _pt, normal) = signed_distance_obstacle(pos, obs);
            if sdist < radius - 0.01 {
                let pen = radius - 0.01 - sdist;
                pos += normal * pen;
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    pos
}
