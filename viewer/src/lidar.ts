import type { ArenaData, ArenaShape, Point2D } from './types';

export interface LidarRayResult {
  angle: number;
  dx: number;
  dy: number;
  wallDist: number;
  hazardDist: number;
  maxRange: number;
}

const EPS = 1e-7;

function raySegmentIntersect(
  ox: number,
  oy: number,
  dx: number,
  dy: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number | null {
  const sx = bx - ax;
  const sy = by - ay;
  const denom = dx * sy - dy * sx;
  if (Math.abs(denom) < EPS) return null;
  const qpx = ax - ox;
  const qpy = ay - oy;
  const t = (qpx * sy - qpy * sx) / denom;
  const u = (qpx * dy - qpy * dx) / denom;
  if (t >= 0 && u >= -EPS && u <= 1 + EPS) {
    return t;
  }
  return null;
}

function rayCircleIntersect(
  ox: number,
  oy: number,
  dx: number,
  dy: number,
  cx: number,
  cy: number,
  r: number,
): number | null {
  const fx = ox - cx;
  const fy = oy - cy;
  const b = 2 * (fx * dx + fy * dy);
  const c = fx * fx + fy * fy - r * r;
  if (c <= 0) return 0; // inside circle
  const disc = b * b - 4 * c;
  if (disc < 0) return null;
  const sqrtDisc = Math.sqrt(disc);
  const t1 = (-b - sqrtDisc) * 0.5;
  if (t1 >= 0) return t1;
  const t2 = (-b + sqrtDisc) * 0.5;
  if (t2 >= 0) return t2;
  return null;
}

function rayObbIntersect(
  ox: number,
  oy: number,
  dx: number,
  dy: number,
  cx: number,
  cy: number,
  hw: number,
  hh: number,
  angleRad: number,
): number | null {
  const cos = Math.cos(-angleRad);
  const sin = Math.sin(-angleRad);
  const rx = ox - cx;
  const ry = oy - cy;
  const lox = rx * cos - ry * sin;
  const loy = rx * sin + ry * cos;
  const ldx = dx * cos - dy * sin;
  const ldy = dx * sin + dy * cos;

  let tmin = -Infinity;
  let tmax = Infinity;

  if (Math.abs(ldx) < EPS) {
    if (lox < -hw || lox > hw) return null;
  } else {
    let t1 = (-hw - lox) / ldx;
    let t2 = (hw - lox) / ldx;
    if (t1 > t2) [t1, t2] = [t2, t1];
    tmin = Math.max(tmin, t1);
    tmax = Math.min(tmax, t2);
  }

  if (Math.abs(ldy) < EPS) {
    if (loy < -hh || loy > hh) return null;
  } else {
    let t1 = (-hh - loy) / ldy;
    let t2 = (hh - loy) / ldy;
    if (t1 > t2) [t1, t2] = [t2, t1];
    tmin = Math.max(tmin, t1);
    tmax = Math.min(tmax, t2);
  }

  if (tmax < 0 || tmin > tmax) return null;
  return tmin >= 0 ? tmin : 0;
}

function pointInPolygon(px: number, py: number, verts: Point2D[]): boolean {
  let inside = false;
  for (let i = 0, j = verts.length - 1; i < verts.length; j = i++) {
    const xi = verts[i].x;
    const yi = verts[i].y;
    const xj = verts[j].x;
    const yj = verts[j].y;
    const intersect = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + EPS) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function rayPolygonIntersect(
  ox: number,
  oy: number,
  dx: number,
  dy: number,
  verts: Point2D[],
): number | null {
  if (verts.length < 3) return null;
  if (pointInPolygon(ox, oy, verts)) return 0;
  let best: number | null = null;
  for (let i = 0; i < verts.length; i++) {
    const a = verts[i];
    const b = verts[(i + 1) % verts.length];
    const t = raySegmentIntersect(ox, oy, dx, dy, a.x, a.y, b.x, b.y);
    if (t !== null && (best === null || t < best)) {
      best = t;
    }
  }
  return best;
}

export function rayShapeIntersect(
  ox: number,
  oy: number,
  dx: number,
  dy: number,
  shape: ArenaShape,
): number | null {
  if (shape.type === 'circle') {
    return rayCircleIntersect(ox, oy, dx, dy, shape.cx, shape.cy, shape.radius);
  }
  if (shape.type === 'obb') {
    return rayObbIntersect(
      ox,
      oy,
      dx,
      dy,
      shape.cx,
      shape.cy,
      shape.half_w,
      shape.half_h,
      shape.angle_rad,
    );
  }
  return rayPolygonIntersect(ox, oy, dx, dy, shape.vertices);
}

function rayBoundsIntersect(
  ox: number,
  oy: number,
  dx: number,
  dy: number,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
): number {
  let best = Infinity;
  if (dx > EPS) best = Math.min(best, (maxX - ox) / dx);
  else if (dx < -EPS) best = Math.min(best, (minX - ox) / dx);
  if (dy > EPS) best = Math.min(best, (maxY - oy) / dy);
  else if (dy < -EPS) best = Math.min(best, (minY - oy) / dy);
  return Math.max(0, best);
}

export function computeLidar16(
  arena: ArenaData,
  brokenPropIds: Set<string>,
  ox: number,
  oy: number,
): LidarRayResult[] {
  const w = arena.bounds.max_x - arena.bounds.min_x;
  const h = arena.bounds.max_y - arena.bounds.min_y;
  const maxRange = Math.hypot(w, h);
  const rays: LidarRayResult[] = [];

  for (let k = 0; k < 16; k++) {
    const angle = (k * Math.PI * 2) / 16;
    const dx = Math.cos(angle);
    const dy = Math.sin(angle);

    let wallDist = Math.min(
      maxRange,
      rayBoundsIntersect(
        ox,
        oy,
        dx,
        dy,
        arena.bounds.min_x,
        arena.bounds.max_x,
        arena.bounds.min_y,
        arena.bounds.max_y,
      ),
    );
    let hazardDist = maxRange;

    for (const wall of arena.solid_walls) {
      const t = rayShapeIntersect(ox, oy, dx, dy, wall);
      if (t !== null && t < wallDist) wallDist = t;
    }

    for (const prop of arena.breakable_props) {
      if (!prop.blocks_movement || brokenPropIds.has(prop.id)) continue;
      const t = rayShapeIntersect(ox, oy, dx, dy, prop.shape);
      if (t !== null && t < wallDist) wallDist = t;
    }

    for (const haz of arena.lethal_hazards) {
      if (!haz.kills_player) continue;
      const t = rayShapeIntersect(ox, oy, dx, dy, haz.shape);
      if (t !== null && t < hazardDist) hazardDist = t;
    }

    rays.push({ angle, dx, dy, wallDist, hazardDist, maxRange });
  }

  return rays;
}
