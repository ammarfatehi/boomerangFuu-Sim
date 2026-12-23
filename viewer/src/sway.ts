/**
 * WobblyObstacle: bamboo, shrubs, trees and poles lean when a disc, a blade, a dashing player or a blast hits them,
 * and shrubs also when somebody walks past. Each is a weight on a spring above its root; the vertex shader turns
 * the plant so that it points at the weight, so any number of them cost no extra draw calls.
 */
import * as THREE from 'three';
import { gapTo } from './soundCues';
import type { ArenaShape, FrameSnapshot } from './types';

const WU = 1.7556; // Unity units per arena unit
const TICK_S = 1 / 60;
const PLAYER_R = 0.5;
const SLASH = 40; // Actor.speedLimit, what a blade hits with

type Vec3 = [number, number, number];
export interface SwayData {
  chain: number[];
  /** Viewer coordinates; `rest` is where the weight sits, seen from the root. */
  root: Vec3;
  rest: Vec3;
  at: Vec3;
  mass: number;
  damp: number;
  drag: number;
  pull: number;
  reach: number;
  give: number;
  /** It only leans along this line. */
  along?: Vec3;
  /** Place and radius in which a passing player shakes it. */
  brush?: [number, number, number, number];
}

export const SWAY_VERT = /* glsl */ `
#ifdef SWAY
attribute float sway;
uniform vec3 swayAt[SWAY];
uniform vec4 swayTurn[SWAY];
vec3 leaning(vec3 v) {
  vec4 q = swayTurn[int(sway + 0.5) - 1];
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
vec3 swayed(vec3 p) {
  if (sway < 0.5) return p;
  vec3 o = swayAt[int(sway + 0.5) - 1];
  return o + leaning(p - o);
}
#endif`;

interface One {
  d: SwayData;
  /** A gong rings and swings by a clip of its own instead. */
  gong?: (side: number) => void;
  carrier: THREE.Object3D | null;
  /** The arena's wall for it, in the pose it is drawn in. */
  shape: ArenaShape | null;
  off: THREE.Vector3;
  vel: THREE.Vector3;
  still: boolean;
  hit: Set<number>;
  bumped: Set<number>;
}

export class Sways {
  readonly uniforms: { swayAt: { value: THREE.Vector3[] }; swayTurn: { value: THREE.Quaternion[] } };
  private all: One[];
  /** How many the shader bends. */
  readonly count: number;
  private prev: FrameSnapshot | null = null;

  constructor(data: SwayData[], carriers: (THREE.Object3D | null)[], shapes: ArenaShape[], gongs: { from: Vec3; up: Vec3; hit: (side: number) => void }[] = []) {
    this.uniforms = {
      swayAt: { value: data.map((d) => new THREE.Vector3(...d.root)) },
      swayTurn: { value: data.map(() => new THREE.Quaternion()) },
    };
    const none = { chain: [], rest: [0, 1, 0] as Vec3, mass: 1, damp: 0, drag: 0, pull: 0, reach: 0, give: 1 };
    const rows = [...data, ...gongs.map((g): SwayData => ({ ...none, root: g.from, at: g.from, along: g.up }))];
    this.count = data.length;
    this.all = rows.map((d, i) => {
      // the wall it stands in: the one it is deepest inside of
      let [shape, best]: [ArenaShape | null, number] = [null, 0.25];
      for (const s of shapes) {
        if (i >= data.length && !(s as { is_interactive?: boolean }).is_interactive) continue; // Enclosed's gong cannot be struck
        const g = gapTo(s, d.at[0], -d.at[2]);
        if (g < best) [shape, best] = [s, g];
      }
      return { d, gong: gongs[i - data.length]?.hit, carrier: carriers[i] ?? null, shape, off: new THREE.Vector3(), vel: new THREE.Vector3(), still: true, hit: new Set(), bumped: new Set() };
    });
  }

  /** InteractiveObstacle.Interact, `f` in Unity units along (dx, dy) of the arena. */
  private push(o: One, dx: number, dy: number, f: number): void {
    const l = Math.hypot(dx, dy);
    if (l < 1e-6 || f <= 1) return;
    if (o.gong) return o.gong(Math.sign(dx * o.d.along![0] - dy * o.d.along![2]) || 1); // AnimatedObstacle: "Hit" or "HitBack"
    const v = new THREE.Vector3(dx / l, 0, -dy / l).multiplyScalar((f * o.d.give) / o.d.mass);
    if (o.d.along) {
      const a = new THREE.Vector3(...o.d.along);
      v.copy(a.multiplyScalar(v.dot(a)));
    }
    o.vel.add(v);
    o.still = false;
  }

  /** A place and a direction as seen by something standing on a carrier that has moved since it was drawn. */
  private static local(o: One, x: number, y: number, vx: number, vy: number): [number, number, number, number] {
    const c = o.carrier;
    if (!c) return [x, y, vx, vy];
    const [a, home] = [c.rotation.y, c.userData.home as THREE.Vector3];
    const [cos, sin, dx, dy] = [Math.cos(a), Math.sin(a), x - c.position.x, y + c.position.z];
    return [home.x + dx * cos + dy * sin, -home.z - dx * sin + dy * cos, vx * cos + vy * sin, -vx * sin + vy * cos];
  }

  /** What touched what since the last frame of the match. */
  touch(f: FrameSnapshot): void {
    const p = this.prev;
    if (p === f) return;
    this.prev = f;
    const gone = p ? f.tick - p.tick : 0;
    if (!p || gone <= 0 || gone > 12) return;
    const was = new Map(p.players.map((q) => [q.id, q]));
    const before = new Map(p.boomerangs.map((b) => [b.id, b]));
    const bounced = f.boomerangs.filter((b) => (b.bounces ?? 0) > (before.get(b.id)?.bounces ?? 0) && before.has(b.id));
    const blasts = (f.explosions ?? []).filter((e) => !p.explosions?.some((q) => q.x === e.x && q.y === e.y));
    for (const o of this.all) {
      const [ax, ay] = [o.d.at[0], -o.d.at[2]];
      for (const a of f.players) {
        if (!a.alive) continue;
        const [x, y, vx, vy] = Sways.local(o, a.x, a.y, a.vx, a.vy);
        const speed = Math.hypot(vx, vy) * WU;
        if (o.d.brush && Math.hypot(x - o.d.brush[0], y + o.d.brush[2]) < o.d.brush[3] + PLAYER_R)
          for (let k = 0; k < gone; k++) this.push(o, o.d.brush[0] - x, -o.d.brush[2] - y, speed * 0.3); // ShrubWobbleCollider
        if (!o.shape) continue;
        const near = a.dashing && gapTo(o.shape, x, y) < PLAYER_R + 0.06;
        if (near && !o.bumped.has(a.id)) this.push(o, ax - x, ay - y, Math.max(speed, Math.hypot(was.get(a.id)?.vx ?? 0, was.get(a.id)?.vy ?? 0) * WU));
        if (near) o.bumped.add(a.id);
        else o.bumped.delete(a.id);
        const q = was.get(a.id);
        if (!a.slashing || !q?.slashing || a.slash_timer > q.slash_timer + 0.02) o.hit.delete(a.id);
        if (a.slashing && !o.hit.has(a.id)) {
          const [bx, by] = Sways.local(o, a.x + Math.cos(a.facing) * 0.85, a.y + Math.sin(a.facing) * 0.85, 0, 0);
          if (gapTo(o.shape, bx, by) < 1.05) {
            o.hit.add(a.id);
            this.push(o, ax - x, ay - y, SLASH);
          }
        }
      }
      if (!o.shape) continue;
      for (const b of bounced) {
        const q = before.get(b.id)!;
        const [x, y] = Sways.local(o, b.x, b.y, 0, 0);
        const [u, v] = Sways.local(o, q.x, q.y, 0, 0);
        if (Math.min(gapTo(o.shape, x, y), gapTo(o.shape, u, v)) > 0.45 + Math.hypot(q.vx, q.vy) * TICK_S * gone) continue;
        this.push(o, ax - u, ay - v, Math.hypot(q.vx, q.vy) * WU * (q.aim_power ?? 0.5) * 0.5); // Disc.CollisionEnter2D
      }
      for (const e of blasts) {
        const [x, y] = Sways.local(o, e.x, e.y, 0, 0);
        if (Math.hypot(ax - x, ay - y) < e.radius) this.push(o, ax - x, ay - y, 50);
      }
    }
  }

  private late = 0;
  /** WobblyObstacle.FixedUpdate */
  update(dt: number): void {
    this.late = Math.min(0.1, this.late + dt);
    const steps = Math.floor(this.late / TICK_S);
    this.late -= steps * TICK_S;
    if (!steps) return;
    this.all.forEach((o, i) => {
      if (o.still) return;
      const { d, off, vel } = o;
      for (let k = 0; k < steps; k++) {
        if (off.length() > 0.05) vel.addScaledVector(off, (-d.pull / d.mass) * TICK_S);
        if (vel.length() > 0.05) vel.multiplyScalar(Math.max(0, 1 - (d.drag / d.mass + d.damp) * TICK_S));
        off.addScaledVector(vel, TICK_S).clampLength(0, d.reach);
      }
      if (off.length() < 0.05 && vel.length() < 0.15) {
        off.set(0, 0, 0);
        vel.set(0, 0, 0);
        o.still = true;
      }
      const rest = new THREE.Vector3(...d.rest).multiplyScalar(WU);
      this.uniforms.swayTurn.value[i].setFromUnitVectors(rest.clone().normalize(), rest.add(off).normalize());
    });
  }
}
