/**
 * Plays the game's own particle effects (scripts/extract/effects.py writes them to /visuals/fx.json).
 *
 * A small stand-in for Unity's particle system: emission, shape, the over-lifetime modules, and the billboard,
 * stretched and mesh renderers. It works in Unity's numbers; `toViewer` places the result in our scene. Every
 * particle of all effects that share a material and a shape is drawn in one go.
 */
import * as THREE from 'three';
import { picture } from './picture';
import type { BookShape } from './gameBook';
import { letGo } from './keepPrograms';

type Num = number | { r: [number, number] } | { c: number[]; d?: number[] };
type RGBA = number[];
type Col = RGBA | { r: [RGBA, RGBA] } | { any: RGBA[] } | { c: RGBA[]; d?: RGBA[] };
interface System {
  dur: number; loop: boolean; prewarm: boolean; rate: number; delay: Num; world: boolean; scaling: 0 | 1 | 2; awake: boolean; max: number;
  life: Num; speed: Num; gravity: Num; color: Col; size: Num[]; rot: Num[];
  emit?: { rate: Num; dist: Num; bursts: { t: number; n: Num; cycles: number; gap: number; p: number }[] };
  shape?: { type: number; angle: number; radius: number; thick: number; arc: number; p: number[]; r: number[]; s: number[]; rand: number; sphere: number; len: number };
  colorOver?: Col; sizeOver?: Num[]; spin?: Num[];
  vel?: { v: Num[]; world: boolean; radial: Num; orbit: Num[]; mod: Num };
  force?: { v: Num[]; world: boolean };
  limit?: { v: Num; damp: number; drag: Num };
  noise?: { k: Num; f: number; scroll: Num };
  uv?: { x: number; y: number; row: boolean; rowMode: number; rowIndex: number; frame: Num; start: Num; cycles: number };
}
interface Rend { mode: number; len: number; vel: number; align: number; pivot: number[]; order: number; mat: number; mesh: number }
interface FxNode { name: string; p: number[]; q: number[]; s: number[]; ps?: System; rend?: Rend; children?: FxNode[]; m?: number[]; at?: number[] }
interface TexRef { file?: string; st: number[]; wrap?: number[] }
interface FxMaterial { name: string; shader: string; colors: Record<string, number[]>; floats: Record<string, number>; tex: Record<string, TexRef>; queue: number }
export interface FxDoc {
  version: number;
  effects: Record<string, { offset: number[]; all: boolean; tint: number; root: FxNode | null }>;
  maps: Record<string, FxNode[]>;
  /** The thrown disc's mesh, in Unity units about the point it spins round. */
  disc?: { p: number[]; n: number[]; u: number[]; c: number[]; i: number[] };
  book?: BookShape;
  materials: FxMaterial[];
  meshes: { name: string; p: number[]; u: number[]; c: number[]; i: number[] }[];
}

let docPromise: Promise<FxDoc | null> | null = null;
export function loadGameFx(): Promise<FxDoc | null> {
  return (docPromise ??= (async () => {
    try {
      const r = await fetch('/visuals/fx.json');
      if (!r.ok || !(r.headers.get('content-type') ?? '').includes('json')) return null;
      const d = (await r.json()) as FxDoc;
      return d.version === 1 ? d : null;
    } catch {
      return null;
    }
  })());
}

// ------------------------------------------------------------------------------------------------ values

const at = (a: number[], t: number): number => {
  const x = Math.min(Math.max(t, 0), 1) * (a.length - 1);
  const i = Math.min(Math.floor(x), a.length - 2);
  return a[i] + (a[i + 1] - a[i]) * (x - i);
};
const num = (v: Num | undefined, t: number, r: number): number => {
  if (v === undefined) return 0;
  if (typeof v === 'number') return v;
  if ('r' in v) return v.r[0] + (v.r[1] - v.r[0]) * r;
  const hi = at(v.c, t);
  return v.d ? at(v.d, t) + (hi - at(v.d, t)) * r : hi;
};
const atCol = (a: RGBA[], t: number, out: number[]): number[] => {
  const x = Math.min(Math.max(t, 0), 1) * (a.length - 1);
  const i = Math.min(Math.floor(x), a.length - 2);
  for (let k = 0; k < 4; k++) out[k] = a[i][k] + (a[i + 1][k] - a[i][k]) * (x - i);
  return out;
};
const col = (v: Col, t: number, r: number, out: number[]): number[] => {
  if (Array.isArray(v)) for (let k = 0; k < 4; k++) out[k] = v[k];
  else if ('r' in v) for (let k = 0; k < 4; k++) out[k] = v.r[0][k] + (v.r[1][k] - v.r[0][k]) * r;
  else if ('any' in v) atCol(v.any, r, out);
  else {
    atCol(v.c, t, out);
    if (v.d) {
      const o = atCol(v.d, t, [0, 0, 0, 0]);
      for (let k = 0; k < 4; k++) out[k] = o[k] + (out[k] - o[k]) * r;
    }
  }
  return out;
};

// --------------------------------------------------------------------------------------------- simulation

interface P {
  x: THREE.Vector3; v: THREE.Vector3; flow: THREE.Vector3; age: number; life: number; size: [number, number, number]; rot: [number, number, number];
  c: number[]; r: number[];
}
const V = (): THREE.Vector3 => new THREE.Vector3();
const [t1, t2, t3, t4] = [V(), V(), V(), V()];
const tq = new THREE.Quaternion();
const te = new THREE.Euler();
const rnd = Math.random;

class Emitter {
  readonly parts: P[] = [];
  readonly pos = V();
  readonly rot = new THREE.Quaternion();
  /** What sizes and speeds are multiplied by, and what the shape is. */
  readonly scale = new THREE.Vector3(1, 1, 1);
  readonly shapeScale = new THREE.Vector3(1, 1, 1);
  time = 0;
  private wait = 0;
  private carry = 0;
  private far = 0;
  last: THREE.Vector3 | null = null;
  override: number[] | null = null;
  on = true;

  constructor(readonly ps: System, readonly rend: Rend | undefined) {
    this.wait = num(ps.delay, 0, rnd());
  }

  get alive(): boolean {
    return this.parts.length > 0 || (this.on && (this.ps.loop || this.wait > 0 || this.time < this.ps.dur));
  }

  emit(n: number, max?: number): void {
    const { ps } = this;
    const upTo = (v: Num): Num => (max === undefined ? v : { r: [typeof v === 'object' && 'r' in v ? v.r[0] : max, max] });
    const cyc = (this.time % ps.dur) / Math.max(ps.dur, 1e-3);
    for (let i = 0; i < n && this.parts.length < ps.max; i++) {
      const r = [rnd(), rnd(), rnd(), rnd(), rnd(), rnd(), rnd(), rnd()];
      const x = V();
      const d = new THREE.Vector3(0, 0, 1);
      if (ps.shape) this.shape(ps.shape, x, d);
      const speed = num(upTo(ps.speed), cyc, r[0]);
      const s = ps.size.map((v) => num(upTo(v), cyc, r[1]));
      const a = ps.rot.map((v) => num(v, cyc, r[2]));
      d.multiplyScalar(speed);
      if (ps.world) {
        x.multiply(this.shapeScale).applyQuaternion(this.rot).add(this.pos);
        d.multiply(this.scale).applyQuaternion(this.rot);
      } else if (ps.scaling === 2) x.multiply(this.shapeScale);
      this.parts.push({
        x, v: d, flow: V(), age: 0, life: Math.max(num(ps.life, cyc, r[3]), 1e-3), size: s.length === 3 ? [s[0], s[1], s[2]] : [s[0], s[0], s[0]],
        rot: a.length === 3 ? [a[0], a[1], a[2]] : [0, 0, a[0]], c: this.override ? [...this.override] : col(ps.color, cyc, r[4], [0, 0, 0, 0]), r,
      });
    }
  }

  private shape(s: NonNullable<System['shape']>, x: THREE.Vector3, d: THREE.Vector3): void {
    const a = (rnd() * s.arc * Math.PI) / 180;
    const inner = 1 - s.thick;
    const disc = s.radius * Math.sqrt(inner * inner + rnd() * (1 - inner * inner));
    switch (s.type) {
      case 0: case 1: case 2: case 3: { // sphere, hemisphere
        d.set(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5);
        while (d.lengthSq() > 0.25 || d.lengthSq() < 1e-6) d.set(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5);
        d.normalize();
        if (s.type >= 2) d.z = Math.abs(d.z);
        x.copy(d).multiplyScalar(s.radius * Math.cbrt(inner ** 3 + rnd() * (1 - inner ** 3)));
        break;
      }
      case 4: case 7: case 8: case 9: { // cone, base or volume
        x.set(Math.cos(a) * disc, Math.sin(a) * disc, 0);
        const lean = Math.tan(((s.angle * Math.PI) / 180) * (s.radius > 1e-4 ? disc / s.radius : Math.sqrt(rnd())));
        d.set(Math.cos(a) * lean, Math.sin(a) * lean, 1).normalize();
        if (s.type >= 8) x.addScaledVector(d, rnd() * s.len);
        break;
      }
      case 5: case 15: case 16: case 18:
        x.set(rnd() - 0.5, rnd() - 0.5, s.type === 18 ? 0 : rnd() - 0.5);
        break;
      case 10: case 11: case 17:
        x.set(Math.cos(a) * disc, Math.sin(a) * disc, 0);
        d.set(Math.cos(a), Math.sin(a), 0);
        break;
      case 12: // edge
        x.set((rnd() * 2 - 1) * s.radius, 0, 0);
        d.set(0, 1, 0);
        break;
    }
    if (s.sphere > 0 && x.lengthSq() > 0) d.lerp(t1.copy(x).normalize(), s.sphere).normalize();
    if (s.rand > 0) d.lerp(t1.set(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize(), s.rand).normalize();
    tq.setFromEuler(te.set((s.r[0] * Math.PI) / 180, (s.r[1] * Math.PI) / 180, (s.r[2] * Math.PI) / 180, 'YXZ'));
    x.multiply(t1.set(s.s[0], s.s[1], s.s[2])).applyQuaternion(tq).add(t1.set(s.p[0], s.p[1], s.p[2]));
    d.applyQuaternion(tq);
  }

  step(real: number): void {
    const { ps } = this;
    let dt = real * ps.rate;
    if (this.wait > 0) {
      this.wait -= dt;
      if (this.wait > 0) return;
      dt = -this.wait;
      this.wait = 0;
    }
    if (this.on && (ps.loop || this.time < ps.dur)) {
      const t0 = this.time;
      this.time += dt;
      const e = ps.emit;
      if (e) {
        this.carry += num(e.rate, (t0 % ps.dur) / ps.dur, 0.5) * dt;
        if (this.last) this.far += this.last.distanceTo(this.pos) * num(e.dist, 0, 0.5);
        const n = Math.floor(this.carry);
        const along = Math.min(Math.floor(this.far), 60);
        this.carry -= Math.floor(this.carry);
        this.far -= Math.floor(this.far);
        if (n > 0) this.emit(n);
        if (along > 0 && this.last) { // "rate over distance": spread along the way since the last frame
          const here = this.pos.clone();
          for (let i = 1; i <= along; i++) {
            this.pos.lerpVectors(this.last, here, i / along);
            this.emit(1);
          }
          this.pos.copy(here);
        }
        const base = ps.loop ? Math.floor(t0 / ps.dur) * ps.dur : 0;
        for (const wrap of ps.loop ? [0, ps.dur] : [0]) {
          for (const b of e.bursts) {
            for (let c = 0; c < Math.max(1, b.cycles); c++) {
              const when = base + wrap + b.t + c * b.gap;
              if ((when > t0 || (when === 0 && t0 === 0)) && when <= this.time && rnd() < b.p) this.emit(Math.round(num(b.n, 0, rnd())));
            }
          }
        }
      }
    } else this.time += dt;
    this.last = (this.last ?? V()).copy(this.pos);

    const inv = tq.copy(this.rot).invert();
    for (let i = this.parts.length - 1; i >= 0; i--) {
      const p = this.parts[i];
      p.age += dt;
      if (p.age >= p.life) {
        this.parts[i] = this.parts[this.parts.length - 1];
        this.parts.pop();
        continue;
      }
      const k = p.age / p.life;
      const g = num(ps.gravity, k, p.r[5]) * 9.8;
      if (g) {
        t1.set(0, 0, g * dt); // the game's Physics.gravity points into the ground, +z
        if (!ps.world) t1.applyQuaternion(inv).divide(this.scale);
        p.v.add(t1);
      }
      if (ps.force) {
        t1.set(num(ps.force.v[0], k, p.r[6]), num(ps.force.v[1], k, p.r[7]), num(ps.force.v[2], k, p.r[5]));
        this.toSim(t1, ps.force.world, inv);
        p.v.addScaledVector(t1, dt);
      }
      p.flow.set(0, 0, 0);
      const vm = ps.vel;
      if (vm) {
        p.flow.set(num(vm.v[0], k, p.r[6]), num(vm.v[1], k, p.r[7]), num(vm.v[2], k, p.r[5]));
        this.toSim(p.flow, vm.world, inv);
        t2.copy(p.x);
        if (ps.world) t2.sub(this.pos);
        const rad = num(vm.radial, k, p.r[6]);
        if (rad && t2.lengthSq() > 1e-8) p.flow.addScaledVector(t3.copy(t2).normalize(), rad);
        t3.set(num(vm.orbit[0], k, p.r[6]), num(vm.orbit[1], k, p.r[7]), num(vm.orbit[2], k, p.r[5]));
        if (t3.lengthSq() > 0) {
          if (ps.world) t3.applyQuaternion(this.rot);
          p.flow.add(t4.crossVectors(t3, t2));
        }
      }
      if (ps.limit) {
        const lim = num(ps.limit.v, k, p.r[6]);
        const sp = p.v.length();
        if (sp > lim && sp > 0) p.v.multiplyScalar(1 - (1 - lim / sp) * (1 - Math.pow(1 - ps.limit.damp, dt * 30)));
        const drag = num(ps.limit.drag, k, p.r[7]);
        if (drag) p.v.multiplyScalar(Math.max(0, 1 - drag * dt));
      }
      if (ps.noise) {
        const s = num(ps.noise.k, k, p.r[6]);
        const f = ps.noise.f * 6.283;
        const w = this.time * num(ps.noise.scroll, k, 0.5) * 6.283;
        p.flow.x += s * Math.sin(p.x.y * f + w + 1.3) * Math.cos(p.x.z * f * 0.7 + w);
        p.flow.y += s * Math.sin(p.x.z * f + w + 4.1) * Math.cos(p.x.x * f * 0.8 - w);
        p.flow.z += s * Math.sin(p.x.x * f - w + 2.2) * Math.cos(p.x.y * f * 0.9 + w);
      }
      const mod = vm ? num(vm.mod, k, p.r[7]) : 1;
      p.x.addScaledVector(p.v, dt * mod).addScaledVector(p.flow, dt * mod);
      if (ps.spin) {
        const s = ps.spin;
        if (s.length === 3) for (let a = 0; a < 3; a++) p.rot[a] += num(s[a], k, p.r[a]) * dt;
        else p.rot[2] += num(s[0], k, p.r[2]) * dt;
      }
    }
  }

  private toSim(v: THREE.Vector3, world: boolean, inv: THREE.Quaternion): void {
    if (this.ps.world && !world) v.multiply(this.scale).applyQuaternion(this.rot);
    else if (!this.ps.world && world) v.applyQuaternion(inv).divide(this.scale);
  }
}

// ---------------------------------------------------------------------------------------------- an effect

export interface PlayOptions {
  /** Colour of the particles (0..1), as the game passes it to PlayPFX. */
  color?: readonly number[];
  /** A part of a player or disc: stays at the place it has in there, turned by `angle`. */
  part?: boolean;
  angle?: number;
  /** false = wait for `emit`, or for `on` to be set. */
  start?: boolean;
  scale?: number;
}

export class FxHandle {
  readonly emitters: Emitter[] = [];
  private nodes: { n: FxNode; e: Emitter | null; parent: number }[] = [];
  readonly pos = V();
  angle = 0;
  scale = 1;
  keep = false;
  /** Where the topmost node is just now, for one that moves within its thing. */
  own: { p: THREE.Vector3; q: THREE.Quaternion } | null = null;
  private wp: THREE.Vector3[] = [];
  private wq: THREE.Quaternion[] = [];
  private ws: THREE.Vector3[] = [];

  constructor(root: FxNode, private part: boolean, private fixed: THREE.Matrix4 | null) {
    const add = (n: FxNode, parent: number): void => {
      const e = n.ps ? new Emitter(n.ps, n.rend) : null;
      if (e) this.emitters.push(e);
      const i = this.nodes.push({ n, e, parent }) - 1;
      this.wp.push(V());
      this.wq.push(new THREE.Quaternion());
      this.ws.push(new THREE.Vector3(1, 1, 1));
      for (const c of n.children ?? []) add(c, i);
    };
    add(root, -1);
  }

  /** Works out where every node is. */
  place(): void {
    this.nodes.forEach(({ n, e, parent }, i) => {
      const [p, q, s] = [this.wp[i], this.wq[i], this.ws[i]];
      if (parent < 0) {
        if (this.fixed) this.fixed.decompose(p, q, s);
        else {
          tq.setFromAxisAngle(t1.set(0, 0, 1), this.angle);
          s.set(n.s[0], n.s[1], n.s[2]).multiplyScalar(this.scale);
          q.set(n.q[0], n.q[1], n.q[2], n.q[3]);
          p.copy(this.pos);
          if (this.own) {
            p.add(this.own.p);
            q.copy(this.own.q);
          } else if (this.part) {
            p.add(t1.set(n.p[0], n.p[1], n.p[2]).multiplyScalar(this.scale).applyQuaternion(tq));
            q.premultiply(tq);
          }
        }
      } else {
        const [pp, pq, ps] = [this.wp[parent], this.wq[parent], this.ws[parent]];
        p.set(n.p[0], n.p[1], n.p[2]).multiply(ps).applyQuaternion(pq).add(pp);
        q.set(n.q[0], n.q[1], n.q[2], n.q[3]).premultiply(pq);
        s.set(n.s[0], n.s[1], n.s[2]).multiply(ps);
      }
      if (e) {
        e.pos.copy(p);
        e.rot.copy(q);
        e.shapeScale.copy(s);
        if (e.ps.scaling === 0) e.scale.copy(s);
        else if (e.ps.scaling === 1) {
          e.scale.set(n.s[0], n.s[1], n.s[2]);
          e.shapeScale.copy(e.scale);
        } else e.scale.set(1, 1, 1);
      }
    });
  }

  set on(v: boolean) {
    for (const e of this.emitters) e.on = v;
  }

  setColor(c: readonly number[], all = true): void {
    this.emitters.forEach((e, i) => {
      if (all || i === 0) e.override = [c[0], c[1], c[2], c[3] ?? 1];
    });
  }

  /** ParticleSystem.Emit on the main system. `max` = startSizeMultiplier and startSpeedMultiplier, which Unity
   *  takes as the new top of a range between two numbers, not as a factor. */
  emit(n: number, max?: number): void {
    this.place();
    this.emitters[0]?.emit(n, max);
  }

  /** ParticleSystem.Play: once more from the start. */
  replay(): void {
    for (const e of this.emitters) {
      e.time = 0;
      e.on = true;
      Object.assign(e, { wait: num(e.ps.delay, 0, rnd()), last: null });
    }
  }

  get alive(): boolean {
    return this.keep || this.emitters.some((e) => e.alive);
  }
}

// ----------------------------------------------------------------------------------------------- drawing

const VERT = /* glsl */ `
attribute vec4 vcol;
attribute vec4 iColor;
attribute vec4 iUv;
varying vec2 vUv0;
varying vec4 vCol;
varying vec3 vPos;
void main() {
  vUv0 = uv * iUv.xy + iUv.zw;
  vCol = vcol * iColor;
  vPos = normalize(mat3(modelViewMatrix) * mat3(instanceMatrix) * position + vec3(1e-6));
  gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
}`;
const FRAG = /* glsl */ `
uniform sampler2D map;
uniform vec4 tint;
uniform float cutoff;
varying vec2 vUv0;
varying vec4 vCol;
varying vec3 vPos;
void main() {
  vec4 c = texture2D(map, vUv0) * vCol * tint;
#if KIND == 1 // additive
  gl_FragColor = vec4(c.rgb * c.a, 1.0);
#elif KIND == 2 // cut-out
  if (c.a < cutoff) discard;
  gl_FragColor = vec4(c.rgb, 1.0);
#elif KIND == 3 // glowing rim of a ball
  float rim = 1.0 - clamp(vPos.z, 0.0, 1.0);
  gl_FragColor = vec4(c.rgb, c.a * rim * rim);
#else
  gl_FragColor = c;
#endif
}`;

const files = new Map<string, THREE.Texture>();
const WHITE = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
WHITE.needsUpdate = true;
function texture(ref: TexRef | undefined): THREE.Texture {
  if (!ref?.file) return WHITE;
  let t = files.get(ref.file);
  if (!t) {
    t = picture(`/visuals/tex/${ref.file}`);
    t.colorSpace = THREE.NoColorSpace;
    t.wrapS = ref.wrap?.[0] === 1 ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
    t.wrapT = ref.wrap?.[1] === 1 ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
    files.set(ref.file, t);
  }
  return t;
}

function makeMaterial(m: FxMaterial): THREE.ShaderMaterial {
  const s = m.shader;
  const add = /Additive/.test(s);
  const cut = /Cutout/.test(s);
  const solid = cut || /Toony/.test(s);
  const legacy = s.startsWith('Legacy');
  const c = legacy ? (m.colors._TintColor ?? [0.5, 0.5, 0.5, 0.5]).map((v) => v * 2) : /UU|Toony/.test(s) ? (m.colors._Color ?? [1, 1, 1, 1]) : [1, 1, 1, 1];
  const mat = new THREE.ShaderMaterial({
    name: m.name,
    defines: { KIND: add ? 1 : cut ? 2 : /Rim/.test(s) ? 3 : 0 },
    uniforms: { map: { value: texture(m.tex._MainTex) }, tint: { value: new THREE.Vector4(c[0], c[1], c[2], c[3]) }, cutoff: { value: m.floats._Cutoff ?? 0.5 } },
    vertexShader: VERT,
    fragmentShader: FRAG,
    side: THREE.DoubleSide,
    transparent: !solid,
    depthWrite: solid,
    depthTest: !/AlwaysOnTop/.test(s),
  });
  if (!solid) {
    mat.blending = THREE.CustomBlending;
    mat.blendSrc = add ? THREE.OneFactor : THREE.SrcAlphaFactor;
    mat.blendDst = add ? (/Soft/.test(s) ? THREE.OneMinusSrcColorFactor : THREE.OneFactor) : THREE.OneMinusSrcAlphaFactor;
    mat.blendSrcAlpha = THREE.ZeroFactor;
    mat.blendDstAlpha = THREE.OneFactor;
  }
  return mat;
}

interface Batch { mesh: THREE.InstancedMesh; color: THREE.InstancedBufferAttribute; uv: THREE.InstancedBufferAttribute; cap: number; n: number; geo: THREE.BufferGeometry; mat: THREE.ShaderMaterial; order: number }

export interface FxPalette { dust: readonly number[]; water: readonly number[] }

export class GameFx {
  readonly group = new THREE.Group();
  private live: FxHandle[] = [];
  private batches = new Map<string, Batch>();
  private quad: THREE.BufferGeometry;
  private toUnity: THREE.Matrix4;
  private lin: [THREE.Vector3, THREE.Vector3, THREE.Vector3] = [V(), V(), V()];
  private k: number;

  /** `carry(at)` finds the moving part that a map's own effect sits on, if any. */
  constructor(private doc: FxDoc, private toViewer: THREE.Matrix4, readonly palette: FxPalette) {
    this.toUnity = toViewer.clone().invert();
    toViewer.extractBasis(...this.lin);
    this.k = this.lin[0].length();
    const g = new THREE.PlaneGeometry(1, 1);
    g.setAttribute('vcol', new THREE.BufferAttribute(new Float32Array(16).fill(1), 4));
    this.quad = g;
  }

  /** The thrown disc's shape in our axes, middle at height 0, spinning round (0, 0). */
  private disc: THREE.BufferGeometry | null = null;
  discGeometry(): THREE.BufferGeometry | null {
    if (this.disc) return this.disc;
    const d = this.doc.disc;
    if (!d) return null;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(d.p), 3));
    g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(d.n), 3));
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(d.u), 2));
    g.setAttribute('vcol', new THREE.BufferAttribute(new Float32Array(d.c), 4));
    g.setIndex(d.i);
    const m = new THREE.Matrix4().copy(this.toViewer).setPosition(0, 0, 0);
    g.applyMatrix4(m);
    const n = g.getAttribute('normal') as THREE.BufferAttribute;
    for (let i = 0; i < n.count; i++) {
      t1.fromBufferAttribute(n, i).normalize();
      n.setXYZ(i, t1.x, t1.y, t1.z);
    }
    g.computeBoundingBox();
    g.translate(0, -(g.boundingBox!.min.y + g.boundingBox!.max.y) / 2, 0);
    return (this.disc = g);
  }

  /** Our direction (x, z on the floor) as an angle for `play`, 0 = Unity's up. */
  angleOf(x: number, z: number): number {
    const d = t1.set(x, 0, z).transformDirection(this.toUnity);
    return Math.atan2(d.y, d.x) - Math.PI / 2;
  }

  /**
   * One invisible particle of every material. Drawing it once, while the map is still covered, loads all pictures
   * and compiles all programs; keeping it keeps them, so that nothing stutters the first time it is used.
   */
  warm(): THREE.Group {
    const group = new THREE.Group();
    const bare = this.quad.clone();
    bare.deleteAttribute('normal'); // the game's particle meshes have none, which makes for another program
    for (const m of this.doc.materials) {
      for (const base of [this.quad, bare]) {
        const g = base.clone();
        g.setAttribute('iColor', new THREE.InstancedBufferAttribute(new Float32Array(4), 4));
        g.setAttribute('iUv', new THREE.InstancedBufferAttribute(new Float32Array(4), 4));
        const mesh = new THREE.InstancedMesh(g, makeMaterial(m), 1);
        mesh.setMatrixAt(0, new THREE.Matrix4().makeScale(0, 0, 0));
        mesh.frustumCulled = false;
        group.add(mesh);
      }
    }
    return group;
  }

  has(name: string): boolean {
    return !!this.doc.effects[name]?.root;
  }

  /** ParticleManager.PlayPFX. `at` is in viewer coordinates. */
  play(name: string, x: number, y: number, z: number, o: PlayOptions = {}): FxHandle | null {
    const e = this.doc.effects[name];
    if (!e?.root) return null;
    // its white sparks never show in recordings of the game
    if (name === 'Splatter') e.root.children = [];
    const h = new FxHandle(e.root, !!o.part, null);
    h.scale = o.scale ?? 1;
    h.angle = o.angle ?? 0;
    this.move(h, x, y, z);
    h.pos.add(t1.set(e.offset[0], e.offset[1], e.offset[2]));
    const own = e.tint === 1 ? this.palette.dust : e.tint === 2 ? this.palette.water : null;
    if (o.color) {
      if (e.all && own) {
        h.setColor(own);
        h.setColor(o.color, false);
      } else h.setColor(o.color, e.all);
    } else if (own) h.setColor(own, e.all);
    if (o.start === false) {
      h.on = false;
      h.keep = true;
    }
    this.live.push(h);
    return h;
  }

  /** From Unity's axes and lengths, about a point given in ours, to ours. */
  frameAt(x: number, y: number, z: number): THREE.Matrix4 {
    return this.mat4.copy(this.toViewer).setPosition(x, y, z);
  }

  get book(): BookShape | null {
    return this.doc.book?.p ? this.doc.book : null;
  }

  move(h: FxHandle, x: number, y: number, z: number): void {
    h.pos.set(x, y, z).applyMatrix4(this.toUnity);
  }

  /** The dust, clouds and light shafts that stand in a map. */
  addMap(name: string): void {
    for (const n of this.doc.maps[name] ?? []) {
      if (!n.m || !n.ps?.awake || /SpeedTrail|SlidingPFX/.test(n.name)) continue;
      const [a, b, c, d, e, f, g, h, i, j, k, l] = n.m;
      const fx = new FxHandle(n, false, new THREE.Matrix4().set(a, b, c, d, e, f, g, h, i, j, k, l, 0, 0, 0, 1));
      this.live.push(fx);
      fx.place();
      // the map has been there for a while when we first see it
      for (const em of fx.emitters) if (em.ps.loop) for (let t = 0; t < Math.min(em.ps.dur * 2, 20); t += 0.1) em.step(0.1);
    }
  }

  drop(h: FxHandle | null | undefined): void {
    if (!h) return;
    h.keep = false;
    h.on = false;
  }

  clear(): void {
    this.live = this.live.filter((h) => h.keep || h.emitters.some((e) => e.ps.loop && e.on));
    for (const h of this.live) if (h.keep) for (const e of h.emitters) e.parts.length = 0;
  }

  update(dt: number, camera: THREE.Camera): void {
    for (const b of this.batches.values()) b.n = 0;
    camera.updateMatrixWorld();
    const cx = V();
    const cy = V();
    const cz = V();
    camera.matrixWorld.extractBasis(cx, cy, cz);
    for (let i = this.live.length - 1; i >= 0; i--) {
      const h = this.live[i];
      h.place();
      for (const e of h.emitters) {
        for (let left = dt; left > 1e-6; left -= 1 / 60) e.step(Math.min(left, 1 / 60));
        if (e.rend && e.parts.length) this.draw(e, e.rend, cx, cy, cz);
      }
      if (!h.alive) this.live.splice(i, 1);
    }
    for (const b of this.batches.values()) {
      b.mesh.count = b.n;
      b.mesh.visible = b.n > 0;
      if (!b.n) continue;
      for (const a of [b.mesh.instanceMatrix, b.color, b.uv]) {
        a.clearUpdateRanges();
        a.addUpdateRange(0, b.n * a.itemSize);
        a.needsUpdate = true;
      }
    }
  }

  private axis(out: THREE.Vector3): THREE.Vector3 {
    const { x, y, z } = out; // a direction in Unity's axes -> ours, unit length kept
    return out.set(0, 0, 0).addScaledVector(this.lin[0], x).addScaledVector(this.lin[1], y).addScaledVector(this.lin[2], z).divideScalar(this.k);
  }

  private mat4 = new THREE.Matrix4();
  private rot4 = new THREE.Matrix4();
  private X = V();
  private Y = V();
  private Z = V();
  private C = V();
  private c4 = [0, 0, 0, 0];

  private draw(e: Emitter, rd: Rend, cx: THREE.Vector3, cy: THREE.Vector3, cz: THREE.Vector3): void {
    if (rd.mat < 0) return;
    const { ps } = e;
    const b = this.batch(rd, e.parts.length);
    const { X, Y, Z, C } = this;
    const st = this.doc.materials[rd.mat].tex._MainTex?.st ?? [1, 1, 0, 0];
    for (const p of e.parts) {
      const k = p.age / p.life;
      C.copy(p.x);
      if (!ps.world) C.multiply(e.scale).applyQuaternion(e.rot).add(e.pos);
      C.applyMatrix4(this.toViewer);
      const so = ps.sizeOver;
      const sx = p.size[0] * (so ? num(so[0], k, p.r[1]) : 1) * e.scale.x * this.k;
      const sy = p.size[1] * (so ? num(so[1] ?? so[0], k, p.r[1]) : 1) * e.scale.y * this.k;
      const sz = p.size[2] * (so ? num(so[2] ?? so[0], k, p.r[1]) : 1) * e.scale.z * this.k;
      if (rd.mode === 1) {
        t1.copy(p.v).add(p.flow);
        if (!ps.world) t1.multiply(e.scale).applyQuaternion(e.rot);
        const speed = t1.length();
        this.axis(t1);
        X.copy(t1).addScaledVector(cz, -t1.dot(cz));
        if (X.lengthSq() < 1e-8) X.copy(cx);
        X.normalize();
        Y.crossVectors(cz, X);
        const len = sx * rd.len + speed * rd.vel * this.k;
        C.addScaledVector(X, -len / 2);
        X.multiplyScalar(len);
        Y.multiplyScalar(sy);
        Z.copy(cz).multiplyScalar(sz);
      } else {
        if (rd.mode === 2) {
          this.axis(X.set(1, 0, 0));
          this.axis(Y.set(0, 0, 1));
          this.axis(Z.set(0, 1, 0));
        } else if (rd.mode === 3) {
          this.axis(Y.set(0, 1, 0));
          Z.copy(cz).addScaledVector(Y, -cz.dot(Y)).normalize();
          X.crossVectors(Y, Z);
        } else if (rd.align === 1 || rd.align === 2) {
          X.set(1, 0, 0);
          Y.set(0, 1, 0);
          Z.set(0, 0, 1);
          if (rd.align === 2) for (const v of [X, Y, Z]) v.applyQuaternion(e.rot);
          for (const v of [X, Y, Z]) this.axis(v);
        } else {
          X.copy(cx);
          Y.copy(cy);
          Z.copy(cz).negate();
        }
        if (p.rot[0] || p.rot[1] || p.rot[2]) {
          this.rot4.makeRotationFromEuler(te.set(p.rot[0], p.rot[1], p.rot[2], 'YXZ'));
          const m = this.rot4.elements;
          t1.copy(X);
          t2.copy(Y);
          t3.copy(Z);
          X.set(0, 0, 0).addScaledVector(t1, m[0]).addScaledVector(t2, m[1]).addScaledVector(t3, m[2]);
          Y.set(0, 0, 0).addScaledVector(t1, m[4]).addScaledVector(t2, m[5]).addScaledVector(t3, m[6]);
          Z.set(0, 0, 0).addScaledVector(t1, m[8]).addScaledVector(t2, m[9]).addScaledVector(t3, m[10]);
        }
        X.multiplyScalar(sx);
        Y.multiplyScalar(sy);
        Z.multiplyScalar(sz);
        C.addScaledVector(X, rd.pivot[0]).addScaledVector(Y, rd.pivot[1]).addScaledVector(Z, rd.pivot[2]);
      }
      const i = b.n++;
      this.mat4.makeBasis(X, Y, Z).setPosition(C);
      b.mesh.setMatrixAt(i, this.mat4);
      const c = this.c4;
      if (ps.colorOver) col(ps.colorOver, k, p.r[4], c);
      else c.fill(1);
      b.color.setXYZW(i, c[0] * p.c[0], c[1] * p.c[1], c[2] * p.c[2], c[3] * p.c[3]);
      let [ux, uy, ox, oy] = st;
      const uv = ps.uv;
      if (uv) {
        const frames = uv.row ? uv.x : uv.x * uv.y;
        const f = Math.min(frames - 1, Math.max(0, Math.floor((((num(uv.start, 0, p.r[7]) + num(uv.frame, k, p.r[6]) * uv.cycles) % 1.0001) * frames))));
        const row = uv.row ? (uv.rowMode === 0 ? uv.rowIndex : Math.floor(p.r[5] * uv.y)) : Math.floor(f / uv.x);
        [ox, oy] = [(f % uv.x) / uv.x, 1 - (row + 1) / uv.y];
        [ux, uy] = [1 / uv.x, 1 / uv.y];
      }
      b.uv.setXYZW(i, ux, uy, ox, oy);
    }
  }

  private batch(rd: Rend, more: number): Batch {
    const key = `${rd.mat}:${rd.mesh}:${rd.order}`;
    let b = this.batches.get(key);
    if (b && b.n + more <= b.cap) return b;
    const cap = Math.max(64, (b ? b.n + more : more) * 2);
    let geo = b?.geo;
    if (!geo) {
      const m = this.doc.meshes[rd.mesh];
      if (m) {
        geo = new THREE.BufferGeometry();
        geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(m.p), 3));
        geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(m.u), 2));
        geo.setAttribute('vcol', new THREE.BufferAttribute(new Float32Array(m.c), 4));
        geo.setIndex(m.i);
      } else geo = this.quad.clone();
    }
    const mat = b?.mat ?? makeMaterial(this.doc.materials[rd.mat]);
    const g = geo.clone();
    const mesh = new THREE.InstancedMesh(g, mat, cap);
    mesh.frustumCulled = false;
    mesh.renderOrder = 8 + rd.order;
    const color = new THREE.InstancedBufferAttribute(new Float32Array(cap * 4), 4);
    const uv = new THREE.InstancedBufferAttribute(new Float32Array(cap * 4), 4);
    g.setAttribute('iColor', color);
    g.setAttribute('iUv', uv);
    const next: Batch = { mesh, color, uv, cap, n: b?.n ?? 0, geo, mat, order: rd.order };
    if (b) {
      mesh.instanceMatrix.array.set(b.mesh.instanceMatrix.array.subarray(0, b.n * 16));
      color.array.set(b.color.array.subarray(0, b.n * 4));
      uv.array.set(b.uv.array.subarray(0, b.n * 4));
      this.group.remove(b.mesh);
      b.mesh.geometry.dispose();
      b.mesh.dispose();
    }
    this.group.add(mesh);
    this.batches.set(key, next);
    return next;
  }

  dispose(): void {
    this.group.removeFromParent();
    for (const b of this.batches.values()) {
      b.mesh.geometry.dispose();
      b.mesh.dispose();
      b.geo.dispose();
      letGo(b.mat);
    }
    this.quad.dispose();
    this.batches.clear();
    this.live = [];
  }
}
