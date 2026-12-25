import * as THREE from 'three';
import { groundShadow, outlineMaterial, propMaterial, type CharMaterial } from './gameCharacter';
import type { FxHandle, GameFx } from './gameFx';
import { letGo } from './keepPrograms';

/** The powerup book of Powerup.prefab, written into fx.json by scripts/extract/effects.py. */
export interface BookShape {
  p: number[]; n: number[]; u: number[]; c: number[]; i: number[];
  scale: number; at: number[]; q: number[];
  mat: CharMaterial;
  shadow: { p: number[]; s: number; mat: CharMaterial };
  clips: Record<'spawn' | 'glow' | 'collect', { len: number; curves: number[][][] }>;
}

/** A curve of [start time, cubic coefficients a b c d] at time t. */
function at(curve: number[][], t: number): number {
  let k = curve[0];
  for (const q of curve) if (q[0] <= t + 1e-6) k = q;
  const u = Math.max(0, t - k[0]);
  return ((k[1] * u + k[2]) * u + k[3]) * u + k[4];
}

const OUTLINE = 0.01 * 0.57; // of a unit of _Outline: the shader's hundredth, times the scale of the mesh in BookTransform
const TURN = Math.PI / 3; // Powerup.Update: 60 degrees a second about its own, tilted axis
const GONE = 0.2; // Powerup.DestroyAfterDelay, before the shrinking is over

/** How the book stands `age` s after it appeared, or `taken` s after somebody took it. Lengths in Unity units, z into the ground. */
export function bookPose(b: BookShape, age: number, taken = -1): { x: number; y: number; z: number; size: number; shadow: number; light: number; turn: number } {
  const turn = age * TURN;
  if (taken >= 0) {
    const s = at(b.clips.collect.curves[0], Math.min(taken, b.clips.collect.len));
    return { x: b.at[0], y: b.at[1], z: b.at[2], size: s, shadow: b.shadow.s, light: 0, turn };
  }
  const { spawn, glow } = b.clips;
  const up = Math.min(age, spawn.len);
  const [x, y, z, size] = [0, 1, 2, 3].map((i) => at(spawn.curves[i], up));
  if (age <= spawn.len) return { x, y, z, size, shadow: b.shadow.s, light: 0, turn };
  // the animator goes over from one clip to the other during as long again
  const t = age - spawn.len;
  const k = Math.min(1, t / spawn.len);
  const g = [0, 1, 2, 3, 6].map((i) => at(glow.curves[i], t % glow.len));
  const mix = (a: number, c: number): number => a + (c - a) * k;
  return { x: mix(x, g[0]), y: mix(y, g[1]), z: mix(z, g[2]), size: mix(size, 1), shadow: mix(b.shadow.s, g[3]), light: mix(0, g[4]), turn };
}

export class GameBook {
  readonly root = new THREE.Group();
  private book: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private outline: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private shadow: THREE.Mesh;
  private glow: FxHandle | null;
  private sparkles: FxHandle | null;
  private rest: THREE.Quaternion;
  private spin = new THREE.Quaternion();

  constructor(private shape: BookShape, readonly fx: GameFx, private x: number, private y: number) {
    const g = new THREE.BufferGeometry();
    for (const [name, v, n] of [['position', shape.p, 3], ['normal', shape.n, 3], ['uv', shape.u, 2], ['vcol', shape.c, 4]] as const) g.setAttribute(name, new THREE.BufferAttribute(new Float32Array(v), n));
    g.setIndex(shape.i);
    this.book = new THREE.Mesh(g, propMaterial(shape.mat));
    this.outline = new THREE.Mesh(g, GameBook.outlineOf(shape));
    this.outline.renderOrder = 1; // over the map
    this.book.renderOrder = 1.5;
    this.book.add(this.outline);
    this.shadow = groundShadow(shape.shadow.mat);
    this.rest = new THREE.Quaternion(shape.q[0], shape.q[1], shape.q[2], shape.q[3]);
    this.root.matrixAutoUpdate = false;
    this.root.add(this.book, this.shadow);
    this.glow = fx.play('BookGlow', x, 0, -y, { part: true });
    if (this.glow) this.glow.own = { p: new THREE.Vector3(), q: new THREE.Quaternion() };
    this.sparkles = fx.play('BookSparkles', x, 0, -y, { part: true, scale: shape.scale });
    this.pose(0);
  }

  /** Where it is, in arena units. */
  get at(): [number, number] {
    return [this.x, this.y];
  }

  move(x: number, y: number): void {
    [this.x, this.y] = [x, y];
  }

  /** Returns true once a book that was taken is gone. */
  pose(age: number, taken = -1): boolean {
    const { shape, book, shadow } = this;
    const s = bookPose(shape, age, taken);
    this.root.matrix.copy(this.fx.frameAt(this.x, 0, -this.y));
    this.root.matrixWorldNeedsUpdate = true;
    book.position.set(s.x, s.y, s.z).multiplyScalar(shape.scale);
    book.quaternion.copy(this.rest).multiply(this.spin.setFromAxisAngle(new THREE.Vector3(0, 0, 1), s.turn));
    book.scale.setScalar(s.size * shape.scale);
    (book.material.uniforms.emission.value as THREE.Vector3).setScalar(s.light);
    shadow.position.fromArray(shape.shadow.p).multiplyScalar(shape.scale);
    shadow.scale.setScalar(s.shadow * shape.scale);
    if (taken >= 0) this.dark();
    for (const h of [this.glow, this.sparkles]) if (h) this.fx.move(h, this.x, 0, -this.y);
    if (this.glow?.own) {
      this.glow.own.p.copy(book.position);
      this.glow.own.q.copy(book.quaternion);
      this.glow.scale = s.size * shape.scale;
    }
    return taken >= GONE;
  }

  /** Its glow and sparkles go out at once. */
  private dark(): void {
    for (const h of [this.glow, this.sparkles]) {
      if (!h) continue;
      this.fx.drop(h);
      for (const e of h.emitters) e.parts.length = 0;
    }
    this.glow = this.sparkles = null;
  }

  dispose(): void {
    this.dark();
    this.root.removeFromParent();
    this.book.geometry.dispose();
    letGo(this.book.material);
    letGo(this.outline.material);
    this.shadow.geometry.dispose();
    letGo(this.shadow.material as THREE.Material);
  }

  private static outlineOf(shape: BookShape): THREE.ShaderMaterial {
    return outlineMaterial(shape.mat, (shape.mat.floats._Outline ?? 0) * OUTLINE);
  }

  /** What a book is drawn with, too small to see: drawn once ahead of time, the first book does not stutter. */
  static samples(shape: BookShape): THREE.Mesh[] {
    const flat = new THREE.PlaneGeometry(1, 1);
    flat.setAttribute('vcol', new THREE.BufferAttribute(new Float32Array(16), 4));
    const all = [new THREE.Mesh(flat, propMaterial(shape.mat)), new THREE.Mesh(flat, GameBook.outlineOf(shape)), groundShadow(shape.shadow.mat)];
    for (const m of all) {
      m.scale.setScalar(1e-6);
      m.frustumCulled = false;
    }
    return all;
  }
}
