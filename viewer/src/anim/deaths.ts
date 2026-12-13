/**
 * Cause-aware death animations, from the game's AnimationClips (sharedassets1.assets;
 * numbers in captures/anim_audit/deaths.md):
 *   - DeathSliced (1272) + DeathSlice (1358): blade kills. The bottom half stays and tips backward
 *     90 deg (flat at 0.93 s); the top half drops straight down and bounces twice (1.58 s).
 *   - DeathBurnt (1639): explosion kills. The whole body face-plants forward, flat by 0.67 s.
 *   - Fall (1342): water/cliff. Hip hop, ~20 deg back-lean, arms thrown up between 0.43 and 0.63 s.
 *
 * Rig axes (viewer): the body faces local +X, y is up. rotation.z > 0 tips the head toward -X
 * (backward); rotation.z < 0 face-plants forward. Corpses pivot about the feet (bodyGroup origin).
 */
import * as THREE from 'three';
import type { FighterRig } from '../meshes3d';
import { DEG, MODEL_TO_WORLD, armPivots, sampleKeys } from './clip';

export type DeathKind = 'sliced' | 'burnt' | 'fall' | 'none';

/** Map a sim kill cause to the game's death type (the game picks by damage type). */
export function deathKindForCause(cause: string | null | undefined): DeathKind {
  switch (cause) {
    case 'explosion':
    case 'explosive':
      return 'burnt';
    case 'water':
    case 'cliff':
      return 'fall'; // played by the falling branch in renderer3d, not by a kill effect
    default:
      return 'sliced'; // boomerang, slash, dash, unknown
  }
}

const QSTEP = 4 / 60; // decoded pitch samples are every 4 frames at 60 fps
const qToDeg = (qx: number) => (2 * Math.asin(qx)) / DEG;

/** DeathSliced Hips_CTRL rot-x quaternion x, 4-frame steps (negative = backward in the game rig). */
const SLICED_QX = [0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.11, 0.15, 0.2, 0.26, 0.32, 0.4, 0.48, 0.59, 0.71];
const SLICED_PITCH_DEG = SLICED_QX.map(qToDeg);
const SLICED_FINAL_DEG = SLICED_PITCH_DEG[SLICED_PITCH_DEG.length - 1];
export const SLICED_LEN = 1.467;
/** Hips travel backward 0.76 model units by the time the bottom half is flat. */
const SLICED_BACK_Z = 0.76;

/** Backward tip of the bottom half (deg, + = backward) at time t. ~90 at 0.93 s, holds after. */
export function slicedPitchDeg(t: number): number {
  return (sampleKeys(SLICED_PITCH_DEG, t, QSTEP) / SLICED_FINAL_DEG) * 90;
}

/** DeathSlice TopSlice local z, every 0.05 s (-z = up in that prefab). */
const TOP_Z = [
  -2.0, -2.13, -2.2, -2.24, -2.25, -2.24, -2.19, -2.08, -1.91, -1.65, -1.28, -0.8, -0.54, -0.88, -1.1, -1.22, -1.27,
  -1.27, -1.22, -1.1, -0.9, -0.63, -0.47, -0.63, -0.73, -0.76, -0.72, -0.61, -0.46, -0.48, -0.53, -0.49, -0.4,
];
export const TOP_LEN = 1.583;
/** Top-half height change in model units (+ = up) relative to the cut: ~+0.25 pop, lands ~-1.6. */
export function topSliceDy(t: number): number {
  return -(sampleKeys(TOP_Z, t) - TOP_Z[0]);
}
const TOP_FINAL_DROP = -topSliceDy(TOP_LEN);

/** DeathBurnt Hips_CTRL rot-x quaternion x, 4-frame steps (positive = forward). */
const BURNT_QX = [0, 0.01, 0.02, 0.05, 0.09, 0.15, 0.24, 0.34, 0.46, 0.6, 0.71];
const BURNT_PITCH_DEG = BURNT_QX.map(qToDeg);
const BURNT_FINAL_DEG = BURNT_PITCH_DEG[BURNT_PITCH_DEG.length - 1];
export const BURNT_LEN = 1.25;
const BURNT_FWD_Z = 0.73;

/** Forward face-plant (deg, + = forward) at time t. 90 at 0.67 s, holds after. */
export function burntPitchDeg(t: number): number {
  return (sampleKeys(BURNT_PITCH_DEG, t, QSTEP) / BURNT_FINAL_DEG) * 90;
}
/** Hip height change (world units): rises slightly to 0.33 s, then drops 0.53 -> 0.34 model units. */
export function burntDy(t: number): number {
  const up = 0.03 * MODEL_TO_WORLD; // 0.53 -> 0.56
  if (t < 0.33) return up * (t / 0.33);
  return up - (0.22 * MODEL_TO_WORLD) * Math.min(1, (t - 0.33) / 0.34);
}

/** Fall clip hip height (model units), every 1/30 s, 0..0.767 s. */
const FALL_HIPS = [
  0.59, 1.06, 1.52, 1.9, 2.18, 2.37, 2.5, 2.58, 2.63, 2.65, 2.66, 2.63, 2.54, 2.37, 2.09, 1.69, 1.14, 0.41, -0.48,
  -1.52, -2.73, -4.11, -5.61, -7.17,
];
/** Fall hop height (world units) relative to the start pose. Peaks ~1.32 at 0.33 s. */
export function fallDy(t: number): number {
  return (sampleKeys(FALL_HIPS, t, 1 / 30) - FALL_HIPS[0]) * MODEL_TO_WORLD;
}
/** Fall back-lean (deg, + = backward): 20 by 0.1 s, relaxing to 10 by 0.6 s. */
export function fallLeanDeg(t: number): number {
  return t < 0.1 ? 20 * (t / 0.1) : 20 - 10 * Math.min(1, (t - 0.1) / 0.5);
}
/** Arms-up weight 0..1 (hand z 0.92 -> 1.56 between 0.43 and 0.63 s). */
export function fallArmsUp(t: number): number {
  const a = Math.min(1, Math.max(0, (t - 0.43) / 0.2));
  return a * a * (3 - 2 * a);
}
/** How far the arms swing up from hanging when thrown up (rad). */
const FALL_ARM_RAISE = 2.5;

/**
 * Shoulder pivot raise. Geometry check: the arm hangs at (0,-0.07,0) under a pivot placed at
 * z = side*armZ; Rx(theta) maps (0,-1,0) to (0,-cos,-sin), so a POSITIVE rotation.x moves the arm
 * toward -z. Outward/up for side s is therefore rotation.x = -s * raise (clip.ts poseArms uses
 * +s * raise, which swings the arms inward across the body).
 */
function raiseArms(rig: FighterRig, raise: number): void {
  for (const a of armPivots(rig.root)) {
    a.rotation.x = -(a.userData.armPivot as number) * raise;
    a.rotation.z = 0;
  }
}

/** Fall pose on top of the hop: back-lean and arms thrown up. Call each frame while falling. */
export function applyFallPose(rig: FighterRig, t: number): void {
  rig.bodyGroup.rotation.z = fallLeanDeg(t) * DEG;
  // real footage (real_fall_into_water.mp4): arms flap up and down while bobbing, ~0.45-1.0 s
  const flap = t > 0.43 && t < 1.0 ? 0.6 * Math.sin(2 * Math.PI * 4 * (t - 0.43)) : 0;
  raiseArms(rig, fallArmsUp(t) * FALL_ARM_RAISE + flap);
  rig.root.userData.fallPosed = true;
}

/** Undo applyFallPose once the fighter is back (respawn). No-op if the pose was never applied. */
export function resetFallPose(rig: FighterRig): void {
  if (!rig.root.userData.fallPosed) return;
  rig.root.userData.fallPosed = false;
  raiseArms(rig, 0);
}

// ---------------------------------------------------------------------------------------------

interface Corpse {
  kind: 'sliced' | 'burnt';
  holder: THREE.Group; // at the death spot, yaw = facing
  bottom: THREE.Group; // sliced: lower half; burnt: whole body
  top: THREE.Group | null;
  planes: { plane: THREE.Plane; local: THREE.Plane; obj: THREE.Object3D }[];
  materials: THREE.Material[];
  cut: number;
  knock: [number, number]; // holder-local (x, z) direction the sliced top half flies
  t: number;
  life: number;
}

interface Puff {
  mesh: THREE.Mesh;
  vy: number;
  vx: number;
  vz: number;
  t: number;
  life: number;
}

const BURNT_COLOR = new THREE.Color('#2b1d14');
const SMOKE_GEO = new THREE.SphereGeometry(0.22, 10, 8);

/** Owns the corpse copies and smoke for sliced/burnt deaths. */
export class DeathEffects {
  private corpses: Corpse[] = [];
  private puffs: Puff[] = [];

  constructor(private parent: THREE.Object3D) {}

  /** Copy the fighter's body (no held rangs/slash/shield) with its own materials. */
  private cloneBody(rig: FighterRig, materials: THREE.Material[], clip?: THREE.Plane): THREE.Group {
    const skip = new Set<THREE.Object3D>(rig.heldRangs);
    const g = new THREE.Group();
    for (const child of rig.bodyGroup.children) {
      if (skip.has(child) || !child.visible) continue;
      const c = child.clone(true);
      c.traverse((o) => {
        const m = o as THREE.Mesh;
        if (!m.isMesh) return;
        const src = Array.isArray(m.material) ? m.material : [m.material];
        const copies = src.map((mm) => {
          const cm = mm.clone();
          if (clip) cm.clippingPlanes = [clip];
          cm.userData.baseColor = (cm as THREE.MeshStandardMaterial).color?.clone();
          materials.push(cm);
          return cm;
        });
        m.material = Array.isArray(m.material) ? copies : copies[0];
      });
      g.add(c);
    }
    // arms are posed by other animations; let them hang naturally on the corpse
    for (const a of armPivots(g)) a.rotation.set(0, 0, 0);
    return g;
  }

  spawn(kind: DeathKind, rig: FighterRig | undefined, x: number, z: number, from?: { x: number; z: number }): void {
    if (!rig || (kind !== 'sliced' && kind !== 'burnt')) return;
    const holder = new THREE.Group();
    holder.position.set(x, 0, z);
    holder.rotation.y = rig.root.rotation.y;
    const bodyH: number =
      rig.root.userData.bodyH ?? (new THREE.Box3().setFromObject(rig.bodyGroup).max.y || 1.2);
    const cut = bodyH * 0.5;
    const materials: THREE.Material[] = [];
    const planes: Corpse['planes'] = [];
    let bottom: THREE.Group;
    let top: THREE.Group | null = null;
    if (kind === 'sliced') {
      // Two clipped copies of the rig: keep below the cut / keep above the cut (planes in body space,
      // re-projected to world each frame since three.js clipping planes are world-space).
      const lowLocal = new THREE.Plane(new THREE.Vector3(0, -1, 0), cut);
      const highLocal = new THREE.Plane(new THREE.Vector3(0, 1, 0), -cut);
      const low = lowLocal.clone();
      const high = highLocal.clone();
      bottom = this.cloneBody(rig, materials, low);
      top = this.cloneBody(rig, materials, high);
      planes.push({ plane: low, local: lowLocal, obj: bottom }, { plane: high, local: highLocal, obj: top });
      holder.add(top);
    } else {
      bottom = this.cloneBody(rig, materials);
      for (let i = 0; i < 7; i++) this.spawnPuff(x, z, i * 0.08);
    }
    holder.add(bottom);
    this.parent.add(holder);
    // real footage (real_disc_landing_close.mp4): sliced corpses stay until the round ends;
    // Renderer3D.resetEffects clears them when the next round starts.
    const life = kind === 'sliced' ? 600 : BURNT_LEN + 0.2;
    // Top half flies away from the attacker; without one, backward from the victim's facing.
    let knock: [number, number] = [-1, 0];
    if (from) {
      const dx = x - from.x, dz = z - from.z, n = Math.hypot(dx, dz);
      if (n > 1e-3) {
        const a = -holder.rotation.y, c0 = Math.cos(a), s0 = Math.sin(a);
        knock = [(dx * c0 + dz * s0) / n, (-dx * s0 + dz * c0) / n];
      }
    }
    const c: Corpse = { kind, holder, bottom, top, planes, materials, cut, knock, t: 0, life };
    this.corpses.push(c);
    this.pose(c);
  }

  private spawnPuff(x: number, z: number, delay: number): void {
    const mat = new THREE.MeshStandardMaterial({
      color: 0x4b4b4b,
      roughness: 1,
      transparent: true,
      opacity: 0,
      depthWrite: false,
    });
    const mesh = new THREE.Mesh(SMOKE_GEO, mat);
    const a = Math.random() * Math.PI * 2;
    const r = Math.random() * 0.35;
    mesh.position.set(x + Math.cos(a) * r, 0.4 + Math.random() * 0.3, z + Math.sin(a) * r);
    mesh.scale.setScalar(0.6 + Math.random() * 0.5);
    this.parent.add(mesh);
    // rising smoke, little outward speed (vy ~ +1.5, gravity -2 per the spec)
    this.puffs.push({ mesh, vy: 1.3 + Math.random() * 0.4, vx: Math.cos(a) * 0.2, vz: Math.sin(a) * 0.2, t: -delay, life: 0.9 });
  }

  private pose(c: Corpse): void {
    const t = c.t;
    if (c.kind === 'sliced') {
      // DeathSliced: tip backward about the feet, hips travel backward along facing
      const p = slicedPitchDeg(t);
      c.bottom.rotation.z = p * DEG;
      c.bottom.position.x = -SLICED_BACK_Z * MODEL_TO_WORLD * (p / 90);
      // DeathSlice: straight down, no spin or sideways travel; scaled so it ends resting on the ground
      if (c.top) {
        c.top.position.y = (topSliceDy(t) / TOP_FINAL_DROP) * c.cut;
        // Measured on claude_real2 kills (front, right, behind): the top half lands 1.7, 1.35 and
        // 3.1 body widths from the legs (median 1.7, ~1.8 wu), settling by ~0.4 s, tumbling as it goes
        const k = 1 - Math.pow(1 - Math.min(1, t / 0.4), 3);
        c.top.position.x = 1.8 * k * c.knock[0];
        c.top.position.z = 1.8 * k * c.knock[1];
        // tumble about the axis perpendicular to the flight direction
        c.top.rotation.z = -1.2 * k * c.knock[0];
        c.top.rotation.x = 1.2 * k * c.knock[1];
      }
    } else {
      const p = burntPitchDeg(t);
      c.bottom.rotation.z = -p * DEG;
      c.bottom.position.x = BURNT_FWD_Z * MODEL_TO_WORLD * (p / 90);
      c.bottom.position.y = burntDy(t);
      const k = Math.min(1, t / 0.15) * 0.85;
      for (const m of c.materials) {
        const base = m.userData.baseColor as THREE.Color | undefined;
        const sm = m as THREE.MeshStandardMaterial;
        if (base && sm.color) sm.color.copy(base).lerp(BURNT_COLOR, k);
      }
    }
    const fadeStart = c.kind === 'sliced' ? 599.5 : BURNT_LEN;
    const s = t > fadeStart ? Math.max(0.01, 1 - (t - fadeStart) / (c.life - fadeStart)) : 1;
    c.holder.scale.setScalar(s);
    if (c.planes.length) {
      c.holder.updateMatrixWorld(true);
      for (const pl of c.planes) pl.plane.copy(pl.local).applyMatrix4(pl.obj.matrixWorld);
    }
  }

  update(dt: number): void {
    for (let i = this.corpses.length - 1; i >= 0; i--) {
      const c = this.corpses[i];
      c.t += dt;
      if (c.t >= c.life) {
        this.removeCorpse(c);
        this.corpses.splice(i, 1);
        continue;
      }
      this.pose(c);
    }
    for (let i = this.puffs.length - 1; i >= 0; i--) {
      const p = this.puffs[i];
      p.t += dt;
      const mat = p.mesh.material as THREE.MeshStandardMaterial;
      if (p.t >= p.life) {
        this.parent.remove(p.mesh);
        mat.dispose();
        this.puffs.splice(i, 1);
        continue;
      }
      if (p.t < 0) continue;
      p.vy = Math.max(0.2, p.vy - 2 * dt);
      p.mesh.position.x += p.vx * dt;
      p.mesh.position.y += p.vy * dt;
      p.mesh.position.z += p.vz * dt;
      p.mesh.scale.multiplyScalar(1 + 0.9 * dt);
      mat.opacity = 0.75 * Math.min(1, p.t / 0.1) * (1 - p.t / p.life);
    }
  }

  private removeCorpse(c: Corpse): void {
    this.parent.remove(c.holder);
    for (const m of c.materials) m.dispose();
  }

  reset(): void {
    for (const c of this.corpses) this.removeCorpse(c);
    for (const p of this.puffs) {
      this.parent.remove(p.mesh);
      (p.mesh.material as THREE.Material).dispose();
    }
    this.corpses = [];
    this.puffs = [];
  }
}
