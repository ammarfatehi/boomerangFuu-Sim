/**
 * Shared helpers for playing curves decoded from the real game's AnimationClips
 * (sharedassets1.assets; see captures/anim_audit/*.md for each clip's numbers).
 */
import * as THREE from 'three';

/** World units per game model unit (fighter rigs are ~1.15-1.3 tall vs ~1.8-2.07 in the game;
 *  measured in captures/anim_audit/movement.md and deaths.md). */
export const MODEL_TO_WORLD = 0.64;

/** Linear sample of keys spaced `step` seconds apart; clamps at both ends. */
export function sampleKeys(keys: readonly number[], t: number, step = 0.05): number {
  if (keys.length === 0) return 0;
  const f = Math.max(0, Math.min(keys.length - 1, t / step));
  const i = Math.floor(f);
  const j = Math.min(keys.length - 1, i + 1);
  return keys[i] + (keys[j] - keys[i]) * (f - i);
}

/** Sample (time, value) pairs; clamps at both ends. */
export function sampleTimed(pairs: readonly (readonly [number, number])[], t: number): number {
  if (pairs.length === 0) return 0;
  if (t <= pairs[0][0]) return pairs[0][1];
  for (let k = 1; k < pairs.length; k++) {
    if (t <= pairs[k][0]) {
      const [t0, v0] = pairs[k - 1];
      const [t1, v1] = pairs[k];
      return v0 + ((v1 - v0) * (t - t0)) / Math.max(1e-6, t1 - t0);
    }
  }
  return pairs[pairs.length - 1][1];
}

export const DEG = Math.PI / 180;

/** The two shoulder pivots of a fighter rig ([left(-1), right(+1)]), cached on the root. */
export function armPivots(root: THREE.Object3D): THREE.Object3D[] {
  const cached = root.userData.armPivots as THREE.Object3D[] | undefined;
  if (cached) return cached;
  const arms: THREE.Object3D[] = [];
  root.traverse((o) => {
    if (o.userData.armPivot !== undefined) arms.push(o);
  });
  arms.sort((a, b) => a.userData.armPivot - b.userData.armPivot);
  root.userData.armPivots = arms;
  return arms;
}

/** Set both arms: raise (rad, + = up and out to the side) and swing (rad, + = forward).
 *  An arm hangs under its pivot at z = side*armZ; +rotation.x moves its tip toward -Z, so
 *  raising outward needs rotation.x = -side * raise. */
export function poseArms(root: THREE.Object3D, raise: number, swing = 0, swingOpposite = false): void {
  for (const a of armPivots(root)) {
    const side = a.userData.armPivot as number;
    a.rotation.x = -side * raise;
    a.rotation.z = swingOpposite ? side * swing : swing;
  }
}
