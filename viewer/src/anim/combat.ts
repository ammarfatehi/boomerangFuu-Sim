/**
 * Combat body/arm poses from the game's AnimationClips (captures/anim_audit/combat.md):
 * AimRight/AimLeft (+WindUp), MeleeRight/MeleeLeft, Stunned, Disarm, Telekinesis.
 * Frozen is not implemented: the sim has no freeze mechanic.
 *
 * Axis notes (checked against the three.js rotation matrices):
 * - The fighter faces +X in bodyGroup's frame, +Y up, so its right hand side is +Z.
 * - bodyGroup.rotation.z < 0 tips the top toward +X (forward lean); > 0 leans back.
 * - bodyGroup.rotation.y > 0 turns +X toward -Z (to the fighter's left), so rotation.y = -unityYaw.
 * - bodyGroup.rotation.x = -unityRoll (per the audit's mapping).
 * - Shoulder pivot rotation.z > 0 swings the hanging arm (-Y) toward +X (forward).
 * - Shoulder pivot rotation.x > 0 swings the hanging arm toward -Z. So raising an arm OUT to its
 *   own side is rotation.x = -side * angle (this is the opposite of poseArms' doc comment, which
 *   would fold a raised arm across the body; we set the pivots directly here).
 */
import * as THREE from 'three';
import type { PlayerSnapshot } from '../types';
import { DEG, MODEL_TO_WORLD, armPivots, sampleKeys } from './clip';

const MU = MODEL_TO_WORLD;

// --- Aim (AimRight 1261 / AimLeft 1615, WindUp 1322 / 1295) ---
export const AIM_DELAY = 0.1; // Actor.IsAiming at charge_timer >= 0.10 s
export const AIM_WINDUP = 0.067;
export const AIM_LOOP = 0.483;
const AIM_YAW = 90, AIM_PITCH = -15, AIM_ROLL = 30, AIM_RISE = 0.16, AIM_BOB = 0.03, AIM_SIDE = 0.15, AIM_FWD = 0.07;

// --- Melee (MeleeRight 1293, mirrored for Left), keys every 0.05 s ---
export const MELEE_DUR = 0.533;
export const MELEE_YAW = [10, -40, -46, -49, -50, -49, -37, -19, -4, 0, 0];
export const MELEE_PITCH = [-7, 25, 28, 30, 30, 29, 22, 11, 2, 0, 0];
const MELEE_DY = [0, -0.05, -0.01, 0, -0.01, -0.01, -0.01, -0.01, 0, 0, 0]; // t=0 hop crossfaded away
const MELEE_SIDE = [0.06, -0.11, -0.11, -0.12, -0.12, -0.11, -0.09, -0.04, -0.01, 0, 0];
const MELEE_HAND = [0.98, 1.26, 1.29, 1.29, 1.29, 1.27, 1.11, 0.86, 0.64, 0.58, 0.58];

// --- Disarm (1651) ---
export const DISARM_DUR = 0.567;
export const DIS_DY = [0.2, 0.63, 0.78, 0.82, 0.78, 0.63, 0.38, 0.15, -0.01, -0.01, 0.01, 0];
const DIS_FWD = [0.33, 0.36, 0.36, 0.35, 0.35, 0.34, 0.36, 0.35, 0.18, 0.02, 0, 0];
const DIS_YAW = [-64, -88, -91, -92, -92, -92, -88, -65, -26, -5, 0, 0];
const DIS_ROLL = [25, 34, 35, 36, 36, 36, 34, 25, 11, 1, 0, 0];

// --- Stunned (1296) ---
export const STUN_DY = [0.4, 0.97, 0.93, 0.54, 0.02, -0.03, -0.01, 0.01, 0, -0.01, -0.01, 0, 0, 0, 0, 0];
export const STUN_PITCH = [5, 10, 12, 14, 14, 14, 15, 15, 15, 15, 15, 15, 14, 10, 3, 0];
const STUN_YAW = [0, 0, -3, -8, -10, -10, -10, -10, -10, -10, -10, -10, -10, -7, -2, 0];
const STUN_ROLL = [0, 0, 3, 8, 10, 10, 10, 10, 10, 10, 10, 10, 10, 7, 2, 0];
// Measured on claude_real2 clashes 0 and 2 (body-axis PCA, 52 deg camera): the tilt peaks at 30-35 deg,
// 2.2x the clip's 15, by ~0.1 s, holds to ~0.25 s and is upright again by ~0.4 s.
const STUN_TILT_GAIN = 2.2;
const STUN_TILT_HOLD = 0.25, STUN_TILT_OFF = 0.4;
const stunTiltEnvelope = (t: number) =>
  t <= STUN_TILT_HOLD ? 1 : t >= STUN_TILT_OFF ? 0 : 0.5 + 0.5 * Math.cos((Math.PI * (t - STUN_TILT_HOLD)) / (STUN_TILT_OFF - STUN_TILT_HOLD));
const STUN_RECOVER = 0.6; // recovery tail 0.6 -> 0.75 s
const STUN_END = 0.75;

// --- Telekinesis (1260) ---
const TK_YAW = 60, TK_PITCH = 5, TK_ROLL = 5, TK_LOOP = 0.483;

interface CombatState {
  chargeT0?: number;
  slashT0?: number;
  slashOn?: boolean;
  meleeSide: number;
  aimSide: number;
  disarmT0?: number;
  disarmOn?: boolean;
  stunT0?: number;
  stunEnd?: number; // time the stun cleared, for the recovery tail
  stunEndT?: number; // clip time at which it cleared
  armsOwned?: boolean;
}

function stateOf(root: THREE.Object3D): CombatState {
  return (root.userData.combat ??= { meleeSide: -1, aimSide: 1 }) as CombatState;
}

/** Track rising/falling edges. Call every frame for every visible fighter, before posing. */
export function trackCombat(root: THREE.Object3D, p: PlayerSnapshot, now: number): void {
  const s = stateOf(root);
  if (p.charging) s.chargeT0 ??= now;
  else s.chargeT0 = undefined;

  if (p.slashing && !s.slashOn) {
    s.slashT0 = now;
    s.meleeSide = -s.meleeSide; // ASSUMPTION: Right/Left alternate per swing
  }
  s.slashOn = p.slashing;
  if (s.slashT0 !== undefined && !p.slashing && now - s.slashT0 > MELEE_DUR) s.slashT0 = undefined;

  if (p.is_disarming && !s.disarmOn) s.disarmT0 = now;
  s.disarmOn = !!p.is_disarming;
  if (s.disarmT0 !== undefined && !p.is_disarming && now - s.disarmT0 > DISARM_DUR) s.disarmT0 = undefined;

  if (p.stunned) {
    if (s.stunT0 === undefined || s.stunEnd !== undefined) {
      s.stunT0 = now;
      s.stunEnd = undefined;
    }
  } else if (s.stunT0 !== undefined) {
    if (s.stunEnd === undefined) {
      s.stunEnd = now;
      s.stunEndT = Math.max(STUN_RECOVER, now - s.stunT0); // short stuns jump to the recovery tail
    }
    if ((s.stunEndT ?? 0) + (now - s.stunEnd) >= STUN_END) s.stunT0 = s.stunEnd = s.stunEndT = undefined;
  }
}

export function isAiming(p: PlayerSnapshot, root: THREE.Object3D, now: number): boolean {
  if (!p.charging) return false;
  if (p.is_aiming !== undefined) return p.is_aiming;
  const t0 = stateOf(root).chargeT0;
  return (p.aim_timer ?? (t0 !== undefined ? now - t0 : 0)) >= AIM_DELAY;
}

/** Seconds since aiming began (charge time minus the 0.1 s delay). */
function aimTime(p: PlayerSnapshot, s: CombatState, now: number): number {
  const held = p.aim_timer ?? (s.chargeT0 !== undefined ? now - s.chargeT0 : 0);
  return Math.max(0, held - AIM_DELAY);
}

/** Pure curves, exported for the sanity check. Rotations in radians (viewer axes), offsets in world units. */
export interface BodyPose { rx: number; ry: number; rz: number; dx: number; dy: number; dz: number }

export function aimPose(at: number, side = 1): BodyPose {
  const k = Math.min(1, at / AIM_WINDUP);
  const bob = 0.5 * AIM_BOB * (1 - Math.cos((2 * Math.PI * at) / AIM_LOOP));
  return {
    ry: -side * AIM_YAW * DEG * k,
    rz: -AIM_PITCH * DEG * k,
    rx: -side * AIM_ROLL * DEG * k,
    dx: AIM_FWD * MU * k,
    dy: (AIM_RISE * k + bob) * MU,
    dz: side * AIM_SIDE * MU * k,
  };
}

export function meleePose(t: number, side = 1): BodyPose {
  return {
    ry: -side * sampleKeys(MELEE_YAW, t) * DEG,
    rz: -sampleKeys(MELEE_PITCH, t) * DEG,
    rx: 0,
    dx: 0,
    dy: sampleKeys(MELEE_DY, t) * MU,
    dz: side * sampleKeys(MELEE_SIDE, t) * MU,
  };
}

export function disarmPose(t: number): BodyPose {
  return {
    ry: -sampleKeys(DIS_YAW, t) * DEG,
    rz: 0,
    rx: -sampleKeys(DIS_ROLL, t) * DEG,
    dx: sampleKeys(DIS_FWD, t) * MU,
    dy: sampleKeys(DIS_DY, t) * MU,
    dz: 0,
  };
}

export function stunPose(t: number): BodyPose {
  return {
    ry: -sampleKeys(STUN_YAW, t) * DEG,
    rz: -STUN_TILT_GAIN * stunTiltEnvelope(t) * sampleKeys(STUN_PITCH, t) * DEG,
    rx: -sampleKeys(STUN_ROLL, t) * DEG,
    dx: 0,
    dy: sampleKeys(STUN_DY, t) * MU,
    dz: 0,
  };
}

export function telekinesisPose(t: number): BodyPose {
  return {
    ry: -TK_YAW * DEG,
    rz: -TK_PITCH * DEG,
    rx: -TK_ROLL * DEG,
    dx: 0,
    dy: (-0.02 - 0.02 * Math.cos((2 * Math.PI * t) / TK_LOOP)) * MU,
    dz: 0,
  };
}

/** Arm targets per pivot side: [raiseOut, swingForward] in radians. */
type ArmPose = (side: number) => [number, number];

function setArms(root: THREE.Object3D, pose: ArmPose): void {
  for (const a of armPivots(root)) {
    const side = a.userData.armPivot as number;
    const [out, fwd] = pose(side);
    a.rotation.x = -side * out;
    a.rotation.z = fwd;
  }
}

/**
 * Apply the active combat pose to bodyGroup (absolute rotations, additive height on top of the
 * walk/idle lift) and the arm pivots. Returns false when no combat state is active.
 */
export function applyCombatPose(root: THREE.Object3D, body: THREE.Object3D, p: PlayerSnapshot, now: number): boolean {
  const s = stateOf(root);
  let pose: BodyPose | null = null;
  let arms: ArmPose | null = null;

  if (s.slashT0 !== undefined) {
    const t = now - s.slashT0;
    const side = s.meleeSide;
    pose = meleePose(t, side);
    const reach = Math.max(0, (sampleKeys(MELEE_HAND, t) - 0.58) / 0.71); // 0..1 of +0.7 MU hand reach
    arms = (a) => (a === side ? [0.25 * reach, 1.5 * reach] : [0.2, -0.4 * reach]);
  } else if (s.disarmT0 !== undefined) {
    const t = now - s.disarmT0;
    pose = disarmPose(t);
    const k = Math.max(0, Math.min(1, sampleKeys(DIS_FWD, t) / 0.35));
    arms = () => [0.3 * k, 1.3 * k];
  } else if (s.stunT0 !== undefined) {
    const t = s.stunEnd !== undefined ? (s.stunEndT ?? STUN_RECOVER) + (now - s.stunEnd) : now - s.stunT0;
    pose = stunPose(t);
    const k = Math.max(0, Math.min(1, sampleKeys(STUN_PITCH, t) / 15));
    arms = () => [1.0 * k, 0.3 * k];
  } else if (p.retrieving) {
    pose = telekinesisPose(now);
    arms = (a) => (a === 1 ? [0.5, 1.3] : [0.15, 0]);
  } else if (isAiming(p, root, now)) {
    const at = aimTime(p, s, now);
    const side = s.aimSide; // ASSUMPTION: AimRight; the clip data doesn't say when Left plays
    pose = aimPose(at, side);
    const k = Math.min(1, at / AIM_WINDUP);
    // throwing arm raised and back, the other points forward
    // real footage: boomerang held high behind the head
    arms = (a) => (a === side ? [2.5 * k, -0.9 * k] : [0.3 * k, 1.2 * k]);
  }

  if (!pose) {
    if (s.armsOwned) {
      setArms(root, () => [0, 0]);
      s.armsOwned = false;
    }
    if (body.userData.combatShift) {
      body.position.x = 0;
      body.position.z = 0;
      body.userData.combatShift = false;
    }
    return false;
  }
  body.scale.set(1, 1, 1);
  body.rotation.set(pose.rx, pose.ry, pose.rz);
  body.position.x = pose.dx;
  body.position.y += pose.dy;
  body.position.z = pose.dz;
  body.userData.combatShift = true;
  if (arms) {
    setArms(root, arms);
    s.armsOwned = true;
  }
  return true;
}
