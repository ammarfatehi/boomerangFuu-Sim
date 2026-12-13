/**
 * Movement animations from the real game's AnimationClips (Avocado's override set; see
 * captures/anim_audit/movement.md): DashStart + DashEnd, walk squash and arm swing, idle
 * breathing, Appear (spawn pop with two forward flips) and Hero (victory dance).
 *
 * Everything is layered on top of the pose renderer3d's walk/idle block has already set on
 * rig.bodyGroup (position.y = walk lift, rotation = walk twist/roll/pitch, scale = 1).
 *
 * Axis notes (checked against characters3d.ts geometry; fighters face +X locally):
 *  - bodyGroup rotation.z > 0 tips the +X nose UP, so game pitch (+ = lean forward) is negated.
 *  - Shoulder pivots sit at z = side * armZ with the arm hanging along -Y. Rotation.x = +a maps
 *    the hanging tip (0,-1,0) to (0,-cos a,-sin a), i.e. toward -Z. So for the right arm
 *    (side +1, at +Z) a positive rotation.x swings the hand INWARD. Raising an arm out to the
 *    side therefore needs rotation.x = -side * raise (poseArms in clip.ts has this the other way).
 *  - Rotation.z = +a maps the tip to (sin a, -cos a, 0): toward +X, i.e. forward. Swing + = forward.
 */
import * as THREE from 'three';
import { DEG, MODEL_TO_WORLD, armPivots, sampleKeys, sampleTimed } from './clip.ts';
import type { PlayerSnapshot } from '../types';

const S60 = 1 / 60;

// ---- DashStart (1473, 0.233 s) followed by DashEnd (1486), both at 60 Hz, model units / deg ----
export const DASH_Y = [0.274, 0.627, 0.899, 1.099, 1.238, 1.326, 1.363, 1.384, 1.365, 1.303, 1.191, 1.023, 0.791, 0.487, 0.217,
  0.115, -0.003, -0.015, -0.023, -0.020, -0.014, -0.008, -0.002, 0, 0];
export const DASH_PITCH = [36.8, 36.4, 35.3, 33.6, 31.1, 28.1, 24.5, 20.4, 15.8, 10.5, 4.4, -2.6, -8.5, -10.4, -5.8,
  2.3, 10.3, 12.6, 14.4, 14.8, 15.0, 13.6, 11.9, 8.6, 5.0, 1.6, -1.9, -3.6, -5.1, -4.9, -4.5, -3.3, -2.1, -1.0, 0, 0.6, 1.0, 1.2, 1.2, 0.9, 0.4, 0];
export const DASH_SQ = [1.135, 1.119, 1.094, 1.059, 1.021, 0.985, 0.957, 0.946, 0.963, 1.015, 1.074, 1.141, 1.201, 1.252, 1.270,
  1.168, 1.068, 0.966, 0.865, 0.912, 0.959, 1.007, 1.054, 1.041, 1.027, 1.014, 1.0];
/** Hands thrust forward 0 -> 1 by 0.13 s, back to 0.64 at the end of DashStart, rest 0.1 s into DashEnd. */
const DASH_REACH: [number, number][] = [[0, 0], [0.13, 1], [0.233, 0.64], [0.333, 0]];
const DASH_REACH_SWING = 80 * DEG; // "superman" reach: arms swing up to nearly level in front
export const DASH_DUR = 0.8;
// Measured on claude_real2 dashes 0 and 2 (sideways, body-axis PCA under the 52 deg camera): the lean
// peaks at 21-27 deg and crosses zero at ~0.17 s with a -12 deg back-swing at ~0.22 s, the clip's timing
// at 0.53x and 0.81x amplitude. The earlier x2 counted the same-orange arms as body.
const DASH_PITCH_GAIN = 0.67;

// ---- Walk (WalkZero 1436, 0.65 s loop): upper-body squash every 0.05 s ----
export const WALK_SQUASH = [1.070, 0.985, 0.912, 0.912, 0.984, 1.069, 1.095, 1.042, 0.954, 0.903, 0.932, 1.014, 1.086];
const WALK_ARM_SWING = 25 * DEG; // shoulders swing opposite, +-0.1 model units fore/aft

// ---- Idle (1423): breathing 0.972..1.028, two breaths per loop; hands bob with it ----
const BREATHE_AMP = 0.028;

// ---- Appear (1632, 1.717 s) at 20 Hz ----
export const APPEAR_Y = [-3.086, -0.41, 1.617, 2.998, 3.739, 3.809, 2.939, 1.593, 0.424, 0.049, 0.055, 0.081, 0.080, 0.067,
  ...Array<number>(14).fill(0.068), 0.059, 0.050, 0.067, 0.095, 0.100, 0.060, 0.013, 0];
export const APPEAR_PITCH = [60, 154, 247, 341, 434, 526, 616, 696, 724, 730, 733, 733]; // deg, unwrapped
export const APPEAR_SQ = [1, 1, 1, 1, 1, 1.017, 1.135, 1.243, 1.287, 1.260, 0.992, 0.871, 0.945, 1.042, 1.059, 1.021, 0.988, 1];
export const APPEAR_DUR = 1.717;

// ---- Hero (1680) at 20 Hz: intro then a 0.8 s side-to-side loop ----
export const HERO_Y = [0, -0.033, -0.087, -0.061, 0.042, 0.093, 0.086, 0.045];
export const HERO_LOOP = [0.020, 0.042, 0.079, 0.087, 0.055, 0.023, 0.031, 0.068, 0.090, 0.068, 0.031, 0.023, 0.055, 0.087, 0.079, 0.042];
const HERO_SQ: [number, number][] = [[0, 1], [0.15, 0.85], [0.3, 1.145], [0.45, 1]];

function loopSample(tab: readonly number[], phase: number): number {
  const f = (((phase % 1) + 1) % 1) * tab.length;
  const i = Math.floor(f) % tab.length;
  return tab[i] + (tab[(i + 1) % tab.length] - tab[i]) * (f - Math.floor(f));
}

// ---- Pure curves (exported for the sanity check) ----
export const dashLift = (t: number) => sampleKeys(DASH_Y, t, S60);
export const dashPitch = (t: number) => sampleKeys(DASH_PITCH, t, S60);
export const dashSquash = (t: number) => sampleKeys(DASH_SQ, t, S60);
export const dashReach = (t: number) => sampleTimed(DASH_REACH, t);
export const walkSquash = (phase: number) => loopSample(WALK_SQUASH, phase);
export const appearLift = (t: number) => sampleKeys(APPEAR_Y, t);
export const appearPitch = (t: number) => (t < 0.55 ? sampleKeys(APPEAR_PITCH, t) : 733);
export const appearSquash = (t: number) => sampleKeys(APPEAR_SQ, t);
export const heroLift = (t: number) => (t < 0.4 ? sampleKeys(HERO_Y, t) : loopSample(HERO_LOOP, (t - 0.4) / 0.8));

/** Jaunty end pose weight of Appear: eases in 0.45-0.6 s, holds to 1.35 s, out by 1.717 s. */
function appearPoseK(t: number): number {
  return sampleTimed([[0.45, 0], [0.6, 1], [1.35, 1], [APPEAR_DUR, 0]], t);
}

interface MoveState {
  dashT0?: number;
  wasDashing: boolean;
  spawnT0?: number;
  wasSpawning: boolean;
  lastSeen: number;
  heroT0?: number;
}

export interface MovementInput {
  /** renderer3d's animation clock (s). */
  now: number;
  /** Walk weight 0..1 and phases from renderer3d's walk/idle block. */
  walkWeight: number;
  walkPhase: number;
  idlePhase: number;
  /** Round is over and this player won. */
  isWinner: boolean;
}

export class MovementAnimator {
  private state = new Map<number, MoveState>();

  /** Forget everyone (new match / replay). */
  reset(): void {
    this.state.clear();
  }

  /**
   * Call once per visible fighter per frame, after renderer3d has set the walk/idle pose and its
   * fall/charge branches. Hidden (dead) players are not passed in; a player that reappears after
   * a gap or appears for the first time just shows; only a rising `spawning` flag plays Appear.
   */
  apply(p: PlayerSnapshot, body: THREE.Object3D, root: THREE.Object3D, inp: MovementInput): void {
    const now = inp.now;
    let st = this.state.get(p.id);
    if (!st || now - st.lastSeen > 0.25) {
      // Real round start (captures/real_spawn_round_start.mp4): fighters are already standing, no
      // pop-in. Appear only plays when the sim raises `spawning` (mid-round respawn modes).
      st = { wasDashing: false, wasSpawning: false, lastSeen: now };
      this.state.set(p.id, st);
    }
    st.lastSeen = now;
    const spawning = !!p.spawning;
    if (spawning && !st.wasSpawning) st.spawnT0 = now;
    st.wasSpawning = spawning;
    if (p.dashing && !st.wasDashing) st.dashT0 = now;
    st.wasDashing = p.dashing;
    if (inp.isWinner) st.heroT0 ??= now;
    else st.heroT0 = undefined;

    // anim/combat.ts owns the body and arms during these states.
    const combat = p.charging || p.slashing || !!p.stunned || !!p.is_disarming || !!p.retrieving;
    const armsFree = p.alive && !combat && !p.falling;
    if (p.falling || !p.alive) return; // fall/death code owns the body

    const M = MODEL_TO_WORLD;
    const arms = armsFree ? armPivots(root) : [];
    let armSwing = 0; // + = forward, both arms
    let armSwingOpp = 0; // + = right arm forward, left back
    let armRaise = 0; // + = up and out to the side

    const tSpawn = st.spawnT0 !== undefined ? now - st.spawnT0 : Infinity;
    const tDash = st.dashT0 !== undefined ? now - st.dashT0 : Infinity;

    if (tSpawn < APPEAR_DUR) {
      // Appear: pop up from under the floor, two forward somersaults, land with a squash.
      const k = appearPoseK(tSpawn);
      body.position.y = appearLift(tSpawn) * M;
      body.rotation.set(9.9 * DEG * k, -12.4 * DEG * k, -(appearPitch(tSpawn) % 360) * DEG * (tSpawn < 0.55 ? 1 : k));
      const sq = appearSquash(tSpawn);
      body.scale.set(1 / Math.sqrt(sq), sq, 1 / Math.sqrt(sq));
      body.visible = body.position.y > -0.3 * M;
      armRaise = sampleTimed([[0.3, 0], [0.4, 45 * DEG], [0.6, 0]], tSpawn); // hand flicks out
    } else if (tDash < DASH_DUR) {
      // DashStart + DashEnd from the first dashing frame; keeps running after `dashing` ends.
      body.position.y += dashLift(tDash) * M;
      body.rotation.z -= DASH_PITCH_GAIN * dashPitch(tDash) * DEG;
      const sq = dashSquash(tDash);
      body.scale.set(1 / Math.sqrt(sq), sq, 1 / Math.sqrt(sq));
      armSwing = dashReach(tDash) * DASH_REACH_SWING;
    } else if (st.heroT0 !== undefined) {
      const t = now - st.heroT0;
      const sway = t < 0.4 ? 0 : Math.sin((2 * Math.PI * (t - 0.4)) / 0.8);
      body.position.y = heroLift(t) * M;
      body.position.z = -0.08 * M * sway;
      body.rotation.set(-7.6 * DEG * sway, 0, 0);
      const sq = t < 0.45 ? sampleTimed(HERO_SQ, t) : 1;
      body.scale.set(1 / Math.sqrt(sq), sq, 1 / Math.sqrt(sq));
      armRaise = 70 * DEG + 20 * DEG * sway; // fists up, waving with the sway
    } else if (combat) {
      return; // combat pose (aim/melee/stun/disarm/telekinesis) owns the body and arms
    } else {
      body.position.z = 0;
      const w = inp.walkWeight;
      const walkSq = 1 + (walkSquash(inp.walkPhase) - 1) * w;
      const breath = Math.sin(2 * Math.PI * (2 * inp.idlePhase + 0.06));
      const sq = walkSq * (1 + BREATHE_AMP * breath * (1 - w));
      body.scale.set(1 / Math.sqrt(sq), sq, 1 / Math.sqrt(sq));
      armSwingOpp = WALK_ARM_SWING * Math.sin(2 * Math.PI * inp.walkPhase) * w;
      armRaise = 5 * DEG * breath * (1 - w);
    }
    if (tSpawn >= APPEAR_DUR) body.visible = true;
    if (st.heroT0 === undefined) body.position.z = 0;

    for (const a of arms) {
      const side = a.userData.armPivot as number;
      a.rotation.x = -side * armRaise; // see axis notes at the top
      a.rotation.z = armSwing + side * armSwingOpp;
    }
  }
}
