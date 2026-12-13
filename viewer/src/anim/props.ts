// Prop animations decoded from the game's AnimationClips (sharedassets1):
// boomerang (Disc*), powerup book (Powerup*), powerup shield (PowerupShield*)
// and level boundary glow (LevelBoundaryGlow*). See captures/anim_audit/props.md.
// Unity units -> viewer/sim units: divide by 1.7556.
import * as THREE from 'three';

export const UNITY_TO_VIEWER = 1 / 1.7556;

export const PROP_TIMINGS = {
  bookBobPeriod: 1.167, // PowerupGlow loop
  bookBobAmpUnity: 0.1, // BookTransform local Z -1.0 <-> -1.2
  bookShadowMin: 0.8 / 0.9, // Shadow 0.9 -> 0.8 (relative)
  bookSpawn: 0.35, // PowerupSpawn scale 0.1 -> 1
  bookCollect: 0.25, // PowerupCollect scale 1 -> 0.1
  bookMinScale: 0.1,
  shieldOn: 0.167, // PowerupShieldOn reaches 1.4 at 0.167 s
  shieldOnStart: 0.75 / 1.4, // renderer turns on at scale 0.75
  shieldOffDur: 0.033, // PowerupShieldOff 1.5 -> 1.9
  shieldOffFrom: 1.5 / 1.4,
  shieldOffTo: 1.9 / 1.4,
  shieldJiggle: 0.133, // PowerupShieldJiggle
  shieldJigglePeak: 0.033,
  discSpinRevPerSec: 4.0, // DiscSpin: 360 deg / 0.25 s
  discSettle: 0.167, // DiscGrounded
  discVanish: 0.5, // DiscVanish 1 -> 0.1
  boundaryRise: 0.5, // LevelBoundaryGlowOn scale Y 0 -> 1
  boundaryPulsePeriod: 1.5, // LevelBoundaryGlowLoop
} as const;

const T = PROP_TIMINGS;
const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);
const smooth = (u: number) => u * u * (3 - 2 * u);

// ---------------------------------------------------------------- books ----

export const BOOK_REST_Y = 0.62;

/** Book scale while spawning (age >= 0) or collecting (collectAge >= 0). */
export function bookScale(age: number, collectAge = -1): number {
  if (collectAge >= 0) return 1 - (1 - T.bookMinScale) * clamp01(collectAge / T.bookCollect);
  return T.bookMinScale + (1 - T.bookMinScale) * clamp01(age / T.bookSpawn);
}

/** 0 at rest -> 1 at the top of the PowerupGlow bob. */
export function bookBobK(age: number): number {
  return 0.5 - 0.5 * Math.cos((2 * Math.PI * age) / T.bookBobPeriod);
}

function findFloorRing(g: THREE.Object3D): THREE.Object3D | undefined {
  if (g.userData.shadow) return g.userData.shadow as THREE.Object3D;
  const ring = g.children.find(
    (c) => c instanceof THREE.Mesh && c.geometry instanceof THREE.RingGeometry,
  );
  if (ring) g.userData.shadow = ring;
  return ring;
}

/**
 * Pose a powerup book. `age` = seconds since spawn, `collectAge` = seconds since
 * it left the frame (-1 while present). Returns true once the collect shrink is done.
 */
export function animateBook(group: THREE.Group, age: number, collectAge = -1): boolean {
  const book = group.userData.book as THREE.Object3D | undefined;
  const glow = group.userData.glow as THREE.Mesh | undefined;
  const shadow = findFloorRing(group);
  const s = bookScale(age, collectAge);
  const spawnU = clamp01(age / T.bookSpawn);
  const k = spawnU < 1 ? 0 : bookBobK(age - T.bookSpawn);
  if (book) {
    const bobPP = 2 * T.bookBobAmpUnity * UNITY_TO_VIEWER;
    // PowerupSpawn: rises 1.5 Unity units into the idle pose, linear (from above, ANALYSIS).
    const drop = 1.5 * UNITY_TO_VIEWER * (1 - spawnU);
    book.position.y = BOOK_REST_Y + bobPP * k + drop;
    book.rotation.y = 0; // no spin in the game
    book.scale.setScalar(s);
  }
  if (shadow) shadow.scale.setScalar(s * (1 - (1 - T.bookShadowMin) * k));
  if (glow) {
    glow.scale.set(0.92 * s, 1.24 * s, 0.92 * s);
    const m = glow.material as THREE.MeshBasicMaterial;
    m.opacity = 0.24 * (0.4 + 0.6 * (1 - k)); // brightest at the bottom of the bob
  }
  return collectAge >= T.bookCollect;
}

// --------------------------------------------------------------- shield ----

export interface ShieldAnimState {
  onT: number; // seconds since shield came on, -1 if off
  offT: number; // seconds since it broke, -1 if not bursting
  hitT: number; // seconds since a hit jiggle started, -1 if none
  last: number; // animTime of the previous update
}

export function newShieldState(): ShieldAnimState {
  return { onT: -1, offT: -1, hitT: -1, last: -1 };
}

/** Start the PowerupShieldJiggle (call when a shield blocks a hit without breaking). */
export function shieldHit(st: ShieldAnimState): void {
  if (st.onT >= 0) st.hitT = 0;
}

/** Drive the shield bubble's visibility and scale. Rest scale is 1 (game 1.4). */
export function animateShield(mesh: THREE.Object3D, st: ShieldAnimState, on: boolean, now: number): void {
  const dt = st.last < 0 ? 0 : Math.max(0, Math.min(0.1, now - st.last));
  st.last = now;
  if (on) {
    st.onT = st.onT < 0 ? 0 : st.onT + dt;
    st.offT = -1;
  } else if (st.onT >= 0) {
    st.onT = -1;
    st.hitT = -1;
    st.offT = 0;
  } else if (st.offT >= 0) {
    st.offT += dt;
  }
  if (st.onT >= 0) {
    const u = clamp01(st.onT / T.shieldOn);
    mesh.visible = true;
    const s = T.shieldOnStart + (1 - T.shieldOnStart) * (1 - (1 - u) * (1 - u));
    let sx = s, sy = s, sz = s;
    if (st.hitT >= 0) {
      st.hitT += dt;
      const h = st.hitT;
      const kk = h < T.shieldJigglePeak ? h / T.shieldJigglePeak : 1 - (h - T.shieldJigglePeak) / (T.shieldJiggle - T.shieldJigglePeak);
      const k = clamp01(kk);
      // Unity X 1.4->1.2 (squash), Y/Z 1.4->1.5. Unity X ~ viewer X, Unity Y/Z ~ viewer Y/Z.
      sx *= 1 - 0.143 * k;
      sy *= 1 + 0.071 * k;
      sz *= 1 + 0.071 * k;
      if (h >= T.shieldJiggle) st.hitT = -1;
    }
    mesh.scale.set(sx, sy, sz);
  } else if (st.offT >= 0) {
    const u = st.offT / T.shieldOffDur;
    mesh.visible = u < 1;
    mesh.scale.setScalar(T.shieldOffFrom + (T.shieldOffTo - T.shieldOffFrom) * clamp01(u));
    if (u >= 1) st.offT = -1;
  } else {
    mesh.visible = false;
  }
}

// ---------------------------------------------------------------- discs ----

export const DISC_FLY_Y = 0.58;
export const DISC_GROUND_Y = 0.14;
export const DISC_SCALE = 1.18;
const SPIN_RAD_S = T.discSpinRevPerSec * Math.PI * 2;

export interface DiscAnimState {
  spin: number;
  groundT: number; // seconds since landing, -1 while flying
  last: number;
}

export function newDiscState(initialSpin = 0): DiscAnimState {
  return { spin: initialSpin, groundT: -1, last: -1 };
}

/**
 * Pose a disc root/blade. Spin is a viewer-side clock at a fixed 4 rev/s (positive
 * about +Y, matching the sim's always-increasing spin_angle); grounded discs keep
 * their last angle. Landing settles over 0.167 s with no scale change.
 */
export function animateDisc(
  root: THREE.Object3D,
  blade: THREE.Object3D,
  st: DiscAnimState,
  x: number,
  z: number,
  dropped: boolean,
  now: number,
): void {
  const dt = st.last < 0 ? 0 : Math.max(0, Math.min(0.1, now - st.last));
  st.last = now;
  if (!dropped) st.spin = (st.spin + SPIN_RAD_S * dt) % (Math.PI * 2);
  st.groundT = dropped ? (st.groundT < 0 ? 0 : st.groundT + dt) : -1;
  const e = st.groundT < 0 ? 0 : smooth(clamp01(st.groundT / T.discSettle));
  root.position.set(x, DISC_FLY_Y + (DISC_GROUND_Y - DISC_FLY_Y) * e, z);
  blade.rotation.y = st.spin;
  blade.scale.setScalar(DISC_SCALE);
}

/** DiscVanish root scale; returns null once finished (remove the disc). */
export function discVanishScale(t: number): number | null {
  if (t >= T.discVanish) return null;
  return 1 - 0.9 * clamp01(t / T.discVanish);
}

// ------------------------------------------------------------- boundary ----

export interface BoundaryAnimState {
  onT: number; // animTime when it became visible, -1 if hidden
}

export function newBoundaryState(): BoundaryAnimState {
  return { onT: -1 };
}

/** Returns {scaleY, opacity} for the sudden-death wall, or null if hidden. */
export function animateBoundary(st: BoundaryAnimState, visible: boolean, now: number): { scaleY: number; opacity: number } | null {
  if (!visible) {
    st.onT = -1;
    return null;
  }
  if (st.onT < 0) st.onT = now;
  const t = now - st.onT;
  return {
    scaleY: Math.max(0.001, clamp01(t / T.boundaryRise)),
    opacity: 0.22 + 0.07 * Math.sin((2 * Math.PI * t) / T.boundaryPulsePeriod),
  };
}

// --------------------------------------------------------- sanity check ----

/** Throws if the timings drift from the decoded clip data (props.md). */
export function checkPropTimings(): void {
  const near = (a: number, b: number, what: string) => {
    if (Math.abs(a - b) > 1e-3) throw new Error(`props anim: ${what} = ${a}, expected ${b}`);
  };
  near(bookBobK(0), 0, 'book bob at 0');
  near(bookBobK(T.bookBobPeriod / 2), 1, 'book bob at half period');
  near(bookBobK(1.167), 0, 'book bob period');
  near(2 * T.bookBobAmpUnity * UNITY_TO_VIEWER, 0.2 / 1.7556, 'book bob p2p');
  near(bookScale(0), 0.1, 'book spawn start');
  near(bookScale(0.35), 1, 'book spawn end');
  near(bookScale(1, 0.25), 0.1, 'book collect end');
  near(bookScale(1, 0.125), 0.55, 'book collect mid');
  near(T.shieldOn, 0.167, 'shield on');
  near(T.shieldOffDur, 0.033, 'shield off');
  near(T.shieldOffTo * 1.4, 1.9, 'shield burst end');
  near(T.shieldJiggle, 0.133, 'shield jiggle');
  near(SPIN_RAD_S / (Math.PI * 2), 4, 'disc rev/s');
  near(T.discSettle, 0.167, 'disc settle');
  near(discVanishScale(0.25) ?? -1, 0.55, 'disc vanish mid');
  if (discVanishScale(0.5) !== null) throw new Error('props anim: disc vanish end');
  const b = newBoundaryState();
  animateBoundary(b, true, 10);
  near(animateBoundary(b, true, 10.25)!.scaleY, 0.5, 'boundary rise');
  near(animateBoundary(b, true, 10 + 1.5)!.opacity, 0.22, 'boundary period');
}
