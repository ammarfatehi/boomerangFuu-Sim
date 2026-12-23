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
  discSettle: 0.167, // DiscGrounded
  discVanish: 0.5, // DiscVanish 1 -> 0.1
  boundaryRise: 0.5, // LevelBoundaryGlowOn scale Y 0 -> 1
  boundaryPulsePeriod: 1.5, // LevelBoundaryGlowLoop
} as const;

const T = PROP_TIMINGS;
const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);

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
    book.rotation.y = (age * Math.PI) / 3; // Powerup.Update: 60 degrees a second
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

/**
 * Disc heights (mesh middle) from Disc.prefab: the Appearance node sits 0.1 wu below the disc
 * plane while flying (DiscFlying) and 0.75 wu once grounded (DiscGrounded), so a flying disc rides
 * 0.65 wu (0.37) above a grounded one, which lies on the floor.
 */
export const DISC_GROUND_Y = 0.07;
export const DISC_FLY_Y = DISC_GROUND_Y + 0.65 * UNITY_TO_VIEWER;
export const DISC_SCALE = 1.2; // = discLook DISC_VIEW_SCALE: game-size geometry, scaled to the viewer's characters
/** DiscGrounded height above rest (viewer units) at 30 Hz: drop by 0.167 s, two small bounces, still by 0.4 s. */
const DISC_LAND = [0.37, 0.344, 0.276, 0.184, 0.086, 0, 0.06, 0.087, 0.085, 0.055, 0, 0.035, 0];
/** DiscVanish scale at 24 Hz (1 -> 0.1 over 0.5 s, easing in). */
const DISC_VANISH = [1, 0.988, 0.955, 0.904, 0.837, 0.757, 0.668, 0.572, 0.473, 0.373, 0.276, 0.184, 0.1];
/** DiscSpin turns 360 deg per 0.25 s at SpinSpeed 1, clockwise seen from above. */
const SPIN_REV_PER_SPEED = 4;

export interface DiscAnimState {
  spin: number;
  groundT: number; // seconds since landing, -1 while flying
  last: number;
}

export function newDiscState(initialSpin = 0): DiscAnimState {
  return { spin: initialSpin, groundT: -1, last: -1 };
}

/**
 * Disc.Update SpinSpeed: 1.5 * (1 + aimPower) when thrown or returning; once Dropped
 * 0.75 * speed / speedLimit, which runs down to 0 as it slides to a stop. Speeds in wu/s.
 */
export function discSpinSpeed(dropped: boolean, aimPower: number, speedWu: number, speedLimitWu: number): number {
  return dropped ? 0.75 * Math.min(1, speedWu / speedLimitWu) : 1.5 * (1 + aimPower);
}

const sampleAt = (keys: number[], t: number, dt: number) => {
  const f = Math.max(0, t / dt);
  const i = Math.floor(f);
  if (i >= keys.length - 1) return keys[keys.length - 1];
  return keys[i] + (keys[i + 1] - keys[i]) * (f - i);
};

/** Pose a disc root/blade for this frame. `spinSpeed` from discSpinSpeed. */
export function animateDisc(
  root: THREE.Object3D,
  blade: THREE.Object3D,
  st: DiscAnimState,
  x: number,
  z: number,
  dropped: boolean,
  now: number,
  spinSpeed = 1.5,
): void {
  const dt = st.last < 0 ? 0 : Math.max(0, Math.min(0.1, now - st.last));
  st.last = now;
  st.spin = (st.spin - spinSpeed * SPIN_REV_PER_SPEED * Math.PI * 2 * dt) % (Math.PI * 2);
  st.groundT = dropped ? (st.groundT < 0 ? 0 : st.groundT + dt) : -1;
  const h = st.groundT < 0 ? DISC_FLY_Y - DISC_GROUND_Y : sampleAt(DISC_LAND, st.groundT, 1 / 30);
  root.position.set(x, DISC_GROUND_Y + h, z);
  blade.rotation.y = st.spin;
  blade.scale.setScalar(DISC_SCALE);
}

/** DiscVanish root scale; returns null once finished (remove the disc). */
export function discVanishScale(t: number): number | null {
  if (t >= T.discVanish) return null;
  return sampleAt(DISC_VANISH, t, 1 / 24);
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
  near(discSpinSpeed(false, 0, 45, 45) * SPIN_REV_PER_SPEED, 6, 'disc rev/s, tap throw');
  near(discSpinSpeed(false, 1, 67.5, 67.5) * SPIN_REV_PER_SPEED, 12, 'disc rev/s, full charge');
  near(T.discSettle, 0.167, 'disc settle');
  near(discVanishScale(0.25) ?? -1, 0.668, 'disc vanish mid');
  if (discVanishScale(0.5) !== null) throw new Error('props anim: disc vanish end');
  const b = newBoundaryState();
  animateBoundary(b, true, 10);
  near(animateBoundary(b, true, 10.25)!.scaleY, 0.5, 'boundary rise');
  near(animateBoundary(b, true, 10 + 1.5)!.opacity, 0.22, 'boundary period');
}
