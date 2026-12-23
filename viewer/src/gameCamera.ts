import * as THREE from 'three';
import { getShapeCenterAndSize } from './meshes3d';
import targetData from './cameraTargets.json';
import type { ArenaData, FrameSnapshot } from './types';

/**
 * Port of the game's Camera3D: it follows players, discs, powerup books, explosions and what `cameraTargets.json`
 * lists per map (portals, switches, moving walls and floors; scripts/extract/camera.py) (LateUpdate / WeightedTargetCentroid / CalculateZoomDistance /
 * GetSteadiCamWiggle / GetCameraShake). All maths is done in Unity world units on the game's
 * world XY plane (the camera is world-aligned, so rotated arenas appear rotated on screen, as in
 * the game), then converted to the viewer's arena frame (x, height, -y in player diameters).
 */

const D = 1.7556; // world units per player diameter
const FOV = 16; // Camera3D.ResetFOV
const CAMERA_ANGLE = new THREE.Vector3(0, -0.425, -0.625); // GameScene's Camera3D (not the code default). Unity XY = ground, -Z = up
const MIN_ZOOM = 75;
const ZOOM_Y_OFFSET = 0.008; // likewise from the scene
const ZOOM_PADDING = 15;
const MOVE_SPEED = 5;
const ZOOM_IN_SPEED = 2;
const ZOOM_OUT_SPEED = 6;
const STEADICAM_SPEED = 0.33;
const STEADICAM_STRENGTH = 1;
const PLAYER_SIZE = 1.7556; // physics collider bounds (radius 0.8778)
const DISC_SIZE = 1.425; // disc trigger collider bounds (radius 0.7125)
const BOOK_SIZE = 1.25;
const EXPLOSION_S = 0.75; // Explosion.explosionDuration
const SETTLE_S = 3; // StartRoundSequence: players appear one by one, then the round titles
const KILL_HOLD_S = 0.3; // ZoomInOnKillDelayed

const center = (s: ArenaData['solid_walls'][number]): { x: number; y: number } => {
  const c = getShapeCenterAndSize(s);
  return { x: c.cx, y: c.cy };
};
const easeOut = (t: number) => Math.sin((Math.min(1, Math.max(0, t)) * Math.PI) / 2);

interface Target {
  key: string;
  last: THREE.Vector3; // Transform position (world, z negative = up)
  cam: THREE.Vector3; // CameraPosition
  influence: number;
  w: number; // collider bounds size as counted when added (Size)
  h: number;
  /** Transitioning: AddTargetLerp or RemoveTargetLerp is running. */
  mode: 'add' | 'remove' | 'steady';
  t: number;
  dur: number;
  from: THREE.Vector3;
  // SetTargetInfluenceLerp
  inflFrom: number;
  inflTo: number;
  inflT: number;
  inflDur: number;
}

interface Scenery { kind: string; at: number[]; influence: number; size: number[]; rides?: number[] }
/** Where something on a map is now, from where it stood in the map's data. */
type Mover = (frame: FrameSnapshot) => { x: number; y: number } | null;

// Unity Mathf.PerlinNoise (2D gradient noise in [0,1]) along one axis is all the steadicam needs.
const PERM = (() => {
  const p = new Uint8Array(512);
  const base = [...Array(256).keys()];
  let s = 1234567;
  for (let i = 255; i > 0; i--) {
    s = (s * 16807) % 2147483647;
    const j = s % (i + 1);
    [base[i], base[j]] = [base[j], base[i]];
  }
  for (let i = 0; i < 512; i++) p[i] = base[i & 255];
  return p;
})();
function perlin2(x: number, y: number): number {
  const fade = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
  const grad = (h: number, dx: number, dy: number) => ((h & 1) ? -dx : dx) + ((h & 2) ? -dy : dy);
  const xi = Math.floor(x) & 255, yi = Math.floor(y) & 255;
  const xf = x - Math.floor(x), yf = y - Math.floor(y);
  const u = fade(xf), v = fade(yf);
  const aa = PERM[PERM[xi] + yi], ab = PERM[PERM[xi] + yi + 1];
  const ba = PERM[PERM[xi + 1] + yi], bb = PERM[PERM[xi + 1] + yi + 1];
  const x1 = THREE.MathUtils.lerp(grad(aa, xf, yf), grad(ba, xf - 1, yf), u);
  const x2 = THREE.MathUtils.lerp(grad(ab, xf, yf - 1), grad(bb, xf - 1, yf - 1), u);
  return (THREE.MathUtils.lerp(x1, x2, v) + 1) * 0.5;
}

export class GameCamera {
  private targets: Target[] = [];
  private scenery: { key: string; def: Scenery; mover: Mover | null; x0: number; y0: number }[] = [];
  private sceneryIn = 0; // seconds until StartRoundSequence adds them
  private alive = new Map<number, boolean>();
  private blasts: { key: string; left: number }[] = [];
  private blastNo = 0;
  /** aboutToZoomInOnKill / zoomingInOnKill: after the last kill nothing new comes into view and nothing leaves it. */
  private killHold: 'no' | 'about' | 'yes' = 'no';
  private killT = 0;
  private focus = new THREE.Vector3(); // world (x, y, z) with z negative = up
  private zoom = 0;
  private arenaKey = '';
  private lastTick = -1;
  private noise = 0;
  private noiseRev = false;
  private shakeI = 0;
  private shakeT = 0;
  private shakeDur = 0;
  // arena frame <-> world
  private cos = 1;
  private sin = 0;
  private cx = 0;
  private cy = 0;
  private halfW = 10;
  private halfH = 10;
  private maxZoom = 350;

  private live = false;
  /** Starts the round's view over, this time seen moving: the wipe opens on it (otherwise it starts out settled). */
  open(): void {
    this.live = true;
  }

  /** Camera3D.Shake(intensity, duration) */
  shake(intensity: number, duration: number): void {
    this.shakeI = intensity;
    this.shakeDur = duration * 3;
    this.shakeT = 0;
  }

  /** Explosion.Init: it draws the view a little while it burns. Viewer's arena axes, player diameters. */
  explosion(x: number, y: number): void {
    if (![...this.alive.values()].some(Boolean)) return;
    const key = `x${this.blastNo++}`;
    this.add(key, this.toWorld(x, y), 0.4, [0, 0], 0.25);
    this.blasts.push({ key, left: EXPLOSION_S });
  }

  private toWorld(px: number, py: number, z = 0): THREE.Vector3 {
    const x = px * D, y = py * D;
    return new THREE.Vector3(x * this.cos - y * this.sin + this.cx, x * this.sin + y * this.cos + this.cy, z);
  }

  /** world XY + height (world z, negative = up) -> viewer (x, y-up, z) in player diameters */
  private toViewer(w: THREE.Vector3, out: THREE.Vector3): THREE.Vector3 {
    const dx = w.x - this.cx, dy = w.y - this.cy;
    const ax = (dx * this.cos + dy * this.sin) / D;
    const ay = (-dx * this.sin + dy * this.cos) / D;
    return out.set(ax, -w.z / D, -ay);
  }

  private zoomForBox(w: number, h: number, aspect: number): number {
    const t = Math.tan((FOV * 0.5 * Math.PI) / 180);
    return Math.max((w / aspect) * 0.5 / t, (h * 0.5) / t);
  }

  /** Camera3D.Reset, at the start of a round. */
  private reset(arena: ArenaData & { box_rot_deg?: number; box_center_wu?: [number, number] }, aspect: number): void {
    const rot = ((arena.box_rot_deg ?? 0) * Math.PI) / 180;
    this.cos = Math.cos(rot);
    this.sin = Math.sin(rot);
    [this.cx, this.cy] = arena.box_center_wu ?? [0, 0];
    this.halfW = ((arena.bounds.max_x - arena.bounds.min_x) * D) / 2;
    this.halfH = ((arena.bounds.max_y - arena.bounds.min_y) * D) / 2;
    // maximumZoom from the level box's world AABB, +15 padding unless the level is rotated
    const ex = Math.abs(this.halfW * this.cos) + Math.abs(this.halfH * this.sin);
    const ey = Math.abs(this.halfW * this.sin) + Math.abs(this.halfH * this.cos);
    const pad = Math.abs(Math.sin(rot / 2)) > 0.1 ? 0 : 15;
    this.maxZoom = this.zoomForBox(ex * 2 + pad, ey * 2 + pad, aspect);
    this.zoom = this.maxZoom;
    this.focus.set(0, 0, 0);
    this.targets = [];
    this.alive.clear();
    this.blasts = [];
    this.killHold = 'no';
    this.shakeT = this.shakeDur = 0;
    this.sceneryIn = 0.1;
    this.scenery = ((targetData as Record<string, Scenery[]>)[arena.id] ?? []).map((def, i) => {
      // tie moving ones to the arena entry that stands where they (or what they ride on) stand
      const [wx, wy] = def.rides ?? def.at;
      const dx = wx - this.cx, dy = wy - this.cy;
      const at = { x: (dx * this.cos + dy * this.sin) / D, y: (-dx * this.sin + dy * this.cos) / D };
      const lists: [{ x: number; y: number }[], (k: number) => Mover][] = [];
      if (def.kind === 'wall') {
        lists.push([(arena.moving_walls ?? []).map((w) => center(arena.solid_walls[w.wall_index])), (k) => (f) => f.moving_walls?.[k] ?? null]);
        lists.push([(arena.moving_floors ?? []) as unknown as { x: number; y: number }[], (k) => (f) => f.moving_floors?.[k] ?? null]);
      } else if (def.kind === 'floor') lists.push([(arena.moving_floors ?? []) as unknown as { x: number; y: number }[], (k) => (f) => f.moving_floors?.[k] ?? null]);
      let best = 2.5;
      let mover: Mover | null = null;
      let start = at;
      for (const [list, make] of lists) {
        list.forEach((q, k) => {
          const d = Math.hypot(q.x - at.x, q.y - at.y);
          if (d < best) [best, mover, start] = [d, make(k), q];
        });
      }
      return { key: `s${i}`, def, mover, x0: start.x, y0: start.y };
    });
  }

  /** AddCameraTarget */
  private add(key: string, pos: THREE.Vector3, influence: number, size: number[], dur: number): void {
    if (this.killHold !== 'no' && influence < 1) return;
    const from = new THREE.Vector3(this.focus.x, this.focus.y, 0);
    this.targets.push({
      key, last: pos.clone(), cam: dur > 0 ? from.clone() : pos.clone(), influence, w: size[0] * influence, h: size[1] * influence,
      mode: dur > 0 ? 'add' : 'steady', t: 0, dur, from, inflFrom: influence, inflTo: influence, inflT: 0, inflDur: 0,
    });
  }

  private find(key: string): Target | undefined {
    return this.targets.find((t) => t.key === key && t.mode !== 'remove');
  }

  /** SetCameraTargetInfluence */
  private setInfluence(t: Target, influence: number, dur = 2): void {
    if (t.inflTo === influence) return;
    [t.inflFrom, t.inflTo, t.inflT, t.inflDur] = [t.influence, influence, 0, dur];
  }

  /** RemoveCameraTarget */
  private remove(t: Target, dur = 1.5): void {
    if (this.killHold !== 'no' && !t.key.startsWith('p')) return;
    [t.mode, t.t, t.dur] = ['remove', 0, dur];
  }

  /** Player.Die: who falls while others still fight leaves the view; the last one does not (ZoomInOnKill). */
  private died(id: number, standing: number, frame: FrameSnapshot): void {
    const t = this.find(`p${id}`);
    if (standing > 1) {
      if (t) this.remove(t);
    } else if (standing === 1 && this.killHold === 'no' && !this.blasts.length && !frame.moving_walls?.some((w) => w.state === 'Moving')) {
      this.killHold = 'about';
      this.killT = this.zoom > MIN_ZOOM * 1.1 ? KILL_HOLD_S : Infinity;
    }
  }

  /** Update the camera for this frame and write it into `camera`. dt = real seconds since last call. */
  update(arena: ArenaData, frame: FrameSnapshot, activePlayers: number, camera: THREE.PerspectiveCamera, dtIn: number): void {
    const aspect = camera.aspect;
    const key = `${arena.id}:${aspect.toFixed(3)}`;
    if (this.live) {
      this.live = false;
      this.reset(arena, aspect);
      this.arenaKey = key;
      this.lastTick = frame.tick;
    }
    // new arena, or the replay jumped backwards / a new round started: snap like Camera3D.Reset
    if (key !== this.arenaKey || frame.tick < this.lastTick || frame.tick - this.lastTick > 120) {
      if (key.split(':')[0] !== this.arenaKey.split(':')[0] || frame.tick < this.lastTick) {
        this.reset(arena, aspect);
        this.arenaKey = key;
        this.lastTick = frame.tick;
        // it follows everyone while they appear and the titles show, so it stands still by the time play starts
        for (let i = 0; i < SETTLE_S * 60; i++) this.update(arena, frame, activePlayers, camera, 1 / 60);
      } else {
        this.maxZoom = this.zoomForBox(this.halfW * 2 + 15, this.halfH * 2 + 15, aspect);
      }
      this.arenaKey = key;
    }
    this.lastTick = frame.tick;
    const dt = Math.min(0.1, Math.max(0, dtIn));

    // --- targets
    if (this.sceneryIn > 0 && (this.sceneryIn -= dt) <= 0) {
      for (const s of this.scenery) this.add(s.key, new THREE.Vector3(s.def.at[0], s.def.at[1], s.def.at[2]), s.def.influence, s.def.size, 2);
    }
    for (const s of this.scenery) {
      const now = s.mover?.(frame);
      const t = now && this.find(s.key);
      if (!now || !t) continue;
      const [a, b] = [this.toWorld(now.x, now.y), this.toWorld(s.x0, s.y0)];
      t.last.set(s.def.at[0] + a.x - b.x, s.def.at[1] + a.y - b.y, s.def.at[2]);
    }
    const players = frame.players.filter((p) => p.id < activePlayers);
    const standing = players.filter((p) => p.alive).length;
    for (const p of players) {
      const k = `p${p.id}`;
      const was = this.alive.get(p.id);
      const pos = this.toWorld(p.x, p.y);
      if (was === undefined) this.add(k, pos, 1, [PLAYER_SIZE, PLAYER_SIZE], frame.tick < 30 ? 1 : 0);
      else if (!was && p.alive && !this.find(k)) this.add(k, pos, 1, [PLAYER_SIZE, PLAYER_SIZE], 0); // revived
      if (was && !p.alive) this.died(p.id, standing, frame);
      this.alive.set(p.id, p.alive);
      if (p.alive || p.falling) for (const t of this.targets) if (t.key === k) t.last.copy(pos);
    }
    this.targets = this.targets.filter((t) => t.key[0] !== 'p' || players.some((p) => t.key === `p${p.id}`));
    const seen = new Set<string>();
    for (const b of frame.boomerangs) {
      if (b.state === 'inactive') continue;
      const k = `d${b.id}`;
      const pos = this.toWorld(b.x, b.y);
      const out = Math.abs(b.x) > this.halfW / D + 10 || Math.abs(b.y) > this.halfH / D + 10; // IsWayOutOfBounds
      const slow = b.state === 'dropped' || (b.state === 'flying' && Math.hypot(b.vx, b.vy) * D < 10);
      if (!(slow && out)) seen.add(k);
      if (!this.find(k) && !(slow && out)) this.add(k, pos, b.explosive ? 1 : 0.66, [DISC_SIZE, DISC_SIZE], 0.25);
      const t = this.find(k);
      if (!t) continue;
      t.last.copy(pos);
      if (slow && standing > 1) this.setInfluence(t, 0.75);
    }
    for (const b of frame.powerups) {
      const k = `b${b.id}`;
      seen.add(k);
      if (!this.find(k)) this.add(k, this.toWorld(b.x, b.y), 0.85, [BOOK_SIZE, BOOK_SIZE], 2);
    }
    for (const d of frame.decoys ?? []) {
      const k = `c${d.owner_id}`;
      seen.add(k);
      const pos = this.toWorld(d.x, d.y);
      if (!this.find(k)) this.add(k, pos, 1, [PLAYER_SIZE, PLAYER_SIZE], 1);
      else this.find(k)!.last.copy(pos);
    }
    for (const b of this.blasts) {
      if ((b.left -= dt) > 0) seen.add(b.key);
    }
    this.blasts = this.blasts.filter((b) => b.left > 0);
    for (const t of this.targets) if (t.mode !== 'remove' && 'dbcx'.includes(t.key[0]) && !seen.has(t.key)) this.remove(t, t.key[0] === 'b' ? 0.5 : 1.5);
    if (this.killHold === 'about' && (this.killT -= dt) <= 0) this.killHold = 'yes';

    // --- UpdateTargetTransforms + coroutine lerps (Vector2: they run at height 0)
    const f2 = new THREE.Vector3(this.focus.x, this.focus.y, 0);
    for (const t of this.targets) {
      if (t.inflDur > 0 && t.inflT < t.inflDur) {
        t.inflT += dt;
        t.influence = THREE.MathUtils.lerp(t.inflFrom, t.inflTo, easeOut(t.inflT / t.inflDur));
      }
      if (t.mode === 'steady') {
        t.cam.copy(t.last);
        continue;
      }
      t.t += dt;
      if (t.mode === 'add') {
        t.cam.lerpVectors(t.from, t.last, easeOut(t.t / t.dur)).setZ(0);
        if (t.t >= t.dur || (t.influence < 1 && this.killHold !== 'no')) t.mode = 'steady';
      } else t.cam.lerpVectors(t.last, f2, easeOut(t.t / t.dur)).setZ(0);
    }
    this.targets = this.targets.filter((t) => t.mode !== 'remove' || t.t < t.dur);

    // --- WeightedTargetCentroid: midpoint of the influence-weighted bounding box, kept in the level box
    const at = this.targets.map((t) => new THREE.Vector3().lerpVectors(this.focus, t.cam, Math.min(1, t.influence)));
    const box = new THREE.Box3().setFromPoints(at);
    const target = at.length ? box.getCenter(new THREE.Vector3()) : new THREE.Vector3();
    if (at.length) {
      // clamp to the level box (box frame, centred on the world origin like focusBoundary)
      const lx = THREE.MathUtils.clamp(target.x * this.cos + target.y * this.sin, -this.halfW, this.halfW);
      const ly = THREE.MathUtils.clamp(-target.x * this.sin + target.y * this.cos, -this.halfH, this.halfH);
      target.set(lx * this.cos - ly * this.sin, lx * this.sin + ly * this.cos, 0); // the box is flat
    }
    const focusTarget = target.setZ(target.z - 1);
    this.focus.lerp(focusTarget, Math.min(1, dt * MOVE_SPEED));

    // --- CalculateZoomDistance
    let minX = this.focus.x, maxX = this.focus.x, minY = this.focus.y, maxY = this.focus.y;
    const grow = (x: number, y: number, w: number, h: number): void => {
      minX = Math.min(minX, x - w); maxX = Math.max(maxX, x + w);
      minY = Math.min(minY, y - h); maxY = Math.max(maxY, y + h);
    };
    for (const t of this.targets) {
      const c = new THREE.Vector3().lerpVectors(this.focus, t.cam, Math.min(1, t.influence));
      grow(c.x, c.y, ((t.w * 2 + ZOOM_PADDING) * t.influence) / 2, ((t.h * 2 + ZOOM_PADDING) * t.influence) / 2);
    }
    const lb = frame.live_bounds;
    if (lb && Math.abs(lb[2] - lb[0] - (arena.bounds.max_x - arena.bounds.min_x)) > 0.01) {
      // isLevelBoundaryShrinking: all of it stays in view
      for (const [x, y] of [[lb[0], lb[1]], [lb[2], lb[1]], [lb[0], lb[3]], [lb[2], lb[3]]]) {
        const c = this.toWorld(x, y);
        grow(c.x, c.y, 0, 0);
      }
    }
    const bw = maxX - minX + 8 * aspect;
    const bh = maxY - minY + 10;
    const targetZoom = THREE.MathUtils.clamp(this.zoomForBox(bw, bh, aspect), MIN_ZOOM, Math.max(MIN_ZOOM, this.maxZoom));
    const zs = this.zoom > targetZoom ? ZOOM_IN_SPEED : ZOOM_OUT_SPEED;
    this.zoom = THREE.MathUtils.lerp(this.zoom, targetZoom, Math.min(1, zs * dt));

    // --- position: focus + angle*zoom, look at focus, then drop zoom*0.015 down-screen, + wiggle + shake
    const camW = this.focus.clone().addScaledVector(CAMERA_ANGLE, this.zoom);
    camW.y -= this.zoom * ZOOM_Y_OFFSET;
    if (!this.noiseRev && this.noise < 1000) this.noise += dt * STEADICAM_SPEED;
    else if (!this.noiseRev) this.noiseRev = true;
    else if (this.noise > 0) this.noise -= dt * STEADICAM_SPEED;
    else { this.noise = 0; this.noiseRev = false; }
    camW.x += (perlin2(this.noise, 0) - 0.5) * STEADICAM_STRENGTH;
    camW.y += (perlin2(0, this.noise) - 0.5) * STEADICAM_STRENGTH;
    if (this.shakeT < this.shakeDur) {
      this.shakeT += dt;
      const u = this.shakeT / this.shakeDur;
      const expoOut = u >= 1 ? 1 : 1 - Math.pow(2, -10 * u);
      const mag = THREE.MathUtils.lerp(this.shakeI, 0, expoOut);
      const r = new THREE.Vector3().randomDirection().multiplyScalar(Math.cbrt(Math.random()) * mag);
      camW.x += r.x * 0.33; camW.y += r.y * 0.33; camW.z += r.z;
    }

    // Unity: LookAt(focus) happens before the y offset/wiggle/shake, which translate without re-aiming.
    const aimDir = this.focus.clone().sub(this.focus.clone().addScaledVector(CAMERA_ANGLE, this.zoom)).normalize();
    const pos = this.toViewer(camW, new THREE.Vector3());
    const look = this.toViewer(camW.clone().addScaledVector(aimDir, 10), new THREE.Vector3());
    if (camera.fov !== FOV || camera.far < this.zoom / D + 200) {
      camera.fov = FOV;
      camera.near = 5;
      camera.far = this.zoom / D + 400;
      camera.updateProjectionMatrix();
    }
    camera.position.copy(pos);
    camera.up.set(0, 1, 0);
    camera.lookAt(look);
  }
}
