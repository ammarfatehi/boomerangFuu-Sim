import * as THREE from 'three';
import type { ArenaData, FrameSnapshot } from './types';

/**
 * Port of the game's Camera3D (LateUpdate / WeightedTargetCentroid / CalculateZoomDistance /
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

const easeOut = (t: number) => Math.sin((Math.min(1, Math.max(0, t)) * Math.PI) / 2);

interface Target {
  last: THREE.Vector2; // Transform position (world XY)
  cam: THREE.Vector2; // CameraPosition
  influence: number;
  size: number; // collider bounds size (square)
  // transitions (AddTargetLerp / RemoveTargetLerp / SetTargetInfluenceLerp)
  mode: 'add' | 'remove' | 'steady';
  t: number;
  dur: number;
  from: THREE.Vector2;
  inflFrom: number;
  inflTo: number;
  inflT: number;
  inflDur: number;
}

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
  private targets = new Map<string, Target>();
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

  /** Camera3D.Shake(intensity, duration) */
  shake(intensity: number, duration: number): void {
    this.shakeI = intensity;
    this.shakeDur = duration * 3;
    this.shakeT = 0;
  }

  private toWorld(px: number, py: number): THREE.Vector2 {
    const x = px * D, y = py * D;
    return new THREE.Vector2(x * this.cos - y * this.sin + this.cx, x * this.sin + y * this.cos + this.cy);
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
    this.targets.clear();
  }

  private addTarget(key: string, pos: THREE.Vector2, influence: number, size: number, dur: number): void {
    const t: Target = {
      last: pos.clone(), cam: pos.clone(), influence, size: size * influence,
      mode: dur > 0 ? 'add' : 'steady', t: 0, dur, from: new THREE.Vector2(this.focus.x, this.focus.y),
      inflFrom: influence, inflTo: influence, inflT: 0, inflDur: 0,
    };
    if (dur > 0) t.cam.copy(t.from);
    this.targets.set(key, t);
  }

  private setInfluence(key: string, influence: number, dur = 2): void {
    const t = this.targets.get(key);
    if (!t || t.inflTo === influence) return;
    t.inflFrom = t.influence;
    t.inflTo = influence;
    t.inflT = 0;
    t.inflDur = dur;
  }

  private removeTarget(key: string, dur = 1.5): void {
    const t = this.targets.get(key);
    if (!t || t.mode === 'remove') return;
    t.mode = 'remove';
    t.t = 0;
    t.dur = dur;
    t.from = t.last.clone();
  }

  /** Update the camera for this frame and write it into `camera`. dt = real seconds since last call. */
  update(arena: ArenaData, frame: FrameSnapshot, activePlayers: number, camera: THREE.PerspectiveCamera, dtIn: number): void {
    const aspect = camera.aspect;
    const key = `${arena.id}:${aspect.toFixed(3)}`;
    // new arena, or the replay jumped backwards / a new round started: snap like Camera3D.Reset
    if (key !== this.arenaKey || frame.tick < this.lastTick || frame.tick - this.lastTick > 120) {
      if (key.split(':')[0] !== this.arenaKey.split(':')[0] || frame.tick < this.lastTick) {
        this.reset(arena, aspect);
      } else {
        this.maxZoom = this.zoomForBox(this.halfW * 2 + 15, this.halfH * 2 + 15, aspect);
      }
      this.arenaKey = key;
    }
    this.lastTick = frame.tick;
    const dt = Math.min(0.1, Math.max(0, dtIn));

    // --- targets: every player (dead ones stay where they fell in elimination), thrown discs
    const seen = new Set<string>();
    for (const p of frame.players) {
      if (p.id >= activePlayers) continue;
      const k = `p${p.id}`;
      seen.add(k);
      const pos = this.toWorld(p.x, p.y);
      const t = this.targets.get(k);
      if (!t) this.addTarget(k, pos, 1, PLAYER_SIZE, 0);
      else if (p.alive || p.falling) t.last.copy(pos);
    }
    for (const b of frame.boomerangs) {
      if (b.state === 'inactive') continue;
      const k = `d${b.id}`;
      seen.add(k);
      const pos = this.toWorld(b.x, b.y);
      if (!this.targets.has(k)) this.addTarget(k, pos, 0.66, DISC_SIZE, 0.25);
      const t = this.targets.get(k)!;
      if (t.mode !== 'remove') t.last.copy(pos);
      const slow = Math.hypot(b.vx, b.vy) * D < 10;
      if (b.state === 'dropped' || (b.state === 'flying' && slow)) this.setInfluence(k, 0.75);
    }
    for (const [k, t] of this.targets) {
      if (!seen.has(k) && k.startsWith('d')) this.removeTarget(k);
      if (!seen.has(k) && k.startsWith('p')) this.targets.delete(k);
      void t;
    }

    // --- UpdateTargetTransforms + coroutine lerps
    const f2 = new THREE.Vector2(this.focus.x, this.focus.y);
    for (const [k, t] of [...this.targets]) {
      if (t.inflDur > 0 && t.inflT < t.inflDur) {
        t.inflT += dt;
        t.influence = THREE.MathUtils.lerp(t.inflFrom, t.inflTo, easeOut(t.inflT / t.inflDur));
      }
      if (t.mode === 'add') {
        t.t += dt;
        t.cam.lerpVectors(t.from, t.last, easeOut(t.t / t.dur));
        if (t.t >= t.dur) t.mode = 'steady';
      } else if (t.mode === 'remove') {
        t.t += dt;
        t.cam.lerpVectors(t.from, f2, easeOut(t.t / t.dur));
        if (t.t >= t.dur) this.targets.delete(k);
      } else {
        t.cam.copy(t.last);
      }
    }

    // --- WeightedTargetCentroid: midpoint of the influence-weighted bounding box, kept in the level box
    let target = new THREE.Vector2(0, 0);
    if (this.targets.size > 0) {
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (const t of this.targets.values()) {
        const v = new THREE.Vector2().lerpVectors(f2, t.cam, t.influence);
        minX = Math.min(minX, v.x); maxX = Math.max(maxX, v.x);
        minY = Math.min(minY, v.y); maxY = Math.max(maxY, v.y);
      }
      target.set((minX + maxX) / 2, (minY + maxY) / 2);
      // clamp to the level box (box frame, centred on the world origin like focusBoundary)
      const lx = target.x * this.cos + target.y * this.sin;
      const ly = -target.x * this.sin + target.y * this.cos;
      const clx = THREE.MathUtils.clamp(lx, -this.halfW, this.halfW);
      const cly = THREE.MathUtils.clamp(ly, -this.halfH, this.halfH);
      target = new THREE.Vector2(clx * this.cos - cly * this.sin, clx * this.sin + cly * this.cos);
    }
    const focusTarget = new THREE.Vector3(target.x, target.y, -1);
    this.focus.lerp(focusTarget, Math.min(1, dt * MOVE_SPEED));

    // --- CalculateZoomDistance
    let minX = this.focus.x, maxX = this.focus.x, minY = this.focus.y, maxY = this.focus.y;
    const fNow = new THREE.Vector2(this.focus.x, this.focus.y);
    for (const t of this.targets.values()) {
      const c = new THREE.Vector2().lerpVectors(fNow, t.cam, t.influence);
      const half = ((t.size * 2 + ZOOM_PADDING) * t.influence) / 2;
      minX = Math.min(minX, c.x - half); maxX = Math.max(maxX, c.x + half);
      minY = Math.min(minY, c.y - half); maxY = Math.max(maxY, c.y + half);
    }
    const bw = maxX - minX + 8 * aspect;
    const bh = maxY - minY + 10;
    const targetZoom = THREE.MathUtils.clamp(this.zoomForBox(bw, bh, aspect), MIN_ZOOM, Math.max(MIN_ZOOM, this.maxZoom));
    const zs = this.zoom > targetZoom ? ZOOM_IN_SPEED : ZOOM_OUT_SPEED;
    this.zoom = THREE.MathUtils.lerp(this.zoom, targetZoom, Math.min(1, zs * dt));

    // --- position: focus + angle*zoom, look at focus, then drop zoom*0.015 down-screen, + wiggle + shake
    const camW = this.focus.clone().addScaledVector(CAMERA_ANGLE, this.zoom);
    const lookW = this.focus.clone();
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
    void lookW;
  }
}
