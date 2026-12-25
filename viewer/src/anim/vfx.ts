// Visual effects seen in the real 60 fps footage (captures/real_stun_parry_clash.mp4, real_dash.mp4)
// that have no pose equivalent: the white light-ray burst on a clash stun and the translucent
// smear trailing a dash. Built lazily per fighter rig, parented to the rig root (local +x = forward).
import * as THREE from 'three';
import type { PlayerSnapshot } from '../types';

const CLASH_DUR = 0.35; // rays flare out and fade (footage: ~0.15-0.4 s)
const SMEAR_DUR = 0.25; // trail visible from dash start (footage: 0.47-0.6 s)
const N_RAYS = 10;

interface Vfx { rays: THREE.Group; smear: THREE.Mesh; stunWas: boolean; stunT0?: number; dashWas: boolean; dashT0?: number }

function build(root: THREE.Object3D): Vfx {
  const rays = new THREE.Group();
  const rayMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide, forceSinglePass: true });
  for (let i = 0; i < N_RAYS; i++) {
    const g = new THREE.PlaneGeometry(1, 0.12);
    g.translate(0.5, 0, 0);
    const m = new THREE.Mesh(g, rayMat);
    m.rotation.set(-Math.PI / 2, 0, (i / N_RAYS) * Math.PI * 2 + (i % 2) * 0.2);
    m.userData.len = i % 2 ? 0.7 : 1.1;
    rays.add(m);
  }
  rays.position.y = 0.5;
  rays.visible = false;
  root.add(rays);
  const smear = new THREE.Mesh(
    new THREE.BoxGeometry(1, 0.7, 0.45).translate(-0.5, 0.4, 0),
    new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, depthWrite: false, opacity: 0.35 }),
  );
  smear.visible = false;
  root.add(smear);
  return { rays, smear, stunWas: false, dashWas: false };
}

/** `trail`: draw our own streak behind a dash (not when the game's own dash effect plays). */
export function updateVfx(root: THREE.Object3D, p: PlayerSnapshot, now: number, trail = true): void {
  const v = (root.userData.vfx ??= build(root)) as Vfx;
  const stunned = !!p.stunned;
  if (stunned && !v.stunWas) v.stunT0 = now;
  v.stunWas = stunned;
  const ts = v.stunT0 !== undefined ? (now - v.stunT0) / CLASH_DUR : 1;
  v.rays.visible = ts < 1;
  if (ts < 1) {
    const grow = 0.4 + 1.2 * Math.sqrt(ts);
    for (const r of v.rays.children) r.scale.set((r.userData.len as number) * grow, 1 - 0.6 * ts, 1);
    ((v.rays.children[0] as THREE.Mesh).material as THREE.MeshBasicMaterial).opacity = 0.9 * (1 - ts);
  }
  if (p.dashing && !v.dashWas) v.dashT0 = now;
  v.dashWas = p.dashing;
  const td = v.dashT0 !== undefined ? (now - v.dashT0) / SMEAR_DUR : 1;
  v.smear.visible = trail && td < 1 && !p.falling;
  if (td < 1) {
    v.smear.scale.set(0.3 + 1.4 * Math.min(1, td * 3), 1, 1);
    (v.smear.material as THREE.MeshBasicMaterial).opacity = 0.35 * (1 - td);
  }
}
