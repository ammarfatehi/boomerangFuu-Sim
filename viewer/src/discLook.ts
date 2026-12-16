// The thrown disc (boomerang) and its effects, rebuilt from measurements of the installed game:
// Disc.prefab (sharedassets1), Disc.cs / ColorManager.cs / VFXRico.cs, the Boomerang mesh and the
// pfx_DiscSpin / DiscTrail / RetrievePFX / VFXRico / DiscSpawnPFX particle systems. Nothing of the
// game is shipped: the outline is a 36-point trace of the mesh silhouette, and the textures are
// drawn here. Game units (wu) are converted to viewer units with 1 pd = 1.7556 wu.
import * as THREE from 'three';

const WU = 1 / 1.7556;

/** CharacterPlayer._discColor per character (the disc colour differs from the body colour for many). */
export const DISC_COLOR: Record<string, string> = {
  avocado: '#69b853', coffee: '#5e3626', bacon: '#b2664f', donut: '#f46a9e', sushi: '#38423f',
  eggplant: '#9670ff', banana: '#d1b500', milk: '#4f97df', watermelon: '#e62341', ice_cream: '#4fd9be',
  bread: '#ac8c4a', carrot: '#e8874d', burger: '#e3b86d', hot_sauce: '#f53530', boba_tea: '#d299ff',
  fries: '#f3d232', pineapple: '#fe9511', ramen: '#9a6045', chocolate: '#5fd7b1', jello: '#e6549b',
  grapes: '#90ce63', salt_and_pepper: '#6796a4', fish: '#00aff3', coconut: '#945d3f',
};
/** Disc.discColorPublic: an ownerless disc. */
export const DISC_PUBLIC = '#a8a8a8';

/**
 * Top view of the Boomerang mesh as Disc.prefab places it (scale 4, offset (0.25, 0.25) wu,
 * 45 deg yaw) relative to the Appearance spin axis, in viewer (x, z) units. The disc spins about
 * (0, 0), so the arch wheels round its elbow instead of its middle.
 */
const OUTLINE: [number, number][] = [
  [-0.134, -0.394], [-0.068, -0.394], [-0.006, -0.386], [0.058, -0.38], [0.119, -0.369], [0.179, -0.355],
  [0.235, -0.331], [0.285, -0.291], [0.325, -0.243], [0.35, -0.187], [0.366, -0.128], [0.378, -0.066],
  [0.384, -0.003], [0.392, 0.059], [0.39, 0.124], [0.376, 0.184], [0.348, 0.238], [0.306, 0.284],
  [0.251, 0.309], [0.195, 0.294], [0.161, 0.243], [0.141, 0.185], [0.126, 0.126], [0.108, 0.068],
  [0.082, 0.013], [0.041, -0.037], [-0.007, -0.079], [-0.061, -0.108], [-0.118, -0.128], [-0.178, -0.144],
  [-0.237, -0.16], [-0.289, -0.193], [-0.314, -0.246], [-0.292, -0.302], [-0.248, -0.346], [-0.195, -0.375],
];
/** Mesh thickness (lens section, thickest in the middle): 0.05 * 4 wu. */
export const DISC_THICKNESS = 0.2 * WU;
/** Held discs (CharacterPlayer BoomerangL/R) use scale 2.86 against the thrown disc's 4. */
export const HELD_SCALE = 2.86 / 4;
/**
 * The viewer's characters are drawn larger than the game's relative to the floor, so discs are scaled
 * to keep the real disc-to-body ratio (span ~0.73 of a carrot's width in claude_real2 close-ups).
 */
export const DISC_VIEW_SCALE = 1.2;

let geoAxis: THREE.BufferGeometry | null = null;
let geoCentred: THREE.BufferGeometry | null = null;
function discGeometry(centred: boolean): THREE.BufferGeometry {
  if (centred ? geoCentred : geoAxis) return (centred ? geoCentred : geoAxis)!;
  const bevel = DISC_THICKNESS * 0.42;
  const inset = 0.03;
  // shrink the outline so the bevel grows it back to the traced size
  let cx = 0, cz = 0;
  for (const [x, z] of OUTLINE) { cx += x; cz += z; }
  cx /= OUTLINE.length; cz /= OUTLINE.length;
  const shape = new THREE.Shape();
  OUTLINE.forEach(([x, z], i) => {
    // shape lives in (x, -z) so that after rotateX(-90 deg) it maps back to (x, z)
    const n = OUTLINE[(i + 1) % OUTLINE.length], p = OUTLINE[(i + OUTLINE.length - 1) % OUTLINE.length];
    const tx = n[0] - p[0], tz = n[1] - p[1], l = Math.hypot(tx, tz) || 1;
    // inward normal for a clockwise (screen) ring: rotate the tangent
    const nx = tz / l, nz = -tx / l;
    const px = x - inset * nx, pz = z - inset * nz;
    if (i === 0) shape.moveTo(px, -pz); else shape.lineTo(px, -pz);
  });
  shape.closePath();
  const g = new THREE.ExtrudeGeometry(shape, {
    depth: DISC_THICKNESS - 2 * bevel,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: inset,
    bevelSegments: 4,
    curveSegments: 1,
  });
  g.translate(0, 0, -(DISC_THICKNESS - 2 * bevel) / 2);
  g.rotateX(-Math.PI / 2);
  if (centred) g.translate(-cx, 0, -cz);
  g.computeVertexNormals();
  if (centred) geoCentred = g; else geoAxis = g;
  return g;
}

/** TCP2 ramp of Disc_DIFF: shadow 71/255 below the 0.5 threshold, full colour above, 0.1 smoothing. */
let toonRamp: THREE.DataTexture | null = null;
function discRamp(): THREE.DataTexture {
  if (toonRamp) return toonRamp;
  const n = 8;
  const data = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    const v = i < 3 ? 120 : i === 3 ? 200 : 255;
    data.set([v, v, v, 255], i * 4);
  }
  toonRamp = new THREE.DataTexture(data, n, 1, THREE.RGBAFormat);
  toonRamp.minFilter = toonRamp.magFilter = THREE.NearestFilter;
  toonRamp.needsUpdate = true;
  return toonRamp;
}

export function discMaterial(hex: string): THREE.MeshToonMaterial {
  const c = new THREE.Color(hex);
  return new THREE.MeshToonMaterial({ color: c, gradientMap: discRamp(), emissive: c.clone().multiplyScalar(0.12) });
}

/** Set a disc mesh's colour (ColorManager.SetDiscColor). */
export function setDiscColor(mesh: THREE.Mesh, hex: string): void {
  const m = mesh.material as THREE.MeshToonMaterial;
  m.color.set(hex);
  m.emissive.set(hex).multiplyScalar(0.12);
}

/** The disc mesh. `centred`: around its own middle (held in a hand) instead of the spin axis. */
export function createDiscMesh(hex: string, centred = false): THREE.Mesh {
  const mesh = new THREE.Mesh(discGeometry(centred), discMaterial(hex));
  mesh.castShadow = true;
  return mesh;
}

// ------------------------------------------------------------------ textures ----

function canvasTex(size: number, draw: (g: CanvasRenderingContext2D, s: number) => void): THREE.CanvasTexture {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  draw(c.getContext('2d')!, size);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

let blurTex: THREE.Texture | null = null;
/** discBlur: a motion-blurred ring with a hole (alpha 0 inside r=0.15, peak ~0.73 at r=0.35-0.45, gone by 0.75). */
function discBlurTexture(): THREE.Texture {
  return (blurTex ??= canvasTex(128, (g, s) => {
    const img = g.createImageData(s, s);
    const prof = [0, 0, 0.13, 0.5, 0.64, 0.73, 0.74, 0.69, 0.6, 0.58, 0.42, 0.15, 0];
    for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
      const dx = (x + 0.5) / s - 0.5, dy = (y + 0.5) / s - 0.5;
      const r = Math.hypot(dx, dy) * 2 * 8; // 0..8 per half width -> profile steps of 1/16
      const i = Math.min(prof.length - 2, Math.floor(r * 1.5));
      const f = r * 1.5 - i;
      let a = r * 1.5 >= prof.length - 1 ? 0 : prof[i] + (prof[i + 1] - prof[i]) * f;
      // swirl: one brighter smeared arc, like the spinning arch's blur
      const ang = Math.atan2(dy, dx);
      a *= 0.72 + 0.28 * Math.cos(ang - r * 0.9);
      const o = (y * s + x) * 4;
      img.data[o] = img.data[o + 1] = img.data[o + 2] = 255;
      img.data[o + 3] = Math.round(255 * Math.max(0, Math.min(1, a)));
    }
    g.putImageData(img, 0, 0);
  }));
}

let softTex: THREE.Texture | null = null;
function softCircleTexture(): THREE.Texture {
  return (softTex ??= canvasTex(64, (g, s) => {
    const r = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
    r.addColorStop(0, 'rgba(255,255,255,1)');
    r.addColorStop(0.45, 'rgba(255,255,255,0.95)');
    r.addColorStop(0.8, 'rgba(255,255,255,0.25)');
    r.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = r;
    g.fillRect(0, 0, s, s);
  }));
}

let glowTex: THREE.Texture | null = null;
function glowTexture(): THREE.Texture {
  return (glowTex ??= canvasTex(64, (g, s) => {
    const r = g.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
    r.addColorStop(0, 'rgba(255,255,255,1)');
    r.addColorStop(0.2, 'rgba(255,255,255,0.55)');
    r.addColorStop(0.5, 'rgba(255,255,255,0.12)');
    r.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = r;
    g.fillRect(0, 0, s, s);
  }));
}

let ringTex: THREE.Texture | null = null;
function ringTexture(): THREE.Texture {
  return (ringTex ??= canvasTex(128, (g, s) => {
    g.strokeStyle = 'rgba(255,255,255,0.9)';
    g.lineWidth = s * 0.06;
    g.beginPath();
    g.arc(s / 2, s / 2, s * 0.44, 0, Math.PI * 2);
    g.stroke();
  }));
}

const flatQuad = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);

function fxMat(tex: THREE.Texture, additive: boolean): THREE.MeshBasicMaterial {
  return new THREE.MeshBasicMaterial({
    map: tex,
    transparent: true,
    depthWrite: false,
    toneMapped: false,
    blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
  });
}

// ------------------------------------------------------------------ spin glow ----

/**
 * pfx_DiscSpin: additive discBlur quads flat on the disc plane, 4.25 * 0.808 wu across, a new one
 * every 0.125 s living 0.25 s with size 0.732 -> 1 -> 0.732; colour = disc colour, alpha
 * 0.1 + 0.5 * aimPower. Shown while thrown or returning, off once dropped.
 */
export class SpinGlow {
  readonly group = new THREE.Group();
  private quads: THREE.Mesh[] = [];
  constructor() {
    for (let i = 0; i < 2; i++) {
      const q = new THREE.Mesh(flatQuad, fxMat(discBlurTexture(), true));
      q.renderOrder = 2;
      this.quads.push(q);
      this.group.add(q);
    }
    this.group.position.y = 0.1 * WU;
  }
  update(now: number, _hex: string, aimPower: number): void {
    // claude_real2 close-ups: the spinning disc's blur reads as one soft pale-yellow ring (250,255,153
    // over a 216,247,137 floor) about the disc's own span, not the disc's colour and not pulsing.
    const D = 1.49 * WU * 1.15 * DISC_VIEW_SCALE;
    this.quads.forEach((q, i) => {
      q.visible = i === 0;
      q.scale.setScalar(D * (1 + 0.03 * Math.sin(now * Math.PI * 8)));
      const m = q.material as THREE.MeshBasicMaterial;
      m.color.set('#fbff99');
      m.opacity = Math.min(1, 0.55 + 0.35 * aimPower);
    });
  }
}

// ------------------------------------------------------------------ effects ----

interface Fx {
  obj: THREE.Object3D;
  t: number;
  update(fx: Fx, dt: number): boolean; // false = finished
}

/** Short-lived disc effects (trail puffs, ricochet sparks, retrieve rings, going-public burst). */
export class DiscFx {
  private list: Fx[] = [];
  constructor(private scene: THREE.Scene) {}

  private add(obj: THREE.Object3D, update: Fx['update']): void {
    this.scene.add(obj);
    this.list.push({ obj, t: 0, update });
  }

  update(dt: number): void {
    for (let i = this.list.length - 1; i >= 0; i--) {
      const f = this.list[i];
      f.t += dt;
      if (!f.update(f, dt)) {
        this.scene.remove(f.obj);
        ((f.obj as THREE.Mesh).material as THREE.Material | undefined)?.dispose();
        this.list.splice(i, 1);
      }
    }
  }

  clear(): void {
    for (const f of this.list) this.scene.remove(f.obj);
    this.list.length = 0;
  }

  /**
   * DiscTrail: soft circles laid flat along the path, 3.5 wu across shrinking to 0 over 1 s,
   * alpha 0.129 -> 0 times the start alpha (0.15, or 0.55 for a full-charge throw). The game emits
   * 10 per wu; this lays one per `spacing` with the alpha of the overlapped stack.
   */
  trailPuff(x: number, y: number, z: number, _hex: string, fullCharge: boolean, spacing: number): void {
    // claude_real2: the trail is a darker, shadow-like smear on the floor (216,247,137 -> 164,221,131),
    // about the disc's width, fading over ~0.6 s. Puffs overlap D/spacing deep, so each one carries
    // only its share of the target darkening.
    const D = 1.3 * WU * DISC_VIEW_SCALE;
    const target = fullCharge ? 0.45 : 0.35;
    const a0 = 1 - Math.pow(1 - target, Math.min(1, (2 * spacing) / D));
    const m = new THREE.Mesh(flatQuad, fxMat(softCircleTexture(), false));
    m.position.set(x, y, z);
    m.renderOrder = 1;
    (m.material as THREE.MeshBasicMaterial).color.set('#43ad78');
    this.add(m, (f) => {
      const u = f.t / 0.6;
      if (u >= 1) return false;
      m.scale.setScalar(D * (1 - 0.3 * u));
      (m.material as THREE.MeshBasicMaterial).opacity = a0 * (1 - u);
      return true;
    });
  }

  /** VFXRico on a wall bounce: Spikes = round(12 * easeIn(min(v,80)/90)) sparks in the disc colour (v >= 20 wu/s). */
  ricochet(x: number, y: number, z: number, hex: string, speedWu: number, nx: number, nz: number): void {
    const s = Math.min(speedWu, 80);
    if (s < 20) return;
    const e = s / 90;
    const n = Math.round(12 * e * e);
    for (let i = 0; i < n; i++) {
      const ang = Math.atan2(nz, nx) + (Math.random() - 0.5) * Math.PI; // hemisphere off the wall
      const sp = (4 + Math.random() * 7) * 2 * WU;
      const life = 0.3 + Math.random() * 0.2;
      const w = (0.1 + Math.random() * 0.1) * 2 * WU;
      const m = new THREE.Mesh(flatQuad, fxMat(softCircleTexture(), true));
      (m.material as THREE.MeshBasicMaterial).color.set(hex);
      m.position.set(x + Math.cos(ang) * 0.8 * WU, y, z + Math.sin(ang) * 0.8 * WU);
      m.rotation.y = -ang;
      const vx = Math.cos(ang) * sp, vz = Math.sin(ang) * sp;
      this.add(m, (f, dt) => {
        const u = f.t / life;
        if (u >= 0.9) return false;
        m.position.x += vx * dt;
        m.position.z += vz * dt;
        const sz = u < 0.12 ? u / 0.12 : u < 0.356 ? 1 : 1 - (u - 0.356) / 0.644;
        // stretched along the velocity (length scale 0.75 + speed * 0.1)
        m.scale.set(w * sz * (0.75 + sp * 1.7556 * 0.1), 1, w * sz);
        (m.material as THREE.MeshBasicMaterial).opacity = u > 0.84 ? 0 : 1;
        return true;
      });
    }
  }

  /**
   * RetrievePFX, while the owner pulls the disc back: an additive ring burst every 0.4 s (2 wu,
   * size 0.754 -> 1 -> 0.814, alpha in by 0.25 and out after 0.75) in the disc colour, plus a soft
   * white glow (3 * 1.75 wu, size 0 -> 1 at 0.64 -> 0, alpha 0.76 -> 0, 1.5 s, two per second).
   */
  retrieveRing(follow: THREE.Object3D, hex: string): void {
    const m = new THREE.Mesh(flatQuad, fxMat(ringTexture(), true));
    (m.material as THREE.MeshBasicMaterial).color.set(hex);
    m.renderOrder = 3;
    this.add(m, (f) => {
      const u = f.t / 0.4;
      if (u >= 1) return false;
      m.position.copy(follow.position);
      const sz = u < 0.503 ? 0.754 + (0.246 * u) / 0.503 : 1 - (0.186 * (u - 0.503)) / 0.497;
      m.scale.setScalar(2 * WU * 2 * sz);
      (m.material as THREE.MeshBasicMaterial).opacity = u < 0.25 ? u / 0.25 : u > 0.75 ? (1 - u) / 0.25 : 1;
      return true;
    });
  }

  retrieveGlow(follow: THREE.Object3D): void {
    const m = new THREE.Mesh(flatQuad, fxMat(glowTexture(), true));
    m.rotation.y = Math.random() * Math.PI * 2;
    m.renderOrder = 2;
    this.add(m, (f) => {
      const u = f.t / 1.5;
      if (u >= 1) return false;
      m.position.copy(follow.position);
      const sz = u < 0.643 ? u / 0.643 : 1 - (u - 0.643) / 0.357;
      m.scale.setScalar(3 * 1.75 * WU * sz);
      const mat = m.material as THREE.MeshBasicMaterial;
      const g = 1 - 0.39 * u;
      mat.color.setRGB(g, g, g);
      mat.opacity = 0.76 * (1 - u);
      return true;
    });
  }

  /** DiscSpawnPFX when a disc becomes public (grey): 8 dark sparks flung out and a quick pale sphere flash. */
  goPublic(x: number, y: number, z: number): void {
    for (let i = 0; i < 8; i++) {
      const ang = (i / 8) * Math.PI * 2 + Math.random() * 0.6;
      const sp = (4 + Math.random() * 2) * 3 * WU;
      const life = 0.3 + Math.random() * 0.1;
      const m = new THREE.Mesh(flatQuad, fxMat(softCircleTexture(), false));
      (m.material as THREE.MeshBasicMaterial).color.setRGB(0.1, 0.1, 0.1);
      m.position.set(x, y, z);
      m.rotation.y = -ang;
      const vx = Math.cos(ang) * sp, vz = Math.sin(ang) * sp;
      this.add(m, (f, dt) => {
        const u = f.t / life;
        if (u >= 1) return false;
        m.position.x += vx * dt;
        m.position.z += vz * dt;
        const w = 0.07 * 3 * WU * (1 - u);
        m.scale.set(w * 4, 1, w); // trail streak behind each spark
        (m.material as THREE.MeshBasicMaterial).opacity = 0.9;
        return true;
      });
    }
    const sph = new THREE.Mesh(
      new THREE.SphereGeometry(0.5, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, depthWrite: false, toneMapped: false }),
    );
    sph.position.set(x, y, z);
    this.add(sph, (f) => {
      const u = f.t / 0.15;
      if (u >= 1) {
        sph.geometry.dispose();
        return false;
      }
      sph.scale.setScalar(3 * WU * (0.678 + 0.322 * u));
      // SphereGlow alpha 0.275 * 0.706; brightened to the white flash seen in real_disc_landing_close
      (sph.material as THREE.MeshBasicMaterial).opacity = 0.275 * 0.706 * (1 - u) * 2.5;
      return true;
    });
  }
}
