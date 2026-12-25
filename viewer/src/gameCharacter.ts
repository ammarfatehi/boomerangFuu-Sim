/**
 * The game's own characters: models, faces, animation clips and the animator that picks between them.
 *
 * Data comes from scripts/extract/characters.py (the player's own copy of the game, never in the repo).
 * Without it `loadGameCharacter` gives null and the viewer keeps its own drawings.
 *
 * Everything below `mirror` is in Unity's numbers (x/y on the ground, -z up, world units); `mirror` turns that
 * into the viewer's frame. It is a reflection, which three.js handles by swapping front and back faces.
 */
import * as THREE from 'three';
import { picture } from './picture';
import { letGo } from './keepPrograms';
import { AMBIENT_GLSL, twin, UNDER_WATER } from './gameLook';
import type { PlayerSnapshot } from './types';

const PD = 1.7556; // world units per player diameter
const BODY_SCALE = 1.33; // Player prefab
const HIP_REST = 0.889; // Character.hipJointPosZ
const BURNT_DISC = new THREE.Vector4(0.55147, 0.55147, 0.55147, 1); // ColorManager.burntDiscColor

interface TexRef { file?: string; st: [number, number, number, number]; wrap?: [number, number]; filter?: number }
export interface CharMaterial { name: string; shader: string; colors: Record<string, number[]>; floats: Record<string, number>; tex: Record<string, TexRef> }
interface CharMesh { node: number; name: string; verts: number; at: number; on: boolean; cast: number; recv: boolean; tris: number[]; mats: number[]; bones?: number[] }
interface CharNode { name: string; parent: number; p: [number, number, number]; q: [number, number, number, number]; s: [number, number, number]; on: boolean }
interface Clip { len: number; loop: boolean; steps?: number[]; tracks: [node: number, prop: 0 | 1 | 2, frames: number, at: number][] }
interface Slice {
  node: number; debris: number; drag: number; speed: number; speedZ: number; gravityMod: number; bounciness: number; floorThreshold: number;
  spinSpeedStart: number; spinSpeedBounce: number; lifetimeDuration: number; vanishDuration: number; orientUpwards: number;
}
interface CharDoc {
  version: number; name: string; color: [number, number, number]; disc_color: [number, number, number];
  offset: [number, number, number]; shadow_offset: [number, number, number]; shadow_scale: number;
  faces: { idleFace: number; blinkFace: number };
  animator: number; hip: number; hat: number; face_joint: number; discs: [number, number]; faceplate: number;
  normal: number[]; sliced: number[]; squishable: number[]; squished: number; body: number[]; burnt: number;
  slices: Slice[]; slice_vectors: [number, number][]; shared: Record<string, number>;
  nodes: CharNode[]; meshes: CharMesh[]; materials: CharMaterial[]; clips: Record<string, Clip>;
}
export interface CharPack { doc: CharDoc; bin: ArrayBuffer }
/** scripts/extract/hats.py */
interface HatDef { id: string; face: boolean; tall: boolean; banned: string[]; nodes: CharNode[]; meshes: CharMesh[]; debris: Omit<Slice, 'node' | 'debris' | 'orientUpwards'> | null }
export interface HatPack { hat: HatDef; materials: CharMaterial[]; bin: ArrayBuffer }

// ---------------------------------------------------------------------------------------------------- loading

/** Viewer character id -> file name. Only the base game's twelve. */
const FILES: Record<string, string> = {
  avocado: 'avocado', coffee: 'coffee', bacon: 'bacon', donut: 'donut', sushi: 'sushi', eggplant: 'eggplant',
  banana: 'banana', milk: 'milk', watermelon: 'watermelon', ice_cream: 'paddlepop', bread: 'bread', carrot: 'carrot',
  burger: 'burger', hot_sauce: 'hotsauce',
  // these come with the game's DLC packs; without the pack there is no file and the simple model stands in
  ramen: 'ramen', pineapple: 'pineapple', boba_tea: 'bubbletea', fries: 'chips',
  chocolate: 'chocolate', jello: 'jelly', grapes: 'grapes', salt_and_pepper: 'saltandpepper', fish: 'fish', coconut: 'coconut',
};
/** The viewer's name for a character -> the game's. */
export const fileOf = (id: string): string => FILES[id] ?? id;
const packs = new Map<string, Promise<CharPack | null>>();

export function loadGameCharacter(id: string): Promise<CharPack | null> {
  const file = FILES[id];
  if (!file) return Promise.resolve(null);
  let p = packs.get(file);
  if (!p) {
    p = (async () => {
      try {
        const [j, b] = await Promise.all([fetch(`/visuals/chars/${file}.json`), fetch(`/visuals/chars/${file}.dat`)]);
        if (!j.ok || !b.ok || !(j.headers.get('content-type') ?? '').includes('json')) return null;
        const doc = (await j.json()) as CharDoc;
        const bin = await b.arrayBuffer();
        return doc.version === 1 && bin.byteLength > 0 ? { doc, bin } : null;
      } catch {
        return null;
      }
    })();
    packs.set(file, p);
  }
  return p;
}

let hats: Promise<{ hats: HatDef[]; materials: CharMaterial[]; bin: ArrayBuffer } | null> | null = null;
export async function loadHat(id: string | null): Promise<HatPack | null> {
  if (!id) return null;
  hats ??= (async () => {
    try {
      const [j, b] = await Promise.all([fetch('/visuals/chars/hats.json'), fetch('/visuals/chars/hats.dat')]);
      if (!j.ok || !b.ok || !(j.headers.get('content-type') ?? '').includes('json')) return null;
      return { ...(await j.json()), bin: await b.arrayBuffer() };
    } catch {
      return null;
    }
  })();
  const all = await hats;
  const hat = all?.hats.find((h) => h.id === id);
  return all && hat ? { hat, materials: all.materials, bin: all.bin } : null;
}

const textures = new Map<string, THREE.Texture>();
/** Every picture of every character so far, to be sent to the graphics card ahead of use. */
export const characterTextures = (): Iterable<THREE.Texture> => textures.values();
const WHITE = (() => {
  const t = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
  t.needsUpdate = true;
  return t;
})();
function texture(ref: TexRef | undefined): THREE.Texture {
  if (!ref?.file) return WHITE;
  let t = textures.get(ref.file);
  if (!t) {
    t = picture(`/visuals/tex/${ref.file}`);
    t.colorSpace = THREE.NoColorSpace; // the game works on the raw values
    t.wrapS = ref.wrap?.[0] === 1 ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
    t.wrapT = ref.wrap?.[1] === 1 ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
    t.anisotropy = 4;
    textures.set(ref.file, t);
  }
  return t;
}

// -------------------------------------------------------------------------------------------------- materials

/** The map's lights, shared by every character. `setCharacterLights` fills them in when a map loads. */
const LIGHT = {
  dir: { value: [0, 1, 2, 3].map(() => new THREE.Vector3(0, -1, 0)) },
  col: { value: [0, 1, 2, 3].map(() => new THREE.Vector3()) },
};
const DEFAULT_LIGHTS = [
  { dir: [0.313, -0.875, -0.368], color: [0.5, 0.478, 0.42] },
  { dir: [0.914, 0.15, -0.376], color: [0.452, 0.574, 0.28] },
  { dir: [-0.139, 0.087, 0.987], color: [0.093, 0.323, 0.7] },
];
export function setCharacterLights(lights: { dir: readonly number[]; color: readonly number[] }[] | null): void {
  const l = lights?.length ? lights : DEFAULT_LIGHTS;
  for (let i = 0; i < 4; i++) {
    LIGHT.dir.value[i].fromArray((l[i]?.dir as number[]) ?? [0, -1, 0]);
    LIGHT.col.value[i].fromArray((l[i]?.color as number[]) ?? [0, 0, 0]);
  }
}
setCharacterLights(null);

/** Runs `draw` with the map's light as it falls on a character shown on a screen, not standing on the ground. */
export function lightScreen(draw: () => void): void {
  const kept = LIGHT.dir.value.map((d) => d.clone());
  for (const d of LIGHT.dir.value) d.set(d.x, -d.z, d.y);
  draw();
  LIGHT.dir.value.forEach((d, i) => d.copy(kept[i]));
}

const VERT = /* glsl */ `
#include <common>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
attribute vec4 vcol;
uniform vec4 mainST;
varying vec2 vUv0;
varying vec4 vCol;
varying vec3 vN;
varying vec3 vWorld;
void main() {
  vUv0 = uv * mainST.xy + mainST.zw;
  vCol = vcol;
  #include <skinbase_vertex>
  vec3 objectNormal = normal;
  #include <skinnormal_vertex>
  vec3 transformed = position;
  #include <skinning_vertex>
  vec3 transformedNormal = normalMatrix * objectNormal;
  vec4 worldPosition = modelMatrix * vec4(transformed, 1.0);
  vWorld = worldPosition.xyz;
  vN = mat3(modelMatrix) * objectNormal;
  gl_Position = projectionMatrix * viewMatrix * worldPosition;
  #include <shadowmap_vertex>
}`;

const FRAG = /* glsl */ `
#include <common>
#include <packing>
#include <lights_pars_begin>
#include <shadowmap_pars_fragment>
#include <shadowmask_pars_fragment>
uniform sampler2D mainTex;
uniform sampler2D rampTex;
uniform vec4 color;
uniform vec3 emission;
uniform vec3 litDir[4];
uniform vec3 litCol[4];
varying vec2 vUv0;
varying vec4 vCol;
varying vec3 vN;
varying vec3 vWorld;
#if KIND == 0
uniform float cutoff;
#ifdef CUTOUT
#define RAMP_AT(x) (x)
#else
#define RAMP_AT(x) ((x) * 0.5 + 0.5)
#endif
uniform vec4 hColor;
uniform vec4 sColor;
uniform vec4 specColor;
uniform vec2 specK; // smoothness, edge
uniform vec4 rimColor;
uniform vec2 rimK;
uniform vec4 snowColor;
uniform vec4 snowShadow;
uniform vec4 snowRim;
uniform float snowThr;
float band(float a, float b, float x) { float k = clamp((x - a) / (b - a), 0.0, 1.0); return k * k * (3.0 - 2.0 * k); }
${AMBIENT_GLSL}
#endif
void main() {
  vec4 t = texture2D(mainTex, vUv0) * color;
#if KIND == 0 // Toony Colors Pro 2/User/Characters and /Disc
#ifdef CUTOUT // .../MobileWithAlphaCutout
  if (t.a < cutoff) discard;
#endif
  float shadow = getShadowMask();
  vec3 n = normalize(vN), l = -litDir[0], e = normalize(cameraPosition - vWorld);
  float rim = band(rimK.x, rimK.y, 1.0 - clamp(dot(e, n), 0.0, 1.0));
  float snow = band(0.0, 1.0, clamp(((n.y + 1.0) * 0.5 - (1.0 - 1.3 * snowThr)) * 3.333333, 0.0, 1.0));
  vec3 base = mix(t.rgb, snowColor.rgb, snow * snowColor.a);
  vec4 sh = mix(sColor, snowShadow, snow);
  vec3 dark = mix(hColor.rgb, sh.rgb, sh.a);
  vec3 ramp = mix(dark, hColor.rgb, texture2D(rampTex, vec2(max(RAMP_AT(dot(n, l)), 0.0), 0.5)).rgb * shadow);
  float spec = pow(max(dot(n, normalize(l + e)), 0.0), specK.x * 128.0);
  spec = band(0.5 - specK.y * 0.5, 0.5 + specK.y * 0.5, spec * 2.0) * shadow;
  vec3 col = base * litCol[0] * ramp + spec * litCol[0] * specColor.rgb + base * ambient(n)
    + emission + rim * rimColor.rgb * rimColor.a + rim * snowRim.rgb * snowRim.a * snow;
  gl_FragColor = vec4(col, t.a);
#elif KIND == 1 // Unlit/Transparent Cutout (faces)
  if (t.a < 0.5) discard;
  gl_FragColor = vec4(t.rgb, 1.0);
#elif KIND == 2 // particle-style blending
  gl_FragColor = t * vCol;
#else // UU/Unlit/Shadow
  gl_FragColor = vec4(t.rgb * vCol.rgb, 1.0);
#endif
}`;

function makeMaterial(m: CharMaterial): THREE.ShaderMaterial {
  const v = (n: string, d: number[]) => new THREE.Vector4(...((m.colors[n] ?? d) as [number, number, number, number]));
  const f = (n: string, d: number) => m.floats[n] ?? d;
  const toon = /Toony/.test(m.shader) || m.shader === 'Standard';
  const disc = m.shader.endsWith('/Disc') || /\/Mobile$/.test(m.shader) || m.shader === 'Standard';
  const kind = toon ? 0 : /Cutout/.test(m.shader) ? 1 : /Particles|Sprites/.test(m.shader) ? 2 : 3;
  const main = m.tex._MainTex;
  const mat = new THREE.ShaderMaterial({
    name: `${m.name} (${m.shader})`,
    defines: { KIND: kind, ...(toon && /WithAlphaCutout$/.test(m.shader) ? { CUTOUT: 1 } : {}) },
    uniforms: {
      ...THREE.UniformsUtils.clone(THREE.UniformsLib.lights),
      mainTex: { value: texture(main) },
      mainST: { value: new THREE.Vector4(...(main?.st ?? [1, 1, 0, 0])) },
      rampTex: { value: texture(m.tex._Ramp) },
      // unlit cut-outs have a _Color left over from another shader; they do not use it
      color: { value: kind === 1 || kind === 2 ? new THREE.Vector4(1, 1, 1, 1) : v('_Color', [1, 1, 1, 1]) },
      emission: { value: new THREE.Vector3() },
      cutoff: { value: f('_Cutoff', 0.5) },
      hColor: { value: v('_HColor', [0.785, 0.785, 0.785, 1]) },
      sColor: { value: v('_SColor', [0.195, 0.195, 0.195, 1]) },
      specColor: { value: disc ? new THREE.Vector4() : v('_SpecColor', [0, 0, 0, 1]) },
      specK: { value: new THREE.Vector2(f('_Smoothness', 0.2), Math.max(f('_SpecSmooth', 0.05), 1e-3)) },
      rimColor: { value: disc ? new THREE.Vector4() : v('_RimColor', [0, 0, 0, 0]) },
      rimK: { value: new THREE.Vector2(f('_RimMin', 0.5), f('_RimMax', 1)) },
      snowColor: { value: v('_SnowColor', [1, 1, 1, 1]) },
      snowShadow: { value: v('_SnowShadowColor', [1, 1, 1, 1]) },
      snowRim: { value: v('_SnowRimColor', [0, 0, 0, 0]) },
      snowThr: { value: 0 },
      litDir: LIGHT.dir,
      litCol: LIGHT.col,
    },
    vertexShader: VERT,
    fragmentShader: FRAG,
    lights: true,
    side: kind === 1 || kind === 2 ? THREE.DoubleSide : THREE.FrontSide,
  });
  // Unity casts shadows with the faces you see; three.js would use the far ones
  mat.shadowSide = mat.side;
  // where the character itself is seen, so that its silhouette (below) stays off it
  mat.stencilWrite = true;
  mat.stencilRef = 1;
  mat.stencilZPass = THREE.ReplaceStencilOp;
  if (kind === 2 || /WithAlpha/.test(m.shader)) {
    mat.transparent = true;
    mat.depthWrite = kind !== 2;
  }
  return mat;
}

/** The game's look for a thing that is not part of a character. */
export function propMaterial(m: CharMaterial): THREE.ShaderMaterial {
  const mat = makeMaterial(m);
  mat.stencilWrite = false;
  mat.transparent = false;
  mat.depthWrite = true;
  return mat;
}

/** The outline pass of Toony Colors Pro 2/User/MobileWithAlphaCutout: the mesh once more, `width` larger all round and added to
 *  what is behind, before the thing itself is drawn over it. */
export function outlineMaterial(m: CharMaterial, width: number): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    name: `${m.name} (outline)`,
    uniforms: { color: { value: new THREE.Vector4(...((m.colors._OutlineColor ?? [0, 0, 0, 1]) as [number, number, number, number])) }, width: { value: width } },
    vertexShader: 'uniform float width; void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position + normal * width, 1.0); }',
    fragmentShader: 'uniform vec4 color; void main() { gl_FragColor = color; }',
    depthWrite: false, side: THREE.DoubleSide,
    blending: THREE.CustomBlending, blendSrc: THREE.SrcColorFactor, blendDst: THREE.OneFactor, // _SrcBlendOutline 3, _DstBlendOutline 1
    blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor,
  });
}

/** The soft disc under something, multiplied onto the ground: 1 x 1, in the plane of the ground. */
export function groundShadow(m: CharMaterial | undefined): THREE.Mesh {
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(1, 1),
    new THREE.ShaderMaterial({
      uniforms: { map: { value: texture(m?.tex._MainTex) } },
      vertexShader: 'varying vec2 v; void main() { v = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      // Legacy Shaders/Particles/Multiply
      fragmentShader: 'uniform sampler2D map; varying vec2 v; void main() { vec4 t = texture2D(map, v); gl_FragColor = vec4(mix(vec3(1.0), t.rgb, t.a), 1.0); }',
      transparent: true, depthWrite: false, side: THREE.DoubleSide,
      blending: THREE.CustomBlending, blendSrc: THREE.ZeroFactor, blendDst: THREE.SrcColorFactor,
      blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4,
    }),
  );
  mesh.renderOrder = 2;
  return mesh;
}

/** Shader tag XRay = ColoredOverlay: a faint tint, `_OccludedColor`, where something stands in front. */
function makeSilhouette(rgb: readonly number[], a: number): THREE.ShaderMaterial {
  const mat = new THREE.ShaderMaterial({
    uniforms: { color: { value: new THREE.Vector4(rgb[0], rgb[1], rgb[2], a) } },
    vertexShader: `#include <common>
#include <skinning_pars_vertex>
void main() {
  #include <skinbase_vertex>
  vec3 transformed = position;
  #include <skinning_vertex>
  gl_Position = projectionMatrix * modelViewMatrix * vec4(transformed, 1.0);
}`,
    fragmentShader: 'uniform vec4 color; void main() { gl_FragColor = color; }',
    transparent: true, depthWrite: false, depthFunc: THREE.GreaterDepth,
    blending: THREE.CustomBlending, blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
    blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor,
  });
  mat.stencilWrite = true; // each pixel once
  mat.stencilRef = 1;
  mat.stencilFunc = THREE.NotEqualStencilFunc;
  mat.stencilZPass = THREE.ReplaceStencilOp;
  return mat;
}

// -------------------------------------------------------------------------------------------------- animation

interface Pose { p: Float32Array; q: Float32Array; s: Float32Array }

interface State {
  clip: string; speed: number; by?: 'move' | 'attack'; loop?: boolean;
  /** Leaves by itself at this point of the clip (1 = end), blending for `dur` (seconds, or of the clip if `rel`). */
  exit?: number; to?: string; dur?: number; rel?: boolean;
}
/** CharacterController, layer 0 (transitions that need a condition are in `Animator`). */
const STATES: Record<string, State> = {
  idle: { clip: 'Idle', speed: 0.65, loop: true },
  Walk0: { clip: 'Walk', speed: 1, by: 'move', loop: true },
  Walk1: { clip: 'WalkOne', speed: 1, by: 'move', loop: true },
  Walk2: { clip: 'WalkTwo', speed: 1, by: 'move', loop: true },
  WindUpMeleeRight: { clip: 'WindUpRight', speed: 0.8, by: 'attack', exit: 0.25, to: 'MeleeRight', dur: 0 },
  WindUpMeleeLeft: { clip: 'WindUpLeft', speed: 3, by: 'attack', exit: 0.25, to: 'MeleeLeft', dur: 0 },
  MeleeRight: { clip: 'MeleeRight', speed: 1, by: 'attack', exit: 0.8, to: 'idle', dur: 0.2, rel: true },
  MeleeLeft: { clip: 'MeleeLeft', speed: 1, by: 'attack', exit: 0.8, to: 'idle', dur: 0.2, rel: true },
  WindUpRight: { clip: 'WindUpRight', speed: 0.333, by: 'attack', exit: 1, to: 'AimRight', dur: 0 },
  WindUpLeft: { clip: 'WindUpLeft', speed: 0.333, by: 'attack', exit: 1, to: 'AimLeft', dur: 0 },
  AimRight: { clip: 'AimRight', speed: 1, loop: true },
  AimLeft: { clip: 'AimLeft', speed: 1, loop: true },
  Dash: { clip: 'Dash', speed: 1, exit: 1, to: 'DashEnd', dur: 0 },
  DashEnd: { clip: 'DashEnd', speed: 1, exit: 0.497, to: 'idle', dur: 0.503, rel: true },
  WindUpDisarm: { clip: 'WindUpRight', speed: 1, exit: 0.25, to: 'Disarm', dur: 0 },
  Disarm: { clip: 'Disarm', speed: 1, exit: 0.8, to: 'idle', dur: 0.2, rel: true },
  Telekinesis: { clip: 'Telekinesis', speed: 1, loop: true },
  Stunned: { clip: 'Stunned', speed: 1 },
  DeathFall: { clip: 'Fall', speed: 1 },
  DeathSliced: { clip: 'DeathSliced', speed: 1 },
  DeathBurnt: { clip: 'DeathBurnt', speed: 1 },
  Appear: { clip: 'Appear', speed: 1, exit: 0.9, to: 'idle', dur: 0.1, rel: true },
  EnterManhole: { clip: 'EnterManhole', speed: 1 },
  Hero: { clip: 'Hero', speed: 1, exit: 0.9, to: 'idle', dur: 0.1, rel: true },
  Wave: { clip: 'Wave', speed: 1, exit: 0.9, to: 'idle', dur: 0.1, rel: true },
};

class Animator {
  state = 'idle';
  time = 0; // in clip lengths, like Unity's normalized time
  private from: { state: string; time: number } | null = null; // null while blending = from `frozen`
  private blendT = 0;
  private blendDur = 0;
  moveSpeed = 0;
  attackSpeed = 1;
  walkOffset = 0;
  discs = 1;
  private rest: Pose;
  private a: Pose;
  private b: Pose;
  private frozen: Pose;
  private animated: number[];

  constructor(private pack: CharPack, private nodes: THREE.Object3D[]) {
    const n = pack.doc.nodes.length;
    const mk = (): Pose => ({ p: new Float32Array(n * 3), q: new Float32Array(n * 4), s: new Float32Array(n * 3) });
    [this.rest, this.a, this.b, this.frozen] = [mk(), mk(), mk(), mk()];
    pack.doc.nodes.forEach((d, i) => {
      this.rest.p.set(d.p, i * 3);
      this.rest.q.set(d.q, i * 4);
      this.rest.s.set(d.s, i * 3);
    });
    const used = new Set<number>();
    for (const c of Object.values(pack.doc.clips)) for (const t of c.tracks) used.add(t[0]);
    this.animated = [...used];
  }

  go(state: string, dur = 0): void {
    if (dur > 0) {
      if (this.blendDur > 0) {
        this.evaluate(this.a); // cut off in the middle of a blend: carry on from the pose it had
        for (const k of ['p', 'q', 's'] as const) this.frozen[k].set(this.a[k]);
        this.from = null;
      } else {
        this.from = { state: this.state, time: this.time };
      }
    }
    this.blendDur = dur;
    this.blendT = 0;
    this.state = state;
    this.time = 0;
  }

  private rate(name: string): number {
    const st = STATES[name];
    const by = st.by === 'move' ? this.moveSpeed : st.by === 'attack' ? this.attackSpeed : 1;
    return (st.speed * by) / Math.max(this.pack.doc.clips[st.clip]?.len ?? 1, 1e-3);
  }

  /** Feet put down since the last call (Footstep events of the walk clips). */
  steps = 0;

  update(dt: number): void {
    const t0 = this.time;
    this.time += dt * this.rate(this.state);
    const feet = this.state.startsWith('Walk') ? this.pack.doc.clips[STATES[this.state].clip] : undefined;
    for (const s of feet?.steps ?? []) {
      const u = s / feet!.len - this.walkOffset;
      this.steps += Math.floor(this.time - u) - Math.floor(t0 - u);
    }
    if (this.from) this.from.time += dt * this.rate(this.from.state);
    if (this.blendDur > 0 && (this.blendT += dt) >= this.blendDur) this.blendDur = 0;
    const st = STATES[this.state];
    if (st.exit !== undefined && this.time >= st.exit) {
      this.go(st.to!, st.rel ? st.dur! / Math.max(this.rate(this.state), 1e-3) : st.dur);
    }
    // the conditions on idle and the walk states
    const walk = this.state.startsWith('Walk');
    if (walk && this.moveSpeed < 0.25) this.go('idle', 0.1);
    else if (walk && this.state !== `Walk${this.discs}`) {
      this.go(`Walk${this.discs}`, (this.state === 'Walk0' && this.discs === 1) || (this.state === 'Walk1' && this.discs === 0) ? 0.1 : 0);
    } else if (this.state === 'idle' && this.moveSpeed > 0.25) this.go(`Walk${this.discs}`, 0.2);
  }

  private sample(name: string, time: number, out: Pose): void {
    const st = STATES[name];
    const { doc, bin } = this.pack;
    const clip = doc.clips[st.clip];
    for (const k of ['p', 'q', 's'] as const) out[k].set(this.rest[k]);
    if (!clip) return;
    let t = name.startsWith('Walk') ? time + this.walkOffset : time;
    t = st.loop ? t - Math.floor(t) : Math.min(Math.max(t, 0), 1);
    for (const [node, prop, frames, at] of clip.tracks) {
      const w = prop === 1 ? 4 : 3;
      const v = new Float32Array(bin, at, frames * w);
      const x = t * (frames - 1);
      const i = Math.min(Math.floor(x), frames - 1);
      const j = Math.min(i + 1, frames - 1);
      const u = x - i;
      const dst = prop === 0 ? out.p : prop === 1 ? out.q : out.s;
      for (let c = 0; c < w; c++) dst[node * w + c] = v[i * w + c] * (1 - u) + v[j * w + c] * u;
    }
  }

  private evaluate(out: Pose): void {
    this.sample(this.state, this.time, out);
    if (this.blendDur <= 0) return;
    const k = 1 - Math.min(1, this.blendT / this.blendDur); // share of the pose it came from
    let src = this.frozen;
    if (this.from) this.sample(this.from.state, this.from.time, (src = this.b));
    for (const i of this.animated) {
      for (let c = 0; c < 3; c++) {
        out.p[i * 3 + c] += (src.p[i * 3 + c] - out.p[i * 3 + c]) * k;
        out.s[i * 3 + c] += (src.s[i * 3 + c] - out.s[i * 3 + c]) * k;
      }
      const o = i * 4;
      const dot = out.q[o] * src.q[o] + out.q[o + 1] * src.q[o + 1] + out.q[o + 2] * src.q[o + 2] + out.q[o + 3] * src.q[o + 3];
      const sign = dot < 0 ? -1 : 1;
      for (let c = 0; c < 4; c++) out.q[o + c] = out.q[o + c] * (1 - k) + sign * src.q[o + c] * k;
    }
  }

  apply(): void {
    this.evaluate(this.a);
    const { p, q, s } = this.a;
    for (const i of this.animated) {
      const n = this.nodes[i];
      n.position.set(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
      n.quaternion.set(q[i * 4], q[i * 4 + 1], q[i * 4 + 2], q[i * 4 + 3]).normalize();
      n.scale.set(s[i * 3], s[i * 3 + 1], s[i * 3 + 2]);
    }
  }
}

// -------------------------------------------------------------------------------------------------- character

/** FacialExpression.cs */
const FACE = { content: 0, aggressive: 1, panic: 2, hurt: 3, bamboozled: 4, focus: 5, happy: 6, worried: 7, retrieving: 8, dead: 9, sad: 10, blinkSad: 12 };

interface Flying {
  def: Slice; node: THREE.Object3D; debris: THREE.Object3D; home: THREE.Object3D; rest: THREE.Matrix4; debrisRest: THREE.Matrix4;
  v: THREE.Vector2; vz: number; axis: THREE.Vector3; spin: number; ready: boolean; bounced: boolean; bounces: number; landed: boolean; age: number;
}

export interface CharacterFrame {
  dt: number;
  /** Nobody else is left standing: the winner looks pleased. */
  winner: boolean;
  /** Radians from Unity's axes to the arena's: minus ArenaData.box_rot_deg. */
  mapTurn: number;
  /** Over a drop rather than water: the body sinks away past the edge. */
  cliff?: boolean;
}

export type CharacterDeath = 'sliced' | 'burnt' | 'squished' | 'gone';

export class GameCharacter {
  /** Stands at the player's spot in viewer coordinates; must not be turned or scaled. */
  readonly root = new THREE.Group();
  dead = false;
  private mirror = new THREE.Group();
  private body: THREE.Object3D;
  private nodes: THREE.Object3D[];
  private anim: Animator;
  private meshOf = new Map<number, THREE.Mesh>();
  private materials: THREE.ShaderMaterial[];
  /** The same for skinned parts. */
  private skinned: THREE.ShaderMaterial[];
  private burntMat: THREE.ShaderMaterial | null;
  private shadow: THREE.Mesh;
  private flying: Flying[] = [];
  private silhouettes: THREE.ShaderMaterial[] = [];
  private discMats: THREE.ShaderMaterial[] = [];
  private face: THREE.ShaderMaterial | null;
  private faceNow = -1;
  private faceT = 0;
  private tilt = 1;
  private fallT = 0;
  private squishT = -1;
  private stillT = 0;
  private still = false;
  private wasAiming = false;
  private wasSlashing = false;
  private lastSlash = 0;
  private wasDisarm = false;
  private wasDash = false;
  private wasSpawning = false;
  private lastHeld = 1;
  private leftNext = false;
  private tmp = new THREE.Vector3();
  private m4 = new THREE.Matrix4();

  private hat: { node: THREE.Object3D; mats: THREE.ShaderMaterial[]; pack: HatPack; fly: Flying | null } | null = null;

  constructor(pack: CharPack, hat: HatPack | null = null) {
    const { doc, bin } = pack;
    this.pack = pack;
    this.root.add(this.mirror);
    // `update` places every bone itself, so the renderer's own pass over the scene (twice a frame) can skip them
    this.root.updateMatrixWorld = (force) => {
      if (force) THREE.Object3D.prototype.updateMatrixWorld.call(this.root, true);
    };
    this.materials = doc.materials.map(makeMaterial);
    this.skinned = this.materials.map(twin);
    this.nodes = doc.nodes.map((d) => {
      const o = new THREE.Bone();
      o.name = d.name;
      o.position.set(...d.p);
      o.quaternion.set(...d.q);
      o.scale.set(...d.s);
      o.visible = d.on;
      return o;
    });
    doc.nodes.forEach((d, i) => (d.parent < 0 ? this.mirror : this.nodes[d.parent]).add(this.nodes[i]));
    this.body = this.nodes[0];

    for (const m of doc.meshes) {
      const geo = new THREE.BufferGeometry();
      let at = m.at;
      const n = m.verts;
      const f32 = (k: number) => {
        const a = new Float32Array(bin.slice(at, at + n * k * 4));
        at += n * k * 4;
        return new THREE.BufferAttribute(a, k);
      };
      geo.setAttribute('position', f32(3));
      geo.setAttribute('normal', f32(3));
      geo.setAttribute('uv', f32(2));
      geo.setAttribute('vcol', new THREE.BufferAttribute(new Uint8Array(bin.slice(at, at + n * 4)), 4, true));
      at += n * 4;
      if (m.bones) {
        geo.setAttribute('skinIndex', new THREE.BufferAttribute(new Uint8Array(bin.slice(at, at + n * 4)), 4));
        at += n * 4;
        geo.setAttribute('skinWeight', f32(4));
      }
      const total = m.tris.reduce((a, b) => a + b, 0) * 3;
      geo.setIndex(new THREE.BufferAttribute(new Uint32Array(bin.slice(at, at + total * 4)), 1));
      at += total * 4;
      let first = 0;
      m.tris.forEach((t, i) => {
        geo.addGroup(first, t * 3, i);
        first += t * 3;
      });
      const isDisc = doc.discs.indexOf(m.node);
      const mats = m.mats.map((i) => {
        if (isDisc >= 0) {
          const dm = makeMaterial(doc.materials[doc.shared.Disc_DIFF]);
          (dm.uniforms.color.value as THREE.Vector4).set(...doc.disc_color, 1);
          this.discMats.push(dm);
          return dm;
        }
        return (m.bones ? this.skinned : this.materials)[Math.max(i, 0)];
      });
      let mesh: THREE.Mesh;
      if (m.bones) {
        const binds = new Float32Array(bin.slice(at, at + m.bones.length * 64));
        const inverses = m.bones.map((_, i) => new THREE.Matrix4().fromArray(binds, i * 16).transpose());
        const sk = new THREE.SkinnedMesh(geo, mats);
        sk.bind(new THREE.Skeleton(m.bones.map((b) => this.nodes[b] as THREE.Bone), inverses), new THREE.Matrix4());
        mesh = sk;
      } else {
        mesh = new THREE.Mesh(geo, mats);
      }
      mesh.name = m.name;
      mesh.castShadow = m.cast > 0;
      mesh.receiveShadow = m.recv;
      mesh.visible = m.on;
      mesh.renderOrder = 1; // after the map, so the stencil only marks what is really in view
      mesh.frustumCulled = false; // three would measure the pose it was modelled in
      this.nodes[m.node].add(mesh);
      const tag = isDisc >= 0 ? [...doc.disc_color, 0.33] : doc.materials[m.mats[0]]?.colors._OccludedColor;
      if (tag && (isDisc >= 0 || /Toony.*\/User\//.test(doc.materials[m.mats[0]].shader))) {
        const mat = makeSilhouette(tag, tag[3]);
        const over = mesh instanceof THREE.SkinnedMesh ? new THREE.SkinnedMesh(geo, mat) : new THREE.Mesh(geo, mat);
        if (mesh instanceof THREE.SkinnedMesh && over instanceof THREE.SkinnedMesh) over.bind(mesh.skeleton, new THREE.Matrix4());
        over.frustumCulled = false;
        over.renderOrder = 6; // after everything solid
        mesh.add(over);
        this.silhouettes.push(mat);
      }
      this.meshOf.set(m.node, mesh);
    }
    this.burntMat = this.materials[doc.burnt] ?? null;
    this.face = null;
    const fm = this.meshOf.get(doc.faceplate);
    if (fm) {
      this.face = makeMaterial(doc.materials[doc.meshes.find((m) => m.node === doc.faceplate)!.mats[0]]);
      fm.material = this.face;
    }

    // The soft disc under the feet (Actor.shadow), multiplied onto the ground
    this.shadow = groundShadow(doc.materials[doc.shared.ShadowCircle]);
    this.mirror.add(this.shadow);

    this.anim = new Animator(pack, this.nodes);
    if (hat) this.putOn(hat);
    for (const def of doc.slices) {
      const node = this.nodes[def.node];
      const debris = this.nodes[def.debris];
      node.updateMatrix();
      debris.updateMatrix();
      this.flying.push({
        def, node, debris, home: node.parent!, rest: node.matrix.clone(), debrisRest: debris.matrix.clone(), v: new THREE.Vector2(), vz: 0,
        axis: new THREE.Vector3(1, 0, 0), spin: 0, ready: false, bounced: false, bounces: 0, landed: false, age: 0,
      });
    }
    this.reset();
  }
  private pack: CharPack;

  /** Character.AddHat. */
  private putOn(pack: HatPack): void {
    const { doc } = this.pack;
    const joint = this.nodes[pack.hat.face ? doc.face_joint : doc.hat];
    if (!joint) return;
    const mats = pack.materials.map(makeMaterial);
    const nodes = pack.hat.nodes.map((d) => {
      const o = new THREE.Group();
      o.position.set(...d.p);
      o.quaternion.set(...d.q);
      o.scale.set(...d.s);
      o.visible = d.on;
      return o;
    });
    pack.hat.nodes.forEach((d, i) => d.parent >= 0 && nodes[d.parent].add(nodes[i]));
    for (const m of pack.hat.meshes) {
      const n = m.verts;
      const geo = new THREE.BufferGeometry();
      const f32 = (at: number, k: number) => new THREE.BufferAttribute(new Float32Array(pack.bin.slice(at, at + n * k * 4)), k);
      geo.setAttribute('position', f32(m.at, 3));
      geo.setAttribute('normal', f32(m.at + n * 12, 3));
      geo.setAttribute('uv', f32(m.at + n * 24, 2));
      geo.setAttribute('vcol', new THREE.BufferAttribute(new Uint8Array(pack.bin.slice(m.at + n * 32, m.at + n * 36)), 4, true));
      const total = m.tris.reduce((a, b) => a + b, 0) * 3;
      geo.setIndex(new THREE.BufferAttribute(new Uint32Array(pack.bin.slice(m.at + n * 36, m.at + n * 36 + total * 4)), 1));
      let first = 0;
      m.tris.forEach((t, i) => {
        geo.addGroup(first, t * 3, i);
        first += t * 3;
      });
      const mesh = new THREE.Mesh(geo, m.mats.map((i) => mats[i]));
      mesh.castShadow = m.cast > 0;
      mesh.receiveShadow = m.recv;
      mesh.visible = m.on;
      mesh.renderOrder = 1;
      mesh.frustumCulled = false;
      nodes[m.node].add(mesh);
    }
    const node = nodes[0];
    joint.add(node);
    node.updateMatrix();
    const { debris } = pack.hat;
    const fly = debris && {
      def: { ...debris, node: -1, debris: -1, orientUpwards: 0 }, node, debris: node, home: joint, rest: node.matrix.clone(), debrisRest: node.matrix.clone(),
      v: new THREE.Vector2(), vz: 0, axis: new THREE.Vector3(1, 0, 0), spin: 0, ready: false, bounced: false, bounces: 0, landed: false, age: 0,
    };
    this.hat = { node, mats, pack, fly };
  }

  /** Shows nothing but the hat, and returns its meshes. */
  onlyHat(): THREE.Mesh[] {
    const mine: THREE.Mesh[] = [];
    this.hat?.node.traverse((o) => (o as THREE.Mesh).isMesh && mine.push(o as THREE.Mesh));
    this.root.traverse((o) => {
      if ((o as THREE.Mesh).isMesh && !mine.includes(o as THREE.Mesh)) o.visible = false;
    });
    return mine;
  }

  hatReady(): boolean {
    return !this.hat || this.hat.mats.every((m) => ['mainTex', 'rampTex'].every((k) => (m.uniforms[k].value as THREE.Texture).image));
  }

  /** Character.LoseCurrentHat. */
  private loseHat(d: THREE.Vector2 | null): void {
    if (!this.hat) return;
    if (d && this.hat.fly) this.launch(this.hat.fly, d);
    else this.hat.node.visible = false;
  }

  get discColor(): [number, number, number] {
    return this.pack.doc.disc_color;
  }

  /** The disc's own material, in this character's colour, for one that is thrown. */
  discMaterial(): THREE.ShaderMaterial {
    const { doc } = this.pack;
    const m = makeMaterial(doc.materials[doc.shared.Disc_DIFF]);
    (m.uniforms.color.value as THREE.Vector4).set(...doc.disc_color, 1);
    m.stencilWrite = false;
    return m;
  }

  get color(): [number, number, number] {
    return this.pack.doc.color;
  }

  /** Player.Teleport: the animator jumps to the end of a dash. */
  teleported(): void {
    this.anim.go('DashEnd');
  }

  /** Back on its feet for a new round. */
  reset(): void {
    const { doc } = this.pack;
    this.dead = false;
    this.tilt = 1;
    this.fallT = 0;
    this.squishT = -1;
    this.wasAiming = this.wasSlashing = this.wasDisarm = this.wasDash = this.wasSpawning = false;
    this.lastSlash = 0;
    this.anim.go('idle');
    for (const i of doc.normal) this.nodes[i].visible = doc.nodes[i].on;
    for (const i of doc.sliced) this.nodes[i].visible = false;
    for (const i of doc.squishable) this.nodes[i].visible = true;
    for (let i = 0; i < doc.nodes.length; i++) if (doc.nodes[i].name.endsWith('LiquidSurface')) this.nodes[i].visible = false;
    if (this.nodes[doc.squished]) this.nodes[doc.squished].visible = false;
    for (const f of this.flying) {
      f.home.add(f.node);
      f.rest.decompose(f.node.position, f.node.quaternion, f.node.scale);
      f.debrisRest.decompose(f.debris.position, f.debris.quaternion, f.debris.scale);
      f.node.visible = false;
    }
    if (this.hat) {
      const { node, fly } = this.hat;
      if (fly) {
        fly.home.add(node);
        fly.rest.decompose(node.position, node.quaternion, node.scale);
      }
      node.visible = true;
    }
    // CharacterCoffee keeps its pile of pieces under one node that only shows once it breaks
    const wreck = this.nodes[doc.nodes.findIndex((n) => n.name === 'CoffeeCup_Death')];
    if (wreck) wreck.visible = false;
    this.setBurnt(false);
    this.body.visible = true;
    this.shadow.visible = true;
    this.setFace(doc.faces.idleFace);
    this.faceT = 0;
  }

  private setBurnt(on: boolean): void {
    const { doc } = this.pack;
    if (this.burntMat) {
      for (const i of doc.body) {
        const mesh = this.meshOf.get(i);
        const src = doc.meshes.find((m) => m.node === i);
        if (mesh && src) mesh.material = src.mats.map((k) => (src.bones ? this.skinned : this.materials)[on ? doc.burnt : Math.max(k, 0)]);
      }
    }
    for (const m of this.discMats) {
      if (on) (m.uniforms.color.value as THREE.Vector4).copy(BURNT_DISC);
      else (m.uniforms.color.value as THREE.Vector4).set(...doc.disc_color, 1);
    }
  }

  /** Character.SetFaceSheetOffset: 4 x 4 faces on one sheet. */
  private setFace(e: number): void {
    if (e === this.faceNow || !this.face) return;
    this.faceNow = e;
    (this.face.uniforms.mainST.value as THREE.Vector4).set(0.25, 0.25, (e % 4) / 4, 0.75 - Math.floor(e / 4) / 4);
  }

  private look(p: PlayerSnapshot, f: CharacterFrame): void {
    this.faceT -= f.dt;
    if (this.faceT > 0) return;
    const { faces } = this.pack.doc;
    let e = -1;
    if (this.dead) e = FACE.dead;
    else if (p.powerups.includes('reverse') || p.powerups.includes('reverse_inputs')) e = FACE.bamboozled;
    else if (p.is_aiming) e = FACE.focus;
    else if (p.falling) e = FACE.panic;
    else if (f.winner) e = FACE.happy;
    else if (p.stunned) e = FACE.hurt;
    else if (p.dashing || p.slashing || p.lunging) e = FACE.aggressive;
    if (e >= 0) {
      this.setFace(e);
      this.faceT = 0.7 + Math.random() * 0.1;
    } else if (this.faceNow === faces.idleFace) {
      // Chance.PercentageTrue(0.2) on every frame: a blink about every 8 s at 60 fps
      if (Math.random() < 1 - Math.pow(1 - 0.002, f.dt * 60)) {
        this.setFace(faces.blinkFace);
        this.faceT = 0.07 + Math.random() * 0.03;
      }
    } else this.setFace(faces.idleFace);
  }

  /** What the game's code tells the animator, worked out from the sim's state. */
  private drive(p: PlayerSnapshot, f: CharacterFrame): void {
    const a = this.anim;
    const held = Math.min(2, Math.max(0, p.boomerangs_held));
    a.discs = held;
    // Actor.UpdateAnimation
    let move = Math.min((Math.hypot(p.vx, p.vy) * PD) / 11, 2);
    if (this.pack.doc.name === 'paddlepop' && move > 0.25) move = Math.max(move, 1);
    if (p.lunging || p.stunned || p.dashing || p.falling) move = 0;
    if (move <= 0.25) {
      move = 0;
      if ((this.stillT += f.dt) > 0.1 && !this.still) {
        this.still = true; // the next walk starts on the other foot
        a.walkOffset = a.walkOffset ? 0 : 0.5;
      }
    } else {
      this.still = false;
      this.stillT = 0;
    }
    a.moveSpeed = move;

    if (p.spawning && !this.wasSpawning) a.go('Appear');
    this.wasSpawning = !!p.spawning;

    const fast = p.powerups.includes('caffeinated') || p.powerups.includes('move_faster');
    const slash = p.slashing && !(p.is_disarming ?? false);
    if (slash && (!this.wasSlashing || p.slash_timer > this.lastSlash + 0.02)) {
      a.attackSpeed = fast ? 1.5 : 1;
      this.leftNext = held === 2 && !this.leftNext; // two discs: left hand first, then right
      a.go(this.leftNext ? 'WindUpMeleeLeft' : 'WindUpMeleeRight');
    }
    if (!slash) this.leftNext = this.leftNext && held === 2 && a.state !== 'idle' && !a.state.startsWith('Walk');
    this.wasSlashing = slash;
    this.lastSlash = p.slash_timer;

    if (p.is_disarming && !this.wasDisarm) a.go('WindUpDisarm');
    this.wasDisarm = !!p.is_disarming;

    const aiming = !!p.is_aiming;
    if (aiming && !this.wasAiming && held > 0) {
      a.attackSpeed = 1;
      a.go(held === 2 ? 'WindUpLeft' : 'WindUpRight');
    }
    if (held < this.lastHeld && !this.dead && !p.stunned && !p.falling && (this.wasAiming || !p.dashing)) {
      a.attackSpeed = 1.75; // Player.Throw
      a.go(this.lastHeld === 2 ? 'MeleeLeft' : 'MeleeRight');
    } else if (!aiming && this.wasAiming && /^(Aim|WindUp(Left|Right)$)/.test(a.state)) a.go('idle');
    this.wasAiming = aiming;
    this.lastHeld = held;

    if (p.dashing && !this.wasDash) a.go('Dash');
    else if (!p.dashing && a.state === 'Dash') a.go('DashEnd', 0.125 * (this.pack.doc.clips.Dash?.len ?? 0.23));
    this.wasDash = p.dashing;

    const down = p.manhole?.[0] === 1;
    if (down && a.state !== 'EnterManhole') a.go('EnterManhole');
    else if (!down && a.state === 'EnterManhole') a.go('idle', 0.05);
    if (p.stunned && a.state !== 'Stunned') a.go('Stunned');
    else if (!p.stunned && a.state === 'Stunned') a.go('idle', 0.2);

    if (p.retrieving && a.state === 'idle') a.go('Telekinesis', 0.1);
    else if (!p.retrieving && a.state === 'Telekinesis') a.go('idle', 0.1);

    if (p.falling && a.state !== 'DeathFall') {
      this.fallT = 0;
      a.go('DeathFall');
    } else if (!p.falling && a.state === 'DeathFall') a.go('idle', 0.05);
  }

  /** `from` = direction the blow travels, in arena axes. */
  die(kind: CharacterDeath, from: { x: number; y: number } | null, facing: number, mapTurn: number): void {
    if (this.dead) return;
    const { doc } = this.pack;
    this.dead = true;
    this.faceT = 0;
    this.setDiscs(0);
    if (kind === 'gone') {
      this.body.visible = false;
      this.shadow.visible = false;
      return;
    }
    if (kind === 'burnt') {
      this.setBurnt(true);
      const a = from ? Math.atan2(from.y, from.x) - mapTurn : Math.random() * 2 * Math.PI;
      this.loseHat(new THREE.Vector2(Math.cos(a), Math.sin(a)));
      this.anim.go('DeathBurnt');
      return;
    }
    if (kind === 'squished') {
      this.loseHat(null);
      for (const i of doc.squishable) this.nodes[i].visible = false;
      this.nodes[doc.squished].visible = true;
      const m = this.meshOf.get(doc.nodes.findIndex((n) => n.parent === doc.squished && n.name === 'Squished'));
      const mat = m && (Array.isArray(m.material) ? m.material[0] : m.material);
      if (mat) ((mat as THREE.ShaderMaterial).uniforms.color.value as THREE.Vector4).set(...doc.color, 1);
      this.shadow.visible = false;
      this.squishT = 0;
      return;
    }
    this.anim.go('DeathSliced');
    for (const i of doc.normal) this.nodes[i].visible = false;
    for (const i of doc.sliced) this.nodes[i].visible = true;
    const wreck = this.nodes[doc.nodes.findIndex((n) => n.name === 'CoffeeCup_Death')];
    if (wreck) wreck.visible = true;
    for (let i = 0; i < doc.nodes.length; i++) if (doc.nodes[i].name.endsWith('LiquidSurface')) this.nodes[i].visible = true;

    const world = facing - mapTurn; // Unity's world angle
    let dir = from ? new THREE.Vector2(from.x, from.y) : new THREE.Vector2(-Math.cos(facing), -Math.sin(facing));
    if (dir.lengthSq() < 1e-6) dir.set(-Math.cos(facing), -Math.sin(facing));
    dir.normalize().rotateAround(new THREE.Vector2(), -mapTurn);
    // Avocado: the stone always pops out of its front (deathSlice.Slice(actor.transform.up))
    if (doc.name === 'avocado') dir = new THREE.Vector2(Math.cos(world), Math.sin(world));
    this.mirror.updateMatrixWorld(true);
    this.loseHat(dir.clone());
    const swing = Math.random() < 0.5 ? 5 : -5;
    this.flying.forEach((fl, i) => {
      const main = doc.nodes[fl.def.node].name === 'DeathSlice';
      const d = dir.clone();
      const turn = (deg: number) => d.rotateAround(new THREE.Vector2(), (deg * Math.PI) / 180);
      if (doc.slice_vectors.length) {
        // CharacterCoffee: each piece has its own direction, relative to the body
        const [sx, sy] = doc.slice_vectors[main ? 0 : Math.min(i + 1, doc.slice_vectors.length - 1)];
        d.set(sx, sy).rotateAround(new THREE.Vector2(), world - Math.PI);
        if (!main) turn(Math.random() * 30 - 15);
      } else if (!main) turn(swing * (i + 1));
      this.launch(fl, d.normalize());
    });
  }

  /** DeathSlice.Slice + Debris3D.ApplyForce. */
  private launch(fl: Flying, d: THREE.Vector2): void {
    fl.home.add(fl.node);
    fl.rest.decompose(fl.node.position, fl.node.quaternion, fl.node.scale);
    fl.debrisRest.decompose(fl.debris.position, fl.debris.quaternion, fl.debris.scale);
    this.mirror.updateMatrixWorld(true);
    this.mirror.attach(fl.node); // keeps its place; from here on it moves in Unity's world axes
    fl.node.visible = true;
    fl.v.copy(d).multiplyScalar(fl.def.speed);
    fl.vz = -fl.def.speedZ;
    fl.axis.set(d.y, -d.x, 0).normalize();
    fl.spin = fl.def.spinSpeedStart;
    fl.ready = fl.bounced = fl.landed = false;
    fl.bounces = fl.age = 0;
  }

  /** Debris3D.Update. Floors and water under the pieces are left out: they always land. */
  private fly(fl: Flying, dt: number): void {
    if (!fl.node.visible) return;
    const { def } = fl;
    const damp = Math.max(0, 1 - def.drag * dt);
    fl.v.multiplyScalar(damp);
    fl.node.position.x += fl.v.x * dt;
    fl.node.position.y += fl.v.y * dt;
    const inMirror = () => this.tmp.setFromMatrixPosition(this.m4.copy(this.mirror.matrixWorld).invert().multiply(fl.debris.matrixWorld));
    fl.node.updateMatrixWorld(true);
    const z = inMirror().z;
    if (!fl.landed) {
      if (z > def.floorThreshold) {
        if (!fl.ready) fl.ready = true;
        if (!fl.bounced) {
          fl.bounced = true;
          fl.vz = -fl.vz * def.bounciness;
          fl.bounces++;
        }
      } else {
        fl.vz += 9.82 * def.gravityMod * dt;
        fl.bounced = false;
      }
      fl.vz *= damp;
      fl.node.position.z += fl.vz * dt;
      if ((Math.abs(z - def.floorThreshold) < 0.2 || fl.v.length() < 0.1) && Math.abs(fl.vz) < 1) {
        fl.vz = 0;
        fl.landed = true;
      }
    } else fl.age += dt;
    if (fl.bounces > 0) fl.spin = def.spinSpeedBounce * Math.hypot(fl.v.x, fl.v.y, fl.vz);
    if (Math.abs(fl.spin) > 15) {
      // RotateAround its own centre, about an axis fixed in the world
      const turn = new THREE.Quaternion().setFromAxisAngle(fl.axis, (fl.spin * dt * Math.PI) / 180);
      const parent = new THREE.Quaternion().copy(fl.node.quaternion);
      if (fl.debris !== fl.node) fl.debris.quaternion.premultiply(parent.clone().invert().multiply(turn).multiply(parent));
      else fl.node.quaternion.premultiply(turn);
    }
    if (def.lifetimeDuration > 0 && fl.age > def.lifetimeDuration) {
      const k = Math.max(0, 1 - (fl.age - def.lifetimeDuration) / def.vanishDuration);
      fl.debris.scale.setScalar(Math.max(1e-3, 1 - Math.pow(1 - k, 3)));
      if (k <= 0) fl.node.visible = false;
    }
  }

  private setDiscs(n: number): void {
    const [r, l] = this.pack.doc.discs;
    if (this.nodes[r]) this.nodes[r].visible = n >= 1;
    if (this.nodes[l]) this.nodes[l].visible = n >= 2;
  }

  update(p: PlayerSnapshot, f: CharacterFrame): void {
    const { doc } = this.pack;
    if (!this.dead) {
      this.drive(p, f);
      this.setDiscs(Math.min(2, p.boomerangs_held));
    }
    this.look(p, f);
    this.anim.update(f.dt);
    this.anim.apply();
    if (p.falling) this.fallT += f.dt;

    // viewer = (arena x, height, -arena y), arena = Unity turned by the map
    const c = Math.cos(f.mapTurn) / PD;
    const s = Math.sin(f.mapTurn) / PD;
    this.mirror.matrixAutoUpdate = false;
    this.mirror.matrix.set(c, -s, 0, 0, 0, 0, -1 / PD, 0, -s, -c, 0, 0, 0, 0, 0, 1);
    this.mirror.matrixWorldNeedsUpdate = true;

    // Actor.TiltActorTowardsCamera: it leans back 25 degrees so the camera sees its face; the dead lie down
    if (this.dead) this.tilt = this.squishT >= 0 ? 0 : Math.max(0, this.tilt - f.dt);
    const angle = p.falling && !this.dead ? -Math.PI / 2 : p.facing - f.mapTurn; // falling: RotateSnapTo((0, -1))
    const o = doc.offset;
    this.body.position.set(o[0] * this.tilt, o[1] * this.tilt, o[2] * this.tilt);
    if (p.falling && f.cliff) {
      const k = Math.max(0, this.fallT - 0.35) * 7 * BODY_SCALE;
      this.body.position.x += Math.cos(angle) * 0.25 * k;
      this.body.position.y += Math.sin(angle) * 0.25 * k;
      this.body.position.z += k;
    }
    const lean = new THREE.Quaternion().setFromAxisAngle(this.tmp.set(1, 0, 0), (25 * this.tilt * Math.PI) / 180);
    this.body.quaternion.setFromAxisAngle(this.tmp.set(0, 0, 1), angle - Math.PI).premultiply(lean);
    this.body.scale.setScalar(BODY_SCALE);
    // Actor.Update: gone after a fifth of a second (Easing.ExpoIn), back at full size
    const sunk = p.manhole?.[0] === 1 ? Math.min(1, 1024 ** (p.manhole[1] * 5 - 1)) : 0;
    if (sunk) this.body.scale.set(BODY_SCALE * Math.max(1e-3, 1 - sunk), BODY_SCALE * Math.max(1e-3, 1 - sunk), BODY_SCALE);

    if (this.squishT >= 0) {
      const k = Math.min(1, (this.squishT += f.dt) / 0.25) - 1; // DOScale(0.8, 0.25), OutBack
      this.nodes[doc.squished].scale.setScalar(Math.max(1e-3, 0.8 * (k * k * (2.70158 * k + 1.70158) + 1)));
    }

    this.root.updateMatrixWorld(true);
    for (const fl of this.flying) this.fly(fl, f.dt);
    if (this.dead && this.hat?.fly) this.fly(this.hat.fly, f.dt);

    // Shadow: shrinks as the hips rise, slides under a body lying down
    const hip = this.tmp.setFromMatrixPosition(this.m4.copy(this.mirror.matrixWorld).invert().multiply(this.nodes[doc.hip].matrixWorld));
    const so = doc.shadow_offset;
    if (p.falling) {
      this.shadow.scale.multiplyScalar(Math.max(0, 1 - f.dt * 5));
    } else {
      const lift = Math.min(1, Math.max(0, (-hip.z - HIP_REST) / 8));
      const pour = this.dead && doc.name === 'coffee';
      this.shadow.scale.setScalar(Math.max(1e-3, pour ? 0 : (1 - sunk) * 1.5 * (1 - lift) * doc.shadow_scale * BODY_SCALE));
    }
    const at = this.dead ? 0.8 : 0;
    this.shadow.position.set(hip.x * at + (o[0] + so[0]) * this.tilt, hip.y * at + (o[1] + so[1]) * this.tilt, -0.03);
    if (this.dead) this.root.updateMatrixWorld(true); // its pieces moved after the pass above
    else this.shadow.updateWorldMatrix(false, false);
    if (p.falling !== this.under) {
      this.under = !!p.falling;
      this.root.traverse((n) => (this.under ? n.layers.enable(UNDER_WATER) : n.layers.disable(UNDER_WATER)));
    }
  }
  private under = false;

  // ------------------------------------------------------------------------------- on a screen (CharacterMode.UI)

  /** Stands on a screen seen by a camera without perspective: 1 = 1 unit of the character, y up, z towards the viewer. */
  onScreen(): void {
    for (const m of this.meshOf.values()) for (const c of m.children) if (this.silhouettes.includes((c as THREE.Mesh).material as THREE.ShaderMaterial)) c.visible = false;
    this.setDiscs(0);
    this.mirror.matrixAutoUpdate = false;
    this.mirror.matrix.makeScale(1, 1, -1);
    this.body.position.set(0, 0, 0);
    // Quaternion.Euler(80, 0, 90): Unity turns about z, then x
    this.body.quaternion.setFromAxisAngle(new THREE.Vector3(1, 0, 0), (80 * Math.PI) / 180)
      .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI / 2));
    this.body.scale.setScalar(1);
    this.body.add(this.shadow);
    this.shadow.material = new THREE.ShaderMaterial({ // the multiplying one needs ground beneath it
      uniforms: { map: { value: texture(this.pack.doc.materials[this.pack.doc.shared.ShadowCircle]?.tex._MainTex) } },
      vertexShader: 'varying vec2 v; void main() { v = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
      fragmentShader: 'uniform sampler2D map; varying vec2 v; void main() { vec4 t = texture2D(map, v); gl_FragColor = vec4(0.0, 0.0, 0.0, (1.0 - t.r) * t.a); }',
      transparent: true, depthWrite: false, side: THREE.DoubleSide,
    });
    this.anim.time = Math.random() * 0.99;
  }
  private mood: 'content' | 'happy' | 'sad' = 'content';

  feel(mood: 'content' | 'happy' | 'sad', hero = false): void {
    this.mood = mood;
    this.faceT = 0;
    if (hero) this.anim.go('Hero', 0.1);
  }

  /** UILobbyPlayer, once its player is ready. */
  wave(): void {
    this.feel('happy');
    this.anim.go('Wave', 0.1);
    window.setTimeout(() => this.mood === 'happy' && this.feel('content'), 1500);
  }

  updateOnScreen(dt: number): void {
    const blink = (this.faceT -= dt) <= 0 && this.mood !== 'happy' && this.faceNow === FACE[this.mood] && Math.random() < 1 - Math.pow(1 - 0.002, dt * 60);
    if (blink) this.faceT = 0.07 + Math.random() * 0.03;
    if (blink || this.faceT <= 0) this.setFace(blink ? (this.mood === 'sad' ? FACE.blinkSad : this.pack.doc.faces.blinkFace) : FACE[this.mood]);
    this.anim.update(dt);
    this.anim.apply();
    const { shadow_offset: so, shadow_scale } = this.pack.doc;
    this.shadow.scale.setScalar(1.5 * shadow_scale);
    this.shadow.position.set(so[0], so[1], -0.03);
    this.root.updateMatrixWorld(true);
  }

  /** Footsteps taken since the last call. */
  takeSteps(): number {
    const n = this.anim.steps;
    this.anim.steps = 0;
    return n;
  }

  /** -1 left hand, 1 right hand: which swing the last attack was. */
  get swing(): 1 | -1 {
    return this.leftNext ? -1 : 1;
  }

  setVisible(on: boolean): void {
    this.root.visible = on;
  }

  dispose(): void {
    this.root.removeFromParent();
    this.root.traverse((n) => (n as THREE.Mesh).geometry?.dispose());
    for (const m of [...(this.hat?.mats ?? []), ...this.materials, ...this.skinned, ...this.discMats, ...this.silhouettes]) letGo(m);
    this.face?.dispose();
    (this.shadow.material as THREE.Material).dispose();
  }
}
