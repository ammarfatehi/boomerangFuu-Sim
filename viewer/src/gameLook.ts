import * as THREE from 'three';
import { picture } from './picture';
import { letGo } from './keepPrograms';
import type { ArenaData, ArenaShape } from './types';
import { getShapeCenterAndSize } from './meshes3d';
import { SWAY_VERT, Sways, type SwayData } from './sway';

/**
 * Draws a map with the real game's own meshes and materials.
 *
 * `scripts/extract/visuals.py` reads them from this machine's copy of the game into ~/.bfu/visuals, which the
 * playtest server serves at /visuals/. They are the game's artwork and never part of this repo; without them
 * `loadGameLook` returns null and the viewer keeps its own drawings (meshes3d.ts).
 *
 * The game draws maps in gamma space with unlit shaders ("UU/Unlit/..."). Their formula, read from the compiled
 * shaders: (texture * _Color * grain + _AddColor) * vertex colour * saturate(min(shadow, N.L) + _ShadowColor).
 */

interface TexRef { file?: string; wrap?: [number, number]; filter?: number; st: [number, number, number, number] }
interface PackMaterial {
  name: string;
  shader: string;
  colors: Record<string, [number, number, number, number]>;
  floats: Record<string, number>;
  tex: Record<string, TexRef>;
  queue: number;
}
interface PackGroup {
  mat: number; chain: number[]; part: string; sprite: number; cast: number; recv: number; order: number;
  verts: number; tris: number; at: number; scroll?: number[]; sway?: number;
}
/** Debris3D's numbers, in Unity units. */
interface Fly {
  speed: number; speedZ: number; gravityMod: number; bounciness: number; floorThreshold: number; speedLimit: number; drag: number;
  spinSpeedStart: number; spinSpeedBounce: number; lifetimeDuration: number; vanishDuration: number;
}
interface Mover { kind: string; cls: string; name: string; at: [number, number, number]; axes: number[]; fly?: Fly; fx?: string; spin?: Spin; wobble?: Wobble; roll?: Roll; swing?: Swing }
/** AutoRotate (degrees a second), WobbleGround (degrees about each of its own axes) and MovingFloorRollingPin. */
interface Spin { axis: Vec3; speed: number }
/** A gong's clip: degrees about `axis`, 60 a second; `from` and `up` are the place and facing of what gets struck. */
interface Swing { axis: Vec3; deg: number[]; from: Vec3; up: Vec3 }
interface Wobble { size: Vec3; speed: number }
interface Roll { axis: Vec3; right: Vec3; factor: number; floor: Vec3 }
type Vec3 = [number, number, number]
/** What stands where, for the pieces that fly about (arena coordinates). */
export interface Ground { floor(x: number, y: number): boolean; wall(x: number, y: number): boolean; fell(x: number, y: number): void }
interface Common { boundary?: { mat: PackMaterial; width: number } }
interface PackLight { dir: [number, number, number]; color: [number, number, number]; shadow: number }
interface Pack {
  version: number;
  sun: (PackLight & { strength: number }) | null;
  lights: PackLight[];
  level_colors: Record<string, [number, number, number]>;
  hide_bounds?: boolean;
  fog: { on: boolean; color: [number, number, number] | null };
  to_viewer: number[];
  materials: PackMaterial[];
  movers: Mover[];
  sways?: SwayData[];
  parts: { chain: number[]; part: string; turn: number; at: [number, number, number]; axes: number[] }[];
  groups: PackGroup[];
}

THREE.Cache.enabled = true; // maps share many pictures; reloading the page still fetches them anew
let busy = false;
THREE.DefaultLoadingManager.onStart = () => { busy = true; };
THREE.DefaultLoadingManager.onLoad = () => { busy = false; };
/** Are any pictures still on their way? */
export const texturesLoading = (): boolean => busy;

/** Movers that are nothing in the arena: each has a pivot of its own. */
const OWN = new Set(['chunk', 'spin', 'wobble', 'roll', 'swing']);

export interface GameLook {
  group: THREE.Group;
  background: THREE.Color;
  sunDir: THREE.Vector3;
  /** Drifting water edges and portals. */
  /** Plants and poles that lean when something hits them: tell it every frame of the match. */
  sways: Sways | null;
  animate(dt: number, floors?: readonly { vx?: number; vy?: number }[]): void;
  /** Teleportal.Flash on the portal at this place: half a second in the user's colour. */
  flashPortal(x: number, z: number, color: readonly number[]): void;
  /**
   * DestructableObstacle.TakeDamage: the prop's planks or shards fly off, away from its middle and along `push`
   * (arena x, y). Returns the name of the particle effect that goes with it, '' for none.
   */
  smash(propId: string, push: [number, number], ground: Ground): string;
  /** Puts a prop's pieces back (new round). */
  mend(propId: string): void;
  /** For gameFx.ts: Unity's coordinates to ours, and the map's own colours. */
  toViewer: THREE.Matrix4;
  colors: Record<string, readonly number[]>;
  /** The lights that reach characters, the one that casts shadows first. */
  lights: PackLight[];
  propMeshes: Map<string, THREE.Object3D>;
  movingWallMeshes: Map<number, THREE.Object3D>;
  switchMeshes: THREE.Object3D[];
  rotatorPivots: THREE.Object3D[];
  /** arena.turntables: at rotation 0 they stand as in the game's scene, whatever pose the arena stores. */
  turnPivots: THREE.Object3D[];
  floorPivots: THREE.Object3D[];
  tilePivots: THREE.Object3D[];
  /** arena.trap_floors, path_movers, sink_floors and manholes, in their order. */
  trapPivots: THREE.Object3D[];
  pathPivots: THREE.Object3D[];
  sinkPivots: THREE.Object3D[];
  manholePivots: THREE.Object3D[];
  /** FallingFloor / TrapFloor: how much of its `_FlashColor` the tile shows, 0 to 0.5. */
  flashTile(kind: 'tile' | 'trap', i: number, amount: number): void;
  /** Water surfaces: they need the depth of what lies under them (see `drawDepth`). */
  water: THREE.Mesh[];
  /** Switch.cs: lever angle and glow. `color` = whoever hit it, needed when `on` turns true. */
  poseSwitch(i: number, on: boolean, t: number, color?: { r: number; g: number; b: number }): void;
  /**
   * LevelBoundaryLine: the dashed line around the play area. `rect` = [min_x, min_y, max_x, max_y] while it
   * shrinks (sudden death), else null; `alert` 0 = nobody near it, 1 = someone near, 2 = someone outside.
   */
  poseBoundary(rect: number[] | null, alert: 0 | 1 | 2, dt: number): void;
  /**
   * Renders the depth of what lies under water (things on `UNDER_WATER`) for the water shader; call before the main
   * render. False: there is no water and nothing was done. `by`: does the drawing, if not all of that layer is wanted.
   */
  drawDepth(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.PerspectiveCamera, by?: () => void): boolean;
  dispose(): void;
}

interface Lever {
  pivot: THREE.Object3D; axis: THREE.Vector3; turn: number; mats: THREE.ShaderMaterial[]; rest: THREE.Vector4[];
  on: boolean; t0: number; color: THREE.Vector4;
}
const WU = 1.7556; // Unity units per player diameter
/**
 * The same material for another use (skinned, or for drawing depth). three.js picks a material's program anew each time
 * its use changes, several times a frame if two uses share one. The settings stay shared.
 */
export function twin(m: THREE.ShaderMaterial): THREE.ShaderMaterial {
  const t = m.clone();
  t.uniforms = m.uniforms;
  return t;
}
/** Layer of all that reaches below the water: nothing else can be seen through it, so only this is drawn twice. */
export const UNDER_WATER = 1;
const LEVER_ON: [number, number][] = [[0, 15], [0.0833, -73.53], [0.1667, -58.6], [0.25, -65]];

function curve(keys: [number, number][], t: number): number {
  for (let i = 1; i < keys.length; i++) {
    const [[t0, a], [t1, b]] = [keys[i - 1], keys[i]];
    if (t < t1) return THREE.MathUtils.lerp(a, b, THREE.MathUtils.smoothstep(t, t0, t1));
  }
  return keys[keys.length - 1][1];
}

const AMBIENT = 0.77; // Level.SetAmbientLight

const packs = new Map<string, Promise<{ pack: Pack; bin: ArrayBuffer } | null>>();

function fetchPack(id: string): Promise<{ pack: Pack; bin: ArrayBuffer } | null> {
  let p = packs.get(id);
  if (!p) {
    p = (async () => {
      try {
        const [j, b] = await Promise.all([fetch(`/visuals/${id}.json`), fetch(`/visuals/${id}.dat`)]);
        // a server without this route answers with its index page
        if (!j.ok || !b.ok || !(j.headers.get('content-type') ?? '').includes('json')) return null;
        const pack = (await j.json()) as Pack;
        const bin = await b.arrayBuffer();
        const need = Math.max(0, ...pack.groups.map((g) => g.at + g.verts * 28 + g.tris * 12));
        if (pack.version !== 1 || bin.byteLength < need) {
          console.warn(`visuals for ${id}: version ${pack.version}, ${bin.byteLength} of ${need} bytes; using the plain look`);
          return null;
        }
        return { pack, bin };
      } catch {
        return null;
      }
    })();
    packs.set(id, p);
  }
  return p;
}

let commonPack: Promise<Common> | null = null;
const fetchCommon = (): Promise<Common> =>
  (commonPack ??= fetch('/visuals/common.json').then((r) => (r.ok ? (r.json() as Promise<Common>) : {})).catch(() => ({})));

/**
 * The game's vignette (post-processing stack v1 "classic", settings of GameScene's profile): it darkens in linear
 * light, so on the gamma picture it is a multiply by v^(1/2.2).
 */
function vignette(): THREE.Mesh {
  const mat = new THREE.ShaderMaterial({
    vertexShader: 'varying vec2 q; void main() { q = uv - 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }',
    fragmentShader: `varying vec2 q; void main() {
      vec2 d = pow(abs(q) * 1.2, vec2(${((1 - 0.948) * 6 + 0.948).toFixed(4)}));
      gl_FragColor = vec4(vec3(pow(pow(clamp(1.0 - dot(d, d), 0.0, 1.0), 1.06), 1.0 / 2.2)), 1.0);
    }`,
    depthTest: false, depthWrite: false, transparent: true,
    blending: THREE.CustomBlending, blendSrc: THREE.ZeroFactor, blendDst: THREE.SrcColorFactor,
    blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor,
  });
  const m = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat);
  m.frustumCulled = false;
  m.renderOrder = 1e6;
  return m;
}

/** Dashed rectangle: a strip of quads along the four sides, u running with the length (world units). */
function boundaryGeometry(r: number[], width: number, geo: THREE.BufferGeometry): void {
  const PD = 1.7556;
  const inset = 0.33 / PD;
  const [x0, y0, x1, y1] = [r[0] + inset, r[1] + inset, r[2] - inset, r[3] - inset];
  const c = [[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]];
  const w = width / PD / 2;
  const pos: number[] = [];
  const uv: number[] = [];
  let run = 0;
  for (let i = 0; i < 4; i++) {
    const [[ax, ay], [bx, by]] = [c[i], c[i + 1]];
    const len = Math.hypot(bx - ax, by - ay);
    const [tx, ty] = [(bx - ax) / len, (by - ay) / len];
    const v = (x: number, y: number, s: number, u: number): void => {
      pos.push(x - ty * w * s, 0.2 / PD, -(y + tx * w * s));
      uv.push(u, s * 0.5 + 0.5);
    };
    const end = run + len * PD;
    v(ax, ay, -1, run); v(bx, by, -1, end); v(bx, by, 1, end);
    v(ax, ay, -1, run); v(bx, by, 1, end); v(ax, ay, 1, run);
    run = end;
  }
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
}

/**
 * Unity's ambient light: a flat grey (Level.SetAmbientLight) plus every light but the brightest, as spherical
 * harmonics. They are summed in linear light and the sum is turned back into the game's gamma values.
 */
export const AMBIENT_GLSL = /* glsl */ `
vec3 toLinear(vec3 c) { return c * (c * (c * 0.305306011 + 0.682171111) + 0.012522878); }
vec3 ambient(vec3 n) {
  vec3 l = toLinear(vec3(${AMBIENT}));
  for (int i = 1; i < 4; i++) {
    float c = dot(n, -litDir[i]);
    l += toLinear(litCol[i]) * (0.25 + 0.5 * c + 0.15625 * (3.0 * c * c - 1.0)) * 0.941176;
  }
  return max(1.055 * pow(max(l, vec3(0.0)), vec3(0.416667)) - 0.055, vec3(0.0));
}`;

const VERT = /* glsl */ `
#include <common>
#include <shadowmap_pars_vertex>
attribute vec4 vcol;
${SWAY_VERT}
uniform vec4 mainST;
uniform mat4 toUnity;
varying vec2 vUv0;
varying vec4 vCol;
varying vec3 vUnity;
varying vec3 vN;
varying vec4 vClip;
varying vec3 vWorld;
void main() {
  vUv0 = uv * mainST.xy + mainST.zw;
  vCol = vcol;
  vec3 at = position;
  vec3 objectNormal = normal;
  #ifdef SWAY
  at = swayed(at);
  if (sway > 0.5) objectNormal = leaning(objectNormal);
  #endif
  vec4 worldPosition = modelMatrix * vec4(at, 1.0);
  vUnity = (toUnity * worldPosition).xyz;
  vWorld = worldPosition.xyz;
  vec3 transformedNormal = normalMatrix * objectNormal;
  vN = normalize(mat3(modelMatrix) * objectNormal);
  gl_Position = projectionMatrix * viewMatrix * worldPosition;
  vClip = gl_Position;
  #include <shadowmap_vertex>
}`;

const FRAG = /* glsl */ `
#include <common>
#include <packing>
#include <lights_pars_begin>
#include <shadowmap_pars_fragment>
#include <shadowmask_pars_fragment>
uniform sampler2D mainTex;
uniform sampler2D grainTex;
uniform sampler2D tileTex;
uniform sampler2D rampTex;
uniform sampler2D noiseTex;
uniform sampler2D depthTex;
uniform vec4 grainST;
uniform vec4 tileST;
uniform vec4 color;
uniform vec4 shadowColor;
uniform vec4 addColor;
uniform vec4 illumColor;
uniform vec4 flashColor;
uniform vec3 fogCol;
uniform vec2 fogDepth;
uniform float cutoff;
uniform float rampBias;
uniform vec3 toSun;
uniform vec3 shallow;
uniform vec3 deep;
uniform vec3 vignette;
uniform vec4 waterK; // depth offset, shallow depth, vignette size, vignette intensity
uniform vec2 nearFar;
uniform float unitsPerPd;
uniform vec3 litDir[4];
uniform vec3 litCol[4];
varying vec2 vUv0;
varying vec4 vCol;
varying vec3 vUnity;
varying vec3 vN;
varying vec4 vClip;
varying vec3 vWorld;
uniform vec3 skyCol;

float viewDepth(float d) {
  float z = d * 2.0 - 1.0;
  return 2.0 * nearFar.x * nearFar.y / (nearFar.y + nearFar.x - z * (nearFar.y - nearFar.x));
}

// Only the brightest light is worked out per pixel; Unity folds the others into the ambient light as
// second order spherical harmonics (Quality Settings: one pixel light)
${AMBIENT_GLSL}
vec3 lit(vec3 n, float shadow) {
  return ambient(n) + litCol[0] * max(dot(n, -litDir[0]), 0.0) * shadow;
}

void main() {
  float shadow = getShadowMask();
  float ndl = max(dot(normalize(vN), toSun), 0.0);
  float att = min(shadow, ndl);
  vec4 t = texture2D(mainTex, vUv0);
  vec3 col;
  float a = 1.0;
#if KIND == 1 // UU/Unlit/No_Overlay
  col = t.rgb * color.rgb * vCol.rgb;
#elif KIND == 2 // sprites and particles with blending
  col = t.rgb * color.rgb * vCol.rgb;
  a = t.a * color.a * vCol.a;
  #ifdef PREMULTIPLY
  col *= vCol.a;
  #endif
#elif KIND == 3 // FX/Water_DepthVignette
  float w = vClip.w;
  float d = viewDepth(texture2D(depthTex, vClip.xy / w * 0.5 + 0.5).x);
  float k = clamp((abs(d - w) * unitsPerPd - waterK.x) * waterK.y, 0.0, 1.0);
  k = k * k * (3.0 - 2.0 * k);
  vec2 q = (vUv0 * 2.0 - 1.0) * waterK.z;
  float v = min(pow(dot(q, q), waterK.w), 1.0);
  col = mix(shallow, deep, k) * mix(vec3(1.0), vignette, v) * 0.779084 * lit(normalize(vN), shadow);
  // Standard surface with smoothness 0: a broad glint of the sun, plus the sky it mirrors
  vec3 n = normalize(vN), l = -litDir[0], e = normalize(cameraPosition - vWorld);
  float nl = max(dot(n, l), 0.0), lh = max(dot(l, normalize(l + e)), 0.0);
  float f = 0.220916 + 0.779084 * pow(1.0 - lh, 5.0);
  col += sqrt(0.5 / (abs(dot(n, e)) + nl + 1e-5)) * nl * f * litCol[0] * shadow + skyCol;
#elif KIND == 4 // Standard and other lit materials
  a = t.a * color.a;
  #ifdef CUTOUT
  if (a < cutoff) discard;
  #endif
  col = t.rgb * color.rgb * lit(normalize(vN), shadow);
#else
  vec3 base = t.rgb * color.rgb;
  #ifdef CUTOUT
    #ifdef VCOL_ALPHA
  if (t.a * color.a * vCol.a < cutoff) discard;
    #else
  if (t.a * color.a < cutoff) discard;
    #endif
  #endif
  #ifdef GRAIN
  base *= texture2D(grainTex, vUnity.yx * grainST.xy + grainST.zw).rgb;
  #endif
  #ifdef TOPMAPPED
  vec4 m = texture2D(tileTex, vUnity.yx * tileST.xy + tileST.zw);
  base = mix(m.rgb, t.rgb, t.a) * color.rgb;
  #endif
  base += addColor.rgb;
  #ifdef WORLDMAPPED
  t = texture2D(mainTex, vUnity.yx * tileST.xy + tileST.zw);
  base = mix(vCol.rgb, t.rgb * vCol.rgb, vCol.a);
    #ifdef FADE
  base = mix(base, color.rgb, color.a);
  att = clamp(shadow * ndl, 0.0, 1.0);
    #else
  base *= color.rgb;
    #endif
  #else
  base *= vCol.rgb;
  #endif
  #ifdef UNSHADED
  col = base;
  #else
    #ifdef RAMP
  att = texture2D(rampTex, vec2(min(shadow, ndl - rampBias), 0.5)).r;
    #endif
  col = base * clamp(vec3(att) + shadowColor.rgb, 0.0, 1.0);
  #endif
  #ifdef SELFILLUM
  col = mix(col, illumColor.rgb, t.a * illumColor.a);
  #endif
  #ifdef TOPMAPPED
  col += flashColor.rgb * flashColor.a;
  #endif
  #ifdef HEIGHTFOG
  float fk = clamp((texture2D(noiseTex, (vClip.xy + vClip.w) * 0.5 * unitsPerPd).r * 0.25 + vUnity.z - fogDepth.x) / (fogDepth.y - fogDepth.x), 0.0, 1.0);
    #ifdef FOG_PLAIN
  col = mix(col, fogCol, fk);
    #else
  col = mix(col, pow(fogCol, vec3(1.0 - (vClip.y / vClip.w * 0.5 + 0.5))), fk);
    #endif
  #endif
#endif
  gl_FragColor = vec4(col, a);
}`;

const WHITE = (() => {
  const t = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
  t.needsUpdate = true;
  return t;
})();

/** Unity shader -> our shader kind and switches. */
function recipe(name: string): { kind: number; defs: string[]; blend?: 'alpha' | 'add' | 'premul'; cut?: boolean } {
  const n = name.replace(/^(UU|Toon)\/(Unlit|Toon)\//, '');
  const ramp = /^(Toon|UU\/Toon)\//.test(name) ? ['RAMP'] : [];
  switch (name) {
    case 'UU/Unlit/No_Overlay': return { kind: 1, defs: [] };
    // foam and lily pads: in the transparent queue, where Unity has no shadows
    case 'UU/Unlit/Alpha/Cutout': return { kind: 0, defs: ['CUTOUT', 'VCOL_ALPHA', 'UNSHADED'], cut: true };
    case 'PK/AmplifyWater':
    case 'FX/Water_DepthVignette': return { kind: 3, defs: [] };
    case 'Unlit/Transparent Cutout': return { kind: 0, defs: ['CUTOUT', 'UNSHADED'], cut: true };
    case 'Sprites/Default':
    case 'PK/SpritesDiffuseWave':
    case 'UU/Unlit/Alpha/Blend':
    case 'Mobile/Particles/Alpha Blended':
    case 'Legacy Shaders/Particles/Alpha Blended': return { kind: 2, defs: [], blend: 'alpha' };
    case 'UU/Unlit/Alpha/Add':
    case 'Legacy Shaders/Particles/Additive': return { kind: 2, defs: ['PREMULTIPLY'], blend: 'add' };
    case 'UU/Unlit/Alpha/BlendAdd': return { kind: 2, defs: ['PREMULTIPLY'], blend: 'premul' };
  }
  if (/Shadow_Heightfog/.test(n)) return { kind: 0, defs: ['HEIGHTFOG', ...(/No_Overlay/.test(n) ? ['FOG_PLAIN'] : [])] };
  if (/Shadow_Grain_SelfIllum/.test(n)) return { kind: 0, defs: ['GRAIN', 'SELFILLUM'] };
  if (/Shadow_Grain/.test(n)) return { kind: 0, defs: ['GRAIN', ...ramp] };
  if (/TopMapped/.test(n)) return { kind: 0, defs: ['TOPMAPPED'] };
  if (/WorldMapped_Fade/.test(n)) return { kind: 0, defs: ['WORLDMAPPED', 'FADE'] };
  if (/WorldMapped/.test(n)) return { kind: 0, defs: ['WORLDMAPPED'] };
  if (/Cutout|Shadow_Receiver/.test(n)) return { kind: 0, defs: ['CUTOUT', ...ramp], cut: true };
  if (/^(UU|Toon)\//.test(name)) return { kind: 0, defs: ramp };
  return { kind: 4, defs: [] };
}

const WRAPS = [THREE.RepeatWrapping, THREE.ClampToEdgeWrapping, THREE.MirroredRepeatWrapping, THREE.ClampToEdgeWrapping] as const;

/** Index of the arena entry nearest to `at`, or -1. */
function nearest(spots: { x: number; y: number }[], at: [number, number, number], max: number): number {
  let best = -1;
  let bestD = max;
  spots.forEach((s, i) => {
    const d = Math.hypot(s.x - at[0], -s.y - at[2]);
    if (d < bestD) [best, bestD] = [i, d];
  });
  return best;
}

export async function loadGameLook(arena: ArenaData): Promise<GameLook | null> {
  const got = await fetchPack(arena.id);
  if (!got) return null;
  const { pack, bin } = got;
  const group = new THREE.Group();
  const owned: { dispose(): void }[] = [];
  const textures = new Map<string, THREE.Texture>();

  const texture = (ref: TexRef | undefined): THREE.Texture => {
    if (!ref?.file) return WHITE;
    const wrap = ref.wrap ?? [0, 0];
    const key = `${ref.file}:${wrap}`;
    let t = textures.get(key);
    if (!t) {
      t = picture(`/visuals/tex/${ref.file}`);
      t.colorSpace = THREE.NoColorSpace; // the game works on the raw values
      [t.wrapS, t.wrapT] = [WRAPS[wrap[0]] ?? THREE.RepeatWrapping, WRAPS[wrap[1]] ?? THREE.RepeatWrapping];
      if (ref.filter === 0) t.magFilter = THREE.NearestFilter;
      t.anisotropy = 4;
      textures.set(key, t);
      owned.push(t);
    }
    return t;
  };

  const m = pack.to_viewer;
  const toUnity = new THREE.Matrix4().set(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], 0, 0, 0, 1).invert();
  const fogColor = pack.level_colors.fogColor ?? pack.fog.color ?? [0.8, 0.9, 1];
  const sunDir = new THREE.Vector3(...(pack.sun?.dir ?? [-0.35, -0.88, 0.33]));
  const lights = [...pack.lights].sort((a, b) => b.shadow - a.shadow).slice(0, 4);
  const litDir = [0, 1, 2, 3].map((i) => new THREE.Vector3(...(lights[i]?.dir ?? [0, -1, 0])));
  const litCol = [0, 1, 2, 3].map((i) => new THREE.Vector3(...(lights[i]?.color ?? [0, 0, 0])));
  const depth = { value: null as THREE.Texture | null };
  const nearFar = { value: new THREE.Vector2(1, 100) };

  const v4 = (c: number[] | undefined, d: [number, number, number, number]) => new THREE.Vector4(...((c ?? d) as [number, number, number, number]));
  const materials = new Map<string, THREE.ShaderMaterial>();
  const isWater = (p: PackMaterial) => recipe(p.shader).kind === 3;
  const makeMaterial = (p: PackMaterial, sprite: boolean): THREE.ShaderMaterial => {
    const r = recipe(p.shader);
    const main = p.tex._MainTex;
    const c3 = (n: string) => new THREE.Vector3(...((p.colors[n] ?? [1, 1, 1]).slice(0, 3) as [number, number, number]));
    const f = p.floats;
    const mat = new THREE.ShaderMaterial({
      name: `${p.name} (${p.shader})`,
      defines: { KIND: r.kind, ...Object.fromEntries(r.defs.map((d) => [d, ''])) },
      uniforms: {
        ...THREE.UniformsUtils.clone(THREE.UniformsLib.lights),
        mainTex: { value: texture(main) },
        mainST: { value: v4(main?.st, [1, 1, 0, 0]) },
        grainTex: { value: texture(p.tex._GrainTex) },
        grainST: { value: v4(p.tex._GrainTex?.st, [1, 1, 0, 0]) },
        tileTex: { value: texture(p.tex._TileTex) },
        tileST: { value: v4((p.tex._TileTex ?? main)?.st, [1, 1, 0, 0]) },
        rampTex: { value: texture(p.tex._Ramp) },
        noiseTex: { value: texture(p.tex._NoiseTex) },
        depthTex: depth,
        color: { value: v4(p.colors._Color ?? p.colors._TintColor, [1, 1, 1, 1]) },
        shadowColor: { value: v4(p.colors._ShadowColor, [1, 1, 1, 1]) },
        addColor: { value: v4(p.colors._AddColor, [0, 0, 0, 0]) },
        illumColor: { value: v4(p.colors._IllumColor, [0, 0, 0, 0]) },
        flashColor: { value: new THREE.Vector4(0, 0, 0, 0) },
        fogCol: { value: new THREE.Vector3(...fogColor) },
        fogDepth: { value: new THREE.Vector2(f._FogMinDepth ?? 0, f._FogMaxDepth ?? 10) },
        cutoff: { value: f._Cutoff ?? 0.5 },
        rampBias: { value: f._RampBias ?? 0 },
        toSun: { value: sunDir.clone().negate() },
        shallow: { value: c3('_ShallowColor') },
        deep: { value: c3('_DeepColor') },
        vignette: { value: c3('_VignetteColor') },
        waterK: { value: new THREE.Vector4(f._DepthOffset ?? 0, f._ShallowDepth ?? 1, f._VignetteSize ?? 0, f._VignetteIntensity ?? 1) },
        nearFar,
        unitsPerPd: { value: 1.7556 },
        litDir: { value: litDir },
        litCol: { value: litCol },
        skyCol: { value: new THREE.Vector3(0.093, 0.095, 0.117) },
        toUnity: { value: toUnity },
      },
      vertexShader: VERT,
      fragmentShader: FRAG,
      lights: true,
      side: sprite || (f._Cull ?? f._CullMode ?? (r.cut ? 0 : 2)) === 0 ? THREE.DoubleSide : THREE.FrontSide,
    });
    if (r.blend) {
      mat.transparent = true;
      mat.depthWrite = false;
      if (r.blend === 'add') mat.blending = THREE.CustomBlending, (mat.blendSrc = THREE.OneFactor), (mat.blendDst = THREE.OneFactor);
      if (r.blend === 'premul') mat.blending = THREE.CustomBlending, (mat.blendSrc = THREE.OneFactor), (mat.blendDst = THREE.OneMinusSrcAlphaFactor);
    } else if (r.kind === 4 && (f._Mode === 2 || f._Mode === 3)) {
      mat.transparent = true;
      mat.depthWrite = false;
    } else if (r.kind === 4 && f._Mode === 1) {
      mat.defines.CUTOUT = '';
    }
    owned.push(mat);
    return mat;
  };
  const materialFor = (i: number, sprite: number, own = ''): THREE.ShaderMaterial => {
    const key = `${i}:${sprite}:${own}`;
    let mat = materials.get(key);
    if (!mat) materials.set(key, (mat = makeMaterial(pack.materials[i], !!sprite)));
    return mat;
  };

  // --- What moves: tie each of the pack's movers to the arena entry it is, by where it stands
  const center = (s: ArenaShape) => {
    const c = getShapeCenterAndSize(s);
    return { x: c.cx, y: c.cy };
  };
  const walls = arena.moving_walls ?? [];
  const spots: Record<string, { x: number; y: number }[]> = {
    wall: walls.map((w) => center(arena.solid_walls[w.wall_index])),
    rotator: (arena.rotators ?? []).map((r) => ({ x: r.cx, y: r.cy })),
    turn: arena.turntables ?? [],
    floor: arena.moving_floors ?? [],
    tile: arena.falling?.tiles ?? [],
    prop: arena.breakable_props.map((p) => center(p.shape)),
    switch: arena.switches ?? [],
    portal: (arena.teleportals ?? []).map((t, i) => {
      const [c, on] = [center(t.shape), arena.turntables?.find((q) => q.portals.includes(i))];
      if (!on) return c;
      const [dx, dy, a] = [c.x - on.x, c.y - on.y, THREE.MathUtils.degToRad(-on.angle_deg)];
      return { x: on.x + dx * Math.cos(a) - dy * Math.sin(a), y: on.y + dx * Math.sin(a) + dy * Math.cos(a) };
    }),
    trap: (arena.trap_floors ?? []).map((t) => center(arena.floor_shapes![t.floor])),
    sink: (arena.sink_floors ?? []).map((t) => center(arena.floor_shapes![t.floor])),
    manhole: arena.manholes ?? [],
    path: [],
    ...Object.fromEntries([...OWN].map((k) => [k, pack.movers.map((m) => ({ x: m.at[0], y: -m.at[2] }))])),
  };
  const reach: Record<string, number> = { wall: 2.5, rotator: 2, turn: 2, floor: 2, tile: 1.5, prop: 1.2, switch: 1.5, portal: 1.5, trap: 1.5, sink: 2, manhole: 1.5 };
  const taken = new Set<string>();
  /** From the pose a tram is drawn in to the pose its wall is stored in. */
  const pathTurn: number[] = [];
  /** A tram may be anywhere on its line when the round starts: the line it stands on, facing the same way. */
  const yawOf = (axes: number[]): number => Math.atan2(-axes[2], axes[0]);
  const onLine = (at: number[], axes: number[]): number => {
    let [best, score] = [-1, 3];
    (arena.path_movers ?? []).forEach((p, i) => {
      if (taken.has(`path:${i}`)) return;
      for (const [x, y, deg] of p.bull ? [[p.bull.x, p.bull.y, NaN]] : (p.path!.length > 2 ? p.path! : Array.from({ length: 65 }, (_, k) => p.path![0].map((v, j) => v + ((p.path![1][j] - v) * k) / 64)))) {
        const off = Number.isNaN(deg) ? 0 : 1 - Math.cos(yawOf(axes) - THREE.MathUtils.degToRad(deg));
        const d = Math.hypot(x - at[0], y + at[2]) + off * 4;
        if (d < score) [best, score] = [i, d];
      }
    });
    return best;
  };
  /** What each mover is in the arena, "wall:3", or null when it never moves there. */
  const bound = pack.movers.map((mv, self): string | null => {
    const find = (kind: string): string | null => {
      const free = (spots[kind] ?? []).map((s, i) => (taken.has(`${kind}:${i}`) ? { x: Infinity, y: Infinity } : s));
      const i = nearest(free, mv.at, reach[kind]);
      return i < 0 ? null : `${kind}:${i}`;
    };
    if (OWN.has(mv.kind)) return (mv.spin && find('turn')) || `${mv.kind}:${self}`;
    const hit = find(mv.kind);
    if (hit) {
      if (mv.kind !== 'rotator') taken.add(hit);
      return hit;
    }
    if (mv.kind === 'wall' && arena.path_movers?.length) {
      const i = onLine(mv.at, mv.axes);
      if (i >= 0) {
        taken.add(`path:${i}`);
        spots.path[i] = { x: mv.at[0], y: -mv.at[2] };
        pathTurn[i] = THREE.MathUtils.degToRad(arena.path_movers[i].rot_deg) - yawOf(mv.axes);
        return `path:${i}`;
      }
    }
    // washer and turnstile: several rings, each a MovingObstacle, that the sim turns as one
    return mv.kind === 'wall' ? find('rotator') : null;
  });

  const pivots = new Map<string, THREE.Object3D>();
  /** The object that carries a chain of movers, e.g. a crate on a raft: raft pivot -> crate pivot. */
  const carrier = (links: string[]): THREE.Object3D => {
    if (!links.length) return group;
    const key = links.join(' ');
    let o = pivots.get(key);
    if (!o) {
      const [kind, i] = links[links.length - 1].split(':');
      const s = spots[kind][Number(i)];
      o = new THREE.Group();
      o.name = key;
      o.position.set(s.x, OWN.has(kind) ? pack.movers[Number(i)].at[1] : 0, -s.y);
      o.visible = kind !== 'chunk';
      group.add(o);
      carrier(links.slice(0, -1)).attach(o);
      o.userData.home = o.position.clone();
      pivots.set(key, o);
    }
    return o;
  };
  const chainOf = (chain: number[]): string[] => [...new Set(chain.map((k) => bound[k]).filter((b): b is string => !!b))];
  const byIndex = (kind: string, n: number): THREE.Object3D[] =>
    Array.from({ length: n }, (_, i) => {
      const key = [...pivots.keys()].find((q) => q.split(' ').pop() === `${kind}:${i}`);
      return (key && pivots.get(key)) || new THREE.Group();
    });

  const water: THREE.Mesh[] = [];
  const levers = new Map<string, Lever>();
  const flash = new Map<string, Set<THREE.Vector4>>();
  const scrolls: { st: THREE.Vector4; speed: number[]; at: number[]; portal: number }[] = [];
  const doors = new Map<number, { wall: THREE.Vector4 | null; glow: THREE.Vector4 | null; own: THREE.Vector4 }>();
  const gong = pack.movers.find((mv) => mv.swing)?.swing;
  const struck = { at: -9, side: 1 };
  const hitGong = (side: number): void => {
    if (clock - struck.at >= 0.2) [struck.at, struck.side] = [clock, side];
  };
  const sways = pack.sways?.length || gong ? new Sways(pack.sways ?? [], (pack.sways ?? []).map((s) => (chainOf(s.chain).length ? carrier(chainOf(s.chain)) : null)), arena.solid_walls, gong ? [{ ...gong, hit: hitGong }] : []) : null;
  for (const g of pack.groups) {
    const geo = new THREE.BufferGeometry();
    let at = g.at;
    const take = <T>(make: (o: number) => T, bytes: number): T => {
      const r = make(at);
      at += bytes;
      return r;
    };
    geo.setAttribute('position', new THREE.BufferAttribute(take((o) => new Float32Array(bin, o, g.verts * 3), g.verts * 12), 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(take((o) => new Int8Array(bin, o, g.verts * 4), g.verts * 4), 4, true));
    geo.setAttribute('uv', new THREE.BufferAttribute(take((o) => new Float32Array(bin, o, g.verts * 2), g.verts * 8), 2));
    geo.setAttribute('vcol', new THREE.BufferAttribute(take((o) => new Uint8Array(bin, o, g.verts * 4), g.verts * 4), 4, true));
    geo.setIndex(new THREE.BufferAttribute(take((o) => new Uint32Array(bin, o, g.tris * 3), g.tris * 12), 1));
    owned.push(geo);
    const pm = pack.materials[g.mat];
    const sw = g.chain.map((k) => bound[k]).find((b) => b?.startsWith('switch:')) ?? undefined;
    const door = g.chain.map((k) => bound[k]).find((b) => b?.startsWith('portal:'));
    // a tile that lights up before it drops has a material of its own
    const drops = /Flash$/.test(pm.shader) ? g.chain.map((k) => bound[k]).find((b) => b?.startsWith('tile:') || b?.startsWith('trap:')) : undefined;
    const mat = materialFor(g.mat, g.sprite, sw ?? drops ?? `${door ?? ''}${g.scroll ? `~${g.scroll}` : ''}${g.sway ? '~sway' : ''}`);
    if (g.sway && sways) {
      const n = geo.getAttribute('normal').array;
      geo.setAttribute('sway', new THREE.BufferAttribute(Uint8Array.from({ length: g.verts }, (_, i) => n[i * 4 + 3]), 1));
      mat.defines.SWAY = sways.count;
      Object.assign(mat.uniforms, sways.uniforms);
    }
    if (drops) {
      const [r, gr, b] = pm.colors._FlashColor ?? [0, 0, 0];
      const c = mat.uniforms.flashColor.value as THREE.Vector4;
      c.set(r, gr, b, 0);
      flash.set(drops, (flash.get(drops) ?? new Set()).add(c));
    }
    if (g.scroll) {
      const from = g.scroll[2] ? [Math.random(), Math.random()] : [0, 0]; // ScrollingUV.randomizeOffset
      const move = { st: mat.uniforms.mainST.value as THREE.Vector4, speed: g.scroll, at: from, portal: door ? Number(door.split(':')[1]) : -1 };
      if (!scrolls.some((q) => q.st === move.st)) scrolls.push(move);
    }
    if (door) {
      const d = doors.get(Number(door.split(':')[1])) ?? { wall: null, glow: null, own: new THREE.Vector4() };
      const c = mat.uniforms.color.value as THREE.Vector4;
      if (/BlendAdd|Alpha\/Add/.test(pm.shader)) d.glow = c;
      else if (g.scroll) [d.wall, d.own] = [c, c.clone()];
      doors.set(Number(door.split(':')[1]), d);
    }
    const mesh = new THREE.Mesh(geo, mat);
    mesh.name = pm.name;
    mesh.castShadow = !!g.cast && !mat.transparent && !('VCOL_ALPHA' in mat.defines);
    mesh.receiveShadow = !!g.recv;
    // As Unity does: the faces you see are the ones that cast (three.js takes the far side by default, which
    // loses the shadow of open shells such as tree crowns)
    mat.shadowSide = 'CUTOUT' in mat.defines ? THREE.DoubleSide : mat.side;
    if ('CUTOUT' in mat.defines) {
      // three copies alphaTest and map from the material onto the one it draws shadows with
      const dm = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide });
      mat.alphaTest = mat.uniforms.cutoff.value as number;
      Object.assign(mat, { map: mat.uniforms.mainTex.value });
      mesh.customDepthMaterial = dm;
      owned.push(dm);
    }
    if (g.sway && sways && mesh.castShadow) {
      const dm = (mesh.customDepthMaterial ??= new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking })) as THREE.MeshDepthMaterial;
      dm.onBeforeCompile = (s) => {
        Object.assign(s.uniforms, sways.uniforms);
        s.vertexShader = `#define SWAY ${sways.count}\n${SWAY_VERT}\n${s.vertexShader.replace('#include <begin_vertex>', 'vec3 transformed = swayed(position);')}`;
      };
      dm.customProgramCacheKey = () => `sway${sways.count}`;
      if (!owned.includes(dm)) owned.push(dm);
    }
    // Unity draws opaque, then cut-out, then blended things; sprites on the floor go by sorting order
    mesh.renderOrder = g.order + (mat.transparent ? 1 : 0);
    if (g.sprite) {
      mat.polygonOffset = true;
      mat.polygonOffsetFactor = -1;
      mat.polygonOffsetUnits = -2;
    }
    if (isWater(pm)) water.push(mesh);
    group.add(mesh); // vertices are in map coordinates; `attach` below keeps them in place
    const home = carrier(chainOf(g.chain));
    if (sw !== undefined && g.part) {
      const p = pack.parts.find((q) => q.part === g.part && q.chain.join() === g.chain.join());
      if (p && g.part === 'Lever') {
        let lever = levers.get(sw);
        if (!lever) {
          const pivot = new THREE.Group();
          pivot.position.set(...p.at);
          group.add(pivot);
          home.attach(pivot);
          const axis = new THREE.Vector3(p.axes[3], p.axes[4], p.axes[5]).normalize();
          levers.set(sw, (lever = { pivot, axis, turn: p.turn, mats: [], rest: [], on: false, t0: -9, color: new THREE.Vector4(1, 1, 1, 1) }));
        }
        lever.pivot.attach(mesh);
        lever.mats.push(mat);
        lever.rest.push((mat.uniforms.illumColor.value as THREE.Vector4).clone());
        continue;
      }
    }
    if (home !== group) {
      let on = home;
      if (/ManholeLid/.test(pm.name) && home.name.includes('manhole:')) {
        // the lid turns over about its own middle, the rim stays
        on = home.userData.lid ??= home.add(new THREE.Group()).children.at(-1);
      }
      on.attach(mesh);
    }
    else mesh.matrixAutoUpdate = false; // it never moves
  }
  group.matrixAutoUpdate = false;
  const top = (m: THREE.Mesh, side: 'min' | 'max'): number => {
    m.geometry.computeBoundingBox();
    return m.geometry.boundingBox![side].y;
  };
  const level = Math.max(-Infinity, ...water.map((w) => top(w, 'max'))) + 0.02;
  const below: { mesh: THREE.Mesh; own: THREE.Material; deep: THREE.Material }[] = [];
  group.traverse((o) => {
    if (!(o instanceof THREE.Mesh) || water.includes(o) || !(o.material as THREE.Material).depthWrite) return;
    let drops = false;
    o.traverseAncestors((a) => { drops ||= /tile:|trap:/.test(a.name); });
    if (!drops && top(o, 'min') >= level) return;
    o.layers.enable(UNDER_WATER);
    const own = o.material as THREE.ShaderMaterial;
    const deep = twin(own);
    below.push({ mesh: o, own, deep });
    owned.push(deep);
  });

  const propMeshes = new Map<string, THREE.Object3D>();
  byIndex('prop', arena.breakable_props.length).forEach((o, i) => propMeshes.set(arena.breakable_props[i].id, o));
  // Pieces of the props: a chunk's chain ends "... prop:3 chunk:17"
  interface Chunk { o: THREE.Object3D; home: THREE.Object3D; at: THREE.Vector3; fly: Fly; vel: THREE.Vector3; axis: THREE.Vector3; spin: number; bounces: number; ready: boolean; landed: boolean; rest: number; ground: Ground }
  const chunks = new Map<string, Chunk[]>();
  const effect = new Map<string, string>();
  bound.forEach((b, k) => {
    if (b?.startsWith('prop:')) effect.set(arena.breakable_props[Number(b.split(':')[1])].id, pack.movers[k].fx ?? '');
  });
  for (const [key, o] of pivots) {
    const m = /prop:(\d+) chunk:(\d+)$/.exec(key);
    const fly = m && pack.movers[Number(m[2])].fly;
    if (!m || !fly || !o.parent) continue;
    const id = arena.breakable_props[Number(m[1])].id;
    const c: Chunk = { o, home: o.parent, at: o.position.clone(), fly, vel: new THREE.Vector3(), axis: new THREE.Vector3(1, 0, 0), spin: 0, bounces: 0, ready: false, landed: false, rest: 0, ground: { floor: () => true, wall: () => false, fell: () => {} } };
    chunks.set(id, [...(chunks.get(id) ?? []), c]);
  }
  const flying = new Set<Chunk>();
  const putBack = (c: Chunk): void => {
    flying.delete(c);
    c.o.visible = false;
    c.home.add(c.o);
    c.o.position.copy(c.at);
    c.o.quaternion.identity();
    c.o.scale.setScalar(1);
  };
  const up = new THREE.Vector3(0, 1, 0);
  /** Debris3D.Update, speeds in Unity units. */
  const flyOn = (c: Chunk, dt: number): void => {
    const { o, fly, vel } = c;
    const low = -fly.floorThreshold / WU; // height at which it touches the ground
    if (!c.landed) {
      if (!c.ready && o.position.y < low) c.ready = true;
      if (o.position.y >= low) vel.y -= 9.82 * fly.gravityMod * dt;
      else {
        if (!c.ground.floor(o.position.x, -o.position.z)) {
          c.ground.fell(o.position.x, -o.position.z);
          putBack(c);
          return;
        }
        if (c.ready && vel.y < 0) {
          vel.y = -vel.y * fly.bounciness;
          c.bounces++;
        }
      }
      vel.y *= Math.max(0, 1 - fly.drag * dt);
      o.position.y += (vel.y * dt) / WU;
      const flat = Math.hypot(vel.x, vel.z);
      if ((Math.abs(o.position.y - low) < 0.2 / WU || flat < 0.1) && Math.abs(vel.y) < 1) {
        vel.y = 0;
        c.landed = true;
        c.rest = -Math.random() * 0.5;
      }
    } else c.rest += dt;
    const k = Math.max(0, 1 - fly.drag * dt);
    const [nx, nz] = [o.position.x + (vel.x * dt) / WU, o.position.z + (vel.z * dt) / WU];
    if (c.ground.wall(nx, -nz)) [vel.x, vel.z] = [-vel.x * 0.3, -vel.z * 0.3];
    else [o.position.x, o.position.z] = [nx, nz];
    vel.x *= k;
    vel.z *= k;
    const spin = c.bounces > 0 ? fly.spinSpeedBounce * vel.length() : c.spin;
    if (Math.abs(spin) > 15) o.rotateOnWorldAxis(c.axis, THREE.MathUtils.degToRad(spin * dt));
    const over = c.rest - fly.lifetimeDuration;
    if (over > 0) {
      const u = Math.max(0, fly.vanishDuration - over / fly.vanishDuration); // as written in the game
      o.scale.setScalar(1 - (1 - u) ** 3);
      if (over >= fly.vanishDuration) putBack(c);
    }
  };
  const movingWallMeshes = new Map<number, THREE.Object3D>();
  byIndex('wall', walls.length).forEach((o, i) => movingWallMeshes.set(walls[i].wall_index, o));
  const switchMeshes = byIndex('switch', arena.switches?.length ?? 0);
  const shade = vignette();
  group.add(shade);
  owned.push(shade.geometry, shade.material as THREE.Material);

  const shared = await fetchCommon();
  let line: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial> | null = null;
  const b = arena.bounds;
  const rest = [b.min_x, b.min_y, b.max_x, b.max_y];
  const alwaysOn = !(arena as { allow_oob?: boolean }).allow_oob && !pack.hide_bounds;
  let lineKey = '';
  if (shared.boundary) {
    const ref = shared.boundary.mat.tex._MainTex;
    const map = texture({ ...ref, wrap: [0, 1] });
    map.repeat.set(ref.st[0], 1);
    line = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ map, color: 0, transparent: true, opacity: 0.102, depthWrite: false, side: THREE.DoubleSide, forceSinglePass: true, toneMapped: false }));
    line.frustumCulled = false;
    owned.push(line.geometry, line.material);
    group.add(line);
  }

  const flashes = new Map<number, { left: number; color: THREE.Vector4 }>();
  const easeOut = (t: number): number => Math.sin((Math.PI / 2) * t);
  /** The same hue at a quarter of the brightness: the glow on the floor (Teleportal.Start). */
  const dim = (c: THREE.Vector4): THREE.Vector4 => {
    const k = 0.25 / Math.max(c.x, c.y, c.z, 1e-3);
    return new THREE.Vector4(c.x * k, c.y * k, c.z * k, 1);
  };
  let target: THREE.WebGLRenderTarget | null = null;
  // Parts that turn by themselves, just to look at
  let clock = 0;
  const portalPivots = byIndex('portal', arena.teleportals?.length ?? 0);
  const turning = pack.movers.flatMap((mv, i): ((dt: number, floors?: readonly { vx?: number; vy?: number }[]) => void)[] => {
    const o = bound[i] === `${mv.kind}:${i}` ? byIndex(mv.kind, i + 1)[i] : null;
    if (!o?.parent) return [];
    const about = (v: ArrayLike<number>, at = 0): THREE.Vector3 => new THREE.Vector3(v[at], v[at + 1], v[at + 2]).normalize();
    if (mv.spin) {
      const [axis, speed] = [about(mv.spin.axis), THREE.MathUtils.degToRad(mv.spin.speed)];
      return [() => void o.quaternion.setFromAxisAngle(axis, (clock * speed) % (2 * Math.PI))];
    }
    if (mv.roll) {
      const [r, axis, on] = [mv.roll, about(mv.roll.axis), nearest(spots.floor, mv.roll.floor, 3)];
      const wu = 1.7556; // Unity units per arena unit
      return [(dt, floors) => {
        const f = floors?.[on];
        if (f) o.rotateOnAxis(axis, THREE.MathUtils.degToRad(r.factor * dt * wu * ((f.vx ?? 0) * r.right[0] - (f.vy ?? 0) * r.right[2])));
      }];
    }
    if (mv.swing) {
      const [w, axis] = [mv.swing, about(mv.swing.axis)];
      return [() => {
        const i = (clock - struck.at) * 60;
        const [a, b] = [w.deg[Math.floor(i)] ?? 0, w.deg[Math.floor(i) + 1] ?? 0];
        o.quaternion.setFromAxisAngle(axis, THREE.MathUtils.degToRad((a + (b - a) * (i % 1)) * struck.side));
      }];
    }
    if (mv.wobble) {
      const [w, phase, q] = [mv.wobble, Math.random(), new THREE.Quaternion()];
      return [() => {
        o.quaternion.identity();
        for (const k of [1, 0, 2]) {
          // Quaternion.Euler: y, x, z from the outside in
          const [t, p] = [clock * w.speed, (phase + 0.3 * k) * 2 * Math.PI];
          const deg = (w.size[k] * (Math.sin(t + p) + 0.5 * Math.sin(t * 2.3 + p))) / 1.5;
          o.quaternion.multiply(q.setFromAxisAngle(about(mv.axes, k * 3), THREE.MathUtils.degToRad(deg)));
        }
      }];
    }
    return [];
  });
  const size = new THREE.Vector2();
  return {
    group,
    sways,
    background: new THREE.Color().setRGB(fogColor[0], fogColor[1], fogColor[2], THREE.SRGBColorSpace),
    sunDir,
    lights,
    toViewer: toUnity.clone().invert(),
    colors: pack.level_colors,
    propMeshes,
    movingWallMeshes,
    switchMeshes,
    rotatorPivots: byIndex('rotator', arena.rotators?.length ?? 0),
    turnPivots: byIndex('turn', arena.turntables?.length ?? 0),
    floorPivots: byIndex('floor', arena.moving_floors?.length ?? 0),
    tilePivots: byIndex('tile', arena.falling?.tiles.length ?? 0),
    trapPivots: byIndex('trap', arena.trap_floors?.length ?? 0),
    pathPivots: byIndex('path', arena.path_movers?.length ?? 0).map((o, i) => Object.assign(o, { userData: { turn: pathTurn[i] ?? 0 } })),
    sinkPivots: byIndex('sink', arena.sink_floors?.length ?? 0),
    manholePivots: byIndex('manhole', arena.manholes?.length ?? 0),
    flashTile(kind, i, amount) {
      flash.get(`${kind}:${i}`)?.forEach((c) => (c.w = amount));
    },
    water,
    poseSwitch(i, on, t, color) {
      const l = levers.get(`switch:${i}`);
      if (!l) return;
      if (on !== l.on) {
        l.on = on;
        l.t0 = t;
        if (on && color) l.color.set(color.r, color.g, color.b, 1);
      }
      const dt = t - l.t0;
      // clips ANM_TriggerSwitch_On (keys below, degrees about the lever's own axis) and _OffIdle (15)
      const deg = on ? curve(LEVER_ON, dt) : dt < 0.1 ? THREE.MathUtils.lerp(-65, 15, dt / 0.1) : 15;
      l.pivot.quaternion.setFromAxisAngle(l.axis, -THREE.MathUtils.degToRad(deg - l.turn)); // mirrored frame
      // Switch.FlashColor: the user's colour while down, then 0.75 s back to its own
      const k = on ? 0 : easeOut(Math.min(1, dt / 0.75));
      l.mats.forEach((mat, j) => (mat.uniforms.illumColor.value as THREE.Vector4).lerpVectors(l.color, l.rest[j], l.t0 < 0 ? 1 : k));
    },
    smash(id, push, ground) {
      const middle = propMeshes.get(id)?.getWorldPosition(new THREE.Vector3());
      for (const c of chunks.get(id) ?? []) {
        if (!middle || flying.has(c)) continue;
        group.attach(c.o);
        c.o.visible = true;
        const dir = new THREE.Vector3(c.o.position.x - middle.x, 0, c.o.position.z - middle.z);
        // the game asks for a full-length direction and takes a random one for rounding misses too: half of them
        if (dir.lengthSq() < 1e-6 || Math.random() < 0.5) {
          const [a, r] = [Math.random() * 2 * Math.PI, Math.sqrt(Math.random())];
          dir.set(Math.cos(a) * r, 0, Math.sin(a) * r);
        } else dir.normalize();
        dir.x += push[0];
        dir.z -= push[1];
        dir.normalize();
        c.vel.copy(dir).multiplyScalar(c.fly.speed).setY(c.fly.speedZ);
        c.axis.crossVectors(up, dir).normalize();
        Object.assign(c, { spin: c.fly.spinSpeedStart, bounces: 0, ready: false, landed: false, rest: 0, ground });
        flying.add(c);
      }
      return effect.get(id) ?? '';
    },
    mend(id) {
      chunks.get(id)?.forEach(putBack);
    },
    animate(dt, floors) {
      clock += dt;
      sways?.update(dt);
      for (const turn of turning) turn(dt, floors);
      for (const c of [...flying]) flyOn(c, dt);
      for (const d of flashes.values()) d.left = Math.max(0, d.left - dt);
      for (const q of scrolls) {
        const f = flashes.get(q.portal);
        const k = f ? easeOut(f.left / 0.5) : 0;
        q.at[0] = (q.at[0] + dt * (q.speed[0] + (-0.5 - q.speed[0]) * k)) % 1; // Teleportal.flashScrollSpeed
        q.at[1] = (q.at[1] + dt * q.speed[1] * (1 - k)) % 1;
        [q.st.z, q.st.w] = q.at;
      }
      for (const [i, d] of doors) {
        const f = flashes.get(i);
        const k = f ? easeOut(f.left / 0.5) : 0;
        if (d.wall) d.wall.lerpVectors(d.own, f?.color ?? d.own, k);
        d.glow?.lerpVectors(dim(d.own), f ? dim(f.color) : d.own, k);
        if (f && f.left <= 0) flashes.delete(i);
      }
    },
    flashPortal(x, z, c) {
      const now = portalPivots.map((o) => o.getWorldPosition(new THREE.Vector3())).map((v) => ({ x: v.x, y: -v.z }));
      const i = nearest(now, [x, 0, z], 3);
      if (i >= 0) flashes.set(i, { left: 0.5, color: new THREE.Vector4(c[0], c[1], c[2], 1) });
    },
    poseBoundary(rect, alert, dt) {
      if (!line) return;
      line.visible = alwaysOn || !!rect;
      if (!line.visible) return;
      const r = rect ?? rest;
      const key = r.map((v) => v.toFixed(3)).join();
      if (key !== lineKey) {
        lineKey = key;
        boundaryGeometry(r, shared.boundary!.width, line.geometry);
      }
      line.material.map!.offset.x = (line.material.map!.offset.x - dt * 0.5 * (rect ? -0.5 : 1)) % 1;
      const goal = rect || alert === 2 ? 0.8 : alert === 1 ? 0.298 : 0.102; // colorOutside / Near / Normal
      line.material.opacity += (goal - line.material.opacity) * Math.min(1, dt * 5);
    },
    drawDepth(renderer, scene, camera, by) {
      if (!water.length) return false;
      renderer.getDrawingBufferSize(size);
      if (!target || target.width !== size.x || target.height !== size.y) {
        target?.dispose();
        target = new THREE.WebGLRenderTarget(size.x, size.y, { depthTexture: new THREE.DepthTexture(size.x, size.y, THREE.UnsignedIntType) });
        depth.value = target.depthTexture;
      }
      nearFar.value.set(camera.near, camera.far);
      camera.layers.set(UNDER_WATER);
      const auto = renderer.shadowMap.autoUpdate;
      renderer.shadowMap.autoUpdate = false;
      for (const b of below) b.mesh.material = b.deep;
      renderer.setRenderTarget(target);
      if (by) by();
      else renderer.render(scene, camera);
      renderer.setRenderTarget(null);
      for (const b of below) b.mesh.material = b.own;
      renderer.shadowMap.autoUpdate = auto;
      camera.layers.set(0);
      return true;
    },
    dispose() {
      owned.forEach((o) => (o instanceof THREE.Material ? letGo(o) : o.dispose()));
      target?.depthTexture?.dispose();
      target?.dispose();
    },
  };
}
