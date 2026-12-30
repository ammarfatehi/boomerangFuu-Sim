import * as THREE from 'three';
import { keepProgramsOf, letGo } from './keepPrograms';
import { getCharacterDef } from './characterCatalog';
import { GameBook } from './gameBook';
import { GameFx, loadGameFx, type FxHandle } from './gameFx';
import { characterTextures, GameCharacter, loadGameCharacter, loadHat, setCharacterLights } from './gameCharacter';
import { createDiscMesh, DISC_COLOR, DISC_PUBLIC, DiscFx, setDiscColor, SpinGlow } from './discLook';
import { GameCamera } from './gameCamera';
import * as propAnim from './anim/props';
import { MovementAnimator } from './anim/movement';
import { IDLE_STATE_SPEED, idleClipFor, sampleClip, walkClipFor } from './walkClip';
import { loadGameLook, texturesLoading, UNDER_WATER, type GameLook } from './gameLook';
import {
  buildArena3D, getShapeCenterAndSize,
  createBambooCluster3D,
  createFighterRig,
  createPowerupBookMesh,
  type FighterRig,
} from './meshes3d';
import { DeathEffects, applyFallPose, deathKindForCause, fallDy, resetFallPose } from './anim/deaths';
import { applyCombatPose, trackCombat } from './anim/combat';
import { updateVfx } from './anim/vfx';
import { GameSound } from './gameSound';
import { powerLook } from './gameUi';
import {
  getCharacter,
  slotCharacterKey,
  slotHat,
  slotLook,
  type ArenaShape,
  type ArenaData,
  type BoomerangSnapshot,
  type DecoySnapshot,
  type FrameSnapshot,
  type PlayerSnapshot,
  type SimEvent,
} from './types';

interface Particle3D {
  mesh: THREE.Mesh;
  vx: number;
  vy: number;
  vz: number;
  vrotX: number;
  vrotY: number;
  vrotZ: number;
  life: number;
  maxLife: number;
  gravity: number;
}

interface Shockwave3D {
  mesh: THREE.Mesh;
  maxScale: number;
  life: number;
  maxLife: number;
}

interface Ghost3D {
  mesh: THREE.Mesh;
  life: number;
  maxLife: number;
}

interface OrbitRingVisual {
  group: THREE.Group;
  track: THREE.Mesh;
  arc: THREE.Mesh;
  lastProgress: number;
}

interface BoomerangVisual {
  root: THREE.Group;
  blade: THREE.Group;
  bladeMesh: THREE.Mesh;
  spinGlow: SpinGlow;
  orbitChargedRing: THREE.Mesh;
  explosiveRing: THREE.Mesh;
  trailMesh: THREE.Mesh;
  trailPts: THREE.Vector3[];
  prevVx: number;
  prevVy: number;
  ownerId: number;
  /** owner's disc colour (CharacterPlayer._discColor) */
  hex: string;
  /** Disc.aimPower, from the launch speed: speedLimit = 45 * (1 + 0.5 * aimPower) wu/s */
  aimPower: number;
  bornT: number;
  /** true once the disc is public (grey): its owner died 1 s ago (Disc.BecomePublic) */
  isPublic: boolean;
  lastPuff: THREE.Vector3 | null;
  nextRetrieveRing: number;
  nextRetrieveGlow: number;
  /** The game's own mesh and particle effects, once they are loaded. */
  own?: { fx: GameFx; mat: THREE.ShaderMaterial; spin: FxHandle | null; trail: FxHandle | null; pull: FxHandle | null; float: FxHandle | null; aim: number; grey: boolean };
}

const WU_PER_PD = 1.7556;

export interface RenderOptions {
  activePlayers?: number;
  /** Who looks pleased: the round's winner, or the leader as the round starts. */
  winnerId?: number | null;
  /** Seats that have not dropped in yet. */
  hidden?: Set<number>;
}

/** Sudden-death rectangle if it has shrunk inside the arena bounds, else null. */
export function suddenDeathRect(
  arena: ArenaData,
  lb?: [number, number, number, number],
): [number, number, number, number] | null {
  if (!lb || lb.length < 4 || !lb.every(Number.isFinite)) return null;
  const b = arena.bounds;
  const eps = 0.05;
  const shrunk = lb[0] > b.min_x + eps || lb[1] > b.min_y + eps || lb[2] < b.max_x - eps || lb[3] < b.max_y - eps;
  return shrunk ? lb : null;
}

/** Decoys use the fighter rigs under id DECOY_ID + owner. */
/** Unity AnimationCurves of the game as [time, value, slope in, slope out]. */
type Curve = [number, number, number, number][];
const LID_HOP: Curve = [[0, 0, 4.8618, 4.5743], [0.75, 0, -5.2464, 1.673], [0.93005, 0, -2.0265, 1.9345], [1, 0, -1.7973, -1.7973]];
const LID_TURN: Curve = [[0, 0, 1.5377, 1.5377], [0.7493, 1.15218, 1.5377, -1.177], [0.93, 0.93949, -1.1867, 1.4469], [1, 1, 0, 0]];
const BULL_HOP: Curve = [[0, 0, 3.4977, 3.4977], [0.5, 1.05, 0, 0], [1, 0, -3.7427, -3.7427]];
const BULL_FLAT: Curve = [[0, 1, -1.1515, -1.1515], [0.2, 0.875, 0, 0], [0.6, 1.04, 0, 0], [1, 1, 0, 0]];
const BULL_TALL: Curve = [[0, 1, 1.9351, 1.9351], [0.2, 1.185, 0, 0], [0.6, 0.97, 0, 0], [1, 1, 0, 0]];
function curveAt(c: Curve, t: number): number {
  if (t <= c[0][0]) return c[0][1];
  const i = c.findIndex((k) => k[0] > t);
  if (i < 0) return c[c.length - 1][1];
  const [t0, v0, , m0] = c[i - 1];
  const [t1, v1, m1] = c[i];
  const d = t1 - t0;
  const u = (t - t0) / d;
  return (2 * u ** 3 - 3 * u * u + 1) * v0 + (u ** 3 - 2 * u * u + u) * d * m0 + (3 * u * u - 2 * u ** 3) * v1 + (u ** 3 - u * u) * d * m1;
}
const DECOY_ID = 100;

/** A decoy drawn as its owner: same character, nothing else going on. */
function decoyAsPlayer(d: DecoySnapshot, players: PlayerSnapshot[]): PlayerSnapshot {
  const owner = players.find((p) => p.id === d.owner_id);
  return {
    id: DECOY_ID + d.owner_id, x: d.x, y: d.y, vx: d.vx, vy: d.vy, facing: d.facing, alive: true,
    dashing: d.dashing, slashing: false, slash_timer: 0, falling: d.is_falling, fall_timer: d.fall_timer,
    fall_duration: owner?.fall_duration, charging: false, charge_level: 0,
    boomerangs_held: d.boomerangs_held, shield: false, powerups: [], kills: 0,
  };
}

const WARM = 30; // layer for drawing single things ahead of time (see warmUp)

export class ArenaRenderer3D {
  private canvas: HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private movement = new MovementAnimator();
  private fallStartY = new Map<number, number>();
  private prevBodyY = new Map<number, number>();
  // Walk animation state per player (Actor.UpdateAnimation + CharacterController walk states)
  private walkAnim = new Map<number, { phase: number; idlePhase: number; weight: number; lastT: number; offset: number; moving: boolean }>();
  private fallStartTime = new Map<number, number>();
  private fallSplashed = new Set<number>();
  private dirLight: THREE.DirectionalLight;

  private arenaGroup: THREE.Group | null = null;
  private arenaDispose: (() => void) | null = null;
  private propMeshes: Map<string, THREE.Object3D> = new Map();
  private waterMeshes: THREE.Mesh[] = [];
  private movingWallMeshes: Map<number, THREE.Object3D> = new Map();
  private switchMeshes: THREE.Object3D[] = [];
  private teleportalMats: THREE.MeshStandardMaterial[] = [];
  private rotatorPivots: THREE.Object3D[] = [];
  private turnPivots: THREE.Object3D[] = [];
  private floorPivots: THREE.Object3D[] = [];
  private tilePivots: THREE.Object3D[] = [];
  private trapPivots: THREE.Object3D[] = [];
  private pathPivots: THREE.Object3D[] = [];
  private sinkPivots: THREE.Object3D[] = [];
  private manholePivots: THREE.Object3D[] = [];
  private trapsNow: FrameSnapshot['trap_floors'];
  /** Last phase and height of each tile, 'tile3' or 'trap3'. */
  private tileWas = new Map<string, { phase: number; y: number; t: number }>();
  private dips: { down: boolean; from: number; t: number; depth: number }[] = [];
  private lids: { t0: number; axis: THREE.Vector3; from: THREE.Quaternion }[] = [];
  private inHole = new Map<number, number>();
  private bullJiggle = -9;
  private disguises = new Map<number, THREE.Object3D>();
  /** Teleportal.Flash: both portals take the user's colour for 0.5 s after a teleport. */
  private portalFlash: { t0: number; color: THREE.Color } | null = null;
  private tpPrev = new Map<number, { x: number; y: number; alive: boolean }>();
  private tpPop = new Map<number, number>();
  private loadedArenaKey = '';
  /** The map in the game's own meshes and colours, when this machine has them (gameLook.ts). */
  /** The game's own particle effects (null = ours). `actorFx`: those a player carries around. */
  private fx: GameFx | null = null;
  private actorFx = new Map<number, { dash: FxHandle | null; feet: FxHandle | null; slide: FxHandle | null; right: FxHandle | null; left: FxHandle | null; dashing: boolean; slash: number; slashing: boolean; pushed: boolean; wet: boolean; slideWait: number; spawning: boolean }>();
  private wallState: string[] = [];
  private switchOn: boolean[] = [];
  private switchBy: number[] = [];
  /** The game's own characters per player (null = no game data for it, use our drawing). */
  private gameChars = new Map<number, { key: string | number; char: GameCharacter | null; pending: boolean }>();
  private look: GameLook | null = null;
  private fill!: THREE.DirectionalLight;

  private fighters: Map<number, FighterRig> = new Map();
  private boomerangs: Map<number, BoomerangVisual> = new Map();
  private orbitRings: Map<number, OrbitRingVisual> = new Map();
  private powerupBooks: Map<number, { mesh: THREE.Group; own: GameBook | null; kind: string; spawnT: number }> = new Map();
  private pickups: { x: number; y: number }[] = [];
  private collectingBooks: { mesh: THREE.Group; own: GameBook | null; spawnT: number; t: number }[] = [];
  private vanishingDiscs: { vis: BoomerangVisual; t: number }[] = [];
  private discFx!: DiscFx;
  private boundaryAnim = propAnim.newBoundaryState();
  private propAnimLast = -1;
  private vfxGroup = new THREE.Group();

  private suddenDeathGroup = new THREE.Group();
  private suddenDeathWall: THREE.Mesh;
  private suddenDeathFloorRing: THREE.Mesh;
  // Rectangular wall + floor outline matching the real game's shrinking live_bounds.
  private suddenDeathRectWall: THREE.Mesh;
  private suddenDeathRectFloor: THREE.LineSegments;

  private particles: Particle3D[] = [];
  private deaths = new DeathEffects(this.vfxGroup);
  private shockwaves: Shockwave3D[] = [];
  private ghosts: Ghost3D[] = [];

  private outerGroundMesh: THREE.Mesh;
  private hemiLight: THREE.HemisphereLight;


  private shakeMagnitude = 0;
  private gameCam = new GameCamera();
  readonly sound = new GameSound();
  private lastRenderMs = 0;
  private hitstopFrames = 0;
  private animTime = 0;
  private lastTick = -1;
  private baseCamPos = new THREE.Vector3(0, 28, 22);
  private baseCamLook = new THREE.Vector3(0, 0, 0);


  // Shared particle geometries
  private sphereGeo = new THREE.SphereGeometry(0.14, 7, 7);
  private boxGeo = new THREE.BoxGeometry(0.22, 0.14, 0.28);
  private ghostGeo = new THREE.SphereGeometry(0.46, 10, 10);
  // Adaptive resolution: drop the pixel ratio when frames run slow (e.g. Retina laptops),
  // raise it back when there's headroom.
  private pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  private lastRenderAt = 0;
  private frameMsAvg = 16.7;
  private lastDprChangeAt = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      stencil: true, // character silhouettes behind walls (gameCharacter.ts)
      alpha: false,
      powerPreference: 'high-performance',
    });
    this.renderer.debug.checkShaderErrors = !!(import.meta as { env?: { DEV?: boolean } }).env?.DEV; // asking costs time
    keepProgramsOf(this.renderer);
    this.renderer.setPixelRatio(this.pixelRatio);
    this.renderer.shadowMap.enabled = true;
    this.renderer.localClippingEnabled = true; // sliced-death halves (anim/deaths.ts)
    this.renderer.shadowMap.type = THREE.PCFShadowMap; // PCFSoft no longer exists: three.js swaps it at the first picture, and all programs compiled until then are for nothing
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;

    this.scene = new THREE.Scene();
    this.scene.matrixAutoUpdate = false; // never moves; without this everything in it is worked out again every frame
    this.discFx = new DiscFx(this.scene);
    this.scene.background = new THREE.Color(0x99d668);
    this.scene.fog = new THREE.Fog(0x99d668, 75, 165);

    this.sound.cues.character = (slot) => getCharacterDef(slotCharacterKey(slot)).id;
    this.camera = new THREE.PerspectiveCamera(38, 16 / 10, 0.5, 240);
    this.camera.position.copy(this.baseCamPos);
    this.camera.lookAt(this.baseCamLook);

    // Bright, cheerful pastel daylight lighting (soft sage shadows, zero harsh black!)
    this.hemiLight = new THREE.HemisphereLight(0xffffff, 0xb8e878, 1.38);
    this.scene.add(this.hemiLight);

    this.dirLight = new THREE.DirectionalLight(0xfffef4, 0.86);
    this.dirLight.position.set(16, 38, 18);
    this.dirLight.castShadow = true;
    this.dirLight.shadow.mapSize.set(2048, 2048);
    this.dirLight.shadow.camera.near = 4;
    this.dirLight.shadow.camera.far = 105;
    this.dirLight.shadow.bias = -0.0005;
    this.dirLight.shadow.radius = 2.5;
    this.scene.add(this.dirLight);
    this.scene.add(this.dirLight.target);

    // Gentle cool pastel fill so walls & characters glow like Boomerang Fu
    const fill = new THREE.DirectionalLight(0xe0f2fe, 0.35);
    fill.position.set(-18, 20, -18);
    this.scene.add(fill);
    this.fill = fill;
    for (const l of [this.hemiLight, this.dirLight, fill]) l.layers.enable(UNDER_WATER); // the same lights, the same programs

    // Seamless outer meadow / misty water plane (dynamically styled per arena biome)
    this.outerGroundMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(260, 260),
      new THREE.MeshStandardMaterial({
        color: 0x99d668,
        roughness: 0.92,
        metalness: 0.0,
      }),
    );
    this.outerGroundMesh.rotation.x = -Math.PI / 2;
    this.outerGroundMesh.position.y = -0.02;
    this.outerGroundMesh.receiveShadow = true;
    this.scene.add(this.outerGroundMesh);

    // Rising translucent glowing red sudden-death ring + wall
    this.suddenDeathWall = new THREE.Mesh(
      new THREE.CylinderGeometry(1, 1, 3.2, 64, 1, true),
      new THREE.MeshBasicMaterial({
        color: 0xef4444,
        transparent: true,
        opacity: 0.28,
        side: THREE.DoubleSide,
        forceSinglePass: true, // flat, so one pass is enough
        depthWrite: false,
      }),
    );
    this.suddenDeathWall.position.y = 1.6;
    this.suddenDeathGroup.add(this.suddenDeathWall);

    this.suddenDeathFloorRing = new THREE.Mesh(
      new THREE.RingGeometry(0.97, 1.03, 64),
      new THREE.MeshBasicMaterial({
        color: 0xf87171,
        transparent: true,
        opacity: 0.9,
        side: THREE.DoubleSide,
        forceSinglePass: true, // flat, so one pass is enough
        depthWrite: false,
      }),
    );
    this.suddenDeathFloorRing.rotation.x = -Math.PI / 2;
    this.suddenDeathFloorRing.position.y = 0.08;
    this.suddenDeathGroup.add(this.suddenDeathFloorRing);

    // Open box (4 walls) of unit size, scaled per frame to the live_bounds rectangle.
    this.suddenDeathRectWall = new THREE.Mesh(
      new THREE.BoxGeometry(1, 3.2, 1).toNonIndexed(),
      (this.suddenDeathWall.material as THREE.Material).clone(),
    );
    {
      // Drop the top/bottom caps (faces 2,3 = +Y/-Y in BoxGeometry order) so it is an open wall.
      const g = this.suddenDeathRectWall.geometry as THREE.BufferGeometry;
      const pos = g.getAttribute('position');
      const keep: number[] = [];
      for (let f = 0; f < 6; f++) {
        if (f === 2 || f === 3) continue;
        for (let v = f * 6; v < f * 6 + 6; v++) keep.push(pos.getX(v), pos.getY(v), pos.getZ(v));
      }
      const ng = new THREE.BufferGeometry();
      ng.setAttribute('position', new THREE.Float32BufferAttribute(keep, 3));
      this.suddenDeathRectWall.geometry = ng;
      g.dispose();
    }
    this.suddenDeathRectWall.position.y = 1.6;
    this.suddenDeathGroup.add(this.suddenDeathRectWall);
    this.suddenDeathRectFloor = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.PlaneGeometry(1, 1)),
      new THREE.LineBasicMaterial({ color: 0xf87171, transparent: true, opacity: 0.9 }),
    );
    this.suddenDeathRectFloor.rotation.x = -Math.PI / 2;
    this.suddenDeathRectFloor.position.y = 0.08;
    this.suddenDeathGroup.add(this.suddenDeathRectFloor);
    this.suddenDeathGroup.visible = false;
    this.scene.add(this.suddenDeathGroup);
    try {
      propAnim.checkPropTimings();
    } catch (e) {
      console.error(e);
    }

    // Pre-build the 6 sculpted food fighters
    for (let id = 0; id < 6; id++) {
      const rig = createFighterRig(id);
      rig.root.visible = false;
      this.scene.add(rig.root);
      this.fighters.set(id, rig);
    }

    this.scene.add(this.vfxGroup);
  }

  public static isWebGLAvailable(): boolean {
    try {
      const test = document.createElement('canvas');
      return Boolean(window.WebGLRenderingContext && (test.getContext('webgl2') || test.getContext('webgl')));
    } catch {
      return false;
    }
  }

  public resetEffects(): void {
    this.sound.reset();
    for (const p of this.particles) this.vfxGroup.remove(p.mesh);
    this.deaths.reset();
    for (const s of this.shockwaves) this.vfxGroup.remove(s.mesh);
    for (const g of this.ghosts) this.vfxGroup.remove(g.mesh);
    this.particles = [];
    this.shockwaves = [];
    this.ghosts = [];

    for (const b of this.boomerangs.values()) {
      this.scene.remove(b.root);
      this.scene.remove(b.trailMesh);
      b.trailMesh.geometry.dispose();
      (b.trailMesh.material as THREE.Material).dispose();
    }
    this.boomerangs.clear();

    for (const bk of [...this.powerupBooks.values(), ...this.collectingBooks]) {
      this.scene.remove(bk.mesh);
      bk.own?.dispose();
    }
    this.powerupBooks.clear();
    this.collectingBooks.length = 0;
    for (const v of this.vanishingDiscs) this.disposeBoomerangVisual(v.vis);
    this.vanishingDiscs.length = 0;
    this.discFx.clear();
    this.fx?.clear();

    for (const ring of this.orbitRings.values()) {
      this.scene.remove(ring.group);
      ring.track.geometry.dispose();
      (ring.track.material as THREE.Material).dispose();
      ring.arc.geometry.dispose();
      (ring.arc.material as THREE.Material).dispose();
    }
    this.orbitRings.clear();

    this.shakeMagnitude = 0;
    this.hitstopFrames = 0;
    this.lastTick = -1;
  }

  /** Once per drawn frame, also when nothing is drawn: `on` is whether play goes on. */
  public updateSound(on: boolean): void {
    this.sound.paused = !on;
    this.sound.update(this.camera);
  }

  public isHitstopped(): boolean {
    if (this.hitstopFrames > 0) {
      this.hitstopFrames--;
      return true;
    }
    return false;
  }

  public ingestFrame(frame: FrameSnapshot): void {
    if (this.lastTick !== -1 && (frame.tick < this.lastTick || frame.tick - this.lastTick > 10)) {
      this.resetEffects();
    }
    const isNewTick = frame.tick !== this.lastTick;
    this.lastTick = frame.tick;
    if (!isNewTick) return;
    this.sound.cues.tick(frame);

    // Spawn dash ghost afterimages
    for (const p of frame.players) {
      if (!this.fx && p.alive && p.dashing && frame.tick % 2 === 0) {
        const theme = getCharacter(p.id);
        const mat = new THREE.MeshBasicMaterial({
          color: new THREE.Color(theme.accent),
          transparent: true,
          opacity: 0.45,
          depthWrite: false,
        });
        const ghost = new THREE.Mesh(this.ghostGeo, mat);
        ghost.position.set(p.x, 0.55, -p.y);
        ghost.scale.set(1.15, 0.9, 0.9);
        ghost.rotation.y = p.facing;
        this.vfxGroup.add(ghost);
        this.ghosts.push({ mesh: ghost, life: 0.28, maxLife: 0.28 });
      }
    }

    for (const ev of frame.events) {
      this.spawnEventVfx(ev);
    }

    // A living player jumping across the map in one tick (the sim has no event for it): through a portal, or
    // to its disc with that power (Player.Teleport).
    for (const p of frame.players) {
      const q = this.tpPrev.get(p.id);
      if (!q || !q.alive || !p.alive || Math.hypot(p.x - q.x, p.y - q.y) < 1.5 || p.manhole) continue;
      const own = this.actorColor(p.id);
      const col = getCharacter(p.id).accent;
      const portal = this.portalNear(p.x, p.y, frame) && this.portalNear(q.x, q.y, frame);
      if (portal) {
        this.gameCam.shake(0.25, 0.1); // Actor.CheckTeleportal
        this.look?.flashPortal(q.x, -q.y, own);
        this.look?.flashPortal(p.x, -p.y, own);
        this.portalFlash = { t0: this.animTime, color: new THREE.Color(col) };
      } else if (this.fx) {
        this.fx.play('Teleport', q.x, 0, -q.y, { color: own });
        this.fx.play('TeleportExit', p.x, 0, -p.y, { color: own });
      }
      if (!this.fx) {
        for (const [x, y] of [[q.x, q.y], [p.x, p.y]]) {
          this.spawnBurst(x, 0.7, -y, '#5ff3ff', 12, 3.2, false);
          this.spawnBurst(x, 0.7, -y, col, 6, 2.4, false);
          this.spawnShockwave(x, 0.06, -y, '#7df9ff', 1.8, 0.45);
        }
      }
      this.tpPop.set(p.id, this.animTime);
      this.gameChars.get(p.id)?.char?.teleported();
    }
    this.tpPrev.clear();
    for (const p of frame.players) this.tpPrev.set(p.id, { x: p.x, y: p.y, alive: !!p.alive });
  }

  /** Unity's axes to the arena's (gameCharacter.ts), and whether falling here means off a roof or into clouds. */
  private arenaId = '';
  private mapTurn = 0;
  private cliffMap = false;
  private charLast = -1;
  /** Character.Color, what the game tints a player's effects with. */
  private actorColor(id: number): readonly number[] {
    const own = this.gameChars.get(id)?.char?.color;
    if (own) return [...own, 1];
    const c = new THREE.Color(getCharacter(id % DECOY_ID).body).getRGB({ r: 0, g: 0, b: 0 }, THREE.SRGBColorSpace);
    return [c.r, c.g, c.b, 1];
  }

  private portals: { x: number; y: number }[] = [];
  private portalNear(x: number, y: number, frame: FrameSnapshot): boolean {
    return this.portals.some((q, i) => {
      let [dx, dy] = [q.x - x, q.y - y];
      const k = this.arenaNow?.turntables?.findIndex((t) => t.portals.includes(i)) ?? -1;
      if (k >= 0 && frame.turntables) {
        const t = this.arenaNow!.turntables![k];
        const a = THREE.MathUtils.degToRad(frame.turntables[k] - t.angle_deg);
        const [rx, ry] = [q.x - t.x, q.y - t.y];
        [dx, dy] = [t.x + rx * Math.cos(a) - ry * Math.sin(a) - x, t.y + rx * Math.sin(a) + ry * Math.cos(a) - y];
      }
      return Math.hypot(dx, dy) < 2.5;
    });
  }

  private wetFloors: readonly ArenaShape[] = [];
  private floors: readonly ArenaShape[] = [];
  private movingFloor = new Set<number>();
  private onShapes(list: readonly ArenaShape[], x: number, y: number, skip?: Set<number>): boolean {
    return list.some((s, i) => {
      if (skip?.has(i)) return false;
      if (s.type === 'circle') return Math.hypot(x - s.cx, y - s.cy) <= s.radius;
      if (s.type === 'polygon') {
        let inside = false;
        const v = s.vertices;
        for (let k = 0, j = v.length - 1; k < v.length; j = k++)
          if (v[k].y > y !== v[j].y > y && x < ((v[j].x - v[k].x) * (y - v[k].y)) / (v[j].y - v[k].y) + v[k].x) inside = !inside;
        return inside;
      }
      const [dx, dy, c, n] = [x - s.cx, y - s.cy, Math.cos(s.angle_rad), Math.sin(s.angle_rad)];
      return Math.abs(dx * c + dy * n) <= s.half_w && Math.abs(-dx * n + dy * c) <= s.half_h;
    });
  }

  /** Is there ground here right now, moving platforms and falling tiles included? */
  private onFloor(x: number, y: number): boolean {
    if (!this.floors.length || this.onShapes(this.floors, x, y, this.loose)) return true;
    const a = this.arenaNow;
    const under = (part: { x: number; y: number; floors?: number[] }, at: { x: number; y: number; angle?: number }): boolean => {
      const [dx, dy, c, s] = [x - at.x, y - at.y, Math.cos(at.angle ?? 0), Math.sin(at.angle ?? 0)];
      return this.onShapes((part.floors ?? []).map((i) => this.floors[i]).filter(Boolean), part.x + dx * c + dy * s, part.y - dx * s + dy * c);
    };
    return (a?.moving_floors ?? []).some((m, i) => under(m, this.floorsNow?.[i] ?? m)) ||
      (a?.falling?.tiles ?? []).some((t, i) => (this.tilesNow?.[i]?.[0] ?? 0) < 2 && under(t, t)) ||
      (a?.trap_floors ?? []).some((t, i) => [0, 1, 4].includes(this.trapsNow?.[i]?.[0] ?? 0) && this.onShapes([this.floors[t.floor]], x, y));
  }
  private arenaNow: ArenaData | null = null;
  private floorsNow: FrameSnapshot['moving_floors'];
  private tilesNow: FrameSnapshot['falling_tiles'];
  private loose = new Set<number>();
  private propGone = new Map<string, boolean>();

  /** DestructableObstacle: planks and shards fly off along the blow. */
  private breakProp(id: string, mesh: THREE.Object3D, frame: FrameSnapshot): void {
    const p = mesh.getWorldPosition(new THREE.Vector3());
    let push: [number, number] = [0, 0];
    let best = 2.5;
    for (const b of frame.boomerangs) {
      const d = Math.hypot(b.x - p.x, b.y + p.z);
      const v = Math.hypot(b.vx, b.vy);
      if (d < best && v > 1) [best, push] = [d, [b.vx / v, b.vy / v]];
    }
    for (const q of frame.players) {
      const d = Math.hypot(q.x - p.x, q.y + p.z);
      if (q.alive && d < best && d > 1e-3) [best, push] = [d, [(p.x - q.x) / d, (-p.z - q.y) / d]];
    }
    const effect = this.look?.smash(id, push, {
      floor: (x, y) => this.onFloor(x, y),
      wall: (x, y) => this.onShapes(this.arenaNow?.solid_walls ?? [], x, y),
      fell: (x, y) => {
        this.fx?.play(this.cliffMap ? 'CloudPuffMini' : 'SplashMini', x, 0, -y);
        this.sound.play(this.cliffMap ? 'environment/cloud_puff_mini' : 'environment/splash_small', { x, y });
      },
    });
    if (effect) this.fx?.play(effect, p.x, 0, p.z);
  }

  /** ColorManager.GetDustColorAtPosition (a floor that is not a still one here is a moving one). */
  private dustAt(x: number, y: number): readonly number[] {
    const c = this.look?.colors ?? {};
    const still = !this.floors.length || this.onShapes(this.floors, x, y, this.movingFloor);
    return [...((still ? c.dustColor : c.movingPlatformColor) ?? [0.7, 0.7, 0.7]), 1];
  }

  /** Dash trail, footsteps, slash arcs, splashes: what Player and its animation events start. */
  private actorEffects(p: PlayerSnapshot, dt: number): void {
    const fx = this.fx;
    if (!fx) return;
    let a = this.actorFx.get(p.id);
    if (!a) {
      const color = this.actorColor(p.id);
      const part = { part: true, start: false, scale: 1.33, color };
      a = {
        dash: fx.play('DashTrail', 0, 0, 0, part), feet: fx.play('Footstep', 0, 0, 0, { start: false, scale: 1.33, color: fx.palette.dust }),
        slide: fx.play('Sliding', 0, 0, 0, { start: false, scale: 1.33, color: [...(this.look?.colors.slidingColor ?? [0.72, 0.92, 0.89]), 1] }),
        right: fx.play('MeleeRightPFX', 0, 0, 0, { ...part, color: [color[0], color[1], color[2], 0.8] }),
        left: fx.play('MeleeLeftPFX', 0, 0, 0, { ...part, color: [color[0], color[1], color[2], 0.8] }),
        dashing: false, slash: 0, slashing: false, pushed: false, wet: false, slideWait: 0, spawning: false,
      };
      this.actorFx.set(p.id, a);
    }
    const angle = p.facing - this.mapTurn - Math.PI / 2;
    for (const h of [a.dash, a.feet, a.slide, a.right, a.left]) {
      if (!h) continue;
      fx.move(h, p.x, 0, -p.y);
      h.angle = angle;
    }
    if (a.dash && p.dashing !== a.dashing) {
      if (p.dashing) a.dash.replay();
      else a.dash.on = false;
    }
    // Actor.EmitFootstep: dust in the floor's own colour, or spray on a wet floor
    const wet = this.onShapes(this.wetFloors, p.x, p.y);
    const kick = (n: number, max: number): void => {
      if (wet) return a!.slide?.emit(1);
      a!.feet?.setColor(this.dustAt(p.x, p.y));
      a!.feet?.emit(n, max);
    };
    if (p.alive && a.dashing && !p.dashing) kick(3, 2);
    a.dashing = p.dashing;
    const pushed = !!p.stunned;
    if (pushed && !a.pushed) kick(3, 2);
    a.pushed = pushed;
    if (wet && p.alive && !p.dashing) {
      const speed = Math.hypot(p.vx, p.vy) * WU_PER_PD;
      a.slideWait -= dt;
      if (!a.wet) a.slide?.emit(3);
      else if (a.slideWait <= 0 && speed > 0.1) {
        const along = (p.vx * Math.cos(p.facing) + p.vy * Math.sin(p.facing)) / Math.max(Math.hypot(p.vx, p.vy), 1e-6);
        a.slide?.emit(1);
        a.slideWait = Math.max(1 / (speed * 10 * Math.max(0.25, 1 - (along * 0.5 + 0.5))), 0.0166); // Actor.FixedUpdate
      }
    }
    a.wet = wet;
    const steps = this.gameChars.get(p.id)?.char?.takeSteps() ?? 0;
    if (steps > 0 && p.alive && !p.dashing && !p.falling) {
      kick(steps, 1);
      this.sound.cues.footstep(p);
    }
    if (p.slashing && (!a.slashing || p.slash_timer > a.slash + 0.02) && !p.is_disarming) {
      a.feet?.setColor(this.dustAt(p.x, p.y));
      a.feet?.emit(3, 2); // Actor.Attack
      (this.gameChars.get(p.id)?.char?.swing === -1 ? a.left : a.right)?.replay();
    }
    a.slashing = p.slashing;
    a.slash = p.slash_timer;
    if (p.spawning && !a.spawning) fx.play('SpawnBurst', p.x, 0, -p.y);
    if (!p.spawning && a.spawning && p.alive) {
      fx.play('GroundSlam', p.x, 0, -p.y, { color: this.actorColor(p.id) });
      this.gameCam.shake(1.2, 0.2); // Player.SpawnIn
    }
    a.spawning = !!p.spawning;
  }

  private killGameChar(char: GameCharacter, vid: number, ev: SimEvent, killer?: FighterRig): void {
    // OnDamageColliderTriggered: the blow travels from the disc (or the attacker) to the victim
    let from: { x: number; y: number } | null = null;
    if (ev.cause === 'boomerang') {
      let best = 4;
      for (const b of this.boomerangs.values()) {
        const d = Math.hypot(ev.x - b.root.position.x, ev.y + b.root.position.z);
        if (b.ownerId !== vid && d < best) [best, from] = [d, { x: ev.x - b.root.position.x, y: ev.y + b.root.position.z }];
      }
    }
    if (!from && killer) from = { x: ev.x - killer.root.position.x, y: ev.y + killer.root.position.z };
    const kind = ev.cause === 'explosion' || ev.cause === 'explosive' || ev.cause === 'fire' ? 'burnt'
      : ev.cause === 'squished' || ev.cause === 'moving_wall' ? 'squished' : ev.cause === 'out_of_bounds' ? 'gone' : 'sliced';
    char.die(kind, from, this.fighters.get(vid)?.root.rotation.y ?? 0, this.mapTurn);
  }

  /** Is the map still covered? Its match should wait (at most as long as `holdUntil` allows). */
  public get covered(): boolean {
    return this.holdUntil > 0;
  }

  /** A new map stays covered until its art is there (10 s at most), so that no half-loaded picture shows. */
  private stillLoading(): boolean {
    if (!this.holdUntil) return false;
    const wait = this.lookPending || texturesLoading() || [...this.gameChars.values()].some((c) => c.pending);
    if (wait && performance.now() < this.holdUntil) return true;
    if (!this.compiled) {
      this.compiled = 'busy';
      const key = this.loadedArenaKey;
      const done = (): void => { if (this.loadedArenaKey === key) this.compiled = 'done'; };
      if (!this.keepers) this.setKeepers(new THREE.Group());
      this.renderer.compileAsync(this.scene, this.camera).then(done, done); // side by side, while the page goes on
      return true;
    }
    if (this.compiled === 'busy' && performance.now() < this.holdUntil) return true;
    // every program and picture stops the page when it is first used: they are used here, a few at a time
    this.warming ??= this.warmUp();
    const until = performance.now() + (this.patient ? 5 : 60);
    let step: IteratorResult<'wait' | void>;
    do step = this.warming.next();
    while (!step.done && step.value !== 'wait' && performance.now() < until);
    if (step.done) {
      this.warming = null;
      this.holdUntil = 0;
    }
    return true;
  }

  /** Others are to play on this map: they get ready like the map did, bit by bit. */
  public cover(): void {
    this.holdUntil = performance.now() + 10000;
    this.compiled = null;
    this.warming = null;
  }

  /** The map gets ready behind the menu, which must stay smooth meanwhile. */
  public patient = false;
  private warming: Generator<'wait' | void> | null = null;

  /** Uses all that the map and what can turn up in it will need, one thing per step. */
  private *warmUp(): Generator<'wait' | void> {
    const { renderer, scene, camera } = this;
    if (!this.keepers) this.setKeepers(new THREE.Group());
    const meshes: THREE.Mesh[] = [];
    scene.traverse((o) => { if ((o as THREE.Mesh).isMesh || (o as THREE.Line).isLine || (o as THREE.Points).isPoints || (o as THREE.Sprite).isSprite) meshes.push(o as THREE.Mesh); });
    const materials = (o: THREE.Mesh): THREE.Material[] => (Array.isArray(o.material) ? o.material : [o.material]);

    const pictures = new Set<THREE.Texture>(characterTextures());
    for (const o of meshes) for (const m of materials(o)) {
      for (const v of [...Object.values(m), ...Object.values((m as THREE.ShaderMaterial).uniforms ?? {}).map((u) => u?.value)]) if (v instanceof THREE.Texture) pictures.add(v);
    }
    for (const t of pictures) {
      if (!t.image || t.isRenderTargetTexture || (t as THREE.DepthTexture).isDepthTexture) continue;
      renderer.initTexture(t);
      yield;
    }

    /** Draws only these, though they or what they hang on may be hidden. */
    const only = (list: THREE.Object3D[], draw: () => void): void => {
      const hidden: THREE.Object3D[] = [];
      for (const o of list) {
        o.layers.enable(WARM);
        for (let up: THREE.Object3D | null = o; up; up = up.parent) if (!up.visible) (up.visible = true), hidden.push(up);
      }
      const mask = camera.layers.mask;
      camera.layers.set(WARM);
      draw();
      camera.layers.mask = mask;
      for (const o of list) o.layers.disable(WARM);
      for (const o of hidden) o.visible = false;
    };
    const inScene = (o: THREE.Object3D): boolean => {
      for (let up: THREE.Object3D | null = o; up; up = up.parent) if (up === scene) return true;
      return false;
    };
    const lights: THREE.Object3D[] = [];
    scene.traverseVisible((o) => { if ((o as THREE.Light).isLight) lights.push(o); }); // others would make for other programs
    const seen = new Set<unknown>();
    /** The first with each material, one by one; then all with shapes that are new, in handfuls. */
    const each = function* (list: THREE.Mesh[], of: (o: THREE.Mesh) => THREE.Material[], draw: () => void): Generator<void> {
      const rest: THREE.Mesh[] = [];
      for (const o of list) {
        if (of(o).every((m) => seen.has(m))) {
          if (!seen.has(o.geometry)) rest.push(o);
          continue;
        }
        for (const m of of(o)) seen.add(m);
        seen.add(o.geometry);
        if (inScene(o)) only([...lights, o], draw);
        yield;
      }
      for (let k = 0; k < rest.length; k += 12) {
        only([...lights, ...rest.slice(k, k + 12).filter(inScene)], draw);
        yield;
      }
    };
    // what lies under water, or falls into it, is drawn into its depth picture too, which takes programs of its own
    const wet = meshes.filter((o) => o.layers.isEnabled(UNDER_WATER));
    for (const c of this.gameChars.values()) c.char?.root.traverse((o) => { if ((o as THREE.Mesh).isMesh) wet.push(o as THREE.Mesh); });
    const deep = !!this.look?.water.length;
    if (deep) this.look!.drawDepth(renderer, scene, camera, () => {
      const some = new THREE.Group();
      some.traverse = (f) => wet.forEach(f);
      renderer.compile(some, camera, scene);
    });
    // the graphics card's side builds them, all at once, while the page goes on
    for (const from = performance.now(); performance.now() < from + 4000 && !renderer.info.programs!.every((p) => (p as unknown as { isReady(): boolean }).isReady());) yield 'wait';

    yield* each(meshes, materials, () => renderer.render(scene, camera));
    if (deep) {
      seen.clear();
      const depth = (): void => void this.look?.drawDepth(renderer, scene, camera, () => {
        camera.layers.set(WARM);
        renderer.render(scene, camera);
      });
      yield* each([...new Set(wet)], materials, depth);
    }

    // and once all together
    this.keepers!.visible = true;
    this.look?.drawDepth(renderer, scene, camera);
    renderer.render(scene, camera);
    this.keepers!.visible = false;
  }

  private compiled: 'busy' | 'done' | null = null;

  /** Samples of the materials that come and go; as long as they exist their programs stay compiled. */
  private setKeepers(fx: THREE.Group): void {
    if (this.keepers) {
      this.scene.remove(this.keepers);
      this.keepers.traverse((o) => { if (o instanceof THREE.Mesh) { letGo(o.material as THREE.Material); o.geometry.dispose(); } });
    }
    const map = new THREE.DataTexture(new Uint8Array(4), 1, 1);
    map.needsUpdate = true;
    const flat = { transparent: true, depthWrite: false };
    const kinds: THREE.Material[] = [
      ...[true, false].flatMap((toneMapped) => [THREE.FrontSide, THREE.DoubleSide].flatMap((side) => [
        new THREE.MeshBasicMaterial({ ...flat, side, toneMapped }),
        new THREE.MeshBasicMaterial({ ...flat, side, toneMapped, map }),
      ])),
      new THREE.MeshBasicMaterial(),
      new THREE.MeshStandardMaterial(),
      new THREE.MeshStandardMaterial({ transparent: true }),
      new THREE.MeshToonMaterial({ gradientMap: map }),
    ];
    for (const m of kinds) {
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), m);
      mesh.scale.setScalar(1e-6);
      mesh.frustumCulled = false;
      fx.add(mesh);
    }
    fx.visible = false;
    this.keepers = fx;
    this.scene.add(fx);
  }
  private keepers: THREE.Group | null = null;
  private holdUntil = 0;
  private lookPending = false;

  /** Draws `p` with the game's model if there is one. Returns false when our own rig has to do it. */
  private poseGameChar(p: PlayerSnapshot, key: string | number, dt: number, show: boolean, winner: boolean): boolean {
    let entry = this.gameChars.get(p.id);
    const slot = p.id % DECOY_ID;
    const look = slotLook(slot);
    if (!entry || entry.key !== look) {
      entry?.char?.dispose();
      const made = { key: look, char: null as GameCharacter | null, pending: true };
      entry = made;
      this.gameChars.set(p.id, made);
      void Promise.all([loadGameCharacter(getCharacterDef(key).id), loadHat(slotHat(slot))]).then(([pack, hat]) => {
        made.pending = false;
        if (!pack || this.gameChars.get(p.id) !== made) return;
        made.char = new GameCharacter(pack, hat);
        this.scene.add(made.char.root);
      });
    }
    const c = entry.char;
    if (!c) return false;
    if (p.alive && c.dead) c.reset();
    c.setVisible(show);
    c.root.position.set(p.x, 0, -p.y);
    c.update(p, { dt, winner, mapTurn: this.mapTurn, cliff: this.cliffMap });
    return true;
  }

  /** How hard the disc nearest to an event was thrown, 0 to 1; 0 when no disc is near. */
  private discPower(ev: SimEvent): number {
    let [near, power] = [3, 0];
    for (const b of this.boomerangs.values()) {
      const d = Math.hypot(ev.x - b.root.position.x, ev.y + b.root.position.z);
      if (d < near) [near, power] = [d, b.aimPower];
    }
    return power;
  }

  private spawnEventVfx(ev: SimEvent): void {
    const wx = ev.x;
    const wz = -ev.y;

    switch (ev.type) {
      case 'kill': {
        const vid = ev.victim_id ?? 0;
        const theme = getCharacter(vid);
        // Death by cause (anim/deaths.ts): blade -> sliced halves, explosion -> burnt face-plant.
        const kind = deathKindForCause(ev.cause);
        this.gameCam.shake(0.4, 0.4); // Actor.Die, whatever the cause
        if (kind === 'fall') break; // the falling branch plays the Fall clip
        const own = this.gameChars.get(vid)?.char;
        const killer = ev.killer_id != null && ev.killer_id !== vid ? this.fighters.get(ev.killer_id) : undefined;
        if (own) this.killGameChar(own, vid, ev, killer);
        else this.deaths.spawn(kind, this.fighters.get(vid), wx, wz, killer ? { x: killer.root.position.x, z: killer.root.position.z } : undefined);
        if (this.fx) {
          const color = this.actorColor(vid);
          if (ev.cause === 'fire') this.fx.play('FireBurst', wx, 0.5, wz);
          else if (kind !== 'burnt') this.fx.play('Splatter', wx, 0, wz, { color });
          if (ev.cause === 'out_of_bounds') this.fx.play('OOBBurst', wx, 0, wz, { color });
          if (kind !== 'burnt') this.hitstopFrames = Math.max(this.hitstopFrames, 4);
          break;
        }
        if (kind === 'burnt') break; // the explosion event brings its own burst
        // real footage (real_disc_kill_sliced.mp4): ~30 chunks in the fighter's colours, spread wide
        this.spawnBurst(wx, 0.6, wz, theme.body, 20, 6.5, false);
        this.spawnBurst(wx, 0.6, wz, theme.accent, 10, 5.5, false);
        this.spawnShockwave(wx, 0.15, wz, theme.body, 2.8, 0.36);
        this.hitstopFrames = Math.max(this.hitstopFrames, 4);
        break;
      }
      case 'explosion': {
        this.gameCam.explosion(ev.x, ev.y);
        this.gameCam.shake(2, 0.75); // Explosion.Init
        if (this.fx) {
          this.fx.play('Explosion', wx, 0, wz);
          this.fx.play('ExplosionDebris', wx, 0, wz);
          this.hitstopFrames = Math.max(this.hitstopFrames, 4);
          break;
        }
        this.spawnBurst(wx, 0.55, wz, '#f97316', 28, 10.5, false);
        this.spawnBurst(wx, 0.55, wz, '#fef08a', 16, 7.5, false);
        // Expanding 3D blast sphere
        const sphere = new THREE.Mesh(
          new THREE.SphereGeometry(1, 20, 14),
          new THREE.MeshBasicMaterial({
            color: 0xf97316,
            transparent: true,
            opacity: 0.45,
            depthWrite: false,
          }),
        );
        sphere.position.set(wx, 0.5, wz);
        sphere.scale.setScalar(0.4);
        this.vfxGroup.add(sphere);
        this.shockwaves.push({ mesh: sphere, maxScale: 5.5, life: 0.42, maxLife: 0.42 });
        this.hitstopFrames = Math.max(this.hitstopFrames, 4);
        break;
      }
      case 'shield_break': {
        if (this.discPower(ev) >= 1) this.gameCam.shake(0.25, 0.25); // Player.OnDamageColliderTriggered: only a full throw
        if (this.fx) {
          this.fx.play('ShieldPop', wx, 0, wz, { color: this.actorColor(ev.victim_id ?? 0) });
          break;
        }
        this.spawnBurst(wx, 0.6, wz, '#38bdf8', 18, 6.5, true);
        this.spawnShockwave(wx, 0.5, wz, '#7dd3fc', 2.2, 0.32);
        break;
      }
      case 'parry': {
        this.spawnBurst(wx, 0.6, wz, '#fef08a', 16, 7.5, true);
        this.spawnShockwave(wx, 0.5, wz, '#38bdf8', 2.0, 0.26);
        if (this.discPower(ev) >= 1) this.gameCam.shake(1, 0.5); // Actor.OnMeleeColliderTriggered: disc blocked
        else this.gameCam.shake(0.5, 1);
        break;
      }
      case 'clash': {
        this.discFx.ricochet(wx, 0.5, wz, getCharacter(ev.killer_id ?? 0).body, 90, 0, 1);
        this.gameCam.shake(0.5, 0.4); // Player: blades meet
        break;
      }
      case 'tram_hit': {
        this.fx?.play('HitByObstacle', wx, 0, wz, { color: this.actorColor(ev.victim_id ?? 0) });
        break;
      }
      case 'bull_hit': {
        if (this.animTime - this.bullJiggle > 1) this.bullJiggle = this.animTime; // MovingObstacleBull.Jiggle
        break;
      }
      case 'disarm': {
        this.fx?.play('Disarm', wx, 0, wz, { color: this.actorColor(ev.killer_id ?? 0) });
        break;
      }
      case 'prop_break': {
        if (this.look) break; // breakProp does it
        this.spawnBurst(wx, 0.5, wz, '#b45309', 14, 5.5, true);
        this.spawnBurst(wx, 0.5, wz, '#d97706', 8, 4.2, true);
        break;
      }
      case 'powerup_pickup': {
        this.pickups.push(ev);
        if (this.fx) {
          this.fx.play('SparkleBurst', wx, 0, wz, { color: [...powerLook(ev.cause ?? '').color, 1] });
          break;
        }
        this.spawnBurst(wx, 0.6, wz, '#fde047', 12, 4.8, false);
        this.spawnShockwave(wx, 0.15, wz, '#fde047', 1.7, 0.28);
        break;
      }
      case 'orbit_charged': {
        this.spawnBurst(wx, 0.58, wz, '#fde047', 10, 5.2, true);
        this.spawnBurst(wx, 0.58, wz, '#38bdf8', 6, 4.2, false);
        this.spawnShockwave(wx, 0.48, wz, '#fde047', 2.0, 0.28);
        break;
      }
      case 'orbit_shield': {
        this.spawnBurst(wx, 0.65, wz, '#38bdf8', 16, 6.2, false);
        this.spawnBurst(wx, 0.65, wz, '#fde047', 12, 5.4, true);
        this.spawnShockwave(wx, 0.25, wz, '#fde047', 2.5, 0.34);
        this.spawnShockwave(wx, 0.35, wz, '#38bdf8', 3.4, 0.42);
        break;
      }
      case 'orbiter_launch': {
        // VFXRico-style golden tangential spark burst
        this.spawnBurst(wx, 0.58, wz, '#fde047', 16, 8.2, true);
        this.spawnBurst(wx, 0.58, wz, '#38bdf8', 8, 6.5, true);
        this.spawnShockwave(wx, 0.5, wz, '#fde047', 2.4, 0.28);
        break;
      }
      default:
        break;
    }
  }

  private spawnBurst(
    x: number,
    y: number,
    z: number,
    colorHex: string,
    count: number,
    maxSpeed: number,
    splinter: boolean,
  ): void {
    const col = new THREE.Color(colorHex);
    for (let i = 0; i < count; i++) {
      const mat = new THREE.MeshStandardMaterial({
        color: col,
        roughness: 0.4,
        transparent: true,
        opacity: 1,
      });
      const mesh = new THREE.Mesh(splinter ? this.boxGeo : this.sphereGeo, mat);
      mesh.position.set(x, y, z);
      const scale = 0.6 + Math.random() * 0.85;
      mesh.scale.setScalar(scale);
      mesh.castShadow = true;
      this.vfxGroup.add(mesh);

      const a = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.4;
      const spd = (0.35 + Math.random() * 0.65) * maxSpeed;
      const maxLife = 0.35 + Math.random() * 0.42;
      this.particles.push({
        mesh,
        vx: Math.cos(a) * spd,
        vy: 2.5 + Math.random() * 4.5,
        vz: Math.sin(a) * spd,
        vrotX: (Math.random() - 0.5) * 16,
        vrotY: (Math.random() - 0.5) * 16,
        vrotZ: (Math.random() - 0.5) * 16,
        life: maxLife,
        maxLife,
        gravity: 16,
      });
    }
  }

  private spawnShockwave(
    x: number,
    y: number,
    z: number,
    colorHex: string,
    maxScale: number,
    maxLife: number,
  ): void {
    const mesh = new THREE.Mesh(
      new THREE.RingGeometry(0.75, 1.0, 28),
      new THREE.MeshBasicMaterial({
        color: new THREE.Color(colorHex),
        transparent: true,
        opacity: 0.9,
        side: THREE.DoubleSide,
        forceSinglePass: true, // flat, so one pass is enough
        depthWrite: false,
      }),
    );
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(x, y, z);
    mesh.scale.setScalar(0.25);
    this.vfxGroup.add(mesh);
    this.shockwaves.push({ mesh, maxScale, life: maxLife, maxLife });
  }

  public stepVfx(dt: number): void {
    this.animTime += dt;
    this.shakeMagnitude = Math.max(0, this.shakeMagnitude - dt * 2.8);

    // Step 3D particles with gravity & floor bounce
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.life -= dt;
      if (p.life <= 0) {
        this.vfxGroup.remove(p.mesh);
        (p.mesh.material as THREE.Material).dispose();
        this.particles.splice(i, 1);
        continue;
      }
      p.vy -= p.gravity * dt;
      p.mesh.position.x += p.vx * dt;
      p.mesh.position.y += p.vy * dt;
      p.mesh.position.z += p.vz * dt;
      if (p.mesh.position.y < 0.1) {
        p.mesh.position.y = 0.1;
        p.vy = -p.vy * 0.35;
        p.vx *= 0.72;
        p.vz *= 0.72;
      }
      p.mesh.rotation.x += p.vrotX * dt;
      p.mesh.rotation.y += p.vrotY * dt;
      p.mesh.rotation.z += p.vrotZ * dt;
      (p.mesh.material as THREE.MeshStandardMaterial).opacity = Math.min(1, (p.life / p.maxLife) * 1.4);
    }

    this.deaths.update(dt);
    this.fx?.update(dt, this.camera);
    this.look?.animate(dt, this.floorsNow);

    // Step shockwaves
    for (let i = this.shockwaves.length - 1; i >= 0; i--) {
      const s = this.shockwaves[i];
      s.life -= dt;
      if (s.life <= 0) {
        this.vfxGroup.remove(s.mesh);
        s.mesh.geometry.dispose();
        (s.mesh.material as THREE.Material).dispose();
        this.shockwaves.splice(i, 1);
        continue;
      }
      const prog = 1 - s.life / s.maxLife;
      const eased = 1 - Math.pow(1 - prog, 3);
      s.mesh.scale.setScalar(0.25 + s.maxScale * eased);
      (s.mesh.material as THREE.MeshBasicMaterial).opacity = (s.life / s.maxLife) * 0.75;
    }

    // Step dash ghosts
    for (let i = this.ghosts.length - 1; i >= 0; i--) {
      const g = this.ghosts[i];
      g.life -= dt;
      if (g.life <= 0) {
        this.vfxGroup.remove(g.mesh);
        (g.mesh.material as THREE.Material).dispose();
        this.ghosts.splice(i, 1);
        continue;
      }
      const frac = g.life / g.maxLife;
      (g.mesh.material as THREE.MeshBasicMaterial).opacity = frac * 0.42;
      g.mesh.scale.setScalar(0.7 + 0.35 * frac);
    }

    // Subtle shimmer on recessed water ponds
    const shimmer = 0.3 + Math.sin(this.animTime * 2.8) * 0.08;
    for (const wm of this.waterMeshes) {
      (wm.material as THREE.MeshStandardMaterial).emissiveIntensity = shimmer;
    }
    // Portal curtain shimmer (the game scrolls its UVs), and Teleportal.Flash: 0.5 s in the user's
    // colour, easing back (Easing.EaseOut(flashTime / flashDuration)).
    const flick = 0.7 + Math.sin(this.animTime * 9.1) * 0.12 + Math.sin(this.animTime * 23.7) * 0.08;
    const fl = this.portalFlash;
    const f = fl ? Math.max(0, 1 - (this.animTime - fl.t0) / 0.5) : 0;
    if (fl && f <= 0) this.portalFlash = null;
    const base = new THREE.Color(0x2fe6ff);
    for (const m of this.teleportalMats) {
      m.emissiveIntensity = flick + f * 1.4;
      if (fl) {
        m.color.copy(base).lerp(fl.color, f * f);
        m.emissive.copy(m.color);
      }
    }
  }

  /**
   * FallingFloor.Update and TrapFloor.Update: the tile shivers and lights up, drops out of sight with whatever
   * stands on it, and a trap floor comes back up. `t`: seconds in this phase.
   */
  private poseTile(kind: 'tile' | 'trap', i: number, phase: number, t: number): void {
    const pivot = (kind === 'tile' ? this.tilePivots : this.trapPivots)[i];
    if (!pivot) return;
    const key = `${kind}${i}`;
    const was = this.tileWas.get(key);
    if (!phase && !was) return; // most tiles, most of the time
    const rest = (pivot.userData.rest ??= pivot.position.clone()) as THREE.Vector3;
    const trap = kind === 'trap';
    const ease = (k: number): number => Math.sin((Math.PI / 2) * Math.min(1, Math.max(0, k)));
    const drop = (trap ? 5 : 6) / WU_PER_PD;
    const [warn, fall] = trap ? [2.5, 1] : [2, 0.75];
    let [y, glow, shake] = [0, 0, 0];
    if (phase === 1) {
      const k = Math.min(1, t / warn);
      glow = trap ? k ** 3 : k;
      shake = trap ? 0.25 * (0.25 + 0.75 * k) : 0.2;
    } else if (phase === 2) [y, glow] = [-drop * ease(t / fall), 1];
    else if (phase === 3) [y, glow] = [-drop, trap ? 1 - Math.min(1, t / 4) : 1];
    else if (phase === 4) y = -drop * (1 - ease(t / 0.5));
    // The game picks a new spot every 10 ms or so and is there the next frame
    const jump = (): number => ((Math.random() * 2 - 1) * shake) / WU_PER_PD;
    pivot.position.set(rest.x + jump(), rest.y + y, rest.z + jump());
    pivot.visible = phase !== 3;
    this.look?.flashTile(kind, i, glow * 0.5);
    if (trap && was && phase === 2 && was.y > -1 / WU_PER_PD && y <= -1 / WU_PER_PD) {
      const size = ['TileSplash', 'TileSplashMedium', 'TileSplashLarge'][this.arenaNow?.trap_floors?.[i]?.size ?? 0];
      this.fx?.play(size, rest.x, 0, rest.z);
    }
    if (phase) this.tileWas.set(key, { phase, y, t });
    else this.tileWas.delete(key);
  }

  /** A tram or cart where the sim has it; the bull also hops along (MovingObstacleBull). */
  private posePath(i: number, m: { x: number; y: number; angle: number }): void {
    const pivot = this.pathPivots[i];
    if (!pivot) return;
    pivot.position.set(m.x, 0, -m.y);
    pivot.rotation.y = m.angle + ((pivot.userData.turn as number | undefined) ?? 0);
    if (!this.arenaNow?.path_movers?.[i]?.bull) return;
    const hop = (this.animTime * 3) % 1;
    pivot.position.y = Math.max(0, curveAt(BULL_HOP, hop)) / WU_PER_PD;
    const t = this.animTime - this.bullJiggle;
    const [flat, tall] = t < 1 ? [curveAt(BULL_FLAT, t), curveAt(BULL_TALL, t)] : [1, 1];
    pivot.scale.set(flat, tall, flat);
  }

  /** SinkWhenStoodOn: a gondola dips under whoever stands in it. */
  private poseSinks(frame: FrameSnapshot): void {
    this.arenaNow?.sink_floors?.forEach((s, i) => {
      const pivot = this.sinkPivots[i];
      if (!pivot) return;
      const down = frame.players.some((p) => p.alive && !p.falling && !p.dashing && this.onShapes([this.floors[s.floor]], p.x, p.y));
      const d = (this.dips[i] ??= { down: false, from: 0, t: -9, depth: 0 });
      if (down !== d.down) this.dips[i] = { down, from: d.depth, t: this.animTime, depth: d.depth };
      const now = this.dips[i];
      const k = Math.min(1, (this.animTime - now.t) / (down ? s.down : s.up));
      now.depth = now.from + ((down ? 1 : 0) - now.from) * Math.sin((Math.PI / 2) * k);
      pivot.position.y = (-s.depth * now.depth) / WU_PER_PD;
    });
  }

  /** Manhole.SpinCoroutine: the lid jumps up and turns over when someone goes in or comes out. */
  private poseManholes(frame: FrameSnapshot): void {
    for (const p of frame.players) {
      const [way, , hole] = p.manhole ?? [0, 0, 0];
      if (way && way !== this.inHole.get(p.id)) {
        const at = this.arenaNow?.manholes?.[hole];
        const lid = this.manholePivots[hole]?.userData.lid as THREE.Object3D | undefined;
        // the axis lies across the way in, or out
        const [dx, dy] = way === 1 && at ? [at.x - p.x, at.y - p.y] : [Math.cos(p.facing), Math.sin(p.facing)];
        const l = Math.hypot(dx, dy) || 1;
        if (lid) this.lids[hole] = { t0: this.animTime, axis: new THREE.Vector3(-dy / l, 0, -dx / l), from: lid.quaternion.clone() };
        if (way === 2) this.fx?.play('ExitManhole', p.x, 0, -p.y, { color: this.actorColor(p.id) });
      }
      this.inHole.set(p.id, way);
    }
    this.lids.forEach((l, i) => {
      const lid = this.manholePivots[i]?.userData.lid as THREE.Object3D | undefined;
      if (!lid) return;
      const k = Math.min(1, (this.animTime - l.t0) / 0.5);
      lid.quaternion.setFromAxisAngle(l.axis, curveAt(LID_TURN, k) * Math.PI).multiply(l.from);
      lid.position.y = (Math.max(0, curveAt(LID_HOP, k)) * 1.6) / WU_PER_PD;
      if (k >= 1) delete this.lids[i];
    });
  }

  /** A disguised player looks like the nearest crate or pot (Player.TurnOnDisguise picks nearby scenery). */
  private showDisguise(p: PlayerSnapshot, on: boolean): void {
    let g = this.disguises.get(p.id);
    if (!on) {
      if (g) this.scene.remove(g);
      this.disguises.delete(p.id);
      return;
    }
    if (!g) {
      const at = new THREE.Vector3(p.x, 0, -p.y);
      const pos = new THREE.Vector3();
      let best: THREE.Object3D | null = null;
      let bestD = Infinity;
      for (const m of this.propMeshes.values()) {
        const d = m.getWorldPosition(pos).distanceTo(at);
        if (d < bestD) [best, bestD] = [m, d];
      }
      g = new THREE.Group();
      const body = best ? (best as THREE.Object3D).clone() : createBambooCluster3D(0.6);
      body.position.set(0, 0, 0);
      body.visible = true;
      g.add(body);
      this.scene.add(g);
      this.disguises.set(p.id, g);
    }
    g.position.set(p.x, 0, -p.y);
  }

  private ensureArenaLoaded(arena: ArenaData): void {
    const key = `${arena.id}:${arena.biome ?? ''}:${arena.solid_walls.length}:${arena.breakable_props.length}:${arena.lethal_hazards.length}`;
    if (key === this.loadedArenaKey) return;
    this.loadedArenaKey = key;
    this.mapTurn = (-(arena.box_rot_deg ?? 0) * Math.PI) / 180;
    this.cliffMap = !!arena.lethal_hazards?.some((h) => h.kind === 'cliff') && !arena.lethal_hazards.some((h) => h.kind === 'water');
    setCharacterLights(null);
    this.arenaId = arena.id;
    this.portals = (arena.teleportals ?? []).map(({ shape }) => {
      const c = getShapeCenterAndSize(shape);
      return { x: c.cx, y: c.cy };
    });
    this.wetFloors = arena.wet_floor_shapes ?? [];
    this.floors = arena.floor_shapes ?? [];
    this.arenaNow = arena;
    this.sound.cues.setArena(arena);
    this.propGone.clear();
    this.loose = new Set([...(arena.moving_floors ?? []), ...(arena.falling?.tiles ?? [])].flatMap((m) => m.floors ?? []));
    for (const t of arena.trap_floors ?? []) this.loose.add(t.floor);
    this.movingFloor = new Set((arena.moving_floors ?? []).flatMap((m) => m.floors ?? []));
    this.fx?.dispose();
    this.fx = null;
    this.actorFx.clear();
    this.wallState = [];
    this.switchOn = [];

    if (this.arenaGroup) {
      this.scene.remove(this.arenaGroup);
      this.arenaDispose?.();
    }
    this.look = null;
    this.fill.visible = true;
    this.outerGroundMesh.visible = true;
    this.dirLight.position.set(16, 38, 18);
    this.dirLight.target.position.set(0, 0, 0);
    const built = buildArena3D(arena);
    this.arenaGroup = built.group;
    this.arenaDispose = built.dispose;
    this.propMeshes = built.propMeshes;
    this.waterMeshes = built.waterMeshes;
    this.movingWallMeshes = built.movingWallMeshes;
    this.switchMeshes = built.switchMeshes;
    this.teleportalMats = built.teleportalMats;
    this.rotatorPivots = built.rotatorPivots;
    this.turnPivots = built.turnPivots;
    this.floorPivots = built.floorPivots;
    this.tilePivots = built.tilePivots;
    this.trapPivots = built.trapPivots;
    this.pathPivots = built.pathPivots;
    [this.sinkPivots, this.manholePivots] = [[], []];
    this.tileWas.clear();
    [this.dips, this.lids] = [[], []];
    this.inHole.clear();
    for (const g of this.disguises.values()) this.scene.remove(g);
    this.disguises.clear();
    this.scene.add(this.arenaGroup);

    // Apply biome-specific sky, fog, lighting, and seamless outer meadow / misty water / clouds
    const biome = built.biome;
    const bgCol = new THREE.Color(biome.bgHex);
    this.scene.background = bgCol;
    this.scene.fog = new THREE.Fog(bgCol, 72, 165);
    const isElevated = biome.isElevatedPlatform ?? (biome.kind !== 'meadow' && biome.kind !== 'red_forest');
    const outerMat = this.outerGroundMesh.material as THREE.MeshStandardMaterial;
    outerMat.color.set(biome.outerGroundHex);
    outerMat.roughness = biome.outerGroundRoughness ?? (isElevated ? 0.28 : 0.94);
    outerMat.metalness = isElevated && biome.hazardStyle !== 'cloud' ? 0.12 : 0.0;
    this.outerGroundMesh.position.y = biome.outerGroundY ?? (isElevated ? -1.6 : -0.02);
    this.hemiLight.groundColor.set(biome.hemiGroundHex ?? (biome.kind === 'temple' ? '#8b90c4' : '#b8e878'));

    // Adjust directional shadow camera to tightly wrap this arena
    const w = arena.bounds.max_x - arena.bounds.min_x;
    const h = arena.bounds.max_y - arena.bounds.min_y;
    const halfExt = Math.max(w, h) * 0.62 + 4;
    this.dirLight.shadow.camera.left = -halfExt;
    this.dirLight.shadow.camera.right = halfExt;
    this.dirLight.shadow.camera.top = halfExt;
    this.dirLight.shadow.camera.bottom = -halfExt;
    this.dirLight.shadow.camera.updateProjectionMatrix();

    this.holdUntil = performance.now() + 10000;
    this.lookPending = true;
    this.compiled = null;
    this.warming = null;
    void loadGameLook(arena).then((look) => {
      if (!look && this.loadedArenaKey === key) this.lookPending = false;
      if (!look) return;
      if (this.loadedArenaKey !== key) look.dispose(); // the map changed while this one loaded
      else this.useGameLook(look, halfExt);
    });
  }

  /** Swap our drawing of the map for the game's. */
  private useGameLook(look: GameLook, halfExt: number): void {
    if (this.arenaGroup) this.scene.remove(this.arenaGroup);
    this.arenaDispose?.();
    this.look = look;
    setCharacterLights(look.lights);
    void loadGameFx().then((doc) => {
      if (this.look === look) this.lookPending = false;
      if (!doc || this.look !== look || this.fx) return;
      const a1 = (c: readonly number[] | undefined): number[] => [...(c ?? [0.7, 0.7, 0.7]), 1];
      this.fx = new GameFx(doc, look.toViewer, { dust: a1(look.colors.dustColor), water: a1(look.colors.waterColor) });
      const warm = this.fx.warm();
      if (this.fx.book) warm.add(...GameBook.samples(this.fx.book));
      this.setKeepers(warm);
      this.fx.addMap(this.arenaId);
      this.scene.add(this.fx.group);
    });
    this.arenaGroup = look.group;
    this.arenaDispose = look.dispose;
    this.propMeshes = look.propMeshes;
    this.movingWallMeshes = look.movingWallMeshes;
    this.switchMeshes = look.switchMeshes;
    this.rotatorPivots = look.rotatorPivots;
    this.turnPivots = look.turnPivots;
    this.floorPivots = look.floorPivots;
    this.tilePivots = look.tilePivots;
    this.trapPivots = look.trapPivots;
    this.pathPivots = look.pathPivots;
    this.sinkPivots = look.sinkPivots;
    this.manholePivots = look.manholePivots;
    this.waterMeshes = [];
    this.teleportalMats = [];
    this.scene.add(look.group);
    this.scene.background = look.background;
    this.scene.fog = null;
    this.outerGroundMesh.visible = false;
    this.fill.visible = false;
    this.dirLight.target.position.set(0, 0, 0);
    this.dirLight.position.copy(look.sunDir).multiplyScalar(-60);
    this.dirLight.shadow.camera.near = 1;
    this.dirLight.shadow.camera.far = 120;
    this.dirLight.shadow.mapSize.set(4096, 4096);
    this.dirLight.shadow.map?.dispose();
    this.dirLight.shadow.map = null;
    const s = halfExt + 6;
    Object.assign(this.dirLight.shadow.camera, { left: -s, right: s, top: s, bottom: -s });
    this.dirLight.shadow.camera.updateProjectionMatrix();
  }

  private fitCamera(arena: ArenaData, width: number, height: number): void {
    const aspect = Math.max(0.5, width / Math.max(1, height));
    if (Math.abs(this.camera.aspect - aspect) > 1e-4) {
      this.camera.aspect = aspect;
      this.camera.updateProjectionMatrix();
    }

    const arenaW = Math.max(10, arena.bounds.max_x - arena.bounds.min_x) + 3.0;
    const arenaH = Math.max(10, arena.bounds.max_y - arena.bounds.min_y) + 3.0;
    const midX = (arena.bounds.min_x + arena.bounds.max_x) * 0.5;
    const midZ = -((arena.bounds.min_y + arena.bounds.max_y) * 0.5);

    // ~52 degree isometric pitch down toward the arena deck
    const pitchRad = (52 * Math.PI) / 180;
    const vFovRad = (this.camera.fov * Math.PI) / 180;
    const hFovRad = 2 * Math.atan(Math.tan(vFovRad * 0.5) * aspect);

    // Distance needed to frame both arena width and foreshortened arena depth cleanly
    const distForH = (arenaH * Math.sin(pitchRad) * 0.56) / Math.tan(vFovRad * 0.5) + arenaH * 0.25;
    const distForW = (arenaW * 0.54) / Math.tan(hFovRad * 0.5);
    const dist = Math.max(distForH, distForW);

    this.baseCamLook.set(midX, 0, midZ + 0.6);
    const horizDist = Math.cos(pitchRad) * dist + 1.0;
    this.baseCamPos.set(midX, Math.sin(pitchRad) * dist, midZ + horizDist);

    const sx = this.shakeMagnitude > 0.01 ? (Math.random() - 0.5) * this.shakeMagnitude : 0;
    const sz = this.shakeMagnitude > 0.01 ? (Math.random() - 0.5) * this.shakeMagnitude : 0;
    this.camera.position.set(this.baseCamPos.x + sx, this.baseCamPos.y, this.baseCamPos.z + sz);
    this.camera.lookAt(this.baseCamLook.x + sx * 0.4, 0, this.baseCamLook.z + sz * 0.4);
  }

  private adaptPixelRatio(): void {
    const now = performance.now();
    const dt = this.lastRenderAt ? now - this.lastRenderAt : 16.7;
    this.lastRenderAt = now;
    if (dt > 250) return; // tab was hidden / paused; not a perf signal
    this.frameMsAvg += (dt - this.frameMsAvg) * 0.05;
    if (now - this.lastDprChangeAt < 1500) return;
    const maxDpr = Math.min(window.devicePixelRatio || 1, 2);
    let next = this.pixelRatio;
    if (this.frameMsAvg > 22 && next > 1) next = Math.max(1, next - 0.25);
    else if (this.frameMsAvg < 12 && next < maxDpr) next = Math.min(maxDpr, next + 0.25);
    if (next !== this.pixelRatio) {
      this.pixelRatio = next;
      this.lastDprChangeAt = now;
      this.renderer.setPixelRatio(next);
    }
  }

  /** While the game is paused the camera rests and stands back a little (UIMenuPause: 17.5 degrees for 16, in 0.15 s). */
  public still = false;
  /** How many times as fast the match runs; the camera keeps up. */
  public speed = 1;
  private standBack = 0;

  /** The round starts: the camera moves in from the whole map, as in the game. */
  public openCamera(): void {
    this.gameCam.open();
  }

  /** Where a point of the arena is on the canvas, in CSS pixels; `up` in the game's own units. */
  public toScreen(x: number, y: number, up: number): { x: number; y: number } {
    const v = new THREE.Vector3(x, up / WU_PER_PD, -y).project(this.camera);
    return { x: (v.x * 0.5 + 0.5) * this.canvas.clientWidth, y: (-v.y * 0.5 + 0.5) * this.canvas.clientHeight };
  }

  public render(arena: ArenaData, frame: FrameSnapshot, opts: RenderOptions): void {
    const width = this.canvas.clientWidth || 960;
    const height = this.canvas.clientHeight || 600;
    this.adaptPixelRatio();
    const dpr = this.pixelRatio;
    if (
      this.canvas.width !== Math.round(width * dpr) ||
      this.canvas.height !== Math.round(height * dpr)
    ) {
      this.renderer.setSize(width, height, false);
    }

    this.ensureArenaLoaded(arena);
    {
      const aspect = Math.max(0.5, width / Math.max(1, height));
      if (Math.abs(this.camera.aspect - aspect) > 1e-4) {
        this.camera.aspect = aspect;
        this.camera.updateProjectionMatrix();
      }
      const now = performance.now();
      const camDt = this.lastRenderMs ? (now - this.lastRenderMs) / 1000 : 0;
      this.lastRenderMs = now;
      if (frame.players.length === 0) {
        this.camera.fov = 38;
        this.camera.near = 0.5;
        this.camera.far = 240;
        this.camera.updateProjectionMatrix();
        this.fitCamera(arena, width, height); // no fighters: frame the whole arena
      } else {
        this.gameCam.update(arena, frame, opts.activePlayers ?? frame.players.length, this.camera, this.still ? 0 : camDt * this.speed);
        const back = Math.min(1, Math.max(0, this.standBack + (this.still ? camDt : -camDt) / 0.15));
        if (back !== this.standBack || this.camera.zoom !== 1) {
          this.standBack = back;
          this.camera.zoom = 1 / (1 + (back * (2 - back)) * (Math.tan((8.75 * Math.PI) / 180) / Math.tan((8 * Math.PI) / 180) - 1));
          this.camera.updateProjectionMatrix();
        }
      }
      // fog band follows the (much farther) game camera so the arena itself stays clear
      if (this.scene.fog instanceof THREE.Fog) {
        const camDist = this.camera.position.length() + 10;
        this.scene.fog.near = camDist + 25;
        this.scene.fog.far = camDist + 140;
      }
    }

    const brokenSet = new Set(frame.broken_prop_ids);

    // 1. Update breakable prop visibility
    this.look?.sways?.touch(frame);
    [this.floorsNow, this.tilesNow, this.trapsNow] = [frame.moving_floors, frame.falling_tiles, frame.trap_floors];
    for (const [id, mesh] of this.propMeshes.entries()) {
      const gone = brokenSet.has(id);
      const was = this.propGone.get(id);
      if (gone && was === false) this.breakProp(id, mesh, frame);
      if (!gone && was) this.look?.mend(id);
      this.propGone.set(id, gone);
      mesh.visible = !gone;
    }

    // 1b. Sliding walls follow the sim; switches sink while their cooldown runs (just hit).
    for (const mw of frame.moving_walls ?? []) {
      const mesh = this.movingWallMeshes.get(mw.wall_index);
      if (mesh) mesh.position.set(mw.x, mesh.position.y, -mw.y);
      if (this.wallState[mw.wall_index] === 'Moving' && mw.state === 'Static') this.gameCam.shake(0.2, 0.25); // MovingObstacle
      this.wallState[mw.wall_index] = mw.state ?? '';
    }
    frame.rotators?.forEach((r, i) => {
      const pivot = this.rotatorPivots[i];
      if (pivot) pivot.rotation.y = r.angle;
    });
    frame.turntables?.forEach((deg, i) => {
      const pivot = this.turnPivots[i];
      if (pivot) pivot.rotation.y = THREE.MathUtils.degToRad(deg - (this.look ? 0 : this.arenaNow!.turntables![i].angle_deg));
    });
    frame.moving_floors?.forEach((f, i) => {
      const pivot = this.floorPivots[i];
      if (!pivot) return;
      pivot.position.set(f.x, 0, -f.y);
      pivot.rotation.y = f.angle;
    });
    frame.falling_tiles?.forEach(([phase, t], i) => this.poseTile('tile', i, phase, t));
    frame.trap_floors?.forEach(([phase, t], i) => this.poseTile('trap', i, phase, t));
    frame.path_movers?.forEach((m, i) => this.posePath(i, m));
    this.poseSinks(frame);
    this.poseManholes(frame);
    const cds = frame.switch_cooldowns ?? [];
    this.switchMeshes.forEach((sw, i) => {
      // Switch.cs: Animator "Activated" is true while cooldownTimer > 0 (0.5 s), the lever glows
      const on = (cds[i] ?? 0) > 0;
      if (on && !this.switchOn[i]) {
        this.gameCam.shake(0.2, 0.1); // Switch.Activate
        const at = sw.getWorldPosition(new THREE.Vector3());
        let best = Infinity;
        for (const p of frame.players) {
          // whoever stands or has a disc nearest to it
          for (const q of [p, ...frame.boomerangs.filter((b) => b.owner_id === p.id)]) {
            const d = Math.hypot(q.x - at.x, -q.y - at.z);
            if (p.alive && d < best) [best, this.switchBy[i]] = [d, p.id];
          }
        }
      }
      this.switchOn[i] = on;
      const by = this.actorColor(this.switchBy[i] ?? 0);
      this.look?.poseSwitch(i, on, this.animTime, { r: by[0], g: by[1], b: by[2] });
      const pivot = sw.userData.pivot as THREE.Object3D | undefined;
      if (pivot) pivot.rotation.y += ((on ? -0.32 : 0.32) - pivot.rotation.y) * 0.35;
      const km = sw.userData.knobMat as THREE.MeshStandardMaterial | undefined;
      if (km) km.emissiveIntensity = on ? 0.9 : 0.15;
    });

    // 2. Update fighters
    const charDt = this.charLast < 0 ? 0 : Math.max(0, Math.min(0.1, this.animTime - this.charLast));
    this.charLast = this.animTime;
    const activeCount = opts.activePlayers ?? frame.players.length;
    const seenPlayers = new Set<number>();
    const decoys = (frame.decoys ?? []).map((d) => decoyAsPlayer(d, frame.players));
    for (const p of [...frame.players, ...decoys]) {
      seenPlayers.add(p.id);
      let rig = this.fighters.get(p.id);
      const slot = p.id % DECOY_ID;
      const charKey = slotCharacterKey(slot);
      const look = slotLook(slot);
      if (rig && rig.root.userData.slotCharKey !== undefined && rig.root.userData.slotCharKey !== look) {
        // the slot's character was changed (Bot Match picker): rebuild its model
        this.scene.remove(rig.root);
        this.fighters.delete(p.id);
        rig = undefined;
      } else if (rig && rig.root.userData.slotCharKey === undefined && charKey !== slot) {
        this.scene.remove(rig.root);
        this.fighters.delete(p.id);
        rig = undefined;
      }
      if (!rig) {
        rig = createFighterRig(charKey, { hatId: slotHat(slot) ?? 'none' });
        rig.root.userData.slotCharKey = look;
        this.scene.add(rig.root);
        this.fighters.set(p.id, rig);
      }

      // The sim kills a falling player partway through the fall (fall_timer freezes), but the
      // game keeps playing the drop, so keep falling players visible until it finishes.
      const fallT0 = this.fallStartTime.get(p.id);
      const fallDur = p.fall_duration && p.fall_duration > 0 ? p.fall_duration : 0.7;
      const stillDropping = !!p.falling && (fallT0 === undefined || this.animTime - fallT0 < fallDur);
      // the game's own model, if there is one: it also plays its own deaths and leaves the body lying there
      const dropped = !p.alive && !stillDropping;
      const own = this.gameChars.get(p.id)?.char;
      if (own && dropped && !own.dead) own.die('gone', null, p.facing, this.mapTurn);
      const absent = slot >= activeCount || !!opts.hidden?.has(slot);
      const isOwn = this.poseGameChar(p, charKey, charDt, !absent && !(p.disguised && !p.falling), opts.winnerId != null && opts.winnerId === p.id);
      if (!absent && !p.disguised) this.actorEffects(p, charDt);
      if (absent || dropped) {
        rig.root.visible = false;
        this.showDisguise(p, false);
        continue;
      }
      const hidden = !!p.disguised && !p.falling;
      this.showDisguise(p, hidden);
      if (hidden) {
        rig.root.visible = false;
        continue;
      }

      rig.root.visible = true;
      rig.root.position.set(p.x, 0, -p.y);
      // just came out of a teleportal: pop back in from small (stands in for the game's "Teleport" clip)
      const tpT = this.tpPop.get(p.id);
      if (tpT !== undefined) {
        const k = (this.animTime - tpT) / 0.3;
        if (k >= 1) {
          this.tpPop.delete(p.id);
          rig.root.scale.setScalar(1);
        } else {
          rig.root.scale.setScalar(0.35 + 0.65 * (1 - (1 - k) * (1 - k)));
        }
      }
      rig.root.rotation.y = p.facing;

      // Walk / idle: each character's own Walk and Idle clips (Hips_CTRL bone, see walkClip.ts).
      // Actor.UpdateAnimation: MoveSpeed = min(|v| / 11 wu/s, 2), 0 while lunging; the walk state plays
      // at MoveSpeed x from idle when MoveSpeed > 0.25 (0.2 s crossfade) and returns below 0.25 (0.1 s).
      // Each stop flips WalkOffset 0 <-> 0.5 so the next walk starts on the other foot.
      const speed = Math.hypot(p.vx, p.vy);
      const wa = this.walkAnim.get(p.id) ?? { phase: 0, idlePhase: (p.id * 0.37) % 1, weight: 0, lastT: this.animTime, offset: 0, moving: false };
      this.walkAnim.set(p.id, wa);
      const fdt = Math.min(0.1, Math.max(0, this.animTime - wa.lastT));
      wa.lastT = this.animTime;
      let moveSpeed = Math.min((speed * 1.7556) / 11, 2);
      if (p.lunging) moveSpeed = 0;
      const walking = moveSpeed > 0.25 && !p.dashing && !p.stunned;
      if (walking && !wa.moving) wa.phase = wa.offset;
      if (!walking && wa.moving) wa.offset = wa.offset === 0 ? 0.5 : 0;
      wa.moving = walking;
      const charId: string = rig.root.userData.charId ??
        (rig.root.userData.charId = (() => { let id = ''; rig.root.traverse((o) => { if (!id && o.userData.characterId) id = String(o.userData.characterId); }); return id; })());
      const wc = walkClipFor(charId);
      const ic = idleClipFor(charId);
      if (walking) wa.phase = (wa.phase + (fdt * moveSpeed) / wc.dur) % 1;
      wa.idlePhase = (wa.idlePhase + (fdt * IDLE_STATE_SPEED) / ic.clip.dur) % 1;
      wa.weight = walking ? Math.min(1, wa.weight + fdt / 0.2) : Math.max(0, wa.weight - fdt / 0.1);
      const w = wa.weight;
      const mix = (k: 'lift' | 'twist' | 'roll' | 'pitch') =>
        sampleClip(wc[k], wa.phase) * w + sampleClip(ic.clip[k], wa.idlePhase) * ic.scale * (1 - w);
      const bodyH: number = rig.root.userData.bodyH ??
        (rig.root.userData.bodyH = new THREE.Box3().setFromObject(rig.bodyGroup).max.y || 1.2);
      // Game axes -> viewer (x forward, y up, z side): twist about up, roll about forward, pitch about side
      const lift = mix('lift') * bodyH;
      rig.bodyGroup.position.y = lift;
      rig.bodyGroup.rotation.y = THREE.MathUtils.degToRad(mix('twist'));
      rig.bodyGroup.rotation.x = THREE.MathUtils.degToRad(mix('roll'));
      rig.bodyGroup.rotation.z = THREE.MathUtils.degToRad(mix('pitch'));
      // feet stay on the ground while the body hops, stepping in time with the walk
      if (!rig.root.userData.feet) {
        const feet: THREE.Object3D[] = [];
        rig.root.traverse((o) => { if (o.userData.walkFoot !== undefined) feet.push(o); });
        rig.root.userData.feet = feet;
      }
      for (const foot of rig.root.userData.feet as THREE.Object3D[]) {
        const step = Math.sin(2 * Math.PI * wa.phase) * (foot.userData.walkFoot > 0 ? 1 : -1);
        foot.position.x = foot.userData.baseX + step * 0.08 * w;
        foot.position.y = 0.085 - lift + Math.max(0, step) * 0.04 * w;
      }

      // Dash hop (game DashStart + DashEnd clips): applied by this.movement below.
      trackCombat(rig.root, p, this.animTime);
      updateVfx(rig.root, p, this.animTime, !this.fx);
      if (!p.falling) {
        rig.bodyGroup.visible = true;
        resetFallPose(rig);
        this.fallStartY.delete(p.id);
        this.fallStartTime.delete(p.id);
      }
      if (p.falling) {
        // Off the edge: the fighter turns to the camera, does a short surprised hop (arms-up
        // stretch at the top), then drops into the water, which splashes as it goes under.
        if (!this.fallStartTime.has(p.id)) {
          this.fallStartTime.set(p.id, this.animTime);
          this.fallSplashed.delete(p.id);
        }
        const t = this.animTime - (this.fallStartTime.get(p.id) ?? this.animTime);
        const start = this.fallStartY.get(p.id) ?? this.prevBodyY.get(p.id) ?? 0;
        this.fallStartY.set(p.id, start);
        // Hip height from the game's "Fall" AnimationClip (path_id 1342), x MODEL_TO_WORLD (anim/deaths.ts).
        const dy = fallDy(t);
        rig.root.rotation.y = -Math.PI / 2; // face the camera like the game
        rig.bodyGroup.rotation.x = 0;
        rig.bodyGroup.rotation.y = 0;
        rig.bodyGroup.rotation.z = 0;
        applyFallPose(rig, t); // ~20 deg back-lean, arms thrown up 0.43-0.63 s
        rig.bodyGroup.position.y = start + dy;
        const rising = t < 0.33;
        rig.bodyGroup.scale.set(rising ? 0.92 : 0.95, rising ? 1.14 : 1.06, rising ? 0.92 : 0.95);
        const SUBMERGED_T = 0.62;
        rig.bodyGroup.visible = t < SUBMERGED_T;
        if (t >= 0.55 && !this.fallSplashed.has(p.id)) {
          this.fallSplashed.add(p.id);
          const wx = p.x;
          const wz = -p.y;
          this.sound.play(this.cliffMap ? 'environment/cloud_puff' : 'death/splash_medium', { x: p.x, y: p.y });
          if (this.fx && this.cliffMap) {
            this.fx.play('CloudPuff', wx, -8 / WU_PER_PD, wz, { color: [...(this.look?.colors.cloudColor ?? [1, 1, 1]), 1] });
            continue;
          }
          if (this.fx) {
            this.fx.play('Splash', wx, 0, wz);
            this.fx.play('WaterBubbles', wx, 0, wz);
            continue;
          }
          this.spawnShockwave(wx, 0.05, wz, '#bae6fd', 1.6, 0.9);
          this.spawnShockwave(wx, 0.05, wz, '#e0f2fe', 2.4, 1.1);
          this.spawnBurst(wx, 0.3, wz, '#7dd3fc', 16, 4.5, true);
          this.spawnBurst(wx, 0.3, wz, '#e0f2fe', 8, 3.0, true);
        }
      } else if (applyCombatPose(rig.root, rig.bodyGroup, p, this.animTime)) {
        // aim / melee / disarm / stunned / telekinesis (anim/combat.ts)
      } else {
        rig.bodyGroup.scale.set(1, 1, 1);
      }

      // Movement clips (dash/DashEnd, walk squash, breathing, arms, Appear, Hero): anim/movement.ts
      this.movement.apply(p, rig.bodyGroup, rig.root, {
        now: this.animTime, walkWeight: w, walkPhase: wa.phase, idlePhase: wa.idlePhase,
        isWinner: opts.winnerId != null && opts.winnerId === p.id,
      });

      this.prevBodyY.set(p.id, rig.bodyGroup.position.y);
      if (isOwn) {
        rig.bodyGroup.removeFromParent(); // hidden is not enough: three.js still updates all its parts
        if (rig.contactShadow) rig.contactShadow.visible = false;
      } else if (!rig.bodyGroup.parent) rig.root.add(rig.bodyGroup);

      // Held boomerangs
      rig.heldRangs[0].visible = p.boomerangs_held >= 1;
      rig.heldRangs[1].visible = p.boomerangs_held >= 2;

      // Melee slash: the game's MeleeRightPFX timing. 4 additive particles burst at the attack,
      // lifetime 0.17 s; UV frame = 7 * curve(t) with curve keys (0,0) (0.406,0.428)
      // (0.694,0.426) (1,1) -> sweep in, hold the full crescent, then erase; alpha
      // 0.534 * lerp(0.39, 0.04, t) per particle.
      const SLASH_TOTAL = 0.5; // windup 0 + active 0.2 + recovery 0.3 (data/game_constants.json)
      const slashElapsed = p.slashing ? Math.max(0, SLASH_TOTAL - p.slash_timer) : Infinity;
      const u = slashElapsed / 0.17; // the PFX lifetime; claude_real2 slash_0 is gone by ~0.17 s
      rig.slashMesh.visible = u < 1 && !this.fx;
      if (rig.slashMesh.visible) {
        const curve =
          u < 0.406 ? (u / 0.406) * 0.428 : u < 0.694 ? 0.428 - ((u - 0.406) / 0.288) * 0.002 : 0.426 + ((u - 0.694) / 0.306) * 0.574;
        const frame = Math.min(7, Math.floor(curve * 7));
        const quad = rig.slashSegments[0];
        const mat = quad.material as THREE.MeshBasicMaterial;
        if (mat.map) mat.map.offset.set((frame % 4) * 0.25, frame < 4 ? 0.5 : 0);
        mat.opacity = Math.min(1, 6 * 0.534 * (0.39 + (0.04 - 0.39) * u));
        rig.slashMesh.scale.setScalar(1.35);
        quad.visible = frame < 7;
      }

      // Glossy 3D Shield bubble
      const shieldSt = (rig.shieldMesh.userData.anim ??= propAnim.newShieldState()) as propAnim.ShieldAnimState;
      propAnim.animateShield(rig.shieldMesh, shieldSt, p.shield, this.animTime);

      // Charge indicator & aim guide cone
      rig.chargeGroup.visible = p.charging;
      if (p.charging) {
        const lvl = Math.max(0.08, Math.min(1, p.charge_level));
        rig.chargeFill.scale.setScalar(0.85 + lvl * 0.25);
        (rig.chargeFill.material as THREE.MeshBasicMaterial).color.setHex(
          lvl > 0.8 ? 0xf97316 : 0xfde047,
        );
        rig.chargeCone.scale.set(0.55 + lvl * 0.85, 1, 1);
      }

      // Floating overhead power-up gems
      const activePus = p.powerups;
      rig.powerupGroup.rotation.y = this.animTime * 2.4;
      rig.powerupRings.forEach((gem, kind) => {
        const idx = activePus.indexOf(kind);
        gem.visible = idx !== -1;
        if (idx !== -1) {
          const ang = (idx / Math.max(1, activePus.length)) * Math.PI * 2;
          const rad = activePus.length > 1 ? 0.32 : 0;
          gem.position.set(Math.cos(ang) * rad, Math.sin(this.animTime * 4 + idx) * 0.06, Math.sin(ang) * rad);
          gem.rotation.y = this.animTime * 3.5;
        }
      });
    }
    for (const [id, rig] of this.fighters.entries()) {
      if (!seenPlayers.has(id)) rig.root.visible = false;
    }
    for (const [id, e] of this.gameChars) if (!seenPlayers.has(id)) e.char?.setVisible(false);

    // 3. Update boomerangs, velocity arc trails, & owner ground orbit-charge rings
    this.syncBoomerangs(frame.boomerangs, frame.players);
    this.syncOrbitRings(frame.boomerangs, frame.players, activeCount);

    // 4. Update floating power-up books
    const propDt = this.propAnimLast < 0 ? 0 : Math.max(0, Math.min(0.1, this.animTime - this.propAnimLast));
    this.propAnimLast = this.animTime;
    const seenBooks = new Set<number>();
    for (const bk of frame.powerups) {
      if (bk.collected) continue;
      seenBooks.add(bk.id);
      let entry = this.powerupBooks.get(bk.id);
      const shape = this.fx?.book;
      if (!entry || entry.kind !== bk.kind || (shape && entry.own?.fx !== this.fx)) {
        if (entry) {
          this.scene.remove(entry.mesh);
          entry.own?.dispose();
        }
        const own = shape ? new GameBook(shape, this.fx!, bk.x, bk.y) : null;
        const mesh = own?.root ?? createPowerupBookMesh(bk.kind);
        this.scene.add(mesh);
        entry = { mesh, own, kind: bk.kind, spawnT: entry?.spawnT ?? this.animTime };
        this.powerupBooks.set(bk.id, entry);
      }
      if (entry.own) {
        entry.own.move(bk.x, bk.y);
        entry.own.pose(this.animTime - entry.spawnT);
        continue;
      }
      entry.mesh.position.set(bk.x, 0, -bk.y);
      propAnim.animateBook(entry.mesh, this.animTime - entry.spawnT);
    }
    for (const [id, entry] of [...this.powerupBooks.entries()]) {
      if (!seenBooks.has(id)) {
        this.powerupBooks.delete(id);
        const [x, y] = entry.own ? entry.own.at : [0, 0];
        if (entry.own && !this.pickups.some((p) => Math.hypot(p.x - x, p.y - y) < 4)) {
          // fell in, left the map, blown up or run over by a wall: gone in the same blue burst whatever is in it
          this.fx?.play('SparkleBurst', x, 0, -y, { color: [0.1, 0.7318, 1, 1] });
          this.scene.remove(entry.mesh);
          entry.own.dispose();
          continue;
        }
        this.collectingBooks.push({ mesh: entry.mesh, own: entry.own, spawnT: entry.spawnT, t: 0 });
      }
    }
    this.pickups.length = 0;
    for (let i = this.collectingBooks.length - 1; i >= 0; i--) {
      const cb = this.collectingBooks[i];
      cb.t += propDt;
      if (cb.own ? cb.own.pose(this.animTime - cb.spawnT, cb.t) : propAnim.animateBook(cb.mesh, this.animTime - cb.spawnT, cb.t)) {
        this.scene.remove(cb.mesh);
        cb.own?.dispose();
        this.collectingBooks.splice(i, 1);
      }
    }
    this.discFx.update(propDt);
    for (let i = this.vanishingDiscs.length - 1; i >= 0; i--) {
      const vd = this.vanishingDiscs[i];
      vd.t += propDt;
      const sc = propAnim.discVanishScale(vd.t);
      if (sc === null) {
        this.disposeBoomerangVisual(vd.vis);
        this.vanishingDiscs.splice(i, 1);
      } else vd.vis.root.scale.setScalar(sc);
    }

    // 5. Sudden-death shrinking crimson wall
    const halfDiag =
      Math.hypot(arena.bounds.max_x - arena.bounds.min_x, arena.bounds.max_y - arena.bounds.min_y) *
      0.5;
    const sdRect = suddenDeathRect(arena, frame.live_bounds);
    const sdActive = frame.live_bounds ? sdRect !== null : frame.zone_radius < halfDiag + 0.5;
    const boundary = propAnim.animateBoundary(this.boundaryAnim, sdActive, this.animTime);
    this.suddenDeathWall.visible = this.suddenDeathFloorRing.visible = !sdRect;
    this.suddenDeathRectWall.visible = this.suddenDeathRectFloor.visible = !!sdRect;
    if (boundary && sdRect) {
      this.suddenDeathGroup.visible = true;
      const w = Math.max(0.5, sdRect[2] - sdRect[0]);
      const h = Math.max(0.5, sdRect[3] - sdRect[1]);
      const cx = (sdRect[0] + sdRect[2]) / 2;
      const cy = (sdRect[1] + sdRect[3]) / 2;
      // world (x, y) -> three (x, -y)
      this.suddenDeathRectWall.scale.set(w, boundary.scaleY, h);
      this.suddenDeathRectWall.position.set(cx, 1.6 * boundary.scaleY, -cy);
      this.suddenDeathRectFloor.scale.set(w, h, 1);
      this.suddenDeathRectFloor.position.set(cx, 0.08, -cy);
      (this.suddenDeathRectWall.material as THREE.MeshBasicMaterial).opacity = boundary.opacity;
    } else if (boundary) {
      this.suddenDeathGroup.visible = true;
      const r = Math.max(0.5, frame.zone_radius);
      this.suddenDeathWall.scale.set(r, boundary.scaleY, r);
      this.suddenDeathWall.position.y = 1.6 * boundary.scaleY; // rise from the floor
      this.suddenDeathFloorRing.scale.set(r, r, 1);
      (this.suddenDeathWall.material as THREE.MeshBasicMaterial).opacity = boundary.opacity;
    } else {
      this.suddenDeathGroup.visible = false;
    }

    if (this.look) {
      this.suddenDeathRectFloor.visible = false; // the game's dashed line stands in for it
      const b = sdRect ?? [arena.bounds.min_x, arena.bounds.min_y, arena.bounds.max_x, arena.bounds.max_y];
      let alert: 0 | 1 | 2 = 0;
      for (const p of frame.players) {
        if (!p.alive || p.id >= activeCount) continue;
        const d = Math.min(p.x - b[0], b[2] - p.x, p.y - b[1], b[3] - p.y);
        if (d < 0) alert = 2;
        else if (d < 2.3 && alert < 1) alert = 1; // LevelManager.IsCloseToBoundaryEdge
      }
      this.look.poseBoundary(boundary && sdRect ? sdRect : null, alert, propDt);
    }
    const covered = this.stillLoading();
    const placed = !covered && (this.look?.drawDepth(this.renderer, this.scene, this.camera) ?? false);
    if (covered) {
      this.renderer.setClearColor(0x2c333b); // the colour of the game's own wipe between maps
      this.renderer.clear();
    } else {
      this.scene.matrixWorldAutoUpdate = !placed; // drawDepth has just done it
      this.renderer.render(this.scene, this.camera);
      this.scene.matrixWorldAutoUpdate = true;
    }
  }

  private updateRibbonGeometry(mesh: THREE.Mesh, pts: THREE.Vector3[], maxHalfW: number): void {
    const n = pts.length;
    if (n < 2) {
      mesh.visible = false;
      return;
    }
    const positions = new Float32Array(n * 2 * 3);
    const indices: number[] = [];
    for (let i = 0; i < n; i++) {
      const curr = pts[i];
      const prev = pts[Math.max(0, i - 1)];
      const next = pts[Math.min(n - 1, i + 1)];
      const tx = next.x - prev.x;
      const tz = next.z - prev.z;
      const tlen = Math.hypot(tx, tz) || 1;
      const nx = -tz / tlen;
      const nz = tx / tlen;
      const frac = i / (n - 1);
      const hw = maxHalfW * frac * frac;
      const base = i * 6;
      positions[base] = curr.x - nx * hw;
      positions[base + 1] = curr.y;
      positions[base + 2] = curr.z - nz * hw;
      positions[base + 3] = curr.x + nx * hw;
      positions[base + 4] = curr.y;
      positions[base + 5] = curr.z + nz * hw;
      if (i < n - 1) {
        const a = i * 2;
        indices.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setIndex(indices);
    mesh.geometry.dispose();
    mesh.geometry = geo;
    mesh.visible = true;
  }

  private syncBoomerangs(list: BoomerangSnapshot[], players: PlayerSnapshot[] = []): void {
    const activeIds = new Set<number>();
    for (const b of list) {
      activeIds.add(b.id);
      let vis = this.boomerangs.get(b.id);
      const theme = getCharacter(b.owner_id);
      if (!vis) {
        const root = new THREE.Group();
        const hex = b.explosive ? '#f97316' : (DISC_COLOR[theme.id] ?? theme.blade);
        const blade = new THREE.Group();
        const bladeMesh = createDiscMesh(hex);
        blade.add(bladeMesh);
        root.add(blade);
        const spinGlow = new SpinGlow();
        root.add(spinGlow.group);

        // Supercharged golden-cyan electric halo when boomerang orbit is charged (Stage 1+)
        const orbitChargedRing = new THREE.Mesh(
          new THREE.RingGeometry(0.62, 0.84, 28),
          new THREE.MeshBasicMaterial({
            color: 0xfde047,
            transparent: true,
            opacity: 0.92,
            side: THREE.DoubleSide,
            forceSinglePass: true, // flat, so one pass is enough
            depthWrite: false,
          }),
        );
        orbitChargedRing.rotation.x = -Math.PI / 2;
        orbitChargedRing.position.y = 0.02;
        orbitChargedRing.visible = false;
        root.add(orbitChargedRing);

        const explosiveRing = new THREE.Mesh(
          new THREE.RingGeometry(0.46, 0.72, 24),
          new THREE.MeshBasicMaterial({
            color: 0xef4444,
            transparent: true,
            opacity: 0.9,
            side: THREE.DoubleSide,
            forceSinglePass: true, // flat, so one pass is enough
            depthWrite: false,
          }),
        );
        explosiveRing.rotation.x = -Math.PI / 2;
        root.add(explosiveRing);

        const trailMesh = new THREE.Mesh(
          new THREE.BufferGeometry(),
          new THREE.MeshBasicMaterial({
            color: new THREE.Color(b.explosive ? '#fb923c' : theme.body),
            transparent: true,
            opacity: 0.45,
            side: THREE.DoubleSide,
            forceSinglePass: true, // flat, so one pass is enough
            depthWrite: false,
          }),
        );
        trailMesh.visible = false;

        this.scene.add(root);
        this.scene.add(trailMesh);
        vis = {
          root,
          blade,
          bladeMesh,
          spinGlow,
          orbitChargedRing,
          explosiveRing,
          trailMesh,
          trailPts: [],
          prevVx: b.vx,
          ownerId: b.owner_id,
          prevVy: b.vy,
          hex,
          aimPower: 0,
          bornT: this.animTime,
          isPublic: false,
          lastPuff: null,
          nextRetrieveRing: 0,
          nextRetrieveGlow: 0,
        };
        this.boomerangs.set(b.id, vis);
      }

      if (this.fx && !b.explosive && vis.own?.fx !== this.fx) this.dressDisc(vis);
      const speed = Math.hypot(b.vx, b.vy);
      const speedWu = speed * WU_PER_PD;
      const prevSpeed = Math.hypot(vis.prevVx, vis.prevVy);
      const st = (b.state || '').toLowerCase();
      const isDropped = st === 'dropped' || st === 'grounded' || (st !== 'returning' && st !== 'retrieving' && speed < 0.8);
      const isReturning = b.returning || st === 'returning' || st === 'retrieving';
      // aimPower from the launch speed, read over the first 0.1 s of flight
      if (this.animTime - vis.bornT < 0.1 && !isDropped) {
        vis.aimPower = Math.max(vis.aimPower, Math.min(1, Math.max(0, (speedWu / 45 - 1) * 2)));
      }
      const owner = players.find((p) => p.id === b.owner_id);

      // Wall bounce: VFXRico sparks in the disc colour, scaled by speed
      if (speed > 4 && prevSpeed > 4 && !isReturning) {
        const dot = (b.vx * vis.prevVx + b.vy * vis.prevVy) / (speed * prevSpeed);
        if (dot < 0.25) {
          const nx = b.vx / speed - vis.prevVx / prevSpeed, nz = -(b.vy / speed - vis.prevVy / prevSpeed);
          if (this.fx && vis.own) this.sparks(vis, b.x, -b.y, prevSpeed * WU_PER_PD, nx, nz);
          else this.discFx.ricochet(b.x, vis.root.position.y, -b.y, vis.hex, prevSpeed * WU_PER_PD, nx, nz);
        }
      }
      vis.prevVx = b.vx;
      vis.prevVy = b.vy;

      // Disc.OwnerJustDied -> BecomePublic: about 1 s after its owner dies the disc turns grey
      // (discColorPublic) with the DiscSpawn burst; until then it keeps the owner's colour.
      if (!vis.isPublic && !b.explosive) {
        const ownerGone = !owner || !owner.alive;
        if (ownerGone) {
          vis.root.userData.ownerDeadT ??= this.animTime;
          if (this.animTime - vis.root.userData.ownerDeadT >= 1.0 && isDropped) {
            vis.isPublic = true;
            if (vis.own) this.fx?.play('DiscSpawn', vis.root.position.x, 0, vis.root.position.z, { color: [0.1, 0.1, 0.1, 1] });
            else setDiscColor(vis.bladeMesh, DISC_PUBLIC);
            if (!vis.own) this.discFx.goPublic(vis.root.position.x, vis.root.position.y, vis.root.position.z);
          }
        } else vis.root.userData.ownerDeadT = undefined;
      }

      const discSt = (vis.root.userData.anim ??= propAnim.newDiscState(b.spin_angle)) as propAnim.DiscAnimState;
      const spinSpeed = propAnim.discSpinSpeed(isDropped, vis.aimPower, speedWu, 45 * (1 + 0.5 * vis.aimPower));
      propAnim.animateDisc(vis.root, vis.blade, discSt, b.x, -b.y, isDropped, this.animTime, spinSpeed);

      if (vis.own) this.discEffects(vis, b, isDropped, !!(owner?.retrieving && owner.alive && !vis.isPublic));

      // pfx_DiscSpin while thrown or returning; off once dropped
      vis.spinGlow.group.visible = !isDropped && !b.explosive && !vis.own;
      if (vis.spinGlow.group.visible) vis.spinGlow.update(this.animTime, vis.hex, vis.aimPower);

      // DiscTrail: a darker shadow-like smear on the floor along the flight path
      if (!vis.own && !isDropped && !b.explosive && speed > 1.2) {
        const spacing = 0.18;
        const p = vis.root.position;
        if (!vis.lastPuff || vis.lastPuff.distanceTo(p) >= spacing) {
          this.discFx.trailPuff(p.x, 0.015, p.z, vis.hex, vis.aimPower >= 1, spacing);
          vis.lastPuff = (vis.lastPuff ?? new THREE.Vector3()).copy(p);
        }
      } else vis.lastPuff = null;

      // RetrievePFX while the owner pulls its discs back
      if (!vis.own && owner?.retrieving && owner.alive && !vis.isPublic) {
        if (this.animTime >= vis.nextRetrieveRing) {
          this.discFx.retrieveRing(vis.root, vis.hex);
          vis.nextRetrieveRing = this.animTime + 0.4;
        }
        if (this.animTime >= vis.nextRetrieveGlow) {
          this.discFx.retrieveGlow(vis.root);
          vis.nextRetrieveGlow = this.animTime + 0.5;
        }
      } else {
        vis.nextRetrieveRing = vis.nextRetrieveGlow = 0;
      }

      const isOrbitCharged = Boolean(b.orbit_charged);
      vis.orbitChargedRing.visible = isOrbitCharged && !isDropped;
      vis.explosiveRing.visible = b.explosive;

      if (vis.orbitChargedRing.visible) {
        const pulse = 1.0 + Math.sin(this.animTime * 22 + b.id) * 0.16;
        vis.orbitChargedRing.scale.setScalar(pulse);
        (vis.orbitChargedRing.material as THREE.MeshBasicMaterial).color.setHex(
          Math.sin(this.animTime * 18 + b.id) > 0 ? 0xfde047 : 0x67e8f9,
        );
      }
      if (b.explosive) {
        const pulse = 0.9 + Math.sin(this.animTime * 20 + b.id) * 0.28;
        vis.explosiveRing.scale.setScalar(pulse);
      }

      // Update tapering 3D ribbon trail (supercharged golden-cyan glow when orbit_charged!)
      // powered-up discs keep the viewer's ribbon (powerups are out of scope); plain throws use DiscTrail
      if (!isDropped && speed > 1.2 && (isOrbitCharged || b.explosive)) {
        const last = vis.trailPts[vis.trailPts.length - 1];
        if (!last || last.distanceToSquared(vis.root.position) > 0.04) {
          vis.trailPts.push(vis.root.position.clone());
          if (vis.trailPts.length > (isOrbitCharged ? 26 : 20)) vis.trailPts.shift();
        }
        const trailMat = vis.trailMesh.material as THREE.MeshBasicMaterial;
        trailMat.color.set(
          b.explosive
            ? '#f97316'
            : isOrbitCharged
              ? '#fde047'
              : isReturning
                ? '#38bdf8'
                : theme.body,
        );
        trailMat.opacity = isOrbitCharged ? 0.72 : 0.45;
        this.updateRibbonGeometry(vis.trailMesh, vis.trailPts, isOrbitCharged ? 0.48 : 0.34);
      } else {
        vis.trailPts.length = 0;
        vis.trailMesh.visible = false;
      }
    }

    for (const [id, vis] of [...this.boomerangs.entries()]) {
      if (!activeIds.has(id)) {
        this.boomerangs.delete(id);
        this.undressDisc(vis);
        // Caught: the disc goes straight into the owner's hand (no vanish anim). The sim's
        // pickup radius is ~1.24 Unity units; allow a little slack for one tick of travel.
        const owner = players.find((p) => p.id === vis.ownerId);
        const caught =
          owner !== undefined && owner.alive &&
          Math.hypot(owner.x - vis.root.position.x, -owner.y - vis.root.position.z) < 1.6;
        if (caught) {
          this.disposeBoomerangVisual(vis);
          continue;
        }
        // DiscVanish: shrink over 0.5 s, then dispose (see anim/props.ts)
        vis.trailMesh.visible = false;
        this.vanishingDiscs.push({ vis, t: 0 });
      }
    }
  }

  private syncOrbitRings(
    boomerangs: BoomerangSnapshot[],
    players: PlayerSnapshot[],
    activeCount: number,
  ): void {
    const ownerProgress = new Map<number, { progress: number; charged: boolean }>();
    for (const b of boomerangs) {
      const prog = Math.max(0, Math.min(1, b.orbit_progress ?? 0));
      const charged = Boolean(b.orbit_charged);
      if (prog <= 0.01 && !charged) continue;
      const cur = ownerProgress.get(b.owner_id);
      if (!cur || prog > cur.progress || (charged && !cur.charged)) {
        ownerProgress.set(b.owner_id, {
          progress: Math.max(prog, cur?.progress ?? 0),
          charged: charged || Boolean(cur?.charged),
        });
      }
    }

    const activeOwners = new Set<number>();
    for (const p of players) {
      if (p.id >= activeCount || !p.alive) continue;
      const info = ownerProgress.get(p.id);
      if (!info) continue;
      activeOwners.add(p.id);

      let vis = this.orbitRings.get(p.id);
      if (!vis) {
        const group = new THREE.Group();
        const track = new THREE.Mesh(
          new THREE.RingGeometry(0.96, 1.12, 40),
          new THREE.MeshBasicMaterial({
            color: 0xffffff,
            transparent: true,
            opacity: 0.22,
            side: THREE.DoubleSide,
            forceSinglePass: true, // flat, so one pass is enough
            depthWrite: false,
          }),
        );
        track.rotation.x = -Math.PI / 2;
        track.position.y = 0.055;
        group.add(track);

        const arc = new THREE.Mesh(
          new THREE.RingGeometry(0.94, 1.15, 40, 1, 0, Math.PI * 0.05),
          new THREE.MeshBasicMaterial({
            color: 0x38bdf8,
            transparent: true,
            opacity: 0.9,
            side: THREE.DoubleSide,
            forceSinglePass: true, // flat, so one pass is enough
            depthWrite: false,
          }),
        );
        arc.rotation.x = -Math.PI / 2;
        arc.position.y = 0.065;
        group.add(arc);

        this.scene.add(group);
        vis = { group, track, arc, lastProgress: -1 };
        this.orbitRings.set(p.id, vis);
      }

      vis.group.visible = true;
      vis.group.position.set(p.x, 0, -p.y);

      const effProg = Math.max(0.02, info.progress);
      if (Math.abs(effProg - vis.lastProgress) > 0.012) {
        vis.lastProgress = effProg;
        vis.arc.geometry.dispose();
        const segs = Math.max(6, Math.round(44 * effProg));
        vis.arc.geometry = new THREE.RingGeometry(
          0.94,
          1.15,
          segs,
          1,
          0,
          Math.PI * 2 * effProg,
        );
      }

      const arcMat = vis.arc.material as THREE.MeshBasicMaterial;
      const isStage2 = info.charged || effProg >= 0.5;
      if (isStage2) {
        const pulse = 0.5 + 0.5 * Math.sin(this.animTime * 16);
        arcMat.color.setHex(pulse > 0.35 ? 0xfde047 : 0x67e8f9);
        const scalePulse = 1.0 + Math.sin(this.animTime * 14) * 0.04;
        vis.group.scale.setScalar(scalePulse);
      } else {
        arcMat.color.setHex(0x38bdf8);
        vis.group.scale.setScalar(1.0);
      }
    }

    for (const [ownerId, vis] of this.orbitRings.entries()) {
      if (!activeOwners.has(ownerId)) {
        vis.group.visible = false;
      }
    }
  }

  /** Gives a disc the game's mesh and its own effects (Disc.prefab, Disc.cs). */
  private dressDisc(vis: BoomerangVisual): void {
    const char = this.gameChars.get(vis.ownerId % DECOY_ID)?.char;
    const geo = char && this.fx?.discGeometry();
    if (!this.fx || !char || !geo) return;
    this.undressDisc(vis);
    vis.blade.remove(vis.bladeMesh);
    const mat = char.discMaterial();
    vis.bladeMesh = new THREE.Mesh(geo, mat);
    vis.bladeMesh.castShadow = true;
    vis.blade.add(vis.bladeMesh);
    const [r, g, b] = char.discColor;
    const color = [r, g, b, 1];
    const hidden = { start: false, color } as const;
    vis.own = {
      fx: this.fx, mat, aim: -1, grey: false,
      spin: this.fx.play('Disc_pfx_DiscSpin', 0, 0, 0, { ...hidden, part: true }),
      trail: this.fx.play('DiscTrail', 0, 0, 0, hidden),
      pull: this.fx.play('Disc_RetrievePFX', 0, 0, 0, { ...hidden, part: true }),
      float: null,
    };
  }

  private undressDisc(vis: BoomerangVisual): void {
    const o = vis.own;
    if (!o) return;
    for (const h of [o.spin, o.trail, o.pull, o.float]) o.fx.drop(h);
    for (const h of [o.spin, o.pull]) h?.emitters.forEach((e) => (e.parts.length = 0)); // these sit on the disc itself
    vis.own = undefined;
  }

  private discEffects(vis: BoomerangVisual, b: BoomerangSnapshot, dropped: boolean, pulled: boolean): void {
    const o = vis.own;
    if (!o) return;
    const { x, y, z } = vis.root.position;
    vis.blade.scale.setScalar(1);
    const low = y - 0.55 / WU_PER_PD; // the mesh hangs 0.55 above the object it belongs to
    const c = vis.isPublic ? [0.7, 0.7, 0.7] : (o.mat.uniforms.color.value as THREE.Vector4).toArray();
    if (vis.isPublic && !o.grey) {
      o.grey = true;
      (o.mat.uniforms.color.value as THREE.Vector4).set(0.7, 0.7, 0.7, 1); // Disc.discColorPublic
    }
    if (o.aim !== vis.aimPower) { // Disc.SetDiscColors
      o.aim = vis.aimPower;
      o.spin?.setColor([c[0], c[1], c[2], Math.min(1, o.aim) * 0.5 + 0.1]);
      o.trail?.setColor([c[0], c[1], c[2], o.aim >= 1 ? 0.55 : 0.15]);
      o.pull?.setColor([c[0], c[1], c[2], 1], false);
    }
    const flying = !dropped;
    if (o.spin) {
      o.fx.move(o.spin, x, low, z);
      o.spin.on = flying;
      if (!flying) o.spin.emitters.forEach((e) => (e.parts.length = 0)); // SetActive(false)
    }
    if (o.trail) {
      o.fx.move(o.trail, x, low + 0.4 / WU_PER_PD, z);
      if (!flying) o.trail.emitters.forEach((e) => (e.last = null));
      o.trail.on = flying;
    }
    if (o.pull) {
      o.fx.move(o.pull, x, low, z);
      o.pull.on = pulled;
      if (!pulled) o.pull.emitters.forEach((e) => (e.parts.length = 0));
    }
    const wet = dropped && !this.onFloor(b.x, b.y); // Disc.IsDroppedInHazard
    if (wet && !o.float) {
      const tint = this.look?.colors[this.cliffMap ? 'cloudColor' : 'waterColor'];
      o.float = o.fx.play(this.cliffMap ? 'DiscFloatingOnClouds' : 'DiscFloatingOnWater', x, 0, z, tint ? { color: [...tint, 1] } : {});
    } else if (!wet && o.float) {
      o.fx.drop(o.float);
      o.float = null;
    }
  }

  /** VFXRico.Emit: sparks off a wall in the disc's colour, more the faster it was. */
  private sparks(vis: BoomerangVisual, x: number, z: number, speed: number, nx: number, nz: number): void {
    const s = Math.min(speed, 80);
    if (!this.fx || !vis.own || s < 20) return;
    const c = (vis.own.mat.uniforms.color.value as THREE.Vector4).toArray();
    const h = this.fx.play('VFXRico', x, 0.05 / WU_PER_PD, z, { start: false, angle: this.fx.angleOf(nx, nz), color: c });
    if (!h) return;
    h.setColor(c);
    h.place();
    h.emitters[1]?.emit(Math.round(12 * (1 - Math.cos((s / 90) * (Math.PI / 2))))); // Easing.EaseIn
    this.fx.drop(h);
  }

  private disposeBoomerangVisual(vis: BoomerangVisual): void {
    this.scene.remove(vis.root);
    this.scene.remove(vis.trailMesh);
    vis.trailMesh.geometry.dispose();
    (vis.trailMesh.material as THREE.Material).dispose();
  }

  public dispose(): void {
    this.resetEffects();
    this.arenaDispose?.();
    this.renderer.dispose();
  }
}
