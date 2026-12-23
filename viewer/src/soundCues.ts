import soundMap from './soundMap.json';
import type { ArenaData, ArenaShape, BoomerangSnapshot, FrameSnapshot, PlayerSnapshot, SimEvent } from './types';

/**
 * When the game plays which of its sounds, worked out from the sim's frames. Names are the game's own FMOD events;
 * the class named after each line is where the game starts it. gameSound.ts does the playing.
 */
export interface Cue {
  x: number;
  y: number;
  /** The event's parameter (throw power, impact speed, pitch ...): the nearest recording is used. */
  value?: number;
  /** Seconds from now. */
  delay?: number;
  /** Which recordings to pick from, where an event has several kinds. */
  kind?: Record<string, number>;
}
export interface Speaker {
  play(event: string, cue: Cue): void;
  /** Keeps a sound going under this name; it dies away once a frame passes without this call. */
  loop(key: string, event: string, cue: Cue | null): void;
}

interface MapSounds {
  ambient?: string;
  walls?: Record<string, string>;
  wobbly?: number[] | 'all';
  breaks?: string | Record<string, string>;
  props?: string | Record<string, string>;
  floors?: string;
  trams?: string;
  /** AnimatedObstacle: walls that ring when struck. */
  gongs?: number[];
}
const MAPS = soundMap as Record<string, MapSounds>;

const WU = 1.7556; // world units per player diameter
const FACEPLANT_S = 0.75; // Character.slicedFaceplantDelay
const FUSE_S = 1.33; // Grenade.explosiveTimer
const ACTOR_SPEED = 40 / WU; // Actor.speedLimit
const TICK_S = 1 / 60;

const easeIn = (t: number) => 1 - Math.cos((Math.PI / 2) * t);
const easeOut = (t: number) => Math.sin((Math.PI / 2) * t);
const clamp01 = (t: number) => Math.min(1, Math.max(0, t));

/** Distance to a shape's edge; negative inside. */
export function gapTo(s: ArenaShape, x: number, y: number): number {
  if (s.type === 'circle') return Math.hypot(x - s.cx, y - s.cy) - s.radius;
  if (s.type === 'polygon') {
    let [best, inside] = [Infinity, false];
    const v = s.vertices;
    for (let k = 0, j = v.length - 1; k < v.length; j = k++) {
      const [ax, ay, bx, by] = [v[j].x, v[j].y, v[k].x, v[k].y];
      const t = clamp01(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / Math.max((bx - ax) ** 2 + (by - ay) ** 2, 1e-9));
      best = Math.min(best, Math.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)));
      if (by > y !== ay > y && x < ((ax - bx) * (y - by)) / (ay - by) + bx) inside = !inside;
    }
    return inside ? -best : best;
  }
  const [dx, dy, c, n] = [x - s.cx, y - s.cy, Math.cos(s.angle_rad), Math.sin(s.angle_rad)];
  const [qx, qy] = [Math.abs(dx * c + dy * n) - s.half_w, Math.abs(-dx * n + dy * c) - s.half_h];
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0);
}

/** For maps we have no list for (DLC): what a wall's name suggests. */
function guess(tag: string | undefined): string {
  const t = tag ?? '';
  if (/bamboo/.test(t)) return 'bamboo';
  if (/tree|cypress|birch/.test(t)) return 'tree';
  if (/shrub|bush|hedge/.test(t)) return 'shrub';
  if (/wood|fence|crate|chair|awning/.test(t)) return 'wood';
  if (/aircon|metal|pipe/.test(t)) return 'metal_hollow';
  return 'stone';
}

interface DiscState { b: BoomerangSnapshot; fuse: number; blink: number; lit: boolean; blinks: number; drilling: boolean }
interface PlayerExtra { oob: number; oobFor: number; danger: number; hit: Set<number> }

export class SoundCues {
  /** Character id of a player slot (coffee and milk spill). */
  character: (slot: number) => string = () => '';
  private arena: ArenaData | null = null;
  private map: MapSounds | undefined;
  private prev: FrameSnapshot | null = null;
  private discs = new Map<number, DiscState>();
  private extra = new Map<number, PlayerExtra>();
  private rotor: { angle: number; tick: number; speed: number }[] = [];
  private now: FrameSnapshot | null = null;
  private appeared = new Map<number, number>();

  constructor(private out: Speaker) {}

  setArena(a: ArenaData): void {
    if (a === this.arena) return;
    this.arena = a;
    this.map = MAPS[a.id];
  }

  reset(): void {
    this.prev = this.now = null;
    this.discs.clear();
    this.extra.clear();
    this.rotor = [];
    this.rung.clear();
    this.waiting.clear();
  }

  /** When each gong and tram bell last rang, and who stands in front of each tram. */
  private rung = new Map<string, number>();
  private waiting = new Map<number, Set<number>>();
  private ring(key: string, event: string, every: number, x: number, y: number): void {
    const now = this.now?.tick ?? 0;
    if ((now - (this.rung.get(key) ?? -1e9)) * TICK_S < every) return;
    this.rung.set(key, now);
    this.play(event, x, y);
  }

  private gong(x: number, y: number, reach: number, every = 0.2): void {
    for (const k of this.map?.gongs ?? []) {
      const w = this.arena?.solid_walls[k];
      if (w && gapTo(w, x, y) <= reach) this.ring(`gong${k}`, 'environment/gong', every, x, y);
    }
  }

  /** TramBellDetector: somebody steps into the zone ahead of a tram. */
  private tramBells(f: FrameSnapshot): void {
    f.path_movers?.forEach((m, i) => {
      const d = this.arena?.path_movers?.[i];
      if (!d?.bell) return;
      const a = m.angle; // how far it has turned since the pose the map was read in
      const [c, s] = [Math.cos(a), Math.sin(a)];
      const was = this.waiting.get(i) ?? new Set();
      const inside = new Set<number>();
      for (const q of f.players) {
        if (!q.alive) continue;
        const [x, y] = [q.x - m.x, q.y - m.y];
        if (gapTo(d.bell, d.x + x * c + y * s, d.y - x * s + y * c) > 0.5) continue;
        inside.add(q.id);
        if (!was.has(q.id)) this.ring(`tram${i}`, 'environment/tram_bell', 6, m.x, m.y);
      }
      this.waiting.set(i, inside);
    });
  }

  private play(event: string, x: number, y: number, rest: Partial<Cue> = {}): void {
    this.out.play(event, { x, y, ...rest });
  }

  /** One new frame from the sim. */
  tick(f: FrameSnapshot): void {
    const p = this.prev;
    this.now = f;
    this.events(f, p);
    for (const a of f.players) this.player(a, p?.players.find((q) => q.id === a.id), f, p);
    this.boomerangs(f, p);
    this.world(f, p);
    this.prev = f;
  }

  private events(f: FrameSnapshot, p: FrameSnapshot | null): void {
    for (const ev of f.events) {
      const at = [ev.x, ev.y] as const;
      switch (ev.type) {
        case 'dash':
          if (ev.cause !== 'teleport') this.play('combat/dash', ...at); // Player.Dash
          break;
        case 'slash': // Player.Attack: with a boomerang in hand, or the unarmed shove
          this.play(f.players.find((q) => q.id === ev.killer_id)?.is_disarming ? 'combat/disarm' : 'combat/melee', ...at);
          break;
        case 'throw':
        case 'orbiter_launch': {
          const disc = f.boomerangs.filter((b) => b.owner_id === ev.killer_id).sort((a, b) => Math.hypot(a.x - ev.x, a.y - ev.y) - Math.hypot(b.x - ev.x, b.y - ev.y))[0];
          this.play('combat/throw', ...at, { value: disc?.aim_power ?? 0.5 }); // Player.Throw
          break;
        }
        case 'parry':
          this.play('combat/block_disc', ...at); // Actor.OnMeleeColliderTriggered
          break;
        case 'tram_hit':
          this.play('combat/tram_hit', ev.x, ev.y);
          break;
        case 'bull_hit':
          this.play('environment/bull_snort', ev.x, ev.y);
          break;
        case 'clash':
          this.play('combat/block_melee', ...at);
          break;
        case 'disarm':
          this.play('combat/disarm_hit', ...at); // Actor.OnDisarmColliderTriggered
          break;
        case 'shield_break':
          this.play('powerups/shield_off', ...at); // Player.ShieldHit
          break;
        case 'powerup_pickup':
          this.play('powerups/collect_power', ...at); // Player.CollectPowerup
          break;
        case 'explosion':
          this.explosion(ev, f, p);
          break;
        case 'kill':
          this.death(ev, p);
          break;
        default:
      }
    }
  }

  private explosion(ev: SimEvent, f: FrameSnapshot, p: FrameSnapshot | null): void {
    const near = <T extends { x: number; y: number }>(list: readonly T[] | undefined): T | undefined =>
      (list ?? []).filter((q) => Math.hypot(q.x - ev.x, q.y - ev.y) < 1.5).sort((a, b) => Math.hypot(a.x - ev.x, a.y - ev.y) - Math.hypot(b.x - ev.x, b.y - ev.y))[0];
    const kind = near(f.explosions)?.kind;
    const mini = !!near(p?.boomerangs.filter((b) => b.explosive))?.is_mini;
    const inWall = (this.arena?.solid_walls ?? []).some((s) => gapTo(s, ev.x, ev.y) < 0);
    // Explosion.Init; only the plain one has a muffled version of its own
    const end = kind === 'fire' ? '_fire' : kind === 'freeze' ? '_ice' : inWall ? '_muted' : '';
    this.play(`powerups/explosion${mini ? '_mini' : ''}${end}`, ev.x, ev.y);
  }

  /** Actor.Die, Character.IsSliced / IsSquished. A fall ends with a splash, which the renderer times. */
  private death(ev: SimEvent, p: FrameSnapshot | null): void {
    const at = [ev.x, ev.y] as const;
    const who = this.character(ev.victim_id ?? 0);
    const squish = (): void => {
      if (who === 'coffee') this.play('death/sliced_coffee', ...at);
      this.play('death/squished', ...at);
    };
    switch (ev.cause) {
      case 'water':
      case 'cliff':
        return;
      case 'explosion':
      case 'explosive':
        squish();
        this.play('death/exploded', ...at);
        break;
      case 'fire':
        this.play('death/burnt', ...at);
        break;
      case 'squished':
      case 'moving_wall':
        squish();
        break;
      case 'out_of_bounds':
      case 'sudden_death':
        this.play('death/outofbounds', ...at);
        break;
      default:
        this.play('death/sliced', ...at);
        if (who === 'coffee') this.play('death/sliced_coffee', ...at);
        this.play(who === 'coffee' || who === 'milk' ? 'death/spill_liquid' : 'combat/faceplant', ...at, { delay: FACEPLANT_S });
    }
    if (p?.players.find((q) => q.id === ev.victim_id)?.frozen) this.play('death/shatter', ...at);
  }

  private player(a: PlayerSnapshot, q: PlayerSnapshot | undefined, f: FrameSnapshot, p: FrameSnapshot | null): void {
    const at = [a.x, a.y] as const;
    if (a.spawning && !q?.spawning && (q || f.tick < 30) && !(Math.abs(f.tick - (this.appeared.get(a.id) ?? -99)) < 10)) {
      this.appeared.set(a.id, f.tick);
      this.play('combat/spawnin_whoosh', ...at); // Player.SpawnIn
    }
    let e = this.extra.get(a.id);
    if (!e) this.extra.set(a.id, (e = { oob: 0, oobFor: 3, danger: 0, hit: new Set() }));
    if (!q) return;
    if (q.spawning && !a.spawning && a.alive) this.play('combat/spawnin_land', ...at); // the GroundSlam effect's own sound
    if (!a.alive) {
      e.oob = 0;
      return;
    }
    const mine = (type: string): boolean => f.events.some((ev) => ev.type === type && ev.victim_id === a.id);
    if (q.dashing && !a.dashing) {
      if (!a.falling && !a.stunned) this.play('combat/dash_end', ...at); // Actor.CalculateDash
      this.footstep(a); // Actor.IsDashing
    }
    if (a.stunned && !q.stunned) {
      this.footstep(a); // Actor.StartPushback
      const rammed = (p?.players ?? []).some((o) => o.id !== a.id && o.alive && o.dashing && Math.hypot(o.x - q.x, o.y - q.y) < 2.4);
      if (rammed && !mine('disarm') && !mine('shield_break')) this.play('combat/dash_slam', ...at); // Actor.CollisionEnter2D
    }
    if (a.falling) {
      const hop = 0.15 * (a.fall_duration || 0.7);
      if ((a.fall_timer ?? 0) >= hop && (q.falling ? q.fall_timer ?? 0 : 0) < hop) this.play('combat/hop', ...at); // Actor.IsFalling
    } else if (q.falling) this.play('combat/footstep', ...at, { value: 0 }); // FallSaved
    if (a.shield && !q.shield) this.play('powerups/shield_on', ...at);
    if (a.on_fire && !q.on_fire) this.play('combat/fire_ignite', ...at);
    if (!a.on_fire && q.on_fire) this.play('combat/fire_extinguish', ...at);
    if (a.frozen && !q.frozen) this.play('powerups/ice_freeze', ...at);
    if (!a.frozen && q.frozen) this.play('powerups/unfreeze', ...at);
    if (a.boomerangs_held > q.boomerangs_held && !a.spawning && p) {
      // picked up, or a new one after the old one was lost (Player.PickUpDisc)
      const left = p.boomerangs.some((b) => Math.hypot(b.x - a.x, b.y - a.y) < 3 && !f.boomerangs.some((n) => n.id === b.id));
      this.play(left ? 'combat/catch' : 'combat/disc_spawn', ...at);
    }
    this.jumped(a, q);
    this.passWall(a, q);
    this.slashScenery(a, q, e);
    this.outOfBounds(a, e, f);
  }

  /** Actor.EmitFootstep: nothing on a wet floor. */
  footstep(a: PlayerSnapshot): void {
    if (!this.wet(a)) this.play('combat/footstep', a.x, a.y, { value: (a.id % 100) * 2 });
  }

  private wet(a: { x: number; y: number }): boolean {
    return (this.arena?.wet_floor_shapes ?? []).some((s) => gapTo(s, a.x, a.y) <= 0);
  }

  private atPortal(x: number, y: number): boolean {
    return (this.arena?.teleportals ?? []).some((t) => gapTo(t.shape, x, y) < 2.5);
  }

  private jumped(a: PlayerSnapshot, q: PlayerSnapshot): void {
    if (Math.hypot(a.x - q.x, a.y - q.y) < 1.5) return;
    const portal = this.atPortal(a.x, a.y) && this.atPortal(q.x, q.y);
    this.play(portal ? 'environment/teleportal' : 'powerups/teleport', a.x, a.y); // Actor.CheckTeleportal, Player.Teleport
  }

  /** InsidesCollider: a player with that power entering a wall. */
  private passWall(a: PlayerSnapshot, q: PlayerSnapshot): void {
    if (!a.dashing || !a.powerups.some((k) => /dash_?through/i.test(k))) return;
    const inside = (o: PlayerSnapshot): boolean => (this.arena?.solid_walls ?? []).some((s) => gapTo(s, o.x, o.y) < 0);
    if (inside(a) && !inside(q)) this.play('powerups/dashthroughwalls_out', a.x, a.y);
  }

  /** Actor.OnMeleeColliderTriggered: a blade makes bamboo, trees and poles ring at full strength. */
  private slashScenery(a: PlayerSnapshot, q: PlayerSnapshot, e: PlayerExtra): void {
    if (a.dashing) this.gong(a.x, a.y, 0.56, 0.5); // one ring a dash
    if (!a.slashing || a.is_disarming) return void e.hit.clear();
    if (!q.slashing || a.slash_timer > q.slash_timer + 0.02) e.hit.clear();
    const walls = this.arena?.solid_walls ?? [];
    const wobbly = this.map?.wobbly === 'all' ? Object.keys(this.map.walls ?? {}).map(Number) : this.map?.wobbly ?? [];
    const [cx, cy] = [a.x + Math.cos(a.facing) * 0.85, a.y + Math.sin(a.facing) * 0.85];
    this.gong(cx, cy, 1.05);
    for (const k of wobbly) {
      if (e.hit.has(k) || !walls[k] || gapTo(walls[k], cx, cy) > 1.05) continue;
      e.hit.add(k);
      this.play(`environment/disc_rico_${this.map?.walls?.[k] ?? 'stone'}`, a.x, a.y, { value: 1 });
    }
  }

  /** Player.UpdateOutOfBounds: a pulse that speeds up as time runs out. */
  private outOfBounds(a: PlayerSnapshot, e: PlayerExtra, f: FrameSnapshot): void {
    if (!a.out_of_bounds) {
      e.oob = e.danger = 0;
      return;
    }
    if (e.oob <= 0) e.oob = e.oobFor = f.boundary_shrinking ? 3.75 : 3;
    const k = easeIn(1 - e.oob / e.oobFor);
    e.oob = Math.max(1e-6, e.oob - TICK_S);
    if (e.oob > e.oobFor * 0.8) return;
    const pulse = 0.5 + Math.sin(4.712389 + (e.oobFor * 0.8 - e.oob) * (3 + k * 17)) * 0.5;
    if (pulse > 0.8 && e.danger <= 0.8) this.play('death/outofbounds_warning', a.x, a.y, { value: k });
    e.danger = pulse;
  }

  private dipped: boolean[] = [];
  private hoof = 0;
  private floorAt(i = -1): { x: number; y: number } {
    const s = this.arena?.floor_shapes?.[i];
    if (!s) return { x: 0, y: 0 };
    if ('cx' in s) return { x: s.cx, y: s.cy };
    const v = 'vertices' in s ? s.vertices : [];
    const mid = (k: 'x' | 'y'): number => (Math.min(...v.map((q) => q[k])) + Math.max(...v.map((q) => q[k]))) / 2;
    return { x: mid('x'), y: mid('y') };
  }

  /** What the thing nearest to a boomerang is made of (InteractiveObstacle.obstacleMaterial). */
  private hitMaterial(b: { x: number; y: number }, f: FrameSnapshot): string {
    let [best, made] = [Infinity, 'stone'];
    const moved = new Map((f.moving_walls ?? []).map((m) => [m.wall_index, m]));
    this.arena?.solid_walls.forEach((s, i) => {
      const m = moved.get(i);
      const c = m && 'cx' in s ? { x: s.cx, y: s.cy } : null;
      const d = c && m ? gapTo(s, b.x - m.x + c.x, b.y - m.y + c.y) : gapTo(s, b.x, b.y);
      if (d < best) [best, made] = [d, this.map ? this.map.walls?.[i] ?? 'stone' : guess(s.tag)];
    });
    const gone = new Set(this.prev?.broken_prop_ids ?? []);
    for (const q of this.arena?.breakable_props ?? []) {
      const d = gone.has(q.id) ? Infinity : gapTo(q.shape, b.x, b.y);
      if (d >= best) continue;
      best = d;
      made = !this.map ? guess(q.kind) : (typeof this.map.props === 'string' ? this.map.props : this.map.props?.[q.id]) ?? 'stone';
    }
    return made;
  }

  private boomerangs(f: FrameSnapshot, p: FrameSnapshot | null): void {
    const seen = new Set<number>();
    const struck: { b: BoomerangSnapshot; before: BoomerangSnapshot }[] = [];
    for (const b of f.boomerangs) {
      seen.add(b.id);
      let d = this.discs.get(b.id);
      if (!d) this.discs.set(b.id, (d = { b, fuse: 0, blink: 0, lit: false, blinks: 0, drilling: false }));
      const before = d.b;
      d.b = b;
      if (b !== before) {
        if (b.bounces !== undefined ? b.bounces > (before.bounces ?? 0) : turned(b, before)) struck.push({ b, before });
        const step = Math.hypot(before.vx, before.vy) * TICK_S * 2;
        if (Math.hypot(b.x - before.x, b.y - before.y) > 1.5 + step && this.atPortal(b.x, b.y) && this.atPortal(before.x, before.y))
          this.play('environment/teleportal_disc', b.x, b.y); // Projectile.OnTriggerEnter2D
      }
      this.fuse(b, d);
      if (!!b.drilling !== d.drilling) this.play('combat/drill_impact', b.x, b.y); // Disc.StartDrilling, StopDrilling
      d.drilling = !!b.drilling;
    }
    for (const { b, before } of struck) {
      this.gong(b.x, b.y, 0.45 + Math.hypot(before.vx, before.vy) * TICK_S);
      // a blade or a shield turned it: those have their own sound
      if (f.events.some((ev) => (ev.type === 'parry' || ev.type === 'shield_break') && Math.hypot(ev.x - b.x, ev.y - b.y) < 2.5)) continue;
      const limit = b.speed_limit || (45 / WU) * (1 + 0.5 * (b.aim_power ?? 0));
      const other = struck.find((o) => o.b !== b && Math.hypot(o.b.x - b.x, o.b.y - b.y) < 1.6);
      if (other) {
        const rel = Math.hypot(before.vx - other.before.vx, before.vy - other.before.vy);
        this.play('environment/disc_rico_disc', b.x, b.y, { value: clamp01(rel / limit) });
      } else this.play(`environment/disc_rico_${this.hitMaterial(b, f)}`, b.x, b.y, { value: clamp01(Math.hypot(before.vx, before.vy) / limit) });
    }
    for (const id of this.discs.keys()) if (!seen.has(id)) this.discs.delete(id);
    if (!p) return;
    for (const a of f.players) {
      const minis = (g: FrameSnapshot): number => g.boomerangs.filter((b) => b.is_mini && b.owner_id === a.id).length;
      if (minis(f) >= minis(p) + 3) this.play('powerups/multidisc_burst', a.x, a.y); // Disc.MultiDiscBurst
    }
  }

  /** Grenade.Update: blinks ever faster until it goes off. */
  private fuse(b: BoomerangSnapshot, d: DiscState): void {
    if (!b.explosive) {
      d.fuse = 0;
      return;
    }
    if (d.fuse === 0 && d.blinks === 0) d.fuse = FUSE_S;
    d.fuse = Math.max(0, d.fuse - TICK_S);
    const every = 0.03 + (0.25 - 0.03) * easeIn(d.fuse / 1.5);
    if (d.blink < every) {
      d.blink += TICK_S;
      return;
    }
    d.blink = 0;
    d.lit = !d.lit;
    if (d.lit) this.play('powerups/grenade_blink', b.x, b.y, { value: d.blinks++ });
  }

  private world(f: FrameSnapshot, p: FrameSnapshot | null): void {
    this.tramBells(f);
    if (!p) return;
    const a = this.arena;
    f.switch_cooldowns?.forEach((cd, i) => {
      const s = a?.switches?.[i];
      if (s && cd > 0 && !((p.switch_cooldowns?.[i] ?? 0) > 0)) this.play('environment/switch', s.x, s.y); // Switch.Activate
    });
    f.moving_walls?.forEach((w, i) => {
      const was = p.moving_walls?.[i];
      if (!was) return;
      // MovingObstacle: one knock when it is set off, one as it arrives
      const start = was.state !== w.state && (w.state === 'PreMoving' || w.state === 'SpringPausing');
      const arrive = w.state === 'Moving' && (w.move_percent ?? 0) > 0.9 && !(was.state === 'Moving' && (was.move_percent ?? 0) > 0.9);
      if (start || arrive) this.play('environment/moving_obstacle_stop', w.x, w.y);
    });
    f.falling_tiles?.forEach(([phase], i) => {
      const t = a?.falling?.tiles[i];
      const was = p.falling_tiles?.[i]?.[0] ?? phase;
      if (t && phase === 2 && was !== 2) this.play('environment/floor_sink', t.x, t.y); // FallingFloor
    });
    f.trap_floors?.forEach(([phase], i) => {
      const was = p.trap_floors?.[i]?.[0] ?? phase;
      if (phase === was) return;
      const t = this.floorAt(a?.trap_floors?.[i]?.floor);
      if (phase === 2) this.play('environment/floor_sink', t.x, t.y); // TrapFloor
      if (phase === 4) this.play('environment/floor_rise', t.x, t.y);
    });
    f.moving_floors?.forEach((m, i) => {
      const [was, now] = [p.moving_floors?.[i]?.state, m.state]; // MovingFloorReactive, as a sliding wall
      if (now && was !== now && (now === 'PreMoving' || now === 'SpringPausing' || now === 'Static')) this.play('environment/moving_obstacle_stop', m.x, m.y);
    });
    for (const q of f.players) {
      const was = p.players.find((o) => o.id === q.id)?.manhole?.[0] ?? 0;
      const hole = a?.manholes?.[q.manhole?.[2] ?? -1];
      if (hole && q.manhole![0] !== was) this.play(q.manhole![0] === 1 ? 'environment/manhole_enter' : 'environment/manhole_exit', hole.x, hole.y);
    }
    a?.sink_floors?.forEach((s, i) => {
      const shape = a.floor_shapes?.[s.floor];
      const on = !!shape && f.players.some((q) => q.alive && !q.falling && !q.dashing && gapTo(shape, q.x, q.y) <= 0);
      if (on && !this.dipped[i]) this.play('environment/gondola_sink', this.floorAt(s.floor).x, this.floorAt(s.floor).y); // SinkWhenStoodOn
      this.dipped[i] = on;
    });
    f.path_movers?.forEach((m, i) => {
      if (!a?.path_movers?.[i]?.bull || f.tick === p.tick) return;
      this.hoof += (f.tick - p.tick) * TICK_S * 3; // MovingObstacleBull.bounceRate
      if (this.hoof >= 1) this.play('combat/footstep_bull', m.x, m.y);
      this.hoof %= 1;
    });
    const broken = new Set(p.broken_prop_ids);
    for (const id of f.broken_prop_ids) {
      if (broken.has(id)) continue;
      const prop = a?.breakable_props.find((q) => q.id === id);
      if (!prop) continue;
      const made = this.map ? (typeof this.map.breaks === 'string' ? this.map.breaks : this.map.breaks?.[id])
        : `environment/break_${/crate/.test(prop.kind) ? 'crate' : /chair/.test(prop.kind) ? 'chair' : 'vase'}`;
      const c = prop.shape.type === 'polygon' ? prop.shape.vertices[0] : { x: prop.shape.cx, y: prop.shape.cy };
      if (made) this.play(made, c.x, c.y); // DestructableObstacle
    }
    for (const k of p.powerups)
      if (!k.collected && !f.powerups.some((n) => n.id === k.id) && !f.events.some((ev) => /pickup|explosion/.test(ev.type) && Math.hypot(ev.x - k.x, ev.y - k.y) < 4))
        this.play('powerups/destroy_power', k.x, k.y); // Powerup: fell in, left the map, or run over by a wall; silent in a blast
    const twins = (g: FrameSnapshot): Map<number, { x: number; y: number }> => new Map((g.decoys ?? []).map((d) => [d.owner_id, d]));
    const [now, before] = [twins(f), twins(p)];
    for (const [id, d] of now) if (!before.has(id)) this.play('powerups/decoy_spawn', d.x, d.y);
    for (const [id, d] of before) if (!now.has(id)) this.play('powerups/decoy_die', d.x, d.y);
    if (f.boundary_shrinking && !p.boundary_shrinking && f.live_bounds) {
      const [x0, y0, x1, y1] = f.live_bounds;
      this.play('powerups/battle_royale', (x0 + x1) / 2, (y0 + y1) / 2); // LevelManager.StartShrinkingLevelBoundary
    }
    const fire = (g: FrameSnapshot): number[][] => (g.cells ?? []).filter((c) => c[2] === 1);
    if (fire(f).length && !fire(p).length) this.play('environment/firecell_start', fire(f)[0][0], fire(f)[0][1]);
  }

  /** Everything that sounds for as long as it lasts; call once per drawn frame. */
  hold(): void {
    const [f, a] = [this.now, this.arena];
    if (!f || !a) return;
    const keep = this.out;
    if (this.map?.ambient) keep.loop('ambient', this.map.ambient, null); // Level.ambientSound
    for (const p of f.players) {
      if (p.on_fire && p.alive) keep.loop(`fire${p.id}`, 'combat/fire_loop', p);
      if (p.alive && !p.spawning && !p.falling && this.wet(p)) {
        const v = Math.hypot(p.vx, p.vy);
        const along = v > 1e-3 ? (p.vx * Math.cos(p.facing) + p.vy * Math.sin(p.facing)) / v : 0;
        keep.loop(`wet${p.id}`, 'environment/wet_floor', { x: p.x, y: p.y, value: p.dashing ? 0 : (along * 0.5 + 0.5) * easeOut(clamp01(v / ACTOR_SPEED)) });
      }
    }
    for (const b of f.boomerangs) {
      const owner = f.players.find((p) => p.id === b.owner_id);
      if (owner?.alive && owner.retrieving) {
        const pitch = (b.owner_id % 6) * 1.5 + 0.25;
        keep.loop(`pull${b.id}`, 'combat/retrieve', { x: b.x, y: b.y, value: pitch }); // Disc.Update
        if (b.movement === 'controlled')
          keep.loop(`will${b.id}`, 'combat/telekinesis', { x: b.x, y: b.y, value: clamp01(Math.hypot(b.vx, b.vy) / (b.speed_limit || 25.6)), kind: { pitch } });
      }
      if (b.drilling) keep.loop(`drill${b.id}`, 'combat/drill', b);
      if (b.sliming) keep.loop(`slime${b.id}`, 'environment/icecell_loop', b);
    }
    for (const w of f.moving_walls ?? []) {
      if (w.state !== 'PreMoving' && w.state !== 'Moving') continue;
      const still = a.moving_walls?.find((m) => m.wall_index === w.wall_index);
      keep.loop(`wall${w.wall_index}`, 'wall_move', { x: w.x, y: w.y, kind: { move: still?.move_dur ?? 1 } });
    }
    f.rotators?.forEach((r, i) => {
      const was = (this.rotor[i] ??= { angle: r.angle, tick: f.tick, speed: 0 });
      if (f.tick !== was.tick) {
        const turn = Math.atan2(Math.sin(r.angle - was.angle), Math.cos(r.angle - was.angle));
        was.speed = Math.abs(turn) / ((f.tick - was.tick) * TICK_S);
        [was.angle, was.tick] = [r.angle, f.tick];
      }
      const n = was.speed / 25; // MovingObstacle.Update
      keep.loop(`turn${i}`, 'environment/moving_obstacle', { x: r.x, y: r.y, value: n * (1 + Math.cos(r.angle)) });
    });
    if (this.map?.floors) f.moving_floors?.forEach((m, i) => keep.loop(`floor${i}`, this.map!.floors!, { x: m.x, y: m.y, value: 0.2 }));
    if (this.map?.trams) f.path_movers?.forEach((m, i) => keep.loop(`tram${i}`, this.map!.trams!, { x: m.x, y: m.y, value: 0.2 }));
    f.trap_floors?.forEach(([phase], i) => {
      if (phase === 1) keep.loop(`trap${i}`, 'environment/floor_cracking', this.floorAt(a.trap_floors?.[i]?.floor));
    });
    f.falling_tiles?.forEach(([phase], i) => {
      const t = a.falling?.tiles[i];
      if (t && phase === 1) keep.loop(`crack${i}`, 'environment/floor_cracking', t);
    });
    const fire = (f.cells ?? []).filter((c) => c[2] === 1);
    if (fire.length) {
      const mid = (k: number): number => (Math.min(...fire.map((c) => c[k])) + Math.max(...fire.map((c) => c[k]))) / 2;
      keep.loop('cells', 'environment/firecell_loop', { x: mid(0), y: mid(1), value: clamp01(fire.length / 150) });
    }
  }
}

/** Old replays carry no bounce count: a sharp turn at speed is one. */
function turned(b: BoomerangSnapshot, was: BoomerangSnapshot): boolean {
  const [v, w] = [Math.hypot(b.vx, b.vy), Math.hypot(was.vx, was.vy)];
  return v > 4 && w > 4 && !b.returning && (b.vx * was.vx + b.vy * was.vy) / (v * w) < 0.25;
}
