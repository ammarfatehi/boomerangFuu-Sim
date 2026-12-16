import { classifyWallShape, getArenaBiome, type BiomePalette } from './biomes';
import { drawReplicaCharacter2D } from './characters2d';
import { computeLidar16, type LidarRayResult } from './lidar';
import {
  getCharacter,
  POWERUP_META,
  type ArenaData,
  type ArenaShape,
  type BoomerangSnapshot,
  type FrameSnapshot,
  type PlayerSnapshot,
  type SimEvent,
} from './types';

interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  color: string;
  life: number;
  maxLife: number;
  shape: 'circle' | 'square' | 'shard';
  rot: number;
  vrot: number;
}

interface Shockwave {
  x: number;
  y: number;
  radius: number;
  maxRadius: number;
  color: string;
  lineWidth: number;
  life: number;
  maxLife: number;
}

interface Callout {
  x: number;
  y: number;
  text: string;
  color: string;
  life: number;
  maxLife: number;
}

interface DashGhost {
  x: number;
  y: number;
  facing: number;
  playerId: number;
  life: number;
  maxLife: number;
}

interface TrailPoint {
  x: number;
  y: number;
  explosive: boolean;
  returning: boolean;
}

export interface Transform {
  scale: number;
  cx: number;
  cy: number;
  midX: number;
  midY: number;
}

export interface RenderOptions {
  debug: boolean;
  selectedPlayerId: number;
  activePlayers?: number;
  playtestMode?: boolean;
  /** Round winner once the round has ended (plays the Hero victory clip). */
  winnerId?: number | null;
}

export class ArenaRenderer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;

  private particles: Particle[] = [];
  private shockwaves: Shockwave[] = [];
  private callouts: Callout[] = [];
  private ghosts: DashGhost[] = [];
  private boomerangTrails: Map<number, TrailPoint[]> = new Map();

  private shakeMagnitude = 0;
  private hitstopFrames = 0;
  private animTime = 0;
  private lastTick = -1;
  private lastTransform: Transform = { scale: 32, cx: 400, cy: 300, midX: 0, midY: 0 };
  public lastLidar: LidarRayResult[] = [];

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Could not acquire 2D canvas context');
    this.ctx = ctx;
  }

  public resetEffects(): void {
    this.particles = [];
    this.shockwaves = [];
    this.callouts = [];
    this.ghosts = [];
    this.boomerangTrails.clear();
    this.shakeMagnitude = 0;
    this.hitstopFrames = 0;
    this.lastTick = -1;
  }

  public isHitstopped(): boolean {
    if (this.hitstopFrames > 0) {
      this.hitstopFrames--;
      return true;
    }
    return false;
  }

  public screenToWorld(clientX: number, clientY: number): { x: number; y: number } {
    const rect = this.canvas.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const { scale, cx, cy, midX, midY } = this.lastTransform;
    return {
      x: midX + (sx - cx) / scale,
      y: midY - (sy - cy) / scale,
    };
  }

  private worldToScreen(wx: number, wy: number, tf: Transform): { x: number; y: number } {
    return {
      x: tf.cx + (wx - tf.midX) * tf.scale,
      y: tf.cy - (wy - tf.midY) * tf.scale,
    };
  }

  public ingestFrame(frame: FrameSnapshot): void {
    // If scrubbed backwards or jumped far, clear transient trails/particles
    if (this.lastTick !== -1 && (frame.tick < this.lastTick || frame.tick - this.lastTick > 10)) {
      this.resetEffects();
    }
    const isNewTick = frame.tick !== this.lastTick;
    this.lastTick = frame.tick;

    if (!isNewTick) return;

    // Record boomerang trails
    const activeIds = new Set<number>();
    for (const b of frame.boomerangs) {
      activeIds.add(b.id);
      const speed = Math.hypot(b.vx, b.vy);
      if (speed > 1.2) {
        let arr = this.boomerangTrails.get(b.id);
        if (!arr) {
          arr = [];
          this.boomerangTrails.set(b.id, arr);
        }
        arr.push({ x: b.x, y: b.y, explosive: b.explosive, returning: b.returning });
        if (arr.length > 16) arr.shift();
      } else {
        this.boomerangTrails.delete(b.id);
      }
    }
    for (const id of [...this.boomerangTrails.keys()]) {
      if (!activeIds.has(id)) this.boomerangTrails.delete(id);
    }

    // Record dash ghosts
    for (const p of frame.players) {
      if (p.alive && p.dashing && frame.tick % 2 === 0) {
        this.ghosts.push({
          x: p.x,
          y: p.y,
          facing: p.facing,
          playerId: p.id,
          life: 0.28,
          maxLife: 0.28,
        });
      }
    }

    // Process frame events for juice!
    for (const ev of frame.events) {
      this.spawnEventVfx(ev);
    }
  }

  private spawnEventVfx(ev: SimEvent): void {
    switch (ev.type) {
      case 'kill': {
        const victimTheme = ev.victim_id !== null ? getCharacter(ev.victim_id) : null;
        const burstColor = victimTheme ? victimTheme.body : '#ef4444';
        this.spawnBurst(ev.x, ev.y, burstColor, 26, 7.5, 'circle');
        this.spawnBurst(ev.x, ev.y, '#fff7ed', 10, 5.0, 'shard');
        this.shockwaves.push({
          x: ev.x,
          y: ev.y,
          radius: 0.3,
          maxRadius: 2.6,
          color: burstColor,
          lineWidth: 5,
          life: 0.38,
          maxLife: 0.38,
        });
        this.callouts.push({
          x: ev.x,
          y: ev.y + 0.6,
          text: ev.cause === 'water' || ev.cause === 'cliff' ? 'SPLASH!' : 'SLICED!',
          color: '#fef08a',
          life: 0.85,
          maxLife: 0.85,
        });
        this.shakeMagnitude = Math.max(this.shakeMagnitude, 9);
        this.hitstopFrames = Math.max(this.hitstopFrames, 4);
        break;
      }
      case 'explosion': {
        this.spawnBurst(ev.x, ev.y, '#fb923c', 30, 9.5, 'circle');
        this.spawnBurst(ev.x, ev.y, '#fef08a', 16, 6.5, 'shard');
        this.shockwaves.push({
          x: ev.x,
          y: ev.y,
          radius: 0.4,
          maxRadius: 3.6,
          color: '#f97316',
          lineWidth: 7,
          life: 0.42,
          maxLife: 0.42,
        });
        this.callouts.push({
          x: ev.x,
          y: ev.y + 0.7,
          text: 'BOOM!',
          color: '#fdba74',
          life: 0.8,
          maxLife: 0.8,
        });
        this.shakeMagnitude = Math.max(this.shakeMagnitude, 12);
        this.hitstopFrames = Math.max(this.hitstopFrames, 4);
        break;
      }
      case 'shield_break': {
        this.spawnBurst(ev.x, ev.y, '#38bdf8', 20, 6.5, 'shard');
        this.shockwaves.push({
          x: ev.x,
          y: ev.y,
          radius: 0.5,
          maxRadius: 2.1,
          color: '#7dd3fc',
          lineWidth: 4,
          life: 0.32,
          maxLife: 0.32,
        });
        this.callouts.push({
          x: ev.x,
          y: ev.y + 0.6,
          text: 'CRACK!',
          color: '#7dd3fc',
          life: 0.7,
          maxLife: 0.7,
        });
        this.shakeMagnitude = Math.max(this.shakeMagnitude, 5);
        break;
      }
      case 'parry': {
        this.spawnBurst(ev.x, ev.y, '#fef08a', 16, 7.0, 'shard');
        this.shockwaves.push({
          x: ev.x,
          y: ev.y,
          radius: 0.2,
          maxRadius: 1.9,
          color: '#fef08a',
          lineWidth: 4,
          life: 0.25,
          maxLife: 0.25,
        });
        this.callouts.push({
          x: ev.x,
          y: ev.y + 0.55,
          text: 'PARRY!',
          color: '#38bdf8',
          life: 0.7,
          maxLife: 0.7,
        });
        this.shakeMagnitude = Math.max(this.shakeMagnitude, 4);
        break;
      }
      case 'prop_break': {
        this.spawnBurst(ev.x, ev.y, '#b45309', 14, 4.8, 'square');
        this.spawnBurst(ev.x, ev.y, '#65a30d', 8, 4.2, 'shard');
        break;
      }
      case 'powerup_pickup': {
        this.spawnBurst(ev.x, ev.y, '#fde047', 14, 4.5, 'circle');
        this.shockwaves.push({
          x: ev.x,
          y: ev.y,
          radius: 0.2,
          maxRadius: 1.5,
          color: '#fde047',
          lineWidth: 3,
          life: 0.3,
          maxLife: 0.3,
        });
        break;
      }
      case 'dash': {
        this.spawnBurst(ev.x, ev.y, '#e2e8f0', 6, 3.0, 'circle');
        break;
      }
      case 'orbit_charged': {
        this.spawnBurst(ev.x, ev.y, '#fde047', 12, 5.2, 'shard');
        this.spawnBurst(ev.x, ev.y, '#38bdf8', 6, 4.0, 'circle');
        this.shockwaves.push({
          x: ev.x,
          y: ev.y,
          radius: 0.25,
          maxRadius: 1.8,
          color: '#fde047',
          lineWidth: 3.5,
          life: 0.28,
          maxLife: 0.28,
        });
        this.callouts.push({
          x: ev.x,
          y: ev.y + 0.6,
          text: 'ORBIT!',
          color: '#fde047',
          life: 0.65,
          maxLife: 0.65,
        });
        break;
      }
      case 'orbit_shield': {
        this.spawnBurst(ev.x, ev.y, '#38bdf8', 18, 6.2, 'circle');
        this.spawnBurst(ev.x, ev.y, '#fde047', 14, 5.4, 'shard');
        this.shockwaves.push({
          x: ev.x,
          y: ev.y,
          radius: 0.3,
          maxRadius: 2.8,
          color: '#38bdf8',
          lineWidth: 5,
          life: 0.4,
          maxLife: 0.4,
        });
        this.shockwaves.push({
          x: ev.x,
          y: ev.y,
          radius: 0.2,
          maxRadius: 2.1,
          color: '#fde047',
          lineWidth: 4,
          life: 0.32,
          maxLife: 0.32,
        });
        this.callouts.push({
          x: ev.x,
          y: ev.y + 0.7,
          text: 'ORBIT SHIELD!',
          color: '#7dd3fc',
          life: 0.85,
          maxLife: 0.85,
        });
        this.shakeMagnitude = Math.max(this.shakeMagnitude, 4);
        break;
      }
      case 'orbiter_launch': {
        this.spawnBurst(ev.x, ev.y, '#fde047', 18, 8.0, 'shard');
        this.spawnBurst(ev.x, ev.y, '#38bdf8', 8, 6.2, 'shard');
        this.shockwaves.push({
          x: ev.x,
          y: ev.y,
          radius: 0.2,
          maxRadius: 2.2,
          color: '#fde047',
          lineWidth: 4.5,
          life: 0.28,
          maxLife: 0.28,
        });
        this.callouts.push({
          x: ev.x,
          y: ev.y + 0.6,
          text: 'ORBITAL!',
          color: '#fde047',
          life: 0.7,
          maxLife: 0.7,
        });
        this.shakeMagnitude = Math.max(this.shakeMagnitude, 4.5);
        break;
      }
      default:
        break;
    }
  }

  private spawnBurst(
    x: number,
    y: number,
    color: string,
    count: number,
    maxSpeed: number,
    shape: Particle['shape'],
  ): void {
    for (let i = 0; i < count; i++) {
      const a = (Math.PI * 2 * i) / count + (Math.random() - 0.5) * 0.4;
      const spd = (0.35 + Math.random() * 0.65) * maxSpeed;
      const maxLife = 0.25 + Math.random() * 0.35;
      this.particles.push({
        x,
        y,
        vx: Math.cos(a) * spd,
        vy: Math.sin(a) * spd,
        size: 0.08 + Math.random() * 0.14,
        color,
        life: maxLife,
        maxLife,
        shape,
        rot: Math.random() * Math.PI * 2,
        vrot: (Math.random() - 0.5) * 14,
      });
    }
  }

  public stepVfx(dt: number): void {
    this.animTime += dt;
    this.shakeMagnitude = Math.max(0, this.shakeMagnitude - dt * 32);

    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.life -= dt;
      if (p.life <= 0) {
        this.particles.splice(i, 1);
        continue;
      }
      p.x += p.vx * dt;
      p.y += p.vy * dt;
      p.vx *= 0.92;
      p.vy *= 0.92;
      p.rot += p.vrot * dt;
    }

    for (let i = this.shockwaves.length - 1; i >= 0; i--) {
      const s = this.shockwaves[i];
      s.life -= dt;
      if (s.life <= 0) {
        this.shockwaves.splice(i, 1);
        continue;
      }
      const prog = 1 - s.life / s.maxLife;
      s.radius = s.maxRadius * (1 - Math.pow(1 - prog, 3));
    }

    for (let i = this.callouts.length - 1; i >= 0; i--) {
      const c = this.callouts[i];
      c.life -= dt;
      c.y += dt * 1.1;
      if (c.life <= 0) this.callouts.splice(i, 1);
    }

    for (let i = this.ghosts.length - 1; i >= 0; i--) {
      const g = this.ghosts[i];
      g.life -= dt;
      if (g.life <= 0) this.ghosts.splice(i, 1);
    }
  }

  public render(arena: ArenaData, frame: FrameSnapshot, opts: RenderOptions): void {
    const dpr = window.devicePixelRatio || 1;
    const width = this.canvas.clientWidth || 960;
    const height = this.canvas.clientHeight || 600;
    if (this.canvas.width !== Math.round(width * dpr) || this.canvas.height !== Math.round(height * dpr)) {
      this.canvas.width = Math.round(width * dpr);
      this.canvas.height = Math.round(height * dpr);
    }

    const ctx = this.ctx;
    const biome = getArenaBiome(arena, arena.biome);
    ctx.save();
    ctx.scale(dpr, dpr);

    // Seamless outer meadow or misty teal water / cloud backdrop matching Boomerang Fu biome!
    const bgGrad = ctx.createLinearGradient(0, 0, width, height);
    bgGrad.addColorStop(0, biome.bgHex);
    bgGrad.addColorStop(1, biome.outerGroundHex);
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, width, height);

    const isElevated = biome.isElevatedPlatform ?? (biome.kind !== 'meadow' && biome.kind !== 'red_forest');
    if (isElevated) {
      // Soft misty water ripples for Temple / Island biomes
      ctx.strokeStyle = 'rgba(240, 253, 250, 0.14)';
      ctx.lineWidth = 2;
      const waveOff = (this.animTime * 16) % 48;
      for (let y = -48; y < height + 48; y += 48) {
        ctx.beginPath();
        for (let x = 0; x <= width; x += 40) {
          const wy = y + waveOff + Math.sin(x * 0.025 + this.animTime * 2) * 4;
          if (x === 0) ctx.moveTo(x, wy);
          else ctx.lineTo(x, wy);
        }
        ctx.stroke();
      }
    }

    // Compute camera transform (auto-fit large 27-46 pd arenas cleanly with crisp margins)
    const arenaW = Math.max(1, arena.bounds.max_x - arena.bounds.min_x);
    const arenaH = Math.max(1, arena.bounds.max_y - arena.bounds.min_y);
    const pad = 26;
    const scale = Math.min((width - pad * 2) / arenaW, (height - pad * 2) / arenaH);
    const midX = (arena.bounds.min_x + arena.bounds.max_x) * 0.5;
    const midY = (arena.bounds.min_y + arena.bounds.max_y) * 0.5;

    const shakeX = this.shakeMagnitude > 0.1 ? (Math.random() - 0.5) * this.shakeMagnitude : 0;
    const shakeY = this.shakeMagnitude > 0.1 ? (Math.random() - 0.5) * this.shakeMagnitude : 0;

    const tf: Transform = {
      scale,
      cx: width * 0.5 + shakeX,
      cy: height * 0.5 + shakeY,
      midX,
      midY,
    };
    this.lastTransform = tf;

    const brokenSet = new Set(frame.broken_prop_ids);

    // 1. Arena deck / floor
    this.drawArenaFloor(ctx, arena, biome, tf);

    // 2. Lethal hazards (water pools, cliffs, pits)
    for (const haz of arena.lethal_hazards) {
      this.drawHazard(ctx, haz.kind, haz.shape, biome, tf);
    }

    // 3. Solid walls
    for (const wall of arena.solid_walls) {
      this.drawSolidWall(ctx, wall, biome, tf);
    }

    // 4. Intact breakable props
    for (const prop of arena.breakable_props) {
      if (!brokenSet.has(prop.id)) {
        this.drawBreakableProp(ctx, prop.kind, prop.shape, tf);
      }
    }

    // 5. Powerup books on ground
    for (const pu of frame.powerups) {
      this.drawPowerupBook(ctx, pu.x, pu.y, pu.kind, tf);
    }

    // 6. Dash ghosts
    for (const g of this.ghosts) {
      this.drawDashGhost(ctx, g, tf);
    }

    // 7. Boomerang trails
    for (const b of frame.boomerangs) {
      this.drawBoomerangTrail(ctx, b, tf);
    }

    // 8. Players (with ground orbit-charge ring when a boomerang is orbiting nearby)
    const orbitByOwner = new Map<number, { progress: number; charged: boolean }>();
    for (const b of frame.boomerangs) {
      const prog = Math.max(0, Math.min(1, b.orbit_progress ?? 0));
      const charged = Boolean(b.orbit_charged);
      if (prog <= 0.01 && !charged) continue;
      const cur = orbitByOwner.get(b.owner_id);
      if (!cur || prog > cur.progress || (charged && !cur.charged)) {
        orbitByOwner.set(b.owner_id, {
          progress: Math.max(prog, cur?.progress ?? 0),
          charged: charged || Boolean(cur?.charged),
        });
      }
    }
    const activeCount = opts.activePlayers ?? frame.players.length;
    for (const p of frame.players) {
      if (p.id >= activeCount) continue;
      if (p.alive) {
        const orbit = orbitByOwner.get(p.id);
        if (orbit) {
          this.drawOrbitChargeRing(ctx, p, orbit.progress, orbit.charged, tf);
        }
        this.drawPlayer(ctx, p, tf, p.id === opts.selectedPlayerId && opts.debug);
      } else {
        this.drawEliminatedMarker(ctx, p, tf);
      }
    }

    // 9. Boomerangs
    for (const b of frame.boomerangs) {
      this.drawBoomerang(ctx, b, tf);
    }

    // 10. Particles & Shockwaves
    this.drawShockwaves(ctx, tf);
    this.drawParticles(ctx, tf);

    // 11. Shrinking Sudden Death Ring
    this.drawSuddenDeathRing(ctx, arena, frame.zone_radius, tf, frame.live_bounds);

    // 12. Floating Callouts
    this.drawCallouts(ctx, tf);

    // 13. Debug overlay (colliders, hitboxes, aim vectors, 16-ray lidar)
    if (opts.debug) {
      this.drawDebugOverlay(ctx, arena, frame, brokenSet, opts.selectedPlayerId, tf);
    }

    ctx.restore();
  }

  private drawArenaFloor(
    ctx: CanvasRenderingContext2D,
    arena: ArenaData,
    biome: BiomePalette,
    tf: Transform,
  ): void {
    const tl = this.worldToScreen(arena.bounds.min_x, arena.bounds.max_y, tf);
    const br = this.worldToScreen(arena.bounds.max_x, arena.bounds.min_y, tf);
    const w = br.x - tl.x;
    const h = br.y - tl.y;

    ctx.save();
    const isElevated = biome.isElevatedPlatform ?? (biome.kind !== 'meadow' && biome.kind !== 'red_forest');
    if (isElevated) {
      // Raised island / temple stone cliff drop shadow & periwinkle stone rim
      ctx.fillStyle = 'rgba(56, 70, 96, 0.25)';
      this.roundRect(ctx, tl.x - 5, tl.y + 8, w + 10, h + 10, 14);
      ctx.fill();

      ctx.fillStyle = biome.rimHex;
      this.roundRect(ctx, tl.x - 6, tl.y - 6, w + 12, h + 12, 13);
      ctx.fill();
    }

    // Sunny lime meadow OR lavender-periwinkle stone courtyard floor
    const floorGrad = ctx.createLinearGradient(tl.x, tl.y, br.x, br.y);
    floorGrad.addColorStop(0, biome.floorAltHex);
    floorGrad.addColorStop(1, biome.floorHex);
    ctx.fillStyle = floorGrad;
    this.roundRect(ctx, tl.x, tl.y, w, h, 10);
    ctx.fill();

    // Subtle tile grid (adaptive step) or dashed meadow boundary
    ctx.save();
    this.roundRect(ctx, tl.x, tl.y, w, h, 10);
    ctx.clip();
    ctx.strokeStyle = biome.gridLineRgba;
    ctx.lineWidth = 1;
    const arenaSpan = Math.max(
      arena.bounds.max_x - arena.bounds.min_x,
      arena.bounds.max_y - arena.bounds.min_y,
    );
    const gridStep = arenaSpan >= 34 ? 4 : 2;
    for (let x = Math.ceil(arena.bounds.min_x / gridStep) * gridStep; x < arena.bounds.max_x; x += gridStep) {
      const p = this.worldToScreen(x, 0, tf);
      ctx.beginPath();
      ctx.moveTo(p.x, tl.y);
      ctx.lineTo(p.x, br.y);
      ctx.stroke();
    }
    for (let y = Math.ceil(arena.bounds.min_y / gridStep) * gridStep; y < arena.bounds.max_y; y += gridStep) {
      const p = this.worldToScreen(0, y, tf);
      ctx.beginPath();
      ctx.moveTo(tl.x, p.y);
      ctx.lineTo(br.x, p.y);
      ctx.stroke();
    }
    ctx.restore();

    if (biome.hasOuterMeadowBorder) {
      ctx.strokeStyle = 'rgba(91, 145, 86, 0.42)';
      ctx.lineWidth = 2;
      ctx.setLineDash([8, 7]);
      this.roundRect(ctx, tl.x, tl.y, w, h, 8);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.restore();
  }

  private traceShapePath(ctx: CanvasRenderingContext2D, shape: ArenaShape, tf: Transform): void {
    ctx.beginPath();
    if (shape.type === 'circle') {
      const c = this.worldToScreen(shape.cx, shape.cy, tf);
      ctx.arc(c.x, c.y, shape.radius * tf.scale, 0, Math.PI * 2);
    } else if (shape.type === 'obb') {
      const c = this.worldToScreen(shape.cx, shape.cy, tf);
      const cos = Math.cos(-shape.angle_rad);
      const sin = Math.sin(-shape.angle_rad);
      const hw = shape.half_w * tf.scale;
      const hh = shape.half_h * tf.scale;
      const corners = [
        [-hw, -hh],
        [hw, -hh],
        [hw, hh],
        [-hw, hh],
      ];
      corners.forEach(([lx, ly], idx) => {
        const sx = c.x + lx * cos - ly * sin;
        const sy = c.y + lx * sin + ly * cos;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
    } else {
      shape.vertices.forEach((v, idx) => {
        const p = this.worldToScreen(v.x, v.y, tf);
        if (idx === 0) ctx.moveTo(p.x, p.y);
        else ctx.lineTo(p.x, p.y);
      });
      ctx.closePath();
    }
  }

  private drawHazard(
    ctx: CanvasRenderingContext2D,
    kind: 'water' | 'cliff' | 'pit',
    shape: ArenaShape,
    biome: BiomePalette,
    tf: Transform,
  ): void {
    ctx.save();
    this.traceShapePath(ctx, shape, tf);
    if (kind === 'water') {
      ctx.fillStyle = biome.waterHex;
      ctx.fill();
      ctx.save();
      ctx.clip();
      ctx.strokeStyle = 'rgba(240, 253, 250, 0.42)';
      ctx.lineWidth = 2;
      const phase = this.animTime * 2.6;
      const bounds = this.getShapeScreenBounds(shape, tf);
      for (let y = bounds.minY; y <= bounds.maxY; y += 14) {
        ctx.beginPath();
        for (let x = bounds.minX; x <= bounds.maxX; x += 12) {
          const wy = y + Math.sin(x * 0.08 + phase + y * 0.1) * 2.2;
          if (x === bounds.minX) ctx.moveTo(x, wy);
          else ctx.lineTo(x, wy);
        }
        ctx.stroke();
      }
      ctx.restore();
      this.traceShapePath(ctx, shape, tf);
      ctx.strokeStyle = '#f0fdfa';
      ctx.lineWidth = 3;
      ctx.stroke();
    } else {
      ctx.fillStyle = '#3b486b';
      ctx.fill();
      this.traceShapePath(ctx, shape, tf);
      ctx.strokeStyle = '#7c85c4';
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }
    ctx.restore();
  }

  private getShapeScreenBounds(shape: ArenaShape, tf: Transform) {
    if (shape.type === 'circle') {
      const c = this.worldToScreen(shape.cx, shape.cy, tf);
      const r = shape.radius * tf.scale;
      return { minX: c.x - r, maxX: c.x + r, minY: c.y - r, maxY: c.y + r };
    }
    if (shape.type === 'obb') {
      const c = this.worldToScreen(shape.cx, shape.cy, tf);
      const r = Math.hypot(shape.half_w, shape.half_h) * tf.scale;
      return { minX: c.x - r, maxX: c.x + r, minY: c.y - r, maxY: c.y + r };
    }
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const v of shape.vertices) {
      const p = this.worldToScreen(v.x, v.y, tf);
      minX = Math.min(minX, p.x);
      maxX = Math.max(maxX, p.x);
      minY = Math.min(minY, p.y);
      maxY = Math.max(maxY, p.y);
    }
    return { minX, maxX, minY, maxY };
  }

  private drawSolidWall(
    ctx: CanvasRenderingContext2D,
    shape: ArenaShape,
    biome: BiomePalette,
    tf: Transform,
  ): void {
    const kind = classifyWallShape(shape, biome.kind);

    let baseFill = biome.wallTopHex;
    let edgeStroke = biome.wallSideHex;
    if (kind === 'tree_autumn') {
      baseFill = '#de604c';
      edgeStroke = '#8b81a6';
    } else if (kind === 'tree_sakura') {
      baseFill = '#f27999';
      edgeStroke = '#8b81a6';
    } else if (kind === 'tree_yellow') {
      baseFill = '#e5a938';
      edgeStroke = '#8b81a6';
    } else if (kind === 'tree_green' || kind === 'bamboo' || kind === 'bush') {
      baseFill = '#59ab4d';
      edgeStroke = '#3f7d3a';
    } else if (kind === 'pole') {
      baseFill = '#8b6f5c';
      edgeStroke = '#5c4638';
    }

    const shadowOff = Math.max(2, Math.min(4, tf.scale * 0.14));
    ctx.save();

    // Soft pastel sage shadow (not harsh black!)
    ctx.save();
    ctx.translate(shadowOff, shadowOff * 1.4);
    this.traceShapePath(ctx, shape, tf);
    ctx.fillStyle = 'rgba(59, 99, 64, 0.24)';
    ctx.fill();
    ctx.restore();

    // Base shape
    this.traceShapePath(ctx, shape, tf);
    ctx.fillStyle = baseFill;
    ctx.fill();

    ctx.lineWidth = Math.max(1.8, Math.min(3.5, tf.scale * 0.12));
    ctx.strokeStyle = edgeStroke;
    ctx.stroke();

    // Grass-capped periwinkle rock mesa & garden beds: draw bright mint-lime inset top!
    if (kind === 'rock_mesa' || kind === 'garden_bed') {
      ctx.save();
      this.traceShapePath(ctx, shape, tf);
      ctx.clip();
      ctx.lineWidth = Math.max(4, tf.scale * 0.36);
      ctx.fillStyle = biome.grassCapHex;
      ctx.fill();
      ctx.strokeStyle = biome.wallTopHex;
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }

  private drawBreakableProp(
    ctx: CanvasRenderingContext2D,
    kind: string,
    shape: ArenaShape,
    tf: Transform,
  ): void {
    const k = kind.toLowerCase();
    const isBush = k.includes('bush') || k.includes('bamboo') || k.includes('hedge');
    const isPottery = k.includes('pot') || k.includes('vase') || k.includes('urn');
    ctx.save();

    ctx.save();
    ctx.translate(2, 3);
    this.traceShapePath(ctx, shape, tf);
    ctx.fillStyle = 'rgba(59, 99, 64, 0.22)';
    ctx.fill();
    ctx.restore();

    this.traceShapePath(ctx, shape, tf);
    ctx.fillStyle = isBush ? '#5da84e' : isPottery ? '#8c584c' : '#9c7182';
    ctx.fill();
    ctx.lineWidth = Math.max(1.5, Math.min(2.5, tf.scale * 0.1));
    ctx.strokeStyle = isBush ? '#3f7d3a' : isPottery ? '#a66d5e' : '#7a546d';
    ctx.stroke();

    if (shape.type === 'obb' && !isBush && !isPottery) {
      const c = this.worldToScreen(shape.cx, shape.cy, tf);
      ctx.save();
      ctx.translate(c.x, c.y);
      ctx.rotate(-shape.angle_rad);
      const hw = shape.half_w * tf.scale * 0.68;
      const hh = shape.half_h * tf.scale * 0.68;
      ctx.strokeStyle = '#7a546d';
      ctx.lineWidth = Math.max(1.5, Math.min(2.4, tf.scale * 0.09));
      ctx.beginPath();
      ctx.moveTo(-hw, -hh);
      ctx.lineTo(hw, hh);
      ctx.stroke();
      ctx.restore();
    } else if (shape.type === 'circle' && isPottery) {
      const c = this.worldToScreen(shape.cx, shape.cy, tf);
      ctx.fillStyle = '#4a2c24';
      ctx.beginPath();
      ctx.arc(c.x, c.y, shape.radius * tf.scale * 0.42, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }

  private drawPowerupBook(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    kind: string,
    tf: Transform,
  ): void {
    const pos = this.worldToScreen(x, y, tf);
    const meta = POWERUP_META[kind] ?? { label: kind, emoji: '★', color: '#fbbf24', short: '?' };
    const bob = Math.sin(this.animTime * 4.5 + x * 2) * 3;
    const r = Math.max(11, tf.scale * 0.42);

    ctx.save();
    // Pulsing aura
    const pulse = 1 + Math.sin(this.animTime * 6) * 0.14;
    ctx.fillStyle = meta.color + '33';
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, r * 1.45 * pulse, 0, Math.PI * 2);
    ctx.fill();

    // Floating book card
    ctx.translate(pos.x, pos.y + bob);
    ctx.fillStyle = '#1e293b';
    ctx.strokeStyle = meta.color;
    ctx.lineWidth = 2.5;
    this.roundRect(ctx, -r * 0.85, -r * 0.95, r * 1.7, r * 1.9, 5);
    ctx.fill();
    ctx.stroke();

    ctx.font = `${Math.round(r * 1.05)}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(meta.emoji, 0, 1);
    ctx.restore();
  }

  private drawDashGhost(ctx: CanvasRenderingContext2D, g: DashGhost, tf: Transform): void {
    const pos = this.worldToScreen(g.x, g.y, tf);
    const theme = getCharacter(g.playerId);
    const alpha = (g.life / g.maxLife) * 0.48;
    const r = tf.scale * 0.5;

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.fillStyle = theme.accent;
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, r * (0.75 + 0.25 * (g.life / g.maxLife)), 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  private drawEliminatedMarker(ctx: CanvasRenderingContext2D, p: PlayerSnapshot, tf: Transform): void {
    const pos = this.worldToScreen(p.x, p.y, tf);
    const theme = getCharacter(p.id);
    const r = tf.scale * 0.32;

    ctx.save();
    ctx.globalAlpha = 0.28;
    ctx.strokeStyle = theme.body;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(pos.x - r, pos.y - r);
    ctx.lineTo(pos.x + r, pos.y + r);
    ctx.moveTo(pos.x + r, pos.y - r);
    ctx.lineTo(pos.x - r, pos.y + r);
    ctx.stroke();
    ctx.restore();
  }

  private drawPlayer(
    ctx: CanvasRenderingContext2D,
    p: PlayerSnapshot,
    tf: Transform,
    isDebugSelected: boolean,
  ): void {
    const pos = this.worldToScreen(p.x, p.y, tf);
    const theme = getCharacter(p.id);
    const r = tf.scale * 0.5;
    const screenAngle = -p.facing;

    ctx.save();

    // Directional melee slash arc
    if (p.slashing) {
      const slashRadius = tf.scale * 1.45;
      const arcHalf = (68 * Math.PI) / 180;
      ctx.save();
      ctx.translate(pos.x, pos.y);
      const grad = ctx.createRadialGradient(0, 0, r * 0.5, 0, 0, slashRadius);
      grad.addColorStop(0, 'rgba(255,255,255,0.08)');
      grad.addColorStop(0.65, theme.blade + '88');
      grad.addColorStop(1, '#ffffffdd');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.arc(0, 0, slashRadius, screenAngle - arcHalf, screenAngle + arcHalf);
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.arc(0, 0, slashRadius, screenAngle - arcHalf, screenAngle + arcHalf);
      ctx.stroke();
      ctx.restore();
    }

    // Charge ring & aim indicator when charging throw
    if (p.charging) {
      const lvl = Math.max(0.05, Math.min(1, p.charge_level));
      ctx.save();
      ctx.translate(pos.x, pos.y);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.25)';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.arc(0, 0, r * 1.38, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = lvl > 0.8 ? '#f97316' : '#fde047';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.arc(0, 0, r * 1.38, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * lvl);
      ctx.stroke();

      // Dotted throw preview line
      ctx.strokeStyle = 'rgba(254, 240, 138, 0.75)';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.moveTo(Math.cos(screenAngle) * r * 1.2, Math.sin(screenAngle) * r * 1.2);
      ctx.lineTo(
        Math.cos(screenAngle) * (r * 1.5 + lvl * tf.scale * 2.5),
        Math.sin(screenAngle) * (r * 1.5 + lvl * tf.scale * 2.5),
      );
      ctx.stroke();
      ctx.restore();
    }

    // Drop shadow
    ctx.fillStyle = 'rgba(0, 0, 0, 0.30)';
    ctx.beginPath();
    ctx.ellipse(pos.x, pos.y + r * 0.82, r * 0.92, r * 0.42, 0, 0, Math.PI * 2);
    ctx.fill();

    // Caffeinated speed sparks
    if (p.powerups.includes('caffeinated')) {
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.75)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, r * 1.18, this.animTime * 6, this.animTime * 6 + Math.PI * 0.9);
      ctx.stroke();
    }

    // Character body (food-inspired)
    ctx.save();
    ctx.translate(pos.x, pos.y);
    if (p.dashing) {
      // Slight squash & stretch along dash velocity
      ctx.rotate(screenAngle);
      ctx.scale(1.22, 0.84);
      ctx.rotate(-screenAngle);
    }

    // Replica food character 2D art
    drawReplicaCharacter2D(ctx, p.id, r);

    // Outline
    ctx.lineWidth = isDebugSelected ? 3.5 : 2.5;
    ctx.strokeStyle = isDebugSelected ? '#38bdf8' : theme.outline;
    ctx.beginPath();
    ctx.arc(0, 0, r, 0, Math.PI * 2);
    ctx.stroke();

    // Cute directional eyes looking along facing
    const eyeDist = r * 0.36;
    const eyeSpread = r * 0.28;
    const fx = Math.cos(screenAngle);
    const fy = Math.sin(screenAngle);
    const px = -fy;
    const py = fx;
    const eyeR = Math.max(2.2, r * 0.17);

    for (const side of [-1, 1]) {
      const ex = fx * eyeDist + px * eyeSpread * side;
      const ey = fy * eyeDist + py * eyeSpread * side;
      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(ex, ey, eyeR * 1.15, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#0f172a';
      ctx.beginPath();
      ctx.arc(ex + fx * eyeR * 0.35, ey + fy * eyeR * 0.35, eyeR * 0.65, 0, Math.PI * 2);
      ctx.fill();
    }

    // Held boomerang(s) tucked at side
    if (p.boomerangs_held > 0) {
      for (let h = 0; h < Math.min(2, p.boomerangs_held); h++) {
        const side = h === 0 ? 1 : -1;
        const hx = px * r * 0.92 * side + fx * r * 0.25;
        const hy = py * r * 0.92 * side + fy * r * 0.25;
        ctx.save();
        ctx.translate(hx, hy);
        ctx.rotate(screenAngle + side * 0.5);
        this.drawMiniBoomerangShape(
          ctx,
          r * 0.55,
          p.powerups.includes('explosive') ? '#fb923c' : theme.blade,
        );
        ctx.restore();
      }
    }

    ctx.restore();

    // Shield bubble
    if (p.shield) {
      ctx.save();
      const shieldPulse = 1 + Math.sin(this.animTime * 7 + p.id) * 0.04;
      ctx.fillStyle = 'rgba(56, 189, 248, 0.22)';
      ctx.strokeStyle = 'rgba(125, 211, 252, 0.92)';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, r * 1.32 * shieldPulse, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // Power-up badges above player head
    if (p.powerups.length > 0) {
      const badgeSize = 14;
      const totalW = p.powerups.length * (badgeSize + 2);
      const startX = pos.x - totalW * 0.5 + badgeSize * 0.5;
      const by = pos.y - r - 13;
      p.powerups.forEach((pu, idx) => {
        const meta = POWERUP_META[pu];
        if (!meta) return;
        const bx = startX + idx * (badgeSize + 2);
        ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
        ctx.strokeStyle = meta.color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(bx, by, badgeSize * 0.55, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.font = '10px sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(meta.emoji, bx, by + 0.5);
      });
    }

    // Tiny player tag below feet
    ctx.font = '700 10px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
    ctx.fillText(`P${p.id}`, pos.x + 1, pos.y + r + 5);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(`P${p.id}`, pos.x, pos.y + r + 4);

    ctx.restore();
  }

  private drawOrbitChargeRing(
    ctx: CanvasRenderingContext2D,
    p: PlayerSnapshot,
    progress: number,
    charged: boolean,
    tf: Transform,
  ): void {
    const pos = this.worldToScreen(p.x, p.y, tf);
    const ringR = tf.scale * 0.92;
    const clamped = Math.max(0.02, Math.min(1, progress));
    const isStage2 = charged || clamped >= 0.5;

    ctx.save();
    ctx.translate(pos.x, pos.y);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.25)';
    ctx.lineWidth = Math.max(3, tf.scale * 0.14);
    ctx.beginPath();
    ctx.arc(0, 0, ringR, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = isStage2
      ? Math.sin(this.animTime * 16) > -0.2
        ? '#fde047'
        : '#67e8f9'
      : '#38bdf8';
    ctx.lineCap = 'round';
    ctx.lineWidth = Math.max(3.5, tf.scale * 0.16);
    ctx.beginPath();
    ctx.arc(0, 0, ringR, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * clamped);
    ctx.stroke();
    ctx.restore();
  }

  private drawBoomerangTrail(ctx: CanvasRenderingContext2D, b: BoomerangSnapshot, tf: Transform): void {
    const pts = this.boomerangTrails.get(b.id);
    if (!pts || pts.length < 2) return;
    const theme = getCharacter(b.owner_id);
    const isOrbitCharged = Boolean(b.orbit_charged);
    const trailColor = b.explosive
      ? '#fb923c'
      : isOrbitCharged
        ? '#fde047'
        : b.returning
          ? '#38bdf8'
          : theme.blade;

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (let i = 1; i < pts.length; i++) {
      const a = this.worldToScreen(pts[i - 1].x, pts[i - 1].y, tf);
      const c = this.worldToScreen(pts[i].x, pts[i].y, tf);
      const frac = i / pts.length;
      ctx.strokeStyle = trailColor;
      ctx.globalAlpha = frac * (isOrbitCharged ? 0.85 : 0.62);
      ctx.lineWidth = Math.max(2, frac * tf.scale * (isOrbitCharged ? 0.5 : 0.38));
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(c.x, c.y);
      ctx.stroke();
    }
    ctx.restore();
  }

  private drawBoomerang(ctx: CanvasRenderingContext2D, b: BoomerangSnapshot, tf: Transform): void {
    const pos = this.worldToScreen(b.x, b.y, tf);
    const theme = getCharacter(b.owner_id);
    const r = Math.max(6, tf.scale * 0.41);
    const speed = Math.hypot(b.vx, b.vy);
    const st = (b.state || '').toLowerCase();
    const isDropped = st === 'dropped' || st === 'grounded' || (st !== 'returning' && st !== 'retrieving' && speed < 0.8);
    const isReturning = b.returning || st === 'returning' || st === 'retrieving';

    ctx.save();
    ctx.translate(pos.x, pos.y);

    // Dropped floor-pickup beacon ring
    if (isDropped && !b.explosive) {
      const pulse = 0.92 + Math.sin(this.animTime * 6 + b.id) * 0.15;
      ctx.strokeStyle = theme.accent + 'aa';
      ctx.fillStyle = 'rgba(15, 23, 42, 0.25)';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.arc(0, 0, r * 1.25 * pulse, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Explosive fuse pulse ring + fiery core
    if (b.explosive) {
      const pulse = 0.85 + Math.sin(this.animTime * 18 + b.id) * 0.28;
      ctx.strokeStyle = 'rgba(239, 68, 68, 0.92)';
      ctx.fillStyle = 'rgba(249, 115, 22, 0.26)';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(0, 0, r * 1.65 * pulse, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.strokeStyle = 'rgba(254, 240, 138, 0.85)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(0, 0, r * 1.15, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Returning / telekinetic retrieve cyan halo
    if (isReturning) {
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.82)';
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.arc(0, 0, r * 1.32, -this.animTime * 9, Math.PI * 2 - this.animTime * 9);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Supercharged golden-cyan electric orbit halo (Stage 1+ orbit charged)
    if (b.orbit_charged && !isDropped) {
      const pulse = 1.0 + Math.sin(this.animTime * 22 + b.id) * 0.16;
      ctx.strokeStyle = Math.sin(this.animTime * 18 + b.id) > 0 ? '#fde047' : '#67e8f9';
      ctx.fillStyle = 'rgba(253, 224, 71, 0.22)';
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(0, 0, r * 1.52 * pulse, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // Motion spin blur ring when airborne
    if (!isDropped) {
      ctx.strokeStyle = (b.explosive ? '#fdba74' : isReturning ? '#7dd3fc' : theme.blade) + '77';
      ctx.lineWidth = Math.max(2, r * 0.28);
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.94, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.rotate(-b.spin_angle);
    this.drawMiniBoomerangShape(
      ctx,
      r * (isDropped ? 0.85 : 1.05),
      b.explosive ? '#f97316' : theme.blade,
    );

    ctx.restore();
  }

  private drawMiniBoomerangShape(ctx: CanvasRenderingContext2D, r: number, color: string): void {
    ctx.beginPath();
    ctx.moveTo(-r * 0.85, -r * 0.35);
    ctx.quadraticCurveTo(r * 0.25, -r * 0.85, r * 0.85, r * 0.45);
    ctx.quadraticCurveTo(r * 0.15, -r * 0.15, -r * 0.85, -r * 0.35);
    ctx.closePath();
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#0f172a';
    ctx.stroke();
  }

  private drawShockwaves(ctx: CanvasRenderingContext2D, tf: Transform): void {
    for (const s of this.shockwaves) {
      const pos = this.worldToScreen(s.x, s.y, tf);
      ctx.save();
      ctx.globalAlpha = Math.max(0, s.life / s.maxLife);
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.lineWidth;
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, s.radius * tf.scale, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  private drawParticles(ctx: CanvasRenderingContext2D, tf: Transform): void {
    for (const p of this.particles) {
      const pos = this.worldToScreen(p.x, p.y, tf);
      const alpha = Math.max(0, p.life / p.maxLife);
      const sz = p.size * tf.scale;
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.translate(pos.x, pos.y);
      ctx.rotate(p.rot);
      ctx.fillStyle = p.color;
      if (p.shape === 'circle') {
        ctx.beginPath();
        ctx.arc(0, 0, sz, 0, Math.PI * 2);
        ctx.fill();
      } else if (p.shape === 'square') {
        ctx.fillRect(-sz, -sz, sz * 2, sz * 2);
      } else {
        ctx.beginPath();
        ctx.moveTo(0, -sz * 1.4);
        ctx.lineTo(sz * 0.7, sz);
        ctx.lineTo(-sz * 0.7, sz);
        ctx.closePath();
        ctx.fill();
      }
      ctx.restore();
    }
  }

  private drawCallouts(ctx: CanvasRenderingContext2D, tf: Transform): void {
    for (const c of this.callouts) {
      const pos = this.worldToScreen(c.x, c.y, tf);
      const alpha = Math.min(1, (c.life / c.maxLife) * 1.6);
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.font = '900 15px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.lineWidth = 4;
      ctx.strokeStyle = '#0f172a';
      ctx.strokeText(c.text, pos.x, pos.y);
      ctx.fillStyle = c.color;
      ctx.fillText(c.text, pos.x, pos.y);
      ctx.restore();
    }
  }

  private drawSuddenDeathRing(
    ctx: CanvasRenderingContext2D,
    arena: ArenaData,
    zoneRadius: number,
    tf: Transform,
    liveBounds?: [number, number, number, number],
  ): void {
    // The real game shrinks a rectangle (live_bounds); draw that when the frame has it.
    const sd = suddenDeathRect(arena, liveBounds);
    if (sd) {
      const a = this.worldToScreen(sd[0], sd[3], tf);
      const b = this.worldToScreen(sd[2], sd[1], tf);
      const w = Math.max(0, b.x - a.x);
      const h = Math.max(0, b.y - a.y);
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, 0, this.canvas.clientWidth, this.canvas.clientHeight);
      ctx.rect(a.x, a.y, w, h);
      ctx.fillStyle = 'rgba(220, 38, 38, 0.26)';
      ctx.fill('evenodd');
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 3.5;
      ctx.setLineDash([12, 8]);
      ctx.lineDashOffset = -this.animTime * 40;
      ctx.strokeRect(a.x, a.y, w, h);
      ctx.restore();
      return;
    }
    if (liveBounds) return; // bounds present but not shrunk yet
    const halfDiag =
      Math.hypot(arena.bounds.max_x - arena.bounds.min_x, arena.bounds.max_y - arena.bounds.min_y) *
      0.5;
    if (zoneRadius >= halfDiag + 0.5) return;

    const center = this.worldToScreen(0, 0, tf);
    const rPx = Math.max(0, zoneRadius * tf.scale);

    ctx.save();
    // Red danger tint outside the circle using evenodd fill rule
    ctx.beginPath();
    ctx.rect(0, 0, this.canvas.clientWidth, this.canvas.clientHeight);
    ctx.arc(center.x, center.y, rPx, 0, Math.PI * 2, true);
    ctx.fillStyle = 'rgba(220, 38, 38, 0.26)';
    ctx.fill('evenodd');

    // Pulsing glowing crimson ring
    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 3.5;
    ctx.setLineDash([12, 8]);
    ctx.lineDashOffset = -this.animTime * 40;
    ctx.beginPath();
    ctx.arc(center.x, center.y, rPx, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  private drawDebugOverlay(
    ctx: CanvasRenderingContext2D,
    arena: ArenaData,
    frame: FrameSnapshot,
    brokenSet: Set<string>,
    selectedPlayerId: number,
    tf: Transform,
  ): void {
    ctx.save();

    // Solid wall outlines
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 1.5;
    for (const w of arena.solid_walls) {
      this.traceShapePath(ctx, w, tf);
      ctx.stroke();
    }

    // Breakable prop outlines
    ctx.strokeStyle = '#a3e635';
    for (const prop of arena.breakable_props) {
      if (brokenSet.has(prop.id)) continue;
      this.traceShapePath(ctx, prop.shape, tf);
      ctx.stroke();
    }

    // Lethal hazard outlines
    ctx.strokeStyle = '#f43f5e';
    ctx.setLineDash([4, 3]);
    for (const haz of arena.lethal_hazards) {
      this.traceShapePath(ctx, haz.shape, tf);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Player hitboxes, aim vectors, velocity vectors, charge bars
    for (const p of frame.players) {
      if (!p.alive) continue;
      const pos = this.worldToScreen(p.x, p.y, tf);
      const r = 0.5 * tf.scale;

      // Hitbox circle
      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, r, 0, Math.PI * 2);
      ctx.stroke();

      // Facing / aim vector
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(pos.x, pos.y);
      ctx.lineTo(
        pos.x + Math.cos(-p.facing) * tf.scale * 1.1,
        pos.y + Math.sin(-p.facing) * tf.scale * 1.1,
      );
      ctx.stroke();

      // Velocity vector
      if (Math.hypot(p.vx, p.vy) > 0.2) {
        ctx.strokeStyle = '#fde047';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(pos.x, pos.y);
        ctx.lineTo(pos.x + p.vx * tf.scale * 0.16, pos.y - p.vy * tf.scale * 0.16);
        ctx.stroke();
      }

      // Charge bar above hitbox
      if (p.charging || p.charge_level > 0.01) {
        const bw = 34;
        const bh = 5;
        ctx.fillStyle = 'rgba(0,0,0,0.7)';
        ctx.fillRect(pos.x - bw * 0.5, pos.y - r - 10, bw, bh);
        ctx.fillStyle = '#fb923c';
        ctx.fillRect(pos.x - bw * 0.5, pos.y - r - 10, bw * Math.min(1, p.charge_level), bh);
      }
    }

    // Boomerang hitboxes
    ctx.strokeStyle = '#f97316';
    ctx.lineWidth = 1.5;
    for (const b of frame.boomerangs) {
      const pos = this.worldToScreen(b.x, b.y, tf);
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, 0.35 * tf.scale, 0, Math.PI * 2);
      ctx.stroke();
    }

    // 16-ray lidar for selected player
    const target =
      frame.players.find((p) => p.id === selectedPlayerId && p.alive) ??
      frame.players.find((p) => p.alive);
    if (target) {
      const rays = computeLidar16(arena, brokenSet, target.x, target.y);
      this.lastLidar = rays;
      const origin = this.worldToScreen(target.x, target.y, tf);

      for (const ray of rays) {
        const hitWall = this.worldToScreen(
          target.x + ray.dx * ray.wallDist,
          target.y + ray.dy * ray.wallDist,
          tf,
        );
        ctx.strokeStyle = 'rgba(250, 204, 21, 0.42)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(origin.x, origin.y);
        ctx.lineTo(hitWall.x, hitWall.y);
        ctx.stroke();

        ctx.fillStyle = '#facc15';
        ctx.beginPath();
        ctx.arc(hitWall.x, hitWall.y, 3, 0, Math.PI * 2);
        ctx.fill();

        if (ray.hazardDist < ray.maxRange - 1e-3) {
          const hitHaz = this.worldToScreen(
            target.x + ray.dx * ray.hazardDist,
            target.y + ray.dy * ray.hazardDist,
            tf,
          );
          ctx.strokeStyle = 'rgba(244, 63, 94, 0.65)';
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.moveTo(origin.x, origin.y);
          ctx.lineTo(hitHaz.x, hitHaz.y);
          ctx.stroke();

          ctx.fillStyle = '#f43f5e';
          ctx.beginPath();
          ctx.arc(hitHaz.x, hitHaz.y, 3.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    } else {
      this.lastLidar = [];
    }

    ctx.restore();
  }

  private roundRect(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    r: number,
  ): void {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }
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
