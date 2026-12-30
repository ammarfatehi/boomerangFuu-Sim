import type { FrameSnapshot, PlayerSnapshot } from './types';

/**
 * Turns the server's 60 updates a second, which arrive unevenly, into even motion at any frame rate.
 *
 * The clock learns which moment an update belongs to from the earliest arrivals (the ones nothing held up). Others are
 * drawn a little in the past, blended between two updates. Your own fighter is drawn at the present, carried on from
 * the newest update at the speed it has there, so smoothing it costs no reaction time.
 */
const TICK = 1000 / 60;
const WINDOW = 30; // arrivals the clock looks back on
const JUMP = 3; // player diameters in one update: a portal or a respawn, not a movement

export class LiveClock {
  private frames: FrameSnapshot[] = [];
  private lags: number[] = [];
  private off: number | null = null;
  private delay = TICK;
  private tick = TICK; // how long one lasts now

  /** The match runs this many times as fast. */
  set speed(x: number) {
    this.tick = TICK / x;
    this.reset();
  }

  reset(): void {
    this.frames = [];
    this.lags = [];
    this.off = null;
    this.delay = this.tick;
  }

  push(frame: FrameSnapshot, now = performance.now()): void {
    const last = this.frames[this.frames.length - 1];
    if (last && (frame.tick <= last.tick || frame.tick > last.tick + 60)) this.reset();
    this.frames.push(frame);
    if (this.frames.length > (8 * TICK) / this.tick) this.frames.shift();
    const lag = now - frame.tick * this.tick;
    this.lags.push(lag);
    if (this.lags.length > WINDOW) this.lags.shift();
    const sorted = [...this.lags].sort((a, b) => a - b);
    this.off = this.off === null ? lag : this.off + (sorted[0] - this.off) * 0.04;
    // one update to blend over, and as much again as most of them come late
    const late = Math.min(14, sorted[Math.floor(sorted.length * 0.85)] - sorted[0]);
    this.delay += (this.tick + late - this.delay) * 0.05;
  }

  /** What to draw now. `own`: the players to show at the present, because somebody here steers them. */
  at(own: number[], now = performance.now()): FrameSnapshot | null {
    const n = this.frames.length;
    if (!n || this.off === null) return null;
    const newest = this.frames[n - 1];
    const present = (now - this.off) / this.tick;
    const then = present - this.delay / this.tick;
    let i = n - 1;
    while (i > 0 && this.frames[i - 1].tick >= then) i--;
    const b = this.frames[i];
    const a = this.frames[Math.max(0, i - 1)];
    const t = b.tick > a.tick ? Math.min(1, Math.max(0, (then - a.tick) / (b.tick - a.tick))) : 1;
    const drawn = blendFrames(a, b, t, newest);
    const ahead = Math.min(1.75, Math.max(0, present - newest.tick)) / 60;
    if (own.length) drawn.players = drawn.players.map((p, k) => (own.includes(p.id) ? carryOn(newest.players[k], ahead) : p));
    return drawn;
  }
}

function carryOn(p: PlayerSnapshot, s: number): PlayerSnapshot {
  return p.alive && !p.falling && !p.spawning ? { ...p, x: p.x + p.vx * s, y: p.y + p.vy * s } : p;
}

export function lerpAngle(a: number, b: number, t: number): number {
  let d = b - a;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return a + d * t;
}

/**
 * Places everything that moves between frame a and frame b. All else (state flags, events) comes from `base`, so what
 * the picture says about the match is never late. Large jumps are not blended.
 */
export function blendFrames(a: FrameSnapshot, b: FrameSnapshot, t: number, base = b): FrameSnapshot {
  const place = <T extends { x: number; y: number }>(now: T, p?: T, q?: T): T => {
    if (!q) return now;
    if (!p || Math.hypot(p.x - q.x, p.y - q.y) > JUMP || Math.hypot(now.x - q.x, now.y - q.y) > JUMP) return now;
    return { ...now, x: p.x + (q.x - p.x) * t, y: p.y + (q.y - p.y) * t };
  };
  const byId = <T extends { id: number }>(list: T[]): Map<number, T> => new Map(list.map((e) => [e.id, e]));
  const [pa, pb, ra, rb] = [byId(a.players), byId(b.players), byId(a.boomerangs), byId(b.boomerangs)];
  const turned = <T extends { x: number; y: number; angle: number }>(l?: T[], p?: T[], q?: T[]): T[] | undefined =>
    l?.map((e, i) => {
      const [u, v] = [p?.[i], q?.[i]];
      return u && v ? { ...place(e, u, v), angle: lerpAngle(u.angle, v.angle, t) } : e;
    });
  return {
    ...base,
    players: base.players.map((p) => {
      const [u, v] = [pa.get(p.id), pb.get(p.id)];
      const m = place(p, u, v);
      return m === p || !u || !v ? p : { ...m, facing: lerpAngle(u.facing, v.facing, t) };
    }),
    boomerangs: base.boomerangs.map((r) => place(r, ra.get(r.id), rb.get(r.id))),
    moving_walls: base.moving_walls?.map((w, i) => place(w, a.moving_walls?.[i], b.moving_walls?.[i])),
    rotators: turned(base.rotators, a.rotators, b.rotators),
    path_movers: turned(base.path_movers, a.path_movers, b.path_movers),
    turntables: base.turntables?.map((d, i) => (a.turntables && b.turntables ? a.turntables[i] + (b.turntables[i] - a.turntables[i]) * t : d)),
    moving_floors: turned(base.moving_floors, a.moving_floors, b.moving_floors),
  };
}
