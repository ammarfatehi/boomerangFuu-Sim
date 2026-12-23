// npx tsx src/liveClock.check.ts : even motion from uneven arrivals
import { LiveClock } from './liveClock';
import type { FrameSnapshot } from './types';

const TICK = 1000 / 60;
const V = 6; // player diameters a second
const frame = (tick: number): FrameSnapshot =>
  ({ tick, zone_radius: 0, broken_prop_ids: [], events: [], powerups: [], boomerangs: [],
    players: [0, 1].map((id) => ({ id, x: (tick * V) / 60, y: 0, vx: V, vy: 0, facing: 0, alive: true })) }) as unknown as FrameSnapshot;
let seed = 7;
const rnd = (): number => (seed = (seed * 16807) % 2147483647) / 2147483647;

const clock = new LiveClock();
const arrivals = Array.from({ length: 600 }, (_, k) => ({ at: 5000 + k * TICK + (rnd() < 0.3 ? rnd() * 12 : rnd() * 2), k }));
let next = 0;
const steps: number[][] = [[], []];
let prev: number[] | null = null;
let worst = 0;
for (let now = 5000; now < 14000; now += 1000 / 164) {
  while (next < arrivals.length && arrivals[next].at <= now) clock.push(frame(arrivals[next].k), arrivals[next++].at);
  const f = clock.at([0], now);
  if (!f) continue;
  const x = f.players.map((p) => p.x);
  if (prev && now > 6000) for (const i of [0, 1]) steps[i].push((x[i] - prev[i]) / (V / 164));
  if (now > 6000) worst = Math.max(worst, Math.abs(x[0] - ((now - 5000) * V) / 1000));
  prev = x;
}
const spread = (a: number[]): number => Math.sqrt(a.reduce((s, v) => s + (v - 1) ** 2, 0) / a.length);
const [own, other] = steps.map(spread);
console.log(`spread of speed: own ${own.toFixed(3)}, others ${other.toFixed(3)}; own is at most ${worst.toFixed(3)} from where it should be`);
if (own > 0.15 || other > 0.15 || worst > 0.03 || steps[0].some((s) => s < 0)) throw new Error('motion is uneven');

// a portal is a jump, not a slide
const c2 = new LiveClock();
for (let k = 0; k < 40; k++) {
  const f = frame(k);
  if (k >= 30) f.players[1].x += 10;
  c2.push(f, 100 + k * TICK);
}
for (let d = 0; d < 60; d += 3) {
  const x = c2.at([], 100 + 29 * TICK + d)!.players[1].x;
  if (x > 4.5 && x < 12.5) throw new Error(`slid through a portal: ${x}`);
}
console.log('ok');
