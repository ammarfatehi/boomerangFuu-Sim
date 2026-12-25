// npx tsx src/gameSound.check.ts : sounds are placed as the game's FMOD does, and started when the game starts them
import { placeSound } from './gameSound';
import { SoundCues, gapTo } from './soundCues';
import type { ArenaData, FrameSnapshot } from './types';

const near = (what: string, got: number, want: number, off: number): void => {
  if (!(Math.abs(got - want) <= off)) throw new Error(`${what}: ${got}, should be ${want}`);
};
// a steady event of the game's, played by its FMOD library: level at each distance straight ahead, and left and right
// of an ear 60 units away
for (const [d, level] of [[20, 0.1319], [40, 0.1186], [60, 0.1058], [100, 0.0824], [200, 0.0366], [300, 0.0092]])
  near(`level at ${d}`, placeSound(0, d, d).gain * 0.1428, level, 0.0006);
for (const [deg, l, r] of [[15, 0.0847, 0.1232], [45, 0.039, 0.1443], [90, 0.0043, 0.1495], [135, 0.039, 0.1443], [-30, 0.1362, 0.0617]]) {
  const a = (deg * Math.PI) / 180;
  const x = ((placeSound(60 * Math.sin(a), 60 * Math.cos(a), 60).pan + 1) * Math.PI) / 4;
  near(`left at ${deg}`, Math.hypot(l, r) * Math.cos(x), l, 0.002);
  near(`right at ${deg}`, Math.hypot(l, r) * Math.sin(x), r, 0.002);
}
near('inside a box', gapTo({ type: 'obb', cx: 0, cy: 0, half_w: 2, half_h: 1, angle_rad: Math.PI / 2 }, 0, 1.5), -0.5, 1e-6);

const wall = (cx: number): object => ({ type: 'circle', cx, cy: 0, radius: 0.5 });
const arena = { id: 'bamboo_grove', solid_walls: [wall(5), ...Array.from({ length: 48 }, () => wall(90)), wall(-5)], breakable_props: [] } as unknown as ArenaData;
let heard: string[] = [];
const cues = new SoundCues({ play: (e, c) => void heard.push(c.value === undefined ? e : `${e} ${c.value.toFixed(2)}`), loop: () => {} });
cues.setArena(arena);
const man = { id: 0, x: 0, y: 0, vx: 0, vy: 0, facing: 0, alive: true, dashing: false, slashing: false, slash_timer: 0, boomerangs_held: 0, shield: false, powerups: [] };
const disc = { id: 7, owner_id: 0, x: 4, y: 0, vx: 20, vy: 0, state: 'flying', bounces: 0, aim_power: 0, speed_limit: 25 };
let tick = 100;
const step = (player: object = {}, discs: object[] = [], events: object[] = []): string => {
  heard = [];
  cues.tick({ tick: tick++, players: [{ ...man, ...player }], boomerangs: discs, powerups: [], broken_prop_ids: [], events } as unknown as FrameSnapshot);
  return heard.join(', ');
};
const is = (got: string, want: string): void => {
  if (got !== want) throw new Error(`heard "${got}", should be "${want}"`);
};
is(step({}, [disc]), '');
is(step({}, [{ ...disc, x: 4.4, vx: -18, bounces: 1 }]), 'environment/disc_rico_bamboo 0.80'); // wall 0 of this map is bamboo
is(step({}, [{ ...disc, x: 4, vx: -18, bounces: 1 }]), '');
is(step({}, [{ ...disc, x: 1, bounces: 1 }]), '');
is(step({ boomerangs_held: 1 }), 'combat/catch');
is(step({ boomerangs_held: 1, dashing: true }, [], [{ type: 'dash', cause: null, killer_id: 0, x: 0, y: 0 }]), 'combat/dash');
is(step({ boomerangs_held: 1 }), 'combat/dash_end, combat/footstep 0.00');
is(step({ boomerangs_held: 1 }, [], [{ type: 'kill', cause: 'boomerang', victim_id: 0, killer_id: 1, x: 0, y: 0 }]), 'death/sliced, combat/faceplant');
console.log('sounds ok');
