// npx tsx src/matchStats.check.ts : kill streaks, awards and ranks from a made-up match
import { MatchStats, ranks } from './matchStats';
import type { FrameSnapshot } from './types';

const player = (id: number, x: number, more = {}): object => ({ id, x, y: 0, vx: 0, vy: 0, facing: 0, alive: true, boomerangs_held: 1, powerups: [], ...more });
const frame = (tick: number, events: object[] = []): FrameSnapshot =>
  ({ tick, events, boomerangs: [], powerups: [], players: [0, 1, 2, 3].map((id) => player(id, id === 0 ? tick * 0.1 : id * 5)) }) as unknown as FrameSnapshot;
const kill = (k: number | null, v: number, cause = 'disc'): object => ({ type: 'kill', killer_id: k, victim_id: v, cause, x: v * 5, y: 0 });
let bad = 0;
const is = (what: string, got: unknown, want: unknown): void => {
  const ok = JSON.stringify(got) === JSON.stringify(want);
  if (!ok) bad++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}${ok ? '' : `: ${JSON.stringify(got)}, not ${JSON.stringify(want)}`}`);
};

const s = new MatchStats(4);
s.newRound();
s.tick(frame(0));
is('first kill is no streak', s.tick(frame(1, [{ type: 'throw', killer_id: 0, victim_id: null, x: 0, y: 0 }, kill(0, 1)])), []);
is('second within 1.2 s is a double kill', s.tick(frame(40, [kill(0, 2)])), [{ id: 0, kills: 2 }]);
is('a frame counts once', s.tick(frame(40, [kill(0, 2)])), []);
is('third later than that starts over', s.tick(frame(200, [kill(0, 3)])), []);
s.tick(frame(201, [kill(null, 1, 'water')]));
s.roundOver(0);
is('distance is in game units', Math.round(s.counts[0].MoveDistance), Math.round(20.1 * 1.7556));
is('suicides and deaths are apart', [s.counts[1].Deaths, s.counts[1].FallSuicides], [1, 1]);
const awards = s.awards({ points: [3, 0, 0, 0], suicides: [0, 1, 0, 0], goal: 3, survival: false }, () => 0.5);
is('everyone gets one to three awards', awards.every((a) => a.length >= 1 && a.length <= 3), true);
is('the double kill counts', s.counts[0].DoubleKills, 1);
is('ties share a rank and the next one skips it', ranks([2, 5, 2, 1]), [2, 1, 2, 4]);
if (bad) throw new Error(`${bad} wrong`);
