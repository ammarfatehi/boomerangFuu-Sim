/**
 * What the game counts during a match (PlayerMetadata.cs) and the awards it gives for it at the end
 * (GameManager.GiveAwardsToPlayers), read off the sim's frames.
 *
 * Left out because a frame does not show them: spins, dashes over hazards, time in plants, extinguished fires, switches
 * and decoys. "Dodges" is worked out from how close a disc came to someone dashing. Awards for slashes ("Swordsmanship")
 * never happen in the game either: it has the counter but nothing adds to it.
 */
import type { FrameSnapshot, PlayerSnapshot, SimEvent } from './types';

const WU = 1.7556; // the game's units per player diameter
const TICK_S = 1 / 60;
const RECENT_KILL_S = 1.2; // Player.recentKillMaxTime

const NONE = {
  MoveDistance: 0, Dashes: 0, Throws: 0, Pushes: 0, TimeAiming: 0, OrbitalThrows: 0, MeleeKills: 0, ThrowKills: 0, ExplosiveKills: 0,
  PushKills: 0, TeleportKills: 0, FireKills: 0, DoubleKills: 0, TripleKills: 0, SquishKills: 0, FrozenKills: 0, ControlledKills: 0,
  LongestKillDistance: 0, KillsAfterDeath: 0, KillsWhileBamboozled: 0, KillsWhileDisarmed: 0, TotalKills: 0, Blocks: 0, Dodges: 0,
  Deaths: 0, TeleportDeaths: 0, SquishDeaths: 0, FallSuicides: 0, ExplosiveSuicides: 0, OutOfBoundsSuicides: 0, TimeOutOfBounds: 0,
  TimeDisguised: 0, LastPlayerStanding: 0, DiscsCaught: 0, PowerupsCollected: 0, DiscsStolen: 0, TimeDisarmed: 0, TimeBamboozled: 0,
  TimeSlimed: 0, TimeOnFire: 0, PlayersDisarmed: 0, DisarmedByPlayers: 0,
};
export type Counts = typeof NONE;
type Count = keyof Counts;

/** award (its name in the game's text list), counter, least it takes, by how much it must beat the next, lowest wins, 0 does not count */
const AWARDS: [string, Count, number, number, boolean?, boolean?][] = [
  ['goodcatch', 'DiscsCaught', 10, 2],
  ['mostunarmed', 'TimeDisarmed', 45, 1],
  ['leastdisarmed', 'TimeDisarmed', 5, 2, true],
  ['mostunitsmoved', 'MoveDistance', 500, 100],
  ['leastunitsmoved', 'MoveDistance', 1000, 100, true],
  ['longestkilldistance', 'LongestKillDistance', 15, 1],
  ['shortestkilldistance', 'LongestKillDistance', 8, 1, true, true],
  ['mostbamboozled', 'TimeBamboozled', 11, 1],
  ['mostcontrolledkills', 'ControlledKills', 1, 1],
  ['mostdashes', 'Dashes', 10, 5],
  ['mostdisarmedbyplayers', 'DisarmedByPlayers', 2, 1],
  ['mostdiscsstolen', 'DiscsStolen', 1, 1],
  ['mostdodges', 'Dodges', 2, 1],
  ['mostexplosivekills', 'ExplosiveKills', 1, 1],
  ['mostexplosivesuicides', 'ExplosiveSuicides', 0, 1],
  ['mostfallsuicides', 'FallSuicides', 2, 1],
  ['mostfirekills', 'FireKills', 0, 1],
  ['mostfrozenkills', 'FrozenKills', 0, 1],
  ['mostkillsafterdeath', 'KillsAfterDeath', 0, 1],
  ['mostkillswhilebamboozled', 'KillsWhileBamboozled', 0, 1],
  ['mostkillswhiledisarmed', 'KillsWhileDisarmed', 0, 1],
  ['mostonfire', 'TimeOnFire', 3, 1],
  ['mostorbitalthrows', 'OrbitalThrows', 0, 1],
  ['mostoutofboundssuicides', 'OutOfBoundsSuicides', 2, 1],
  ['mostplayersdisarmed', 'PlayersDisarmed', 0, 1],
  ['mostpowerupscollected', 'PowerupsCollected', 0, 2],
  ['mostpushes', 'Pushes', 1, 1],
  ['mostpushkills', 'PushKills', 0, 1],
  ['mostsquishdeaths', 'SquishDeaths', 0, 1],
  ['mostsquishkills', 'SquishKills', 0, 1],
  ['mostteleportkills', 'TeleportKills', 0, 1],
  ['mostteleportdeaths', 'TeleportDeaths', 0, 1],
  ['mostthrowkills', 'ThrowKills', 5, 1],
  ['mosttimeaiming', 'TimeAiming', 5, 1],
  ['mosttimedisguised', 'TimeDisguised', 9, 1],
  ['mosttimeoutofbounds', 'TimeOutOfBounds', 9, 1],
  ['mosttimeslimed', 'TimeSlimed', 0, 1],
];
/** Shown before the others. */
const FIRST = new Set([
  'closesecond', 'mostcontrolledkills', 'mostdodges', 'mostexplosivesuicides', 'mostfirekills', 'mostfrozenkills', 'mostkillsafterdeath',
  'mostkillswhiledisarmed', 'mostsquishkills', 'mostteleportdeaths', 'mostteleportkills', 'mosttimedisguised',
]);

export interface FinalScore { points: number[]; suicides: number[]; goal: number; survival: boolean }

export class MatchStats {
  counts: Counts[] = [];
  private rounds = 0;
  private prev: FrameSnapshot | null = null;
  private lastKill: number[] = [];
  private recent: number[] = [];
  private near = new Set<string>();

  constructor(readonly n: number) {
    this.counts = Array.from({ length: n }, () => ({ ...NONE }));
  }

  newRound(): void {
    this.rounds++;
    this.prev = null;
    this.lastKill = Array<number>(this.n).fill(-1e9);
    this.recent = Array<number>(this.n).fill(0);
    this.near.clear();
  }

  /** The round is over; who was left. */
  roundOver(last: number | null): void {
    if (last !== null && this.counts[last]) this.counts[last].LastPlayerStanding++;
  }

  /** One new frame. Tells who has just made their second, third ... kill in quick succession. */
  tick(f: FrameSnapshot): { id: number; kills: number }[] {
    const p = this.prev;
    this.prev = f;
    if (p && f.tick <= p.tick) return [];
    const streaks: { id: number; kills: number }[] = [];
    for (const ev of f.events) this.event(ev, f, p, streaks);
    for (const a of f.players) {
      const c = this.counts[a.id];
      const q = p?.players.find((o) => o.id === a.id);
      if (!c || !q || !a.alive) continue;
      c.MoveDistance += Math.hypot(a.x - q.x, a.y - q.y) * WU;
      const time = (on: unknown, k: Count): void => void (on && (c[k] += TICK_S));
      time(a.is_aiming, 'TimeAiming');
      time(a.boomerangs_held <= 0, 'TimeDisarmed');
      time(a.out_of_bounds, 'TimeOutOfBounds');
      time(a.on_fire, 'TimeOnFire');
      time(a.disguised, 'TimeDisguised');
      time(a.frozen || (a as { slimed?: boolean }).slimed, 'TimeSlimed');
      time(a.powerups.includes('reverse_inputs'), 'TimeBamboozled');
      if (a.boomerangs_held > q.boomerangs_held) this.caught(a, f, p!, c);
      if (a.dashing && f.players.some((o) => o.id !== a.id && o.stunned && !p!.players.find((x) => x.id === o.id)?.stunned && Math.hypot(o.x - a.x, o.y - a.y) < 2.4)) c.Pushes++;
      this.dodged(a, f, c);
    }
    return streaks;
  }

  /** Which disc is gone now that was close by: a flying one of one's own, or one that lay there and was another's. */
  private caught(a: PlayerSnapshot, f: FrameSnapshot, p: FrameSnapshot, c: Counts): void {
    const gone = p.boomerangs.filter((b) => !f.boomerangs.some((o) => o.id === b.id) && Math.hypot(b.x - a.x, b.y - a.y) < 3)
      .sort((x, y) => Math.hypot(x.x - a.x, x.y - a.y) - Math.hypot(y.x - a.x, y.y - a.y))[0];
    if (!gone) return;
    const lay = gone.movement === 'dropped' || gone.state === 'dropped';
    if (gone.owner_id === a.id) c.DiscsCaught += lay ? 0 : 1;
    else if (lay) c.DiscsStolen++;
  }

  private dodged(a: PlayerSnapshot, f: FrameSnapshot, c: Counts): void {
    for (const b of f.boomerangs) {
      const key = `${a.id}:${b.id}`;
      const hits = b.owner_id !== a.id && b.movement !== 'dropped' && b.state !== 'dropped' && Math.hypot(b.x - a.x, b.y - a.y) < 0.75;
      if (hits && !this.near.has(key) && a.dashing) c.Dodges++;
      if (hits) this.near.add(key);
      else this.near.delete(key);
    }
  }

  private event(ev: SimEvent, f: FrameSnapshot, p: FrameSnapshot | null, streaks: { id: number; kills: number }[]): void {
    const by = ev.killer_id === null ? undefined : this.counts[ev.killer_id];
    const of = ev.victim_id === null ? undefined : this.counts[ev.victim_id];
    switch (ev.type) {
      case 'dash': if (by && ev.cause !== 'teleport') by.Dashes++; break;
      case 'throw': if (by) by.Throws++; break;
      case 'orbiter_launch': if (by) by.OrbitalThrows++; break;
      case 'parry': if (by) by.Blocks++; break;
      case 'clash': if (by) by.Blocks++; if (of) of.Blocks++; break;
      case 'disarm': if (by) by.PlayersDisarmed++; if (of) of.DisarmedByPlayers++; break;
      case 'powerup_pickup': if (by ?? of) (by ?? of)!.PowerupsCollected++; break;
      case 'kill': this.kill(ev, f, p, streaks); break;
      default:
    }
  }

  /** Actor.Die, the part of it that counts. */
  private kill(ev: SimEvent, f: FrameSnapshot, p: FrameSnapshot | null, streaks: { id: number; kills: number }[]): void {
    const [k, v] = [ev.killer_id, ev.victim_id ?? -1];
    const of = this.counts[v];
    if (!of) return;
    const own = k === v || k === null;
    const by = own ? undefined : this.counts[k!];
    const fall = ev.cause === 'water' || ev.cause === 'cliff';
    const squished = ev.cause === 'squished' || ev.cause === 'moving_wall';
    const out = ev.cause === 'out_of_bounds' || ev.cause === 'sudden_death';
    if (squished) of.SquishDeaths++;
    if (!own) of.Deaths++;
    else if (fall) of.FallSuicides++;
    else if (out) of.OutOfBoundsSuicides++;
    else if (ev.cause === 'explosion' || ev.cause === 'explosive') of.ExplosiveSuicides++;
    if (!by) return;
    const killer = f.players.find((a) => a.id === k);
    const victim = p?.players.find((a) => a.id === v);
    by.TotalKills++;
    if (fall || out) {
      by.PushKills++;
      if (killer && killer.boomerangs_held <= 0) by.KillsWhileDisarmed++;
    } else if (squished) by.SquishKills++;
    else if (ev.cause === 'explosion' || ev.cause === 'explosive') by.ExplosiveKills++;
    else if (ev.cause === 'teleport') {
      by.TeleportKills++;
      of.TeleportDeaths++;
    } else if (ev.cause === 'fire') by.FireKills++;
    else if (ev.cause === 'slash' || ev.cause === 'dash') by.MeleeKills++;
    else {
      by.ThrowKills++;
      if (killer) by.LongestKillDistance = Math.max(by.LongestKillDistance, Math.hypot(killer.x - ev.x, killer.y - ev.y) * WU);
      const disc = (p ?? f).boomerangs.filter((b) => b.owner_id === k).sort((a, b) => Math.hypot(a.x - ev.x, a.y - ev.y) - Math.hypot(b.x - ev.x, b.y - ev.y))[0];
      if (disc?.movement === 'controlled') by.ControlledKills++;
    }
    if (victim?.frozen) by.FrozenKills++;
    if (killer && !killer.alive) by.KillsAfterDeath++;
    if (killer?.powerups.includes('reverse_inputs')) by.KillsWhileBamboozled++;

    // Player.RecordKill (burning someone does not count)
    if (ev.cause === 'fire') return;
    if ((f.tick - this.lastKill[k!]) * TICK_S > RECENT_KILL_S) this.recent[k!] = 0;
    this.lastKill[k!] = f.tick;
    const kills = ++this.recent[k!];
    if (kills === 2) by.DoubleKills++;
    else if (kills === 3) [by.DoubleKills, by.TripleKills] = [by.DoubleKills - 1, by.TripleKills + 1];
    else if (kills === 4) by.TripleKills--;
    if (kills > 1) streaks.push({ id: k!, kills });
  }

  /** Up to three awards for each player. */
  awards(score: FinalScore, random: () => number = Math.random): string[][] {
    const { n, counts } = this;
    const won: string[][] = counts.map(() => []);
    const total = score.points.map((p, i) => p - score.suicides[i]);
    const give = (name: string, value: number[], least: number, margin = 1, lowest = false, notZero = false): void => {
      let best = -1;
      let mark = least;
      value.forEach((x, i) => {
        // GiveAwardFor: "margin" only counts against someone who has already passed the least it takes
        if (!lowest && x >= mark) [best, mark] = [x > mark + (mark > least ? margin - 1 : 0) ? i : -1, x];
        else if (lowest && x < mark && (!notZero || x !== 0)) [best, mark] = [x < mark - (mark < least ? margin + 1 : 0) ? i : -1, x];
      });
      if (best >= 0) won[best].push(name);
    };
    const kills = counts.map((c) => c.MeleeKills + c.PushKills + c.ThrowKills);
    counts.forEach((c, i) => {
      if (c.TripleKills > 0) won[i].push('triplekill');
      else if (c.DoubleKills > 0) won[i].push('doublekill');
      if (c.Dashes <= 0) won[i].push('nodashes');
      if (kills[i] === 0) won[i].push('nokills');
    });
    if (score.survival && n > 2) give('mostkills', kills.map((k) => k || -1), 0, 7);
    give('lastplayerstanding', counts.map((c) => c.LastPlayerStanding), Math.round(this.rounds / 3));
    for (const [name, count, least, margin, lowest, notZero] of AWARDS) give(name, counts.map((c) => c[count]), least, margin, lowest, notZero);
    give('mostdeaths', counts.map((c) => c.Deaths), this.rounds, 9);
    give('needlessviolence', total, score.goal);
    counts.forEach((c, i) => {
      const hit = c.Throws > 0 ? c.ThrowKills / c.Throws : 0;
      if (hit > 0 && hit < 0.1) won[i].push('inaccuratethrows');
      else if (hit > 0.66) won[i].push('accuratethrows');
    });
    // GiveSpecialAwardFor: the first with the most
    const most = (name: string, value: number[]): void => {
      const top = Math.max(...value);
      if (top > 0) won[value.indexOf(top)].push(name);
    };
    most('onlymeleekills', counts.map((c) => (c.ThrowKills || c.ExplosiveKills || c.PushKills ? 0 : c.MeleeKills)));
    most('mostblocks', counts.map((c) => c.Blocks));
    most('mostefficient', counts.map((c) => (c.Throws > 0 ? Math.floor((c.TotalKills + c.Blocks) / c.Throws) : 0))); // whole numbers, as there
    counts.forEach((c, i) => {
      if (!c.Throws && !c.PushKills && !c.SquishKills) won[i].push('pacifist');
      if (!won[i].length) won[i].push('noaward');
    });
    const second = closeSecond(total);
    if (second >= 0) won[second].push('closesecond');
    return won.map((list) => {
      for (let i = 0; i < list.length; i++) {
        const j = i + Math.floor(random() * (list.length - i));
        [list[i], list[j]] = [list[j], list[i]];
      }
      return [...list.filter((a) => FIRST.has(a)), ...list.filter((a) => !FIRST.has(a))].slice(0, 3);
    });
  }
}

/** GiveCloseSecondAward: alone in second place, one point behind. */
function closeSecond(total: number[]): number {
  if (total.length < 3) return -1;
  let [top, topId, next, nextId, tie] = [0, -1, 0, -1, false];
  total.forEach((x, i) => {
    if (x > top) [nextId, next, top, topId, tie] = [topId, top, x, i, false];
    else if (x === top) tie = true;
    else if (x > next) [next, nextId, tie] = [x, i, false];
    else if (x === next) tie = true;
  });
  return tie || nextId < 0 || top - next >= 2 ? -1 : nextId;
}

/** GiveEveryoneARank: ties share a rank, the next one skips. */
export function ranks(total: number[]): number[] {
  return total.map((x) => 1 + total.filter((y) => y > x).length);
}
