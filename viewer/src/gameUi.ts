/**
 * What the game's own screens are drawn with here: its pictures, typeface and wording (scripts/extract/ui.py takes them
 * from the player's own copy of the game; they are never in the repo), its colours and its ways of moving. Without them
 * plain shapes and English stand in. Lengths are in the game's 1920 x 1080 units.
 */
import * as THREE from 'three';
import { fileOf } from './gameCharacter';
import { POWERUP_META } from './types';

// ------------------------------------------------------------------------------------------------ the game's data

interface Sprite { file: string }
export interface UiPack { sprites: Record<string, Sprite>; chars: Record<string, { portrait: Sprite; slam: number }>; text: Record<string, string>; powers?: Record<string, { icon: Sprite; color: Rgb; name: string }>; maps?: Record<string, Sprite> }

const ENGLISH: Record<string, string> = {
  title_ready: 'Ready', title_go: 'Go', title_tiebreaker: 'Tie-breaker', title_firstkillwins: 'First kill wins', ui_bot: 'Bot', ui_player_prefix: 'P',
  ui_rematch: 'Rematch', ui_quit: 'Quit', ui_suffix_wins: 'wins!', ui_title_draw: "It's a draw!",
  ui_paused: 'Paused', ui_resume: 'Resume', ui_quit_match: 'Quit match', ui_restart: 'Restart',
  ui_heading_lobby: 'Choose characters', ui_add_bot: 'Add bot', ui_back: 'Back', ui_fight: 'Fight!', ui_custom_maps: 'Maps', ui_confirm: 'Confirm',
  ui_custom_maps_error_heading: 'No maps selected', ui_custom_maps_error_body: 'You must choose at least one map!',
  ui_label_victorycondition: 'Victory condition', ui_powerups: 'Powerups', ui_on: 'On', ui_off: 'Off', ui_none: 'None', ui_selectedmaps_all: 'All maps',
  alert_doublekill: 'Double kill', alert_triplekill: 'Triple kill', alert_killingspree: 'Killing spree',
};
const AWARDS: Record<string, string> = {
  accuratethrows: 'Good aim', closesecond: 'So close', doublekill: 'Two at once', goodcatch: 'Safe hands', inaccuratethrows: 'Wild throws',
  lastplayerstanding: 'Last one left', leastdisarmed: 'Firm grip', leastunitsmoved: 'Homebody', longestkilldistance: 'Long shot',
  mostbamboozled: 'Most confused', mostblocks: 'Best blocker', mostcontrolledkills: 'Remote control', mostdashes: 'Most dashes',
  mostdashesoverhazards: 'Risky dashes', mostdeaths: 'Most deaths', mostdisarmedbyplayers: 'Butterfingers', mostdiscsstolen: 'Disc thief',
  mostdodges: 'Best dodger', mostefficient: 'No throw wasted', mostexplosivekills: 'Bomb expert', mostexplosivesuicides: 'Own bomb',
  mostfallsuicides: 'Fell the most', mostfirekills: 'Fire starter', mostfiresextinguished: 'Fire fighter', mostflippedswitches: 'Switch flipper',
  mostfrozenkills: 'Ice breaker', mostkills: 'Most kills', mostkillsafterdeath: 'Late revenge', mostkillswhilebamboozled: 'Confused killer',
  mostkillswhiledisarmed: 'Unarmed killer', mostonfire: 'Most on fire', mostorbitalthrows: 'In orbit', mostoutofboundssuicides: 'Out of bounds',
  mostplayersdisarmed: 'Disarmer', mostpowerupscollected: 'Collector', mostpushes: 'Most pushes', mostpushkills: 'Deadly pushes',
  mostsquishdeaths: 'Squashed', mostsquishkills: 'Squasher', mostteleportdeaths: 'Bad teleport', mostteleportkills: 'Teleport kills',
  mostthrowkills: 'Best thrower', mosttimeaiming: 'Slow aimer', mosttimedisguised: 'Best disguise', mosttimeinplants: 'In the bushes',
  mosttimeoutofbounds: 'Rule bender', mosttimeslimed: 'Most slimed', mostunarmed: 'Empty handed', mostunitsmoved: 'Long distance',
  needlessviolence: 'Beats the dead', noaward: 'Took part', nodashes: 'No dashes', nokills: 'No kills', onlymeleekills: 'Only slashes',
  onlythrowkills: 'Only throws', pacifist: 'Peaceful', shortestkilldistance: 'Point blank', swordsmanship: 'Best blade', triplekill: 'Three at once',
};
export let pack: UiPack | null = null;
export const ready = (async () => {
  try {
    const r = await fetch('/visuals/ui/index.json');
    if (!r.ok || !(r.headers.get('content-type') ?? '').includes('json')) return;
    const p = (await r.json()) as UiPack;
    const face = new FontFace('bfu', "url('/visuals/ui/font.dat')");
    document.fonts.add(await face.load());
    await Promise.all([...Object.values(p.sprites), ...Object.values(p.powers ?? {}).map((w) => w.icon), ...Object.values(p.chars).map((c) => c.portrait)].map(async (s) => {
      const i = new Image();
      i.src = `/visuals/ui/${s.file}`;
      await i.decode();
    }));
    pack = p;
  } catch { /* plain shapes */ }
})();
export const say = (key: string): string => pack?.text[key] ?? ENGLISH[key] ?? AWARDS[key.replace('matchaward_', '')] ?? key;

/** What the game shows a power as (AlertBar.powerupColors). */
export function powerLook(kind: string): { color: Rgb; name: string; icon: string | null } {
  const own = pack?.powers?.[kind];
  if (own) return { color: own.color, name: own.name, icon: own.icon.file };
  const m = POWERUP_META[kind];
  return { color: m ? (new THREE.Color(m.color).convertLinearToSRGB().toArray() as Rgb) : [0.8, 0.74, 0], name: m?.label ?? kind.replace(/_/g, ' '), icon: null };
}

export { fileOf };
/** Did this computer's copy of the game have the character? */
export const hasCharacter = (id: string): boolean => !!pack?.chars[fileOf(id)];
/** ui.py exports the pictures of the maps this PC's game may play, and no others. */
export const ownsMap = (id: string): boolean => !!pack?.maps?.[id];
export const slamOf = (id: string): number => pack?.chars[fileOf(id)]?.slam ?? 0.4333;

// ------------------------------------------------------------------------------------------------------- colours

export type Rgb = [number, number, number];
export const clamp = (x: number, a = 0, b = 1): number => Math.min(b, Math.max(a, x));
export const css = (c: readonly number[], a = 1): string => `rgba(${c.slice(0, 3).map((x) => Math.round(clamp(x) * 255)).join(',')},${a})`;
function hsb([r, g, b]: Rgb): Rgb {
  const top = Math.max(r, g, b);
  const d = top - Math.min(r, g, b);
  const h = d === 0 ? 0 : top === r ? ((g - b) / d + 6) % 6 : top === g ? (b - r) / d + 2 : (r - g) / d + 4;
  return [h / 6, top ? d / top : 0, top];
}
function rgb([h, s, b]: Rgb): Rgb {
  const f = (n: number): number => {
    const k = (n + h * 6) % 6;
    return clamp(b - b * clamp(s) * Math.max(0, Math.min(k, 4 - k, 1)));
  };
  return [f(5), f(3), f(1)];
}
export const tint = (c: Rgb, f: (hsb: Rgb) => Rgb): Rgb => rgb(f(hsb(c)));

export const DARK: Rgb = [0.2157, 0.255, 0.294]; // 0.1725, 0.2, 0.2314 as the game's camera shows it
export const PAPER = css([1, 0.9804, 0.9647]);

// ------------------------------------------------------------------------------------------------------- motion

export type Ease = (t: number) => number;
export const outQuad: Ease = (t) => t * (2 - t);
export const outSine: Ease = (t) => Math.sin((t * Math.PI) / 2);
export const outBack: Ease = (t) => 1 + 2.70158 * (t - 1) ** 3 + 1.70158 * (t - 1) ** 2;
export const inBack: Ease = (t) => t * t * (2.70158 * t - 1.70158);
export const inExpo: Ease = (t) => (t <= 0 ? 0 : 2 ** (10 * (t - 1)));
export const inOutExpo: Ease = (t) => (t <= 0 ? 0 : t >= 1 ? 1 : t < 0.5 ? 2 ** (20 * t - 10) / 2 : 1 - 2 ** (10 - 20 * t) / 2);
export const mix = (a: number, b: number, t: number): number => a + (b - a) * t;

/** Plays `f` (0 to 1 -> style) on an element for `s` seconds; it keeps the last value. */
export function play(el: Element, s: number, f: (t: number) => Keyframe, delay = 0): Animation {
  const n = Math.max(2, Math.ceil(s * 60));
  return el.animate(Array.from({ length: n + 1 }, (_, i) => f(i / n)), { duration: s * 1000, delay: delay * 1000, fill: 'both' });
}
export const scaleTo = (el: Element, from: number, to: number, s: number, ease: Ease): Animation => play(el, s, (t) => ({ scale: String(mix(from, to, ease(t))) }));
export const fade = (el: Element, from: number, to: number, s: number): Animation => play(el, s, (t) => ({ opacity: mix(from, to, outQuad(t)) }));

/** DOTween's DOPunchRotation (10 swings a second, full elasticity): degrees at `t` of its duration. */
export function punch(strength: number, s: number): Ease {
  const n = Math.max(2, Math.floor(10 * s));
  const sum = (n + 1) / 2; // each swing takes as long as its number
  const to = Array.from({ length: n }, (_, i) => (i === n - 1 ? 0 : (i % 2 ? -1 : 1) * strength * (1 - i / n)));
  return (t) => {
    let [i, at] = [0, 0];
    while (i < n - 1 && t > at + (i + 1) / n / sum) at += ++i / n / sum;
    const k = clamp((t - at) / ((i + 1) / n / sum));
    return mix(i ? to[i - 1] : 0, to[i], outQuad(k));
  };
}
export const punchBy = (el: Element, degrees: number, s: number): Animation => {
  const f = punch(degrees, s);
  return play(el, s, (t) => ({ rotate: `${-f(t)}deg` }));
};

/** Unity's AnimationCurve: [time, value, slope] at each key. */
export function curve(keys: [number, number, number][]): Ease {
  return (t) => {
    if (t <= keys[0][0]) return keys[0][1];
    for (let i = 1; i < keys.length; i++) {
      const [a, b] = [keys[i - 1], keys[i]];
      if (t > b[0]) continue;
      const d = b[0] - a[0];
      const u = (t - a[0]) / d;
      return (2 * u ** 3 - 3 * u * u + 1) * a[1] + (u ** 3 - 2 * u * u + u) * d * a[2] + (3 * u * u - 2 * u ** 3) * b[1] + (u ** 3 - u * u) * d * b[2];
    }
    return keys[keys.length - 1][1];
  };
}
/** Size over lifetime of the dashes around GO and a new point. */
const DASH_SIZE = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0.954, 0.903, 0.849, 0.794, 0.738, 0.68, 0.621, 0.561, 0.5, 0.438, 0.376, 0.314, 0.251, 0.188, 0.125, 0.062, 0];

// ------------------------------------------------------------------------------------------------------ elements

export function make(cls: string, parent?: Element, text = ''): HTMLDivElement {
  const d = document.createElement('div');
  d.className = cls;
  if (text) d.textContent = text;
  parent?.append(d);
  return d;
}

/** Gives an element one of the game's white shapes in a colour. */
export function shape(el: HTMLElement, name: string, color: string): HTMLElement {
  el.style.background = color;
  const s = pack?.sprites[name];
  if (s) el.style.mask = `url('/visuals/ui/${s.file}') center / 100% 100% no-repeat`;
  else el.style.borderRadius = name === 'ribbon' ? '4px' : '50%';
  return el;
}

/** A plate; the game stretches a picture for it, which comes out as plain round corners. */
export function slab(el: HTMLElement, name: 'button' | 'row', color: string): HTMLElement {
  el.style.background = color;
  el.style.borderRadius = name === 'button' ? '8px' : '6px';
  return el;
}

export function picture(name: string, parent: Element, cls: string, fallback: string): HTMLElement {
  const s = pack?.sprites[name] ?? pack?.chars[name]?.portrait;
  if (!s) return make(`${cls} rs-emoji`, parent, fallback);
  const d = make(cls, parent);
  d.style.background = `url('/visuals/ui/${s.file}') center / contain no-repeat`;
  return d;
}

/** Dashes flying outwards from a point (GoPFX, AddPointPFX). `rx`, `ry`: where they start and how far they get. */
export function dashes(parent: Element, x: number, y: number, n: number, color: string, life: number, damp: number, size: number, rx: [number, number], ry: [number, number], delay = 0): void {
  const slow = -Math.log(1 - damp) * 30 * life;
  for (let i = 0; i < n; i++) {
    const a = (i / n) * 2 * Math.PI;
    const d = make('rs-dash', parent);
    d.style.cssText = `left:${x}px;top:${y}px;width:${size}px;height:${size}px;margin:${-size / 2}px;background:${color}`;
    play(d, life, (t) => {
      const far = (1 - Math.exp(-slow * t)) / (1 - Math.exp(-slow));
      const k = t * (DASH_SIZE.length - 1);
      const s = mix(DASH_SIZE[Math.floor(k)], DASH_SIZE[Math.min(DASH_SIZE.length - 1, Math.floor(k) + 1)], k % 1);
      return {
        transform: `translate(${Math.cos(a) * mix(...rx, far)}px,${-Math.sin(a) * mix(...ry, far)}px) rotate(${-a}rad) scale(${s * (1 + 0.6 * Math.exp(-slow * t))},${s})`,
        opacity: t === 0 && delay ? 0 : 1,
      };
    }, delay).onfinish = () => d.remove();
  }
}

/** TextMeshPro's auto size: the largest up to 72 that fits the box, 18 at least. */
export function fitText(text: string, w: number, h: number): number {
  const g = document.createElement('canvas').getContext('2d')!;
  g.font = `100px ${pack ? 'bfu' : 'system-ui'}`;
  const m = g.measureText(text.toUpperCase()).width / 100;
  return clamp(Math.min(w / m, h / 1.347), pack ? 12 : 10, 72);
}
