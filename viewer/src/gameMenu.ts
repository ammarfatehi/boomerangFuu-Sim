/**
 * The menu of the game, over the whole stage: who plays (its lobby), where (its map selection) and by which rules, laid
 * out, coloured and moving as in the decompiled UIMenuLobby, UIMenuMatchSettings, UIMapToggle and UIButtonStyle.
 * What cannot be the game's own (bots to choose from, running statistics) is made of the same parts.
 */
import { SELECTABLE_CHARACTERS, getCharacterDef } from './characterCatalog';
import { loadGameCharacter, type GameCharacter } from './gameCharacter';
import { hatsFor } from './types';
import { type Device, GamepadController, padAt, pads } from './gamepad';
import { clamp, css, fade, fileOf, hasCharacter, make, ownsMap, mix, outBack, outSine, pack, picture, play, ready, say, scaleTo, shape, tint, type Rgb } from './gameUi';
import { showMap } from './mapPicture';
import { ScreenCharacters, type Actor } from './screenCharacters';

export interface BotInfo { name: string; spec: string; source: string; character?: string }
export interface MapInfo { id: string; name: string; pack: string; biome: string }
/** `by`: what a human plays with; one who plays alone may use anything, and this is what they used last. */
export interface Seat { bot: string; char: string; by?: Device }
export interface Setup {
  /** Who plays: "human" or a bot, and as which character. Those who share one are told apart by hats. */
  seats: Seat[];
  maps: string[];
  goal: number;
  survival: boolean;
  powerups: boolean;
}
export interface MenuHost {
  readonly setup: Setup;
  readonly bots: BotInfo[];
  readonly maps: MapInfo[];
  changed(): void;
  fight(): void;
  playReal(): void;
  runStats(): void;
  stop(): void;
  sound(event: string, value?: number): void;
}

export const MAIN_MAPS = ['enclosed', 'rooms', 'maze'];
export const HUMAN = 'human';
const DUMMY = 'bot:still';
const MOST = 6;
const SAME_PRESS_MS = 60;

/** The bots to offer first: each owner's entry ("Name: bot"), whatever is in the submissions, and Mickbot. */
export function firstBots(bots: BotInfo[]): BotInfo[] {
  const first = bots.filter((b) => b.source === 'submissions' || (b.source === 'local' && /^([^:()]+: |mickbot)/i.test(b.name)));
  return first.length ? first : bots.filter((b) => b.source === 'built-in' && b.spec !== DUMMY);
}

/** The character the maker of a bot chose for it (`character` in bots.json or bot.json). */
export function botChar(bots: BotInfo[], spec: string): string | null {
  const c = bots.find((b) => b.spec === spec)?.character;
  return c && SELECTABLE_CHARACTERS.some((x) => x.id === c) ? c : null;
}

type Layer = 'lobby' | 'seat' | 'maps' | 'waiting';
type Item = HTMLElement & { act?: () => void; adjust?: (by: number) => void; delay?: boolean };

export class GameMenu {
  private root = make('rs-stage gm hidden');
  private layers: Record<Layer, HTMLElement>;
  private layer: Layer = 'lobby';
  private at: Item | null = null;
  private busy = false;
  private width = 1920;
  private height = 1080;

  private stage3d = new ScreenCharacters();
  /** By `look`. */
  private chars = new Map<string, { char: GameCharacter | null; since: number }>();
  private colors = new Map<string, Rgb>();
  private pads = new Map<number, { c: GamepadController; confirm: boolean; back: boolean; dir: string; next: number }>();

  private seats: { el: Item; disc: HTMLElement; face: HTMLElement; name: HTMLElement; tag: HTMLElement; x: HTMLElement }[] = [];
  private fightBtn!: Item;
  private mapCard!: Item;
  private rules: (() => void)[] = [];
  private hint!: HTMLElement;
  private band: HTMLElement;
  private seat = 0;
  private seatDisc: HTMLElement | null = null;
  private moreBots = false;
  private tab = 'main';
  private waitText!: HTMLElement;

  constructor(wrap: HTMLElement, private host: MenuHost) {
    wrap.append(this.root);
    const bg = make('rs-fill gm-bg', this.root);
    const layer = (name: string): HTMLElement => make('gm-page', make(`rs-ui gm-layer hidden ${name}`, this.root));
    this.layers = { lobby: layer('lobby'), seat: layer('seat'), maps: layer('maps'), waiting: layer('waiting') };
    this.band = make('rs-ui gm-over hidden', this.root);
    new ResizeObserver(() => this.fit()).observe(this.root);
    window.addEventListener('keydown', this.onKey, true);
    void ready.then(() => {
      if (pack) {
        for (const c of ['a', 'b', 'c', 'd']) shape(make(`gm-corner ${c}`, make('rs-ui', bg)), 'corner', css([0.85, 0.83, 0.81]));
        make('rs-fill gm-shade', bg).style.backgroundImage = `url('/visuals/ui/${pack.sprites.vignette.file}')`;
      }
      this.build();
      this.built = true;
      if (this.shown) this.open();
    });
  }
  private built = false;

  get shown(): boolean {
    return !this.root.classList.contains('hidden');
  }

  private fit(): void {
    const [w, h] = [this.root.clientWidth, this.root.clientHeight];
    if (!w || !h) return;
    const s = Math.min(w / 1920, h / 1080);
    [this.width, this.height] = [w / s, h / s];
    this.root.style.setProperty('--w', `${this.width}px`);
    this.root.style.setProperty('--h', `${this.height}px`);
    this.root.style.setProperty('--s', String(s));
    this.stage3d.resize(w, h);
  }

  // ------------------------------------------------------------------------------------------------- coming and going

  open(layer: Layer = 'lobby'): void {
    this.root.classList.remove('hidden');
    this.fit();
    if (!this.built) return;
    this.refresh();
    this.show(layer);
  }

  close(): void {
    this.root.classList.add('hidden');
    this.busy = false;
  }

  /** While the real game is started, and whatever there is to say about it. */
  waiting(text: string): void {
    this.waitText.textContent = text;
    if (!this.shown || this.layer !== 'waiting') this.open('waiting');
  }

  /** The bots and maps have come, or the setup was changed from outside. */
  refresh(): void {
    if (!this.built) return;
    this.showSeats();
    this.showMapCard();
    for (const f of this.rules) f();
  }

  private show(layer: Layer): void {
    this.layer = layer;
    this.busy = false;
    for (const [k, page] of Object.entries(this.layers)) page.parentElement!.classList.toggle('hidden', k !== layer);
    const page = this.layers[layer];
    if (layer === 'seat') this.buildSeat();
    if (layer === 'maps') this.buildMaps();
    play(page.parentElement!, 0.16, (t) => ({ opacity: mix(0.2, 1, outSine(t)) }));
    play(page, 0.1, (t) => ({ scale: String(mix(0.9, 1, outSine(t))) }));
    if (this.stage3d.canvas) {
      this.stage3d.canvas.classList.toggle('hidden', layer !== 'lobby' && layer !== 'seat');
      fade(this.stage3d.canvas, 0, 1, 0.2);
    }
    this.focus(layer === 'lobby' ? this.back ?? this.fightBtn : page.querySelector<Item>('.gm-f.picked') ?? page.querySelector<Item>('.gm-f'), true);
    this.back = null;
  }
  /** What to return to in the lobby. */
  private back: Item | null = null;

  /** Says why something cannot be done, on the game's red band. */
  error(title: string, text: string): void {
    this.host.sound('ui/nope');
    this.band.replaceChildren();
    this.band.classList.remove('hidden');
    const b = make('gm-band', this.band);
    make('gm-band-title', b, title);
    make('gm-band-text', b, text);
    play(b, 0.15, (t) => ({ scale: `1 ${mix(0.2, 1, outBack(t))}` }));
    window.clearTimeout(this.bandTimer);
    this.bandTimer = window.setTimeout(() => (fade(b, 1, 0, 0.25).onfinish = () => this.band.classList.add('hidden')), 2200);
  }
  private bandTimer = 0;

  // --------------------------------------------------------------------------------------------------- the parts

  private item(tag: 'button' | 'div', cls: string, parent: Element, act: () => void, delay = false): Item {
    const b = document.createElement(tag) as Item;
    b.className = `gm-f ${cls}`;
    b.act = act;
    b.delay = delay;
    b.addEventListener('click', () => this.press(b));
    // only when the mouse has really moved: a page that changes under it chooses nothing
    b.addEventListener('mousemove', (e) => { if ((e.movementX || e.movementY) && this.at !== b && !b.classList.contains('later')) this.focus(b); });
    parent.append(b);
    return b;
  }

  private button(parent: Element, cls: string, text: string, act: () => void, delay = false): Item {
    const b = this.item('button', `gm-btn ${cls}`, parent, act, delay);
    b.textContent = text;
    return b;
  }

  /** UISliderButton: a value between two arrows. */
  private slider(parent: Element, label: string, text: () => string, by: (d: number) => void): void {
    const row = make('gm-row', parent);
    make('gm-label', row, label);
    const change = (d: number): void => {
      by(d);
      show();
      this.host.sound('ui/slider');
      scaleTo(b, 0.94, 1, 0.15, outBack);
      this.host.changed();
    };
    const b = this.item('button', 'gm-btn gm-slide', row, () => change(1));
    b.adjust = change;
    const [left, value, right] = [make('gm-arrow left', b), make('gm-value', b), make('gm-arrow right', b)];
    for (const [el, d] of [[left, -1], [right, 1]] as const) {
      if (pack) shape(el, 'arrow', '#fff');
      else el.textContent = d < 0 ? '‹' : '›';
      el.addEventListener('click', (e) => {
        e.stopPropagation();
        change(d);
      });
    }
    const show = (): void => void (value.textContent = text());
    this.rules.push(show);
  }

  /** UIButtonStyle.OnSelect. */
  private focus(el: Item | null, quiet = false): void {
    if (this.at !== el) this.at?.classList.remove('on');
    this.at = el;
    if (!el) return;
    el.classList.add('on');
    if (quiet) return;
    this.host.sound('ui/select');
    if (el.classList.contains('gm-map')) play(el, 0.16, (t) => ({ scale: String(mix(1.1, 1, outSine(t))) }));
    else if (el.classList.contains('gm-btn')) play(el, 0.2, (t) => ({ scale: `${mix(1.08, 1, outBack(clamp(t / 0.8)))} ${mix(1.14, 1, outSine(t))}` }));
    else scaleTo(el, 1.06, 1, 0.16, outBack);
  }

  private press(el: Item): void {
    if (this.busy || !el.act || el.classList.contains('later')) return;
    if (this.at !== el) this.focus(el, true);
    if (el.delay) {
      this.busy = true;
      this.host.sound(el === this.fightBtn ? 'ui/fight' : el.classList.contains('gm-back') ? 'ui/back' : 'ui/submit');
      scaleTo(el, 0.66, 1, 0.2, outBack);
      window.setTimeout(() => {
        this.busy = false;
        if (this.shown) el.act!();
      }, 90);
    } else el.act();
  }

  // ----------------------------------------------------------------------------------------------------- steering

  private move(dx: number, dy: number): void {
    const items = [...this.layers[this.layer].querySelectorAll<Item>('.gm-f')].filter((e) => e.offsetParent && !e.closest('.hidden') && !e.classList.contains('later'));
    if (!this.at || !items.includes(this.at)) return this.focus(items[0] ?? null);
    if (dx && this.at.adjust) return this.at.adjust(dx);
    const a = this.at.getBoundingClientRect();
    let [best, to]: [number, Item | null] = [Infinity, null];
    /** What lies in the same row or column goes before all that does not. */
    const aside = (p: number, q: number): number => (Math.max(p, q) > 0 ? 2000 + Math.max(p, q) * 3 : 0);
    for (const e of items) {
      if (e === this.at) continue;
      const b = e.getBoundingClientRect();
      // how far on, and how far off the line between the two boxes
      const [on, off] = dx
        ? [(b.left + b.right - a.left - a.right) / 2 * dx, aside(b.top - a.bottom, a.top - b.bottom) + Math.abs(b.top + b.bottom - a.top - a.bottom) * 0.25]
        : [(b.top + b.bottom - a.top - a.bottom) / 2 * dy, aside(b.left - a.right, a.left - b.right) + Math.abs(b.left + b.right - a.left - a.right) * 0.15];
      const beyond = dx ? (dx > 0 ? b.left >= a.right - 4 : b.right <= a.left + 4) : dy > 0 ? b.top >= a.bottom - 4 : b.bottom <= a.top + 4;
      if (beyond && on + off < best) [best, to] = [on + off, e];
    }
    if (!to) return;
    this.focus(to);
    to.scrollIntoView({ block: 'nearest' });
  }

  private goBack(): void {
    if (this.busy || this.layer === 'lobby') return;
    const b = this.layers[this.layer].querySelector<Item>('.gm-back');
    if (b) this.press(b);
  }

  private onKey = (e: KeyboardEvent): void => {
    if (!this.shown || e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target as HTMLElement | null;
    if (t instanceof HTMLInputElement && !['checkbox', 'button', 'radio'].includes(t.type)) return; // a field, or the volume
    const dir = ({ ArrowLeft: [-1, 0], KeyA: [-1, 0], ArrowRight: [1, 0], KeyD: [1, 0], ArrowUp: [0, -1], KeyW: [0, -1], ArrowDown: [0, 1], KeyS: [0, 1] } as Record<string, [number, number]>)[e.code];
    const one = this.alone();
    if (one && one.by !== 'keys' && e.code !== 'Escape') {
      one.by = 'keys';
      this.showWho();
    }
    if (dir) this.move(...dir);
    else if (e.code === 'Enter' || e.code === 'NumpadEnter' || e.code === 'Space') { if (!e.repeat && this.at) this.press(this.at); }
    else if (e.code === 'Escape' || e.code === 'Backspace') { if (!e.repeat) this.goBack(); }
    else return;
    e.preventDefault();
    e.stopImmediatePropagation();
  };

  /** The controllers: those that somebody plays with steer the menu, a press on another one joins. */
  private steer(now: number): void {
    const here = pads();
    const known = here.map((g) => g.index).join();
    if (known !== this.padsWere) {
      this.padsWere = known;
      for (const [i, p] of this.pads) if (!here.some((g) => g.index === i)) {
        p.c.dispose();
        this.pads.delete(i);
      }
      this.showWho();
    }
    for (const { index } of here) {
      const { seats } = this.host.setup;
      const people = seats.filter((s) => s.bot === HUMAN);
      const held = !people.length || people.some((s) => s.by === index);
      let was = this.pads.get(index);
      // the press that made the browser show it is no command from somebody who already plays, but does join
      if (!was) this.pads.set(index, (was = { c: new GamepadController(() => padAt(index)), confirm: held, back: true, dir: '', next: 0 }));
      const p = was.c.poll();
      const [x, y] = [p.stickActive ? p.stickX : p.dpadX, -(p.stickActive ? p.stickY : p.dpadY)];
      const dir = Math.max(Math.abs(x), Math.abs(y)) < 0.5 ? '' : Math.abs(x) > Math.abs(y) ? (x > 0 ? 'r' : 'l') : y > 0 ? 'd' : 'u';
      const pressed = (p.confirmHeld && !was.confirm) || p.restartPressed;
      const { back, next, dir: from } = was;
      Object.assign(was, { dir, confirm: p.confirmHeld, back: p.backHeld });
      const one = this.alone();
      if (!held && dir && one && this.device(one) === 'keys') { // the only one here picks up a controller
        one.by = index;
        this.host.changed();
        this.showWho();
      } else if (!held) {
        if (pressed && !this.joining) this.joining = { index, at: now };
        continue;
      }
      if (pressed || (p.backHeld && !back)) this.heldAt = now;
      if (dir && (dir !== from || now > next)) {
        was.next = now + (dir === from ? 130 : 380);
        this.move(dir === 'r' ? 1 : dir === 'l' ? -1 : 0, dir === 'd' ? 1 : dir === 'u' ? -1 : 0);
      }
      if (p.restartPressed && this.layer === 'lobby') this.press(this.fightBtn);
      else if (pressed && !p.restartPressed && this.at) this.press(this.at);
      if (p.backHeld && !back) this.goBack();
    }
    // Some controllers show up twice (once by themselves, once through a helper program) and press everything twice:
    // whatever presses together with one that plays already is that one.
    if (this.joining && now - this.joining.at > SAME_PRESS_MS) {
      const { index, at } = this.joining;
      this.joining = null;
      if (Math.abs(this.heldAt - at) > SAME_PRESS_MS && padAt(index)) this.join(index);
    }
  }
  private padsWere = '';
  private joining: { index: number; at: number } | null = null;
  private heldAt = -1e9;

  /** Somebody pressed a button on a controller that nobody plays with. */
  private join(index: number): void {
    const { seats } = this.host.setup;
    const one = this.alone();
    let i = seats.findIndex((s) => s.bot === HUMAN && (s === one ? this.device(s) === 'keys' : this.device(s) === null));
    if (i < 0) {
      if (this.layer !== 'lobby') return; // not while somebody is busy with a player or the maps
      if (seats.length < MOST) i = seats.push({ bot: HUMAN, char: this.freeChar() }) - 1;
      else i = seats.map((s) => s.bot !== HUMAN).lastIndexOf(true);
      if (i < 0) return this.error('No place left', 'Six people play already.');
    }
    Object.assign(seats[i], { bot: HUMAN, by: index });
    this.host.sound('ui/join', i);
    this.changed();
    this.showWho();
    this.chars.get(this.look(i))?.char?.wave();
    scaleTo(this.seats[i].el, 0.5, 1, 0.2, outBack);
  }

  /** The one human, if there is only one. */
  private alone(): Seat | null {
    const people = this.host.setup.seats.filter((s) => s.bot === HUMAN);
    return people.length === 1 ? people[0] : null;
  }

  /** What a human plays with as things are; null: a controller that is not there. */
  private device(s: Seat): Device {
    const by = s.by ?? null;
    if (by === 'keys' || (by !== null && padAt(by))) return by;
    return this.alone() ? 'keys' : null;
  }

  /** A character with the hat that goes with it. */
  private look(i: number): string {
    const chars = this.host.setup.seats.map((s) => s.char);
    return `${chars[i]}|${hatsFor(chars)[i] ?? ''}`;
  }

  /** What a bot plays as: what its maker chose, or anything, if possible what nobody else has. */
  private charFor(spec: string): string {
    const own = botChar(this.host.bots, spec);
    if (own) return own;
    const all = SELECTABLE_CHARACTERS.map((c) => c.id);
    const free = (all.some(hasCharacter) ? all.filter(hasCharacter) : all).filter((c) => !this.host.setup.seats.some((s) => s.char === c));
    return free[Math.floor(Math.random() * free.length)];
  }

  private freeChar(): string {
    return SELECTABLE_CHARACTERS.find((c) => !this.host.setup.seats.some((s) => s.char === c.id))!.id;
  }

  /** Someone came, went, or took up another device. */
  private showWho(): void {
    this.showSeats();
    if (this.layer === 'seat') this.refill();
  }
  private since = 0;

  /** Once per picture. */
  update(dt: number, now: number): void {
    if (!this.shown || !this.built) return;
    this.steer(now);
    if (!this.shown || (this.layer !== 'lobby' && this.layer !== 'seat')) return;
    this.since += dt;
    if (this.since < 0.011) return; // 60 to 90 pictures a second are plenty here
    const step = Math.min(0.1, this.since);
    this.since = 0;
    const { seats } = this.host.setup;
    const actors: Actor[] = [];
    const add = (id: string, el: HTMLElement): void => {
      const c = this.chars.get(id);
      if (c?.char) actors.push({ char: c.char, el, size: el.offsetWidth, feet: el.offsetWidth * 0.78, s: mix(0.5, 1, outBack(clamp((now - c.since) / 200))), r: 0 });
    };
    if (this.layer === 'lobby') seats.forEach((_, i) => add(this.look(i), this.seats[i].disc));
    else if (seats[this.seat] && this.seatDisc) add(this.look(this.seat), this.seatDisc);
    for (const c of this.chars.values()) if (c.char) c.char.root.visible = false;
    if (actors.length) this.stage3d.draw(step, this.width, this.height, actors);
    else this.stage3d.clear();
  }

  // ------------------------------------------------------------------------------------------------------ the lobby

  private build(): void {
    const page = this.layers.lobby;
    make('gm-title', page, say('ui_heading_lobby'));
    const row = make('gm-seats', page);
    for (let i = 0; i < MOST; i++) {
      const el = this.item('div', 'gm-seat', row, () => this.pickSeat(i));
      shape(make('gm-ring', el), 'circle', '#f5362a');
      const disc = make('gm-disc', el);
      const face = make('gm-face', el);
      const name = make('gm-name', el);
      const tag = make('gm-kind', el);
      const x = make('gm-x', el, '✕');
      x.title = 'Remove';
      x.addEventListener('click', (e) => {
        e.stopPropagation();
        this.remove(i);
      });
      this.seats.push({ el, disc, face, name, tag, x });
    }
    this.mapCard = this.item('button', 'gm-card', page, () => this.leaveFor('maps', this.mapCard), true);
    const rules = make('gm-rules', page);
    const s = this.host.setup;
    this.slider(rules, 'Points to win', () => String(this.host.setup.goal), (d) => (s.goal = ((s.goal - 1 + d + 20) % 20) + 1));
    this.slider(rules, 'Points for', () => (this.host.setup.survival ? 'Last one alive' : 'Each kill'), () => (s.survival = !s.survival));
    this.slider(rules, say('ui_powerups'), () => say(this.host.setup.powerups ? 'ui_on' : 'ui_off'), () => (s.powerups = !s.powerups));
    this.button(page, 'gm-small left', 'Run stats', () => this.host.runStats(), true).title = 'Play a thousand rounds as fast as possible and count who wins';
    this.fightBtn = this.button(page, 'gm-fight', say('ui_fight'), () => this.host.fight(), true);
    this.button(page, 'gm-small right', 'Play in real game', () => this.host.playReal(), true).title = 'Boomerang Fu itself plays this match (needs the BfuBridge mod)';
    this.hint = make('gm-hint', page);

    const wait = this.layers.waiting;
    make('gm-title', wait, 'Real game');
    this.waitText = make('gm-wait', wait);
    this.button(wait, 'gm-fight', 'Stop', () => this.host.stop(), true);
  }

  private leaveFor(layer: Layer, from: Item): void {
    this.back = from;
    const { back } = this;
    this.show(layer);
    this.back = back;
  }

  private showSeats(): void {
    const { seats } = this.host.setup;
    for (const id of [...this.chars.keys()]) {
      if (seats.some((_, i) => this.look(i) === id)) continue;
      this.chars.get(id)!.char?.dispose();
      this.chars.delete(id);
    }
    this.seats.forEach((v, i) => {
      const s = seats[i];
      v.el.classList.toggle('empty', !s);
      v.el.classList.toggle('later', i > seats.length);
      v.x.classList.toggle('hidden', !s || seats.length <= 1);
      v.name.textContent = s ? this.botName(s.bot).replace(/ \(.*\)$/, '') : '';
      this.tag(v.tag, s ?? null);
      v.face.replaceChildren();
      if (!s) {
        shape(v.disc, pack ? 'dashed' : 'circle', 'var(--dash)');
        make('gm-plus', v.face, i === seats.length ? '+' : '');
        make('gm-join', v.face, i === seats.length ? 'Add' : '');
        return;
      }
      this.wear(v.disc, s.char);
      this.load(this.look(i));
      if (!this.chars.get(this.look(i))?.char) this.stand(v.face, s.char);
    });
    this.showHint();
  }

  /** For characters without a model: their portrait, or a sign. */
  private stand(el: HTMLElement, id: string): void {
    el.replaceChildren();
    picture(fileOf(id), el, 'gm-stand', getCharacterDef(id).emoji);
  }

  private wear(disc: HTMLElement, id: string): void {
    const c = this.colorOf(id);
    shape(disc, 'circle', css(tint(c, ([h, s, b]) => [h, b > 0.85 ? s : Math.min(s, 0.8), Math.max(b, 0.8)])));
  }

  private colorOf(id: string): Rgb {
    const known = this.colors.get(id);
    if (known) return known;
    const hex = getCharacterDef(id).body;
    const c = [1, 3, 5].map((k) => parseInt(hex.slice(k, k + 2), 16) / 255) as Rgb;
    this.colors.set(id, c);
    void loadGameCharacter(id).then((p) => {
      if (!p?.doc.color) return;
      this.colors.set(id, p.doc.color as Rgb);
      if (this.shown) this.showSeats();
    });
    return c;
  }

  private load(id: string): void {
    const [who, hat] = id.split('|');
    if (this.chars.has(id)) return;
    const entry = { char: null as GameCharacter | null, since: performance.now() };
    this.chars.set(id, entry);
    void this.stage3d.load([who], [hat || null]).then(([char]) => {
      if (!char) return;
      if (this.chars.get(id) !== entry) return char.dispose();
      entry.char = char;
      entry.since = performance.now();
      char.feel('content');
      if (!this.stage3d.canvas!.isConnected) {
        this.root.insertBefore(this.stage3d.canvas!, this.band);
        this.fit();
      }
      this.stage3d.canvas!.classList.toggle('hidden', this.layer !== 'lobby' && this.layer !== 'seat');
      this.showSeats();
      if (this.seatDisc && this.look(this.seat) === id) this.seatDisc.nextElementSibling?.replaceChildren();
    });
  }

  private showHint(): void {
    const people = this.host.setup.seats.filter((s) => s.bot === HUMAN).map((s) => this.device(s));
    const plays = people.length > 0;
    const keys = !people.includes('keys')
      ? [['Stick', 'move'], ['A', 'throw'], ['B', 'dash'], ['Y', 'slash'], ['+', 'pause']]
      : [['WASD', 'move'], ['Space', 'throw'], ['Shift', 'dash'], ['E', 'slash'], ['Esc', 'pause']];
    this.hint.replaceChildren();
    if (plays) for (const [k, does] of keys) {
      const p = make('gm-prompt', this.hint);
      make('gm-key', p, k);
      p.append(does);
    }
    if (plays) {
      const p = make('gm-prompt join', this.hint);
      make('gm-key', p, 'A');
      p.append(pads().length > 0 && !(people.length === 1 && people[0] === 'keys') ? 'on another controller joins' : 'on a controller to play with it');
    }
    else this.hint.textContent = 'Click a player to change it, or to play yourself';
  }

  /** What is behind a player: what the human holds, or that it is a bot. */
  private kind(spec: string, by: Device = null): string {
    if (spec !== HUMAN) return say('ui_bot');
    return by === 'keys' ? 'Keyboard' : by === null ? 'No controller' : pads().length > 1 ? `Controller ${by + 1}` : 'Controller';
  }

  private tag(el: HTMLElement, s: Seat | null): void {
    const human = s?.bot === HUMAN;
    const by = human ? this.device(s) : null;
    el.textContent = s ? this.kind(s.bot, by) : '';
    el.classList.toggle('human', human);
    el.classList.toggle('gone', human && by === null);
  }

  private botName(spec: string): string {
    // "Ammar: Ammar" says it twice
    return spec === HUMAN ? 'Human' : (this.host.bots.find((b) => b.spec === spec)?.name ?? spec).replace(/^(.+): \1$/, '$1');
  }

  private pickSeat(i: number): void {
    const { seats } = this.host.setup;
    if (i >= seats.length) {
      if (seats.length >= MOST) return;
      const first = firstBots(this.host.bots);
      const bot = first.find((b) => !seats.some((s) => s.bot === b.spec)) ?? first[0];
      const spec = bot?.spec ?? 'bot:chaser';
      i = seats.length;
      seats.push({ bot: spec, char: this.charFor(spec) });
      this.host.sound('ui/add_bot');
      this.changed();
      const v = this.seats[i];
      scaleTo(v.el, 0.5, 1, 0.2, outBack);
      this.focus(v.el, true);
    } else {
      this.seat = i;
      this.host.sound('ui/submit');
      this.leaveFor('seat', this.seats[i].el);
    }
  }

  private remove(i: number): void {
    const { seats } = this.host.setup;
    if (seats.length <= 1) return;
    seats.splice(i, 1);
    this.host.sound('ui/remove_bot');
    this.changed();
  }

  private changed(): void {
    this.host.changed();
    this.refresh();
  }

  // ------------------------------------------------------------------------------------------------------ one player

  private buildSeat(): void {
    const page = this.layers.seat;
    const { seats } = this.host.setup;
    const me = seats[this.seat];
    page.replaceChildren();
    make('gm-title', page, `Player ${this.seat + 1}`);
    this.seatDisc = make('gm-disc big', page);
    const stand = make('gm-face big', page);
    const name = make('gm-name big', page);
    const kind = make('gm-kind big', page);

    const grid = make('gm-chars', page);
    const cells = SELECTABLE_CHARACTERS.map((c) => {
      const cell = this.item('button', 'gm-char', grid, () => {
        me.char = c.id;
        this.host.sound('ui/join', this.seat);
        this.changed();
        show();
        const m = this.chars.get(this.look(this.seat));
        if (m) m.since = performance.now();
        m?.char?.wave();
        scaleTo(cell, 0.7, 1, 0.2, outBack);
      });
      cell.title = c.name;
      picture(fileOf(c.id), cell, 'gm-portrait', c.emoji);
      return { cell, id: c.id, tag: make('gm-tag', cell) };
    });

    const find = document.createElement('input');
    find.className = 'gm-find';
    find.type = 'search';
    find.placeholder = 'Search bots';
    find.spellcheck = false;
    page.append(find);
    const list = make('gm-bots', page);
    let bots: { b: Item; spec: string; by: Device }[] = [];
    const badge = (b: Element, spec: string): void => {
      const own = botChar(this.host.bots, spec);
      if (spec === HUMAN) return;
      const face = make(own ? 'gm-bot-face' : 'gm-bot-face any', b);
      face.title = own ? getCharacterDef(own).name : 'A random character';
      if (!own) return void (face.textContent = '?');
      face.style.background = css(this.colorOf(own));
      picture(fileOf(own), face, 'gm-stand', getCharacterDef(own).emoji);
    };
    const offer = (spec: string, text: string, by: Device): void => {
      const b = this.button(list, 'gm-bot', '', () => {
        // whoever had this device gets what was here
        const other = spec === HUMAN && seats.find((s) => s !== me && s.bot === HUMAN && this.device(s) === by);
        if (other) Object.assign(other, { bot: me.bot, by: me.bot === HUMAN ? this.device(me) : undefined });
        if (spec !== HUMAN && spec !== me.bot) me.char = this.charFor(spec);
        me.bot = spec;
        me.by = spec === HUMAN ? by : undefined;
        this.host.sound('ui/ready', this.seat);
        this.host.sound('ui/on');
        this.changed();
        show();
        this.chars.get(this.look(this.seat))?.char?.wave();
        scaleTo(b, 0.9, 1, 0.2, outBack);
      });
      badge(b, spec);
      make(text.length > 21 ? 'gm-bot-name long' : 'gm-bot-name', b, text);
      const tag = make('gm-kind', b, this.kind(spec, by));
      tag.classList.toggle('human', spec === HUMAN);
      bots.push({ b, spec, by });
    };
    const first = firstBots(this.host.bots);
    const rest = this.host.bots.filter((b) => !first.includes(b) && b.spec !== DUMMY && b.spec !== 'bot:random');
    if (rest.some((b) => b.spec === me.bot)) this.moreBots = true;
    const fill = (): void => {
      if (this.at && list.contains(this.at)) this.at = null;
      list.replaceChildren();
      list.scrollTop = 0;
      bots = [];
      const words = find.value.toLowerCase().split(/\s+/).filter(Boolean);
      const mine: Device[] = ['keys', ...pads().map((g) => g.index)];
      const all: { spec: string; name: string; by?: Device }[] = [...mine.map((by) => ({ spec: HUMAN, name: 'Human', by })), ...first, { spec: DUMMY, name: 'Practice dummy' }, ...rest];
      if (words.length) {
        const hits = all.filter((b) => words.every((w) => `${b.name} ${this.kind(b.spec, b.by)}`.toLowerCase().includes(w)));
        for (const b of hits) offer(b.spec, this.botName(b.spec), b.by ?? null);
        if (!hits.length) make('gm-nobody', list, 'No bot by that name');
      } else {
        for (const b of all.slice(0, this.moreBots ? undefined : mine.length + first.length + 1)) offer(b.spec, this.botName(b.spec), b.by ?? null);
        if (rest.length && !this.moreBots) this.button(list, 'gm-bot gm-more', `More bots (${rest.length})`, () => {
          this.moreBots = true;
          const at = list.children.length - 1;
          fill();
          this.focus(list.children[at] as Item);
        });
      }
      show();
    };
    find.addEventListener('input', () => fill());
    find.addEventListener('focus', () => this.focus(null));
    find.addEventListener('keydown', (e) => {
      const to = bots[0]?.b;
      if (e.key === 'Escape' && find.value) {
        find.value = '';
        fill();
      } else if (e.key === 'Escape') {
        find.blur();
        this.focus(to ?? null);
      } else if ((e.key === 'Enter' || e.key === 'ArrowDown') && to) {
        find.blur();
        this.focus(to);
        if (e.key === 'Enter') this.press(to);
      } else return;
      e.preventDefault();
    });
    if (seats.length > 1) this.button(page, 'gm-small left', 'Remove', () => {
      this.back = null;
      this.show('lobby');
      this.remove(this.seat);
    }, true);
    this.button(page, 'gm-fight gm-back', 'Done', () => this.show('lobby'), true);

    const show = (): void => {
      this.wear(this.seatDisc!, me.char);
      if (this.chars.get(this.look(this.seat))?.char) stand.replaceChildren();
      else this.stand(stand, me.char);
      name.textContent = this.botName(me.bot);
      this.tag(kind, me);
      for (const { cell, id, tag } of cells) {
        const owners = seats.flatMap((s, i) => (s.char === id ? [i] : []));
        cell.classList.toggle('picked', me.char === id);
        cell.style.setProperty('--own', owners.length ? css(this.colorOf(id)) : '');
        tag.textContent = !owners.length ? '' : owners.length > 2 ? `×${owners.length}` : `P${owners.map((i) => i + 1).join('+')}`;
      }
      for (const { b, spec, by } of bots) b.classList.toggle('picked', spec === me.bot && (spec !== HUMAN || by === this.device(me)));
    };
    this.refill = () => {
      const on = this.at && list.contains(this.at) ? [...list.children].indexOf(this.at) : -1;
      const top = list.scrollTop;
      fill();
      list.scrollTop = top;
      if (on >= 0) this.focus((list.children[on] ?? list.lastElementChild) as Item, true);
    };
    fill();
  }
  private refill: () => void = () => {};

  // --------------------------------------------------------------------------------------------------------- the maps

  private showMapCard(): void {
    const card = this.mapCard;
    const { maps } = this.host.setup;
    card.replaceChildren();
    make('gm-card-title', card, say('ui_custom_maps'));
    make('gm-card-count', card, maps.length === 1 ? '1 map' : `${maps.length} maps`);
    const row = make('gm-thumbs', card);
    const some = maps.slice(0, maps.length > 3 ? 2 : 3);
    for (const id of some) {
      const t = make('gm-thumb', row);
      const m = this.host.maps.find((x) => x.id === id);
      showMap(make('gm-pic', t), id, m?.biome ?? '');
      make('gm-thumb-name', t, m?.name ?? id);
    }
    if (maps.length > some.length) make('gm-thumb more', row, `+${maps.length - some.length}`);
  }

  private tabs(): { key: string; name: string; maps: MapInfo[]; pack: boolean }[] {
    const all = this.host.maps;
    const packs = [...new Set(all.map((m) => m.pack).filter(Boolean))];
    return [
      { key: 'main', name: 'Main 3', maps: MAIN_MAPS.flatMap((id) => all.find((m) => m.id === id) ?? []), pack: false },
      { key: '', name: 'Original', maps: all.filter((m) => !m.pack), pack: false },
      ...packs.map((p) => ({ key: p, name: p.replace(/ DLC$/, ''), maps: all.filter((m) => m.pack === p), pack: true })),
    ];
  }

  private buildMaps(): void {
    const page = this.layers.maps;
    page.replaceChildren();
    make('gm-title', page, say('ui_custom_maps'));
    const s = this.host.setup;
    const tabs = this.tabs();
    const now = tabs.find((t) => t.key === this.tab) ?? tabs[0];
    const bar = make('gm-tabs', page);
    const tabEls = tabs.map((t) => {
      const b = this.button(bar, 'gm-tab', t.name, () => {
        this.tab = t.key;
        this.host.sound('ui/submit');
        this.buildMaps();
        this.focus(this.layers.maps.querySelectorAll<Item>('.gm-tab')[tabs.indexOf(t)], true);
      });
      b.classList.toggle('picked', t === now);
      return { t, n: make('gm-tab-n', b) };
    });
    const tools = make('gm-tools', page);
    const count = make('gm-count', tools);
    const cells: { cell: Item; id: string }[] = [];
    const show = (): void => {
      for (const { cell, id } of cells) cell.classList.toggle('picked', s.maps.includes(id));
      for (const { t, n } of tabEls) {
        const k = t.maps.filter((m) => s.maps.includes(m.id)).length;
        n.textContent = k ? String(k) : '';
        n.classList.toggle('hidden', !k);
      }
      const here = now.maps.filter((m) => s.maps.includes(m.id)).length;
      count.textContent = `${here} of ${now.maps.length} picked${here < s.maps.length ? `, ${s.maps.length} in all` : ''}`;
    };
    const pick = (maps: string[], sound: string): void => {
      s.maps = maps;
      this.host.sound(sound);
      if (maps.length) this.host.changed(); // an empty choice is never kept
      this.showMapCard();
      show();
    };
    const ids = now.maps.map((m) => m.id);
    this.button(tools, 'gm-tool', 'All', () => pick([...new Set([...s.maps, ...ids])], 'ui/on'));
    this.button(tools, 'gm-tool', say('ui_none'), () => pick(s.maps.filter((id) => !ids.includes(id)), 'ui/off'));
    if (now.pack && !now.maps.some((m) => ownsMap(m.id))) make('gm-note', tools, 'Only here: the real game needs this pack');

    const scroll = make('gm-scroll', page);
    const groups = now.key === '' ? [...new Set(now.maps.map((m) => m.biome))] : [null];
    for (const biome of groups) {
      if (biome) make('gm-group', scroll, biome);
      const grid = make('gm-grid', scroll);
      for (const m of now.maps) {
        if (biome && m.biome !== biome) continue;
        const cell = this.item('button', 'gm-map', grid, () => {
          const on = !s.maps.includes(m.id);
          pick(on ? [...s.maps, m.id] : s.maps.filter((x) => x !== m.id), on ? 'ui/on' : 'ui/off');
          scaleTo(cell, 0.7, 1, 0.2, outBack);
        });
        showMap(make('gm-pic', cell), m.id, m.biome);
        const badge = make('gm-badge', cell);
        if (pack) shape(make('gm-tick', badge), 'tick', '#fff');
        else badge.textContent = '✓';
        make('gm-map-name', cell, m.name);
        cells.push({ cell, id: m.id });
      }
    }
    this.button(page, 'gm-fight gm-back', 'Done', () => {
      if (s.maps.length) this.show('lobby');
      else this.error(say('ui_custom_maps_error_heading'), say('ui_custom_maps_error_body'));
    }, true);
    show();
  }
}
