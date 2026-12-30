/**
 * The game's own screens around a round: the wipe opening, players dropping in, READY / GO, the score screen and the
 * one that shows who won. The menu before it is in gameMenu.ts.
 *
 * Times, sizes and curves are those of the decompiled game (GameManager.StartRoundSequence, UICircleWipe, AlertBar,
 * UIMenuRoundTitles, UIMenuRoundEnd, UIScoreRow, UIMenuMatchEnd, UIMatchEndPlayer); lengths are in its 1920 x 1080
 * units. Its pictures, typeface and wording come from scripts/extract/ui.py (the player's own copy of the game, never in
 * the repo); without them plain shapes and English stand in.
 */
import * as THREE from 'three';
import { getCharacterDef } from './characterCatalog';
import { loadGameCharacter, type GameCharacter } from './gameCharacter';
import { clamp, css, curve, DARK, dashes, fade, fileOf, fitText, inBack, inExpo, inOutExpo, make, mix, outBack, outQuad, outSine, pack, PAPER, picture, play, powerLook, punch, punchBy, ready, say, scaleTo, shape, slab, slamOf, tint, type Rgb } from './gameUi';
import { MatchStats, ranks } from './matchStats';
import type { ArenaRenderer3D } from './renderer3d';
import { ScreenCharacters } from './screenCharacters';
import { arrows, Tape } from './tape';
import { hatUrl } from './hatPicture';
import { slotCharacterKey, slotHat, type FrameSnapshot } from './types';

// ---------------------------------------------------------------------------------------------------- the screens

export interface RoundStart {
  round: number;
  frame: FrameSnapshot;
  points: number[];
  suicides: number[];
  score_goal: number;
  survival?: boolean;
  /** Seats that play (all, except in a tie-breaker). */
  seats?: number[];
  shields?: number[];
  leader?: number | null;
  tiebreaker?: boolean;
  humans: number[];
  /** Who plays each seat; shown small beside the game's own labels. */
  names?: string[];
  /** The real game plays the round and this page only shows it: no start sequence, no awards. */
  mirror?: boolean;
}
export interface RoundResult {
  points: number[];
  suicides: number[];
  winner: number | null;
  /** The match was won in the middle of the round. */
  decided?: boolean;
  match_winner?: number | null;
  match_over?: boolean;
}
export type Phase = 'off' | 'starting' | 'intro' | 'playing' | 'over' | 'scores' | 'end';

interface Tag { el: HTMLElement; t0: number; hide: number; power: boolean }
interface Row { el: HTMLElement; pips: HTMLElement[]; box: HTMLElement; crown: HTMLElement; light: Rgb; dark: Rgb }
interface EndCard { el: HTMLElement; char: GameCharacter | null; size: number; pose: (() => { s: number; r: number }) | null }

const WIPE = curve([[0, 0, 0.568], [1, 1, 1.4878]]);
const WIN_WIPE = curve([[0, 0, 9.7559], [0.2495, 0.888, 0], [0.9507, 0.8875, 0], [1, 1, 2.2823]]);
const WIN_WIPE_COLOR = curve([[0, 0, 1.2571], [0.2003, 0.2519, 0], [0.9499, 0.2516, 0], [1, 1, 14.9428]]);

const CLOSE_S = 0.25; // of a wipe the game does not have: it is still in its menu then
const READ_SCORES_S = 1; // the game waits for its Continue button here
const LEFT = Symbol('left the screens');

export class RoundScreens {
  phase: Phase = 'off';
  /** How fast effects run: the moment the match is won nearly stands still. */
  timeScale = 1;
  /** Who is to look pleased on the field. */
  happy: number | null = null;

  private root = make('rs-stage hidden');
  private tagLayer = make('rs-tags', this.root);
  private wipeEl = make('rs-wipe hidden', this.root);
  private ui = make('rs-ui', this.root);
  private title = make('rs-title hidden', this.ui);
  private board = make('rs-screen hidden', this.root);
  private end = make('rs-screen hidden', this.root);
  private width = 1920;
  private height = 1080;
  private scale = 1;

  /** Told when the game is paused or goes on, and asked what else to offer then, the last first: a word and what it does. */
  onHold: (on: boolean) => void = () => {};
  other: () => [key: string, act: () => void][] = () => [];
  private pauseEl = make('rs-screen rs-pause hidden', this.root);
  private pauseBtn = document.createElement('button');
  /** Told when the rest of the round is to go faster: 2 or 4 times, or Infinity to skip to its end; 1 when it is over. */
  onSpeed: (x: number) => void = () => {};
  speed = 1;
  private fastBtn = document.createElement('button');
  private tape = new Tape(this.root, this.tagLayer);
  private heldAt = 0;
  private lost = 0; // time spent paused
  private timers = new Set<{ fn: () => void; due: number; id: number }>();
  private asleep: Animation[] = [];
  private freed: (() => void)[] = [];

  private token = 0;
  private hurry = false;
  private wake: (() => void)[] = [];
  private round: RoundStart | null = null;
  private colors: Rgb[] = [];
  private shown = { points: [] as number[], suicides: [] as number[], total: [] as number[], crowns: new Set<number>() };
  private won = false; // AudioManager.someoneHasWonThisMatch
  private stats = new MatchStats(0);
  private appeared = new Map<number, number>();
  private tags = new Map<number, Tag>();
  private last: FrameSnapshot | null = null;
  private wipe: { t0: number; s: number; open: boolean; focus: number | null; win: Rgb | null } | null = null;
  private slowFrom = 0;
  private shot: HTMLCanvasElement | null = null;
  private shotAt = Infinity;
  private pressed: (() => void) | null = null;
  private cards: EndCard[] = [];
  private stage3d = new ScreenCharacters();
  private fadeReady: () => void = () => {};

  constructor(wrap: HTMLElement, private canvas: HTMLCanvasElement, private renderer: ArenaRenderer3D) {
    wrap.append(this.root);
    this.pauseBtn.className = 'rs-hold hidden';
    this.pauseBtn.title = 'Pause (Esc)';
    this.pauseBtn.setAttribute('aria-label', 'Pause');
    this.pauseBtn.addEventListener('click', () => this.toggle());
    this.fastBtn.className = 'rs-hold rs-fast hidden';
    this.fastBtn.addEventListener('click', () => this.setSpeed(this.speed === 1 ? 2 : this.speed === 2 ? 4 : Infinity));
    this.labelSpeed();
    this.root.append(this.pauseBtn, this.fastBtn);
    new ResizeObserver(() => this.fit()).observe(this.root);
    this.board.addEventListener('click', () => this.press());
    this.end.addEventListener('click', () => void (this.pressed || this.press())); // the match only starts over by its button
  }

  private fit(): void {
    const [w, h] = [this.root.clientWidth, this.root.clientHeight];
    if (!w || !h) return;
    this.scale = Math.min(w / 1920, h / 1080);
    [this.width, this.height] = [w / this.scale, h / this.scale];
    this.root.style.setProperty('--w', `${this.width}px`);
    this.root.style.setProperty('--h', `${this.height}px`);
    this.root.style.setProperty('--s', String(this.scale));
    this.stage3d.resize(w, h);
  }

  /** The score or win screen fills the picture; the field need not be drawn. */
  get covers(): boolean {
    return this.phase === 'scores' || this.phase === 'end';
  }

  /** Who has not dropped in yet, and who sits out a tie-breaker. */
  hidden(): Set<number> | undefined {
    const r = this.round;
    if (!r || this.phase === 'off') return undefined;
    const ids = this.players(r.frame).map((p) => p.id);
    return new Set(ids.filter((id) => (this.phase === 'intro' ? !this.appeared.has(id) : !!r.seats && !r.seats.includes(id))));
  }

  /** The frame as it is to be drawn now. */
  cast(f: FrameSnapshot): FrameSnapshot {
    if (this.phase !== 'intro') return f;
    const now = this.now();
    return { ...f, players: f.players.map((p) => ({ ...p, spawning: now - (this.appeared.get(p.id) ?? -Infinity) < this.slam(p.id) * 1000 })) };
  }

  /** Those who take part: a frame can hold empty seats too. */
  private players(f: FrameSnapshot): FrameSnapshot['players'] {
    return f.players.filter((p) => p.id < this.stats.n);
  }
  private id(seat: number): string {
    return getCharacterDef(slotCharacterKey(seat)).id;
  }
  private slam(seat: number): number {
    return slamOf(this.id(seat)) / Math.min(this.speed, 4);
  }

  // --------------------------------------------------------------------------------------------------- pause

  /** The clock of these screens; it stands still while the game is paused. */
  private now(): number {
    return (this.heldAt || performance.now()) - this.lost;
  }

  /** setTimeout by that clock. Returns how to call it off. */
  private later(fn: () => void, ms: number): () => void {
    const t = { fn, due: this.now() + ms, id: 0 };
    this.timers.add(t);
    if (!this.heldAt) this.arm(t);
    return () => {
      window.clearTimeout(t.id);
      this.timers.delete(t);
    };
  }

  private arm(t: { fn: () => void; due: number; id: number }): void {
    t.id = window.setTimeout(() => {
      this.timers.delete(t);
      t.fn();
    }, Math.max(0, t.due - this.now()));
  }

  get held(): boolean {
    return this.heldAt > 0;
  }

  /** As in the game, while the players drop in and during play; here on the score screen too, as that goes on by itself. */
  get canHold(): boolean {
    return (this.phase === 'intro' || this.phase === 'playing' || this.phase === 'scores') && !this.round?.mirror;
  }

  toggle(): void {
    if (this.held) this.hold(false);
    else if (this.canHold) this.hold(true);
  }

  private setSpeed(x: number): void {
    if (x === this.speed) return;
    this.speed = x;
    this.labelSpeed();
    this.tape.show(x); // at once, however slowly the pictures come
    this.onSpeed(x);
    if (x === Infinity && this.phase === 'intro') { // straight to GO; the server skips the rest
      this.hurry = true;
      for (const w of this.wake.splice(0)) w();
    }
  }

  /** From the first player dropping in to the end of play. */
  private get fastPhase(): boolean {
    return this.phase === 'intro' || this.phase === 'playing';
  }

  /** The button shows what the next press does; how fast it goes now stands in the corner (tape.ts). */
  private labelSpeed(): void {
    const [face, hint] = this.speed === 1 ? [arrows(2), 'Fast forward: 2x'] : this.speed === 2 ? [arrows(3), 'Fast forward: 4x'] : [arrows(2, true), this.speed === 4 ? 'Skip to the scores' : 'Skipping to the scores'];
    this.fastBtn.innerHTML = face;
    this.fastBtn.title = hint;
    this.fastBtn.setAttribute('aria-label', hint);
    this.fastBtn.disabled = this.speed === Infinity;
  }

  /** UIManager.Pause and Unpause. */
  private hold(on: boolean): void {
    if (on === this.held) return;
    this.renderer.still = on;
    this.renderer.sound.music.muffle(on);
    this.canvas.classList.toggle('blurred', on);
    this.root.classList.toggle('held', on);
    this.pauseEl.classList.toggle('hidden', !on);
    if (on) {
      this.heldAt = performance.now();
      for (const t of this.timers) window.clearTimeout(t.id);
      this.asleep = this.root.getAnimations({ subtree: true }).filter((a) => a.playState === 'running' && !this.pauseEl.contains((a.effect as KeyframeEffect).target));
      for (const a of this.asleep) a.pause();
      this.showPause();
      this.renderer.sound.screen('ui/show');
    } else {
      this.lost += performance.now() - this.heldAt;
      this.heldAt = 0;
      for (const t of this.timers) this.arm(t);
      for (const a of this.asleep.splice(0)) a.play();
      for (const f of this.freed.splice(0)) f();
    }
    this.onHold(on);
  }

  /** The pause menu of the game: its title at the top, its choices on the right. */
  private showPause(): void {
    this.pauseEl.replaceChildren();
    make('rs-fill', this.pauseEl).style.background = 'rgba(27,27,27,0.33)';
    const ui = make('rs-ui', this.pauseEl);
    make('rs-pause-title', ui, say('ui_paused'));
    const foot = make('rs-pause-foot', ui);
    for (const [key, act] of this.other()) this.button(foot, key, () => {
      this.hold(false);
      act();
    });
    this.button(foot, 'ui_resume', () => this.hold(false));
    fade(this.pauseEl, 0, 1, 0.15);
  }

  // ------------------------------------------------------------------------------------------------ steering

  /** Waits, unless whoever plays is in a hurry; ends the whole sequence if the screens have been left since. */
  private async wait(s: number, token: number): Promise<void> {
    if (!this.hurry) {
      await new Promise<void>((done) => {
        const cancel = this.later(done, (s * 1000) / Math.min(this.speed, 4));
        this.wake.push(() => {
          cancel();
          done();
        });
      });
      this.wake = [];
    }
    if (token !== this.token) throw LEFT;
  }

  private sound(event: string, value?: number): () => void {
    return this.hurry ? () => {} : this.renderer.sound.screen(event, value);
  }

  /**
   * Enter, a click or a controller button. Presses the button on show or, if `hurry`, skips ahead to it.
   * True if the press was for these screens and not for the fighter.
   */
  press(hurry = true): boolean {
    if (this.held) {
      this.hold(false);
      return true;
    }
    if (this.phase === 'off' || this.phase === 'playing') return false;
    if (this.pressed) this.pressed();
    else if (hurry && this.phase !== 'over') {
      this.hurry = true;
      for (const w of this.wake.splice(0)) w();
    }
    return true;
  }

  /** Takes everything down. `toMenu`: with its music. */
  leave(toMenu = false): void {
    this.token++;
    this.hold(false);
    for (const w of this.wake.splice(0)) w();
    this.phase = 'off';
    this.clear();
    this.wipe = null;
    this.wipeEl.classList.add('hidden');
    this.root.classList.add('hidden');
    this.renderer.sound.quietScreens();
    this.renderer.sound.reset();
    if (toMenu) this.renderer.sound.music.menu();
    else this.renderer.sound.music.stop();
  }

  private clear(): void {
    this.setSpeed(1);
    this.hurry = false;
    this.pressed = null;
    this.timeScale = 1;
    this.slowFrom = 0;
    this.happy = null;
    this.shotAt = Infinity;
    for (const el of [this.title, this.board, this.end]) el.classList.add('hidden');
    this.board.replaceChildren();
    this.tagLayer.replaceChildren();
    this.tags.clear();
    for (const d of this.ui.querySelectorAll('.rs-dash')) d.remove();
    this.emptyEnd();
  }

  private async run(phase: Phase, steps: (token: number) => Promise<void>): Promise<boolean> {
    this.hold(false);
    const token = ++this.token;
    for (const w of this.wake.splice(0)) w();
    this.hurry = false;
    this.phase = phase;
    this.root.classList.remove('hidden');
    try {
      await steps(token);
      return true;
    } catch (e) {
      if (e !== LEFT) throw e;
      return false;
    }
  }

  // ----------------------------------------------------------------------------------------------- round start

  /** Start was pressed: the picture closes at once, and stays closed until the first round is here. */
  close(): void {
    this.token++;
    for (const w of this.wake.splice(0)) w();
    this.clear();
    this.phase = 'starting';
    this.round = null;
    this.root.classList.remove('hidden');
    this.wipe = { t0: this.now(), s: CLOSE_S, open: false, focus: null, win: null };
    this.drawWipe(this.now());
    this.wipeEl.classList.remove('hidden');
    this.shut = this.now() + CLOSE_S * 1000;
  }
  private shut = 0;

  /** Resolves once the picture is closed. */
  async closed(): Promise<void> {
    const left = this.phase === 'starting' ? this.shut - this.now() : 0;
    if (left > 0) await new Promise((done) => window.setTimeout(done, left));
  }

  /** GameManager.StartRoundSequence, up to the moment play starts. False if it was cut short by leaving. */
  begin(r: RoundStart): Promise<boolean> {
    return this.run('intro', async (token) => {
      this.clear();
      this.fit();
      const n = r.points.length;
      if (r.round <= 1 || this.stats.n !== n) {
        this.stats = new MatchStats(n);
        this.shown = { points: [...r.points], suicides: [...r.suicides], total: r.points.map((p, i) => p - r.suicides[i]), crowns: new Set() };
        this.won = false;
        if (!r.mirror) this.renderer.sound.music.match(n < 2); // practice is one long match
      }
      this.stats.newRound();
      this.round = r;
      this.last = r.frame;
      this.shot = null;
      this.appeared.clear();
      this.renderer.sound.quietScreens();
      this.wipe = r.mirror ? null : { t0: Infinity, s: 1, open: true, focus: null, win: null };
      if (this.wipe) this.drawWipe(this.now());
      this.wipeEl.classList.toggle('hidden', !this.wipe);
      if (r.mirror) this.phase = 'playing';
      await ready;
      this.colors = await Promise.all(this.players(r.frame).map(async (p) => {
        const c = getCharacterDef(slotCharacterKey(p.id));
        const own = await loadGameCharacter(c.id);
        return own?.doc.color ?? (new THREE.Color(c.body).convertLinearToSRGB().toArray() as Rgb);
      }));
      if (token !== this.token) throw LEFT;
      if (r.mirror) return;
      do {
        await new Promise((done) => window.setTimeout(done, 20));
        if (token !== this.token) throw LEFT;
      } while (this.renderer.covered);

      this.renderer.openCamera();
      this.wipe = { t0: this.now(), s: 1, open: true, focus: null, win: null };
      await this.wait(0.1, token);
      const seats = this.players(r.frame).map((p) => p.id).filter((id) => !r.seats || r.seats.includes(id));
      if (r.leader != null && seats.includes(r.leader)) seats.unshift(...seats.splice(seats.indexOf(r.leader), 1));
      for (const id of seats) await this.dropIn(id, r, n, token);

      if (r.tiebreaker) {
        this.showTitle('title_tiebreaker', 'other');
        await this.wait(1.5, token);
        this.showTitle('title_firstkillwins', 'other', false);
        await this.wait(1.5, token);
        this.title.classList.add('hidden');
        await this.wait(0.3, token);
      }
      const hush = this.showTitle('title_ready', 'ready');
      await this.wait(1, token);
      hush();
      this.hurry = false;
      this.play(token);
    });
  }

  /** GameManager.SpawnPlayer. */
  private async dropIn(id: number, r: RoundStart, n: number, token: number): Promise<void> {
    const p = r.frame.players.find((q) => q.id === id)!;
    this.appeared.set(id, this.now());
    if (!this.hurry) {
      this.renderer.sound.play('combat/spawnin_whoosh', { x: p.x, y: p.y });
      this.later(() => {
        if (token === this.token && this.phase === 'intro') this.renderer.sound.play('combat/spawnin_land', { x: p.x, y: p.y });
      }, this.slam(id) * 1000);
    }
    await this.wait(n > 4 ? 0.35 : 0.4, token);
    if (id === r.leader) {
      this.happy = id;
      this.later(() => this.happy === id && token === this.token && (this.happy = null), 750);
    }
    if (!r.humans.includes(id)) {
      const icons = p.powerups.length;
      const slow = icons > 0 || !!r.shields?.includes(id);
      this.tag(id, say('ui_bot'), slow ? (n > 4 ? 0.4 : 0.5) : 0.7);
      await this.wait(slow ? (n > 4 ? 0.4 : 0.5) : 0.2, token);
      await this.wait(icons * 0.1, token);
    }
  }

  private showTitle(key: string, sound: string, pop = true): () => void {
    this.title.textContent = say(key);
    this.title.dataset.text = this.title.textContent;
    this.title.classList.remove('hidden');
    if (pop) scaleTo(this.title, 0.5, 1, 0.15, outBack);
    return this.sound(`ui/roundtitle_${sound}`);
  }

  private play(token: number): void {
    this.phase = 'playing';
    this.happy = null;
    for (const p of this.players(this.round!.frame)) this.appeared.set(p.id, 0);
    this.showTitle('title_go', 'go');
    dashes(this.ui, this.width / 2, this.height / 2, 8, PAPER, 0.55, 0.17, 15, [138, 170], [87, 100], 0.15);
    this.later(() => token === this.token && this.title.classList.add('hidden'), 700);
  }

  // ------------------------------------------------------------------------------------------------- the round

  /** Each new frame of the match. */
  frame(f: FrameSnapshot): void {
    if (this.phase === 'intro' && f.tick > 0) this.play(++this.token); // the server would not wait any longer
    if (this.phase !== 'playing') return;
    this.last = f;
    if (this.speed === Infinity) return void this.stats.tick(f);
    const alive = this.players(f).filter((p) => p.alive);
    for (const ev of f.events) {
      if (ev.type !== 'powerup_pickup' || !alive.some((p) => p.id === ev.killer_id)) continue;
      const w = powerLook(ev.cause ?? '');
      const el = this.tag(ev.killer_id!, w.name, 2, w.color);
      if (w.icon) make('rs-tag-icon', el).style.backgroundImage = `url('/visuals/ui/${w.icon}')`;
    }
    for (const s of this.stats.tick(f)) {
      if (!alive.some((p) => p.id === s.id)) continue;
      const token = this.token;
      this.later(() => {
        if (token !== this.token || this.tags.get(s.id)?.power) return; // the name of a power stays
        this.tag(s.id, say(s.kills === 2 ? 'alert_doublekill' : s.kills === 3 ? 'alert_triplekill' : 'alert_killingspree'), 1.5);
        this.sound('ui/show_alert');
        this.sound('ui/doublekill');
      }, 100);
    }
    if (this.shotAt === Infinity && !this.shot && alive.length <= 1 && this.stats.n > 1) this.shotAt = this.now() + 100;
  }

  /** AlertBar: a label that stays above a player. */
  private tag(id: number, text: string, s: number, power?: Rgb): HTMLElement {
    this.tags.get(id)?.el.remove();
    const el = make('rs-tag', this.tagLayer, text);
    if (power) el.style.color = '#fff';
    el.style.background = css(power ?? tint(this.colors[id], ([h, sat]) => [h, Math.min(sat, 0.75), 1]));
    this.tags.set(id, { el, t0: this.now(), hide: this.now() + s * 1000, power: !!power });
    return el;
  }

  /** Once per drawn picture, before it is drawn. */
  update(dt: number): void {
    this.pauseBtn.classList.toggle('hidden', !this.canHold || this.held);
    this.fastBtn.classList.toggle('hidden', !this.fastPhase || !this.canHold || this.held || this.stats.n < 2); // practice has no end to get to
    this.tape.show(this.fastPhase && !this.held ? this.speed : 1);
    if (this.phase === 'off') return;
    const now = this.now();
    if (this.slowFrom) this.timeScale = mix(1, 0.015, outSine(clamp((now - this.slowFrom) / 500)));
    if (this.wipe) this.drawWipe(now);
    for (const [id, t] of this.tags) {
      const p = this.last?.players.find((q) => q.id === id);
      const [a, gone] = [(now - t.t0) / 1000, (now - t.hide) / 1000];
      if (gone > 0.083 || !p) {
        t.el.remove();
        this.tags.delete(id);
        continue;
      }
      const at = this.renderer.toScreen(p.x, p.y, 3);
      const size = gone > 0 ? mix(0.8, 0.7, gone / 0.083) : a < 0.133 ? mix(0.7, 0.82, a / 0.133) : a < 0.217 ? mix(0.82, 0.8, (a - 0.133) / 0.084) : 0.8;
      t.el.style.transform = `translate(${at.x}px,${at.y}px) scale(${(size * this.root.clientHeight) / 1080}) translate(-50%,-87.5px)`; // at the top of a 175 high box around the point
      t.el.style.opacity = String(gone > 0 ? 1 - gone / 0.083 : Math.min(1, a / 0.133));
    }
    if (this.phase === 'end') this.drawCharacters(dt);
  }

  /** Right after the field was drawn: keeps the picture that will lie behind the scores. */
  drawn(): void {
    this.tape.draw(this.canvas, this.now());
    if (this.now() < this.shotAt) return;
    this.shotAt = Infinity;
    const c = document.createElement('canvas');
    const k = Math.min(1, 1600 / this.canvas.width);
    [c.width, c.height] = [Math.round(this.canvas.width * k), Math.round(this.canvas.height * k)];
    c.getContext('2d')!.drawImage(this.canvas, 0, 0, c.width, c.height);
    this.shot = c;
  }

  /** UICircleWipe: a hole in a dark sheet. */
  private drawWipe(now: number): void {
    const w = this.wipe!;
    const t = clamp((now - w.t0) / 1000 / w.s);
    const p = w.open ? 1 - t : t;
    const [W, H] = [this.root.clientWidth, this.root.clientHeight];
    let at = { x: W / 2, y: H / 2 };
    const who = w.focus === null ? undefined : this.last?.players.find((q) => q.id === w.focus);
    if (who) at = this.renderer.toScreen(who.x, who.y, 2);
    const r = Math.max(0, W - W * (w.win ? WIN_WIPE : WIPE)(p));
    const k = w.win ? clamp(WIN_WIPE_COLOR(p)) : 1;
    const a = w.win ? mix(0.25, 1, k) : 1;
    const color = w.win ? css(w.win.map((c) => mix(c, 0.1216, k)), a) : css(DARK);
    // darker towards the corners, like everything the game's camera shows
    const edge = [[0, 0], [0.02, 35], [0.09, 51], [0.16, 69], [0.345, 96], [0.37, 100]].map(([o, s]) => `rgba(0,0,0,${o * a}) ${s}%`);
    this.wipeEl.style.background = `radial-gradient(${edge}), ${color}`;
    this.wipeEl.style.mask = r <= 0 ? '' : `radial-gradient(circle at ${at.x}px ${at.y}px, transparent ${r - 0.5}px, #000 ${r + 0.5}px)`;
    if (w.open && t >= 1) {
      this.wipe = null;
      this.wipeEl.classList.add('hidden');
    }
  }

  // ------------------------------------------------------------------------------------------------- round end

  /** From the end of a round to the press on Continue. False if it was cut short by leaving. */
  async finish(e: RoundResult): Promise<boolean> {
    if (this.held) await new Promise<void>((done) => this.freed.push(done)); // it was on its way when the game was paused
    if (this.phase === 'off') return false;
    return this.run('over', async (token) => {
      this.setSpeed(1);
      this.stats.roundOver(e.winner);
      this.title.classList.add('hidden');
      this.happy = e.winner;
      if (this.stats.n < 2) await this.wait(1, token); // practice stops the moment you die
      const now = this.now();
      if (!this.shot && this.shotAt === Infinity) this.shotAt = now;
      this.renderer.sound.stopWorld(e.decided && e.match_winner != null); // GameManager.DisplayRoundScores
      if (e.decided && e.match_winner != null) {
        this.slowFrom = now;
        await this.wait(0.5, token);
        this.wipe = { t0: this.now(), s: 2, open: false, focus: e.match_winner, win: this.colors[e.match_winner] };
        this.wipeEl.classList.remove('hidden');
        this.sound('ui/circlewipe_victory');
        this.winMatch();
        await this.wait(2, token);
        this.renderer.sound.stopWorld();
      } else {
        this.wipe = { t0: now, s: 0.5, open: false, focus: e.winner, win: null };
        this.wipeEl.classList.remove('hidden');
        await this.wait(0.55, token);
      }
      if (this.stats.n < 2) return; // practice: there is nothing to count
      this.phase = 'scores';
      this.tagLayer.replaceChildren();
      this.tags.clear();
      await this.scores(e, token);
    });
  }

  private winMatch(): void {
    if (!this.won) {
      this.sound('music/sting_victory');
      this.renderer.sound.music.stop(true);
    }
    this.won = true;
  }

  private backdrop(parent: Element): HTMLElement {
    const bg = make('rs-back', parent);
    bg.style.background = css([0.1712, 0.1967, 0.2314]);
    const pic = make('rs-fill', bg);
    if (this.shot) {
      this.shot.className = 'rs-fill';
      pic.append(this.shot);
    }
    pic.style.opacity = '0';
    if (pack) make('rs-fill', bg).style.background = `url('/visuals/ui/${pack.sprites.vignette.file}') center / 100% 100%`;
    return pic;
  }

  private button(parent: Element, key: string, act: () => void): HTMLElement {
    const b = document.createElement('button');
    b.className = 'rs-btn';
    b.textContent = say(key);
    slab(b, 'button', css([0.9608, 0.9412, 0.9255]));
    b.addEventListener('click', (e) => {
      e.stopPropagation();
      act();
    });
    parent.prepend(b);
    return b;
  }

  /** Resolves when the button has been pressed. */
  private async answer(foot: Element, key: string, token: number): Promise<void> {
    this.hurry = false;
    await new Promise<void>((done) => {
      const b = this.button(foot, key, () => this.pressed?.());
      this.pressed = () => {
        this.pressed = null;
        b.classList.add('pressed');
        done();
      };
      this.wake.push(done);
    });
    this.wake = [];
    if (token !== this.token) throw LEFT;
  }

  // Off for now: the next round starts as soon as the points are counted.
  // /** On to the next round by itself: a line like the two beside the trophy closes in on its middle. A press goes on at once. */
  // private async goOn(ui: Element, token: number): Promise<void> {
  //   this.hurry = false;
  //   const bar = make('rs-next', ui);
  //   const cream = [1, 0.9804, 0.9647];
  //   slab(make('rs-fill', bar), 'button', css(cream, 0.2));
  //   const left = slab(make('rs-fill', bar), 'button', css(cream, 0.8));
  //   fade(bar, 0, 1, 0.2);
  //   play(left, READ_SCORES_S, (t) => ({ clipPath: `inset(0 ${50 * t}% round 8px)` }));
  //   this.pressed = () => {
  //     this.pressed = null;
  //     for (const w of this.wake.splice(0)) w();
  //   };
  //   await this.wait(READ_SCORES_S, token);
  //   this.pressed = null;
  // }

  private label(seat: number): string {
    const r = this.round!;
    return r.humans.includes(seat) ? say('ui_player_prefix') + (seat + 1) : say('ui_bot');
  }

  /** UIMenuRoundEnd.ShowScores, UIScoreRow.TallyRow. */
  private async scores(e: RoundResult, token: number): Promise<void> {
    const r = this.round!;
    const { shown } = this;
    const n = e.points.length;
    const board = this.board;
    board.replaceChildren();
    const pic = this.backdrop(board);
    const ui = make('rs-ui', board);
    const list = make('rs-rows', ui);
    const rows: Row[] = [];
    if (!r.tiebreaker) {
      const head = make('rs-head', list);
      for (const side of ['left', 'right']) slab(make(`rs-line ${side}`, head), 'button', css([1, 0.9804, 0.9647], 0.8));
      picture('trophy', head, 'rs-trophy', '🏆');
      for (let i = 0; i < n; i++) rows.push(this.row(list, i, r));
    }
    fade(ui, 0, 1, 0.4);
    board.classList.remove('hidden');
    this.wipe = null;
    this.wipeEl.classList.add('hidden');

    if (rows.length) {
      await this.wait(0.2, token);
      for (let i = 0; i < n; i++) await this.tally(rows, i, e, r, token);
    }
    shown.points = [...e.points];
    shown.suicides = [...e.suicides];
    await this.wait(0.4, token);
    // FadeInReplay: half a second's worth of alpha per second
    play(pic, 1, (t) => ({ opacity: t / 2 }));
    this.fadeReady = () => void play(pic, 0.2, (t) => ({ opacity: mix(0.5, 0.25, t) }));
    await this.wait(0.2, token);
    if (rows.length) {
      const top = Math.max(...shown.total);
      const lead = shown.total.flatMap((x, i) => (top > 0 && x === top ? [i] : []));
      const many = lead.length > n / 2;
      let moved = false;
      for (let i = 0; i < n; i++) {
        const want = lead.includes(i) && !many;
        if (lead.length && want !== shown.crowns.has(i)) {
          this.crown(rows[i], i, want);
          moved = true;
        }
      }
      if (moved) {
        this.sound('ui/crown_move');
        await this.wait(0.6, token);
      }
    }
    // await this.goOn(ui, token); // off for now: on to the next round by itself, after a moment to read the scores
    if (!r.mirror) await this.wait(READ_SCORES_S, token);
    this.hurry = false;
  }

  private row(parent: Element, i: number, r: RoundStart): Row {
    const base = this.colors[i];
    const border = tint(base, ([h, s, b]) => [h, s - 0.1, b - 0.28]);
    const dark = tint(base, ([h, s, b]) => [h, s, b - 0.44]);
    const light = tint(base, ([h, s, b]) => [h, Math.min(b > 0.85 ? s - 0.2 : s, 0.6), Math.max(b, 0.95)]);
    const el = make('rs-row', parent);
    const who = make('rs-who', el);
    shape(make('rs-fill', who), 'disc', css(border));
    const name = make('rs-name', who, this.label(i));
    name.style.fontSize = `${fitText(name.textContent!, 40, 40)}px`;
    const box = slab(make('rs-box', el), 'row', css(border));
    const face = make('rs-face', box);
    face.style.background = css(light);
    picture(fileOf(this.id(i)), face, 'rs-fill', getCharacterDef(slotCharacterKey(i)).emoji);
    if (hatUrl(i)) make('rs-hat', face).style.backgroundImage = `url(${hatUrl(i)})`;
    const crown = picture('crown', face, 'rs-crown', '👑');
    crown.classList.toggle('hidden', !this.shown.crowns.has(i));
    const row: Row = { el, box, crown, light, dark, pips: [] };
    for (let k = 0; k < r.score_goal; k++) this.pip(row, k < this.shown.total[i]);
    if (r.names?.[i]) make('rs-note', el, r.names[i]);
    return row;
  }

  private pip(row: Row, on: boolean): HTMLElement {
    const p = shape(make('rs-pip', row.box), 'disc', css(on ? row.light : row.dark));
    p.style.scale = on ? '1.3' : '1';
    row.pips.push(p);
    return p;
  }

  private crown(row: Row, i: number, on: boolean): void {
    if (on) this.shown.crowns.add(i);
    else this.shown.crowns.delete(i);
    row.crown.classList.remove('hidden');
    if (on) scaleTo(row.crown, 0.3, 1, 0.2, outSine);
    else scaleTo(row.crown, 1, 0.3, 0.2, inBack).onfinish = () => row.crown.classList.add('hidden');
  }

  private async tally(rows: Row[], i: number, e: RoundResult, r: RoundStart, token: number): Promise<void> {
    const { shown } = this;
    const row = rows[i];
    while (shown.points[i] < e.points[i]) {
      await this.wait(0.4, token);
      shown.points[i]++;
      const k = shown.total[i]++;
      punchBy(row.el, mix(0.5, 1.5, Math.random()), 0.35);
      const pip = row.pips[k] ?? this.pip(row, false);
      pip.style.background = css(row.light);
      scaleTo(pip, 0.5, 1.3, 0.3, outBack);
      this.sound('ui/add_point', i);
      dashes(row.box, pip.offsetLeft + 15, pip.offsetTop + 15, 6, css(row.light), 0.45, 0.21, 17, [10, 42], [10, 42]);
      if (e.match_winner === i && shown.total[i] >= r.score_goal) {
        rows.forEach((o, j) => {
          if (j === i) return;
          o.el.style.opacity = '0.5';
          scaleTo(o.el, 1, 0.9, 0.2, outQuad);
          if (shown.crowns.has(j)) this.crown(o, j, false);
        });
        this.crown(row, i, true);
        this.winMatch();
        this.sound('ui/winning_point');
      }
    }
    if (r.survival || shown.suicides[i] >= e.suicides[i]) return;
    await this.wait(0.4, token);
    while (shown.suicides[i] < e.suicides[i]) {
      shown.suicides[i]++;
      if (shown.total[i] <= 0) continue;
      await this.wait(0.4, token);
      const pip = row.pips[--shown.total[i]];
      shape(pip, 'skull', css([1, 1, 1]));
      pip.style.aspectRatio = pack ? '512 / 464' : '1';
      play(pip, 0.5, (t) => ({ scale: String(mix(2.25, 1.5, inExpo(t))) }));
      play(pip, 0.66, (t) => ({ background: css(row.dark.map((c) => mix(1, c, inExpo(t)))) }));
      this.sound('ui/remove_point');
    }
  }

  // ------------------------------------------------------------------------------------------------- match end

  /** UIMenuMatchEnd. Resolves true on Rematch, false when left. */
  matchEnd(e: RoundResult, quit?: () => void): Promise<boolean> {
    return this.run('end', async (token) => {
      const r = this.round!;
      const n = e.points.length;
      const total = e.points.map((p, i) => p - e.suicides[i]);
      const winner = e.match_winner ?? null;
      const rank = ranks(total);
      const awards = r.mirror ? e.points.map(() => []) : this.stats.awards({ points: e.points, suicides: e.suicides, goal: r.score_goal, survival: !!r.survival });
      this.fadeReady();
      const end = this.end;
      this.emptyEnd();
      end.append(...this.board.querySelectorAll('.rs-back')); // the same picture stays
      this.board.classList.add('hidden');
      this.board.replaceChildren();
      const ui = make('rs-ui', end);
      end.classList.remove('hidden');
      const top = make('rs-end-title', ui);
      const list = make('rs-cards', ui);
      const foot = make('rs-foot end', ui);
      const size = Math.min(260, (1820 - 30 * (n - 1)) / n - 40);
      const made = this.prepare(n, size, end);

      await this.wait(0.1, token);
      this.sound('ui/matchend_victory');
      top.textContent = winner === null ? say('ui_title_draw') : `${this.charName(winner)} ${say('ui_suffix_wins')}`;
      top.style.color = winner === null ? '#fff' : css(tint(this.colors[winner], ([h, s, b]) => (b > 0.85 ? [h, s - 0.1, b] : [h, Math.min(s, 0.9), Math.max(b, 0.925)])));
      const drop = this.height / 2 - 100;
      top.style.translate = `0 ${drop}px`;
      scaleTo(top, 0.25, 1, 0.33, outBack);
      punchBy(top, mix(1, 3, Math.random()), 0.33);
      await this.wait(0.3, token);
      this.shake(ui, 30, 0.25);
      await this.wait(0.7, token);
      this.sound('ui/matchend_victory_whoosh');
      play(top, 0.5, (t) => ({ translate: `0 ${drop * (1 - inOutExpo(t))}px` }));
      await this.wait(0.35, token);
      if (!r.mirror) this.renderer.sound.music.victory();
      await made;
      if (token !== this.token) throw LEFT;

      const cards = Array.from({ length: n }, (_, i) => this.card(list, i, size, rank[i], r));
      for (let i = 0; i < n; i++) await this.showPlayer(cards[i], i, i === winner, awards[i], ui, token);
      await this.wait(0.2, token);
      await this.wait(0.6, token);
      if (quit) this.button(foot, 'ui_quit', quit);
      await this.wait(0.2, token);
      await this.answer(foot, 'ui_rematch', token); // a finished match stays on show
    });
  }

  private charName(seat: number): string {
    const c = getCharacterDef(slotCharacterKey(seat));
    const key = c.id === 'ice_cream' ? 'icecream' : fileOf(c.id);
    return pack?.text[`character_${key}`] ?? c.name;
  }

  /** UIManager.CameraShake: between random points, fading out. */
  private shake(el: Element, by: number, s: number): void {
    const above = this.stage3d.canvas;
    const n = Math.max(2, Math.round(s * 10));
    const to = Array.from({ length: n }, (_, i) => (i === n - 1 ? 0 : (Math.random() * 2 - 1) * by * (1 - i / n)));
    const at = (t: number): number => {
      const i = Math.min(n - 1, Math.floor(t * n));
      return mix(i ? to[i - 1] : 0, to[i], (1 - Math.cos((t * n - i) * Math.PI)) / 2);
    };
    play(el, s, (t) => ({ translate: `0 ${at(t)}px` }));
    if (above?.isConnected) play(above, s, (t) => ({ translate: `0 ${at(t) * this.scale}px` }));
  }

  private card(parent: Element, i: number, size: number, rank: number, r: RoundStart): HTMLElement {
    const base = this.colors[i];
    const light = tint(base, ([h, s, b]) => (b > 0.85 ? [h, s - 0.1, b] : b < 0.75 ? [h, Math.min(s, 0.8), 0.95] : [h, s, b]));
    const el = make('rs-card', parent);
    el.style.setProperty('--light', css(light));
    el.style.width = `${size + 40}px`;
    el.style.opacity = '0'; // until its turn
    const slot = make('rs-slot', el);
    const circle = make('rs-circle', slot);
    circle.style.width = circle.style.height = `${size}px`;
    shape(make('rs-fill', circle), 'circle', css(light, 0.5));
    if (rank === 1) picture('crown', circle, 'rs-end-crown', '👑');
    else {
      const mark = make('rs-rank', circle);
      shape(make('rs-fill', mark), 'ribbon', css(light));
      make('rs-rank-n', mark, String(rank));
    }
    if (r.names?.[i]) make('rs-end-note', circle, r.names[i]);
    if (!this.cards[i]?.char) make('rs-fill rs-emoji', circle, getCharacterDef(slotCharacterKey(i)).emoji);
    this.cards[i].el = el;
    return el;
  }

  /** UIMatchEndPlayer.ShowAwards. */
  private async showPlayer(el: HTMLElement, i: number, winner: boolean, awards: string[], ui: Element, token: number): Promise<void> {
    const { char } = this.cards[i];
    this.sound('ui/matchend_show_player');
    const [t0, turn] = [this.now(), punch(mix(2, 4, Math.random()), 0.35)];
    let big = 0;
    // the character moves with its card, which the browser moves by itself
    this.cards[i].pose = () => {
      const t = (this.now() - t0) / 1000;
      const s = big ? mix(1.1, 1, outQuad(clamp((this.now() - big) / 160))) : mix(0.5, 1, outBack(clamp(t / 0.2)));
      return { s, r: turn(clamp(t / 0.35)) };
    };
    char?.feel(winner ? 'content' : 'sad');
    scaleTo(el, 0.5, 1, 0.2, outBack);
    play(el, 0.35, (t) => ({ rotate: `${-turn(t)}deg` }));
    fade(el, 0, 1, 0.15);
    this.shake(ui, 10, 0.15);
    await this.wait(0.2, token);
    if (winner) {
      await this.wait(0.2, token);
      this.sound('ui/matchend_show_winner');
      big = this.now();
      scaleTo(el, 1.1, 1, 0.16, outQuad);
      slab(el, 'row', css(tint(this.colors[i], ([h, s, b]) => [h, s - 0.1, b - 0.28])));
      char?.feel('happy', true);
    }
    for (const a of awards) {
      await this.wait(0.2, token);
      const tile = slab(make('rs-award', el, say(`matchaward_${a}`)), 'row', el.style.getPropertyValue('--light'));
      scaleTo(tile, 0.5, 1, 0.2, outBack);
      punchBy(tile, mix(2, 4, Math.random()), 0.35);
      this.sound(`ui/matchend_show_award_${winner ? 'winner' : 'loser'}`);
    }
    await this.wait(0.2, token);
  }

  // ------------------------------------------------------------------------------ the characters on that screen

  private emptyEnd(): void {
    for (const c of this.cards) c.char?.dispose();
    this.cards = [];
    this.stage3d.canvas?.remove();
    this.end.replaceChildren();
  }

  /** Models of their own, drawn over the page without the field. */
  private async prepare(n: number, size: number, parent: Element): Promise<void> {
    this.cards = Array.from({ length: n }, () => ({ el: this.end, char: null, size, pose: null }));
    const cards = this.cards;
    const chars = await this.stage3d.load(cards.map((_, i) => this.id(i)), cards.map((_, i) => slotHat(i)));
    if (cards !== this.cards) for (const c of chars) c?.dispose();
    else if (chars.some(Boolean)) {
      chars.forEach((c, i) => (cards[i].char = c));
      this.stage3d.resize(this.root.clientWidth, this.root.clientHeight);
      parent.append(this.stage3d.canvas!);
    }
  }

  private drawCharacters(dt: number): void {
    this.stage3d.draw(dt, this.width, this.height, this.cards.flatMap(({ char, el, size, pose }) => (char && pose ? [{ char, el, size, feet: 20 + 0.75 * size, ...pose() }] : [])));
  }
}
