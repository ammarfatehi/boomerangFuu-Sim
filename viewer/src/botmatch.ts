// Bot Match tab: its menu (gameMenu.ts) picks 1-6 players, maps and rules, then
//  - Fight: a first-to-N FFA streamed from the sim, with the real game's start, score and win screens
//    (roundScreens.ts, docs/real_game_match_flow.md). You can be one of the players, or practise alone.
//  - Play in real game: the same, but the Steam game (BfuBridge) plays it; the viewer mirrors it.
//  - Run stats: many fast sim rounds on every CPU core, with a win/placement distribution.
import type { ArenaData, FrameSnapshot } from './types';
import { drawHats, hatImg } from './hatPicture';
import { getCharacter, setSlotCharacters, slotHat } from './types';
import { SELECTABLE_CHARACTERS } from './characterCatalog';
import { botChar, firstBots, GameMenu, HUMAN, MAIN_MAPS, type BotInfo, type MapInfo, type Setup } from './gameMenu';
import { type Device, padAt } from './gamepad';
import { ownsMap } from './gameUi';
import { Humans } from './humanInput';
import type { RoundResult, RoundScreens } from './roundScreens';

export interface BotMatchHost {
  onRoundInit(arena: ArenaData, frame: FrameSnapshot): void;
  onFrame(frame: FrameSnapshot): void;
  /** A map to look at before the match starts. */
  onPreview(frame: FrameSnapshot): void;
  toast(msg: string, ms?: number): void;
  /** Play begins: frames come from here on. */
  onGo(): void;
  sound(event: string, value?: number): void;
  screens: RoundScreens;
}

// Dark-mode categorical slots 1-6 of the validated default palette (dataviz skill), checked against
// --panel #1b222e: lightness band, chroma, CVD and contrast all pass. Charts only; the scoreboard
// uses character colours like the real game.
const SERIES = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23'];
// Ordinal blue ramp for placements (1st = lightest = most prominent on the dark surface).
const PLACE_RAMP = ['#84b9f3', '#519ced', '#338ced', '#257de0', '#1b64be', '#1757ac'];

const esc = (s: string): string => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);

const GAME_CHAR_IDS: Record<string, string> = {
  paddlepop: 'ice_cream', chips: 'fries', bubbletea: 'boba_tea', jelly: 'jello',
  saltandpepper: 'salt_and_pepper', hotsauce: 'hot_sauce',
};

/** The game's CharacterType name (e.g. "PaddlePop") -> viewer catalog id. */
function gameCharToId(name: string): string {
  const k = name.toLowerCase().replace(/[^a-z0-9]/g, '');
  return GAME_CHAR_IDS[k] ?? SELECTABLE_CHARACTERS.find((c) => c.id.replace(/_/g, '') === k)?.id ?? k;
}

const STORE = 'bfu.botmatch';

export class BotMatchController {
  arena: ArenaData | null = null;
  frame: FrameSnapshot | null = null;
  /** The players that people at this screen steer. */
  readonly humans = new Humans(
    (msg) => { if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(msg)); },
    (start) => { if (!this.host.screens.press(start) && start) this.host.screens.toggle(); },
    (seat) => {
      if (this.host.screens.canHold && !this.host.screens.held) this.host.screens.toggle();
      this.host.toast(`Player ${seat + 1}: the controller is gone. Turn it on, or press a button on another one`, 6000);
    },
  );

  readonly setup: Setup = { seats: [{ bot: HUMAN, char: 'avocado' }, { bot: '', char: 'coffee' }], maps: [...MAIN_MAPS], goal: 5, survival: false, powerups: false };
  bots: BotInfo[] = [];
  maps: MapInfo[] = [];
  private readonly menu: GameMenu;
  private ws: WebSocket | null = null;
  /** What the connection is for. */
  private kind: 'sim' | 'live' | 'stats' = 'sim';

  private readonly statsView = document.createElement('div');
  private readonly statsBar = document.createElement('div');
  private readonly statsBody = document.createElement('div');
  private readonly stopLive = document.createElement('button');
  private rounds = 1000;

  constructor(private host: BotMatchHost, wrap: HTMLElement) {
    this.restore();
    this.menu = new GameMenu(wrap, {
      setup: this.setup,
      bots: this.bots,
      maps: this.maps,
      changed: () => {
        this.save();
        this.applyChars();
        this.prepare();
      },
      fight: () => this.start('sim'),
      playReal: () => this.start('live'),
      runStats: () => this.start('stats'),
      stop: () => this.quit(),
      sound: host.sound,
    });
    this.statsView.className = 'bm-batch hidden';
    this.statsBar.className = 'bm-b-bar-top';
    this.statsBar.innerHTML = `<button class="btn btn-secondary" data-do="back">← Back to menu</button>
      <label>Rounds <input type="number" min="10" max="100000" step="100" value="${this.rounds}" class="select-input"></label>
      <button class="btn btn-accent" data-do="run">Run again</button><button class="btn btn-secondary" data-do="stop">■ Stop</button>`;
    this.statsBar.addEventListener('click', (e) => {
      const what = (e.target as HTMLElement).closest('button')?.dataset.do;
      if (what === 'back') this.quit();
      if (what === 'run') this.start('stats');
      if (what === 'stop') this.disconnect();
    });
    this.statsView.append(this.statsBar, this.statsBody);
    this.stopLive.className = 'btn btn-secondary bm-live hidden';
    this.stopLive.textContent = '■ Stop the match';
    this.stopLive.addEventListener('click', () => this.quit());
    wrap.append(this.statsView, this.stopLive);
  }

  // ------------------------------------------------------------------ the setup
  private restore(): void {
    try {
      const old = JSON.parse(localStorage.getItem(STORE) ?? 'null');
      if (!old) return;
      const s = this.setup;
      if (Array.isArray(old.seats) && old.seats.length) s.seats = old.seats.slice(0, 6).map((x: any) => ({ bot: String(x.bot), char: String(x.char), ...(x.by === 'keys' || typeof x.by === 'number' ? { by: x.by as Device } : {}) }));
      else if (Array.isArray(old.picks)) { // as the side panel kept it
        const n = Math.min(6, Math.max(2, Number(old.n) || 2));
        s.seats = old.picks.slice(0, n).map((bot: string, i: number) => ({ bot, char: String(old.chars?.[i] ?? '') }));
      }
      if (Array.isArray(old.maps) && old.maps.length) s.maps = old.maps.map(String);
      if (old.goal) s.goal = Math.max(1, Math.min(20, Number(old.goal) || 5));
      s.survival = !!old.survival;
      s.powerups = !!old.powerups;
    } catch { /* no storage, or nonsense in it */ }
  }

  private save(): void {
    try {
      localStorage.setItem(STORE, JSON.stringify(this.setup));
    } catch { /* storage blocked */ }
  }

  /** The bot of a link (?bot=): its spec or its name. Put on once the bots are known. */
  private wanted: string | null = null;

  /** From the address: one plays, on this map, with powerups or without, one against one with this bot. */
  ask(play: boolean, map: string | null, powerups: boolean | null, bot: string | null = null): void {
    const s = this.setup;
    this.wanted = bot;
    if (play && !s.seats.some((x) => x.bot === HUMAN)) s.seats[0].bot = HUMAN;
    if (map) s.maps = [map];
    if (powerups !== null) s.powerups = powerups;
  }

  /** You against the bot of the link. It leaves the address, or a reload would bring it back over a later choice. */
  private meet(): void {
    if (this.wanted === null) return;
    const ask = this.wanted.toLowerCase();
    this.wanted = null;
    const at = new URL(window.location.href);
    at.searchParams.delete('bot');
    window.history.replaceState(null, '', at);
    const bot = this.bots.find((b) => b.spec.toLowerCase() === ask) ?? this.bots.find((b) => b.name.toLowerCase() === ask);
    if (!bot) {
      this.menu.error('No such bot', `${ask.replace(/^reg:/, '')} is not on this computer`);
      return;
    }
    const s = this.setup;
    const me = s.seats.find((x) => x.bot === HUMAN) ?? { bot: HUMAN, char: s.seats[0].char };
    const old = s.seats.find((x) => x !== me && x.char !== me.char)?.char;
    s.seats = [me, { bot: bot.spec, char: botChar(this.bots, bot.spec) ?? old ?? '' }];
    this.save();
  }

  /** Leaves only what there is: known bots and maps, a device of their own for each human, and characters that exist. */
  private tidy(): void {
    const s = this.setup;
    if (this.bots.length) {
      const first = firstBots(this.bots);
      s.seats.forEach((x) => {
        if (x.bot === HUMAN) return;
        if (this.bots.some((b) => b.spec === x.bot)) return;
        x.bot = (first.find((b) => !s.seats.some((o) => o.bot === b.spec)) ?? first[0] ?? this.bots[0]).spec;
        x.char = botChar(this.bots, x.bot) ?? x.char;
      });
    }
    if (this.maps.length) {
      s.maps = [...new Set(s.maps)].filter((id) => this.maps.some((m) => m.id === id));
      if (!s.maps.length) s.maps = MAIN_MAPS.filter((id) => this.maps.some((m) => m.id === id));
    }
    const taken: Device[] = [];
    for (const x of s.seats) {
      if (x.bot !== HUMAN) {
        delete x.by;
        continue;
      }
      if (x.by === undefined && !taken.includes('keys')) x.by = 'keys';
      if (x.by === undefined || taken.includes(x.by)) x.by = null;
      if (x.by !== null) taken.push(x.by);
    }
    const ids = SELECTABLE_CHARACTERS.map((c) => c.id);
    for (const x of s.seats) if (!ids.includes(x.char)) x.char = ids.find((c) => !s.seats.some((o) => o.char === c))!;
  }

  private applyChars(): void {
    setSlotCharacters(this.setup.seats.map((x) => x.char));
    if (this.setup.seats.some((_, i) => slotHat(i))) void drawHats();
  }

  // ------------------------------------------------------------------ the tab
  async activate(): Promise<void> {
    this.tidy();
    this.applyChars();
    this.toMenu();
    if (this.bots.length) return;
    try {
      const j = (await (await fetch('/api/bots')).json()) as { bots: BotInfo[]; maps: MapInfo[] };
      this.bots.push(...j.bots);
      this.maps.push(...j.maps);
      this.meet();
      this.tidy();
      this.applyChars();
      this.menu.refresh();
      this.prepare(true);
    } catch {
      this.menu.error('No server', 'Start it with: python scripts/playtest_server.py');
    }
  }

  deactivate(): void {
    this.disconnect();
    this.host.screens.leave();
    this.menu.close();
    this.statsView.classList.add('hidden');
    window.clearTimeout(this.prepareTimer);
    this.prepareNo++;
    setSlotCharacters(null);
  }

  private toMenu(): void {
    this.host.screens.leave(true);
    this.statsView.classList.add('hidden');
    this.applyChars(); // a real-game match may have shown the game's own characters
    this.menu.open();
  }

  /** Ends the match and goes back to the menu. */
  quit(): void {
    this.disconnect();
    this.toMenu();
    this.prepare(true);
  }

  get inMenu(): boolean {
    return this.menu.shown;
  }

  /** A match is on, or about to be. */
  get running(): boolean {
    return !!this.ws && this.kind !== 'stats';
  }

  /** The results of many rounds cover the stage. */
  get inStats(): boolean {
    return !this.statsView.classList.contains('hidden');
  }

  updateMenu(dt: number, now: number): void {
    this.menu.update(dt, now);
  }

  // ------------------------------------------------------------------ connection
  private startMsg(seats: Setup['seats'], maps: string[]): Record<string, unknown> {
    // Bots repeat across seats: suffix duplicates so every scoreboard row is distinct.
    const base = seats.map((x) => (x.bot === HUMAN ? 'Human' : this.bots.find((b) => b.spec === x.bot)?.name ?? x.bot));
    const s = this.setup;
    return {
      type: 'start',
      players: seats.map((x) => x.bot),
      characters: seats.map((x) => x.char),
      names: base.map((b, i) => (base.filter((o) => o === b).length > 1 ? `${b} ${base.slice(0, i + 1).filter((o) => o === b).length}` : b)),
      arenas: maps,
      score_goal: s.goal,
      backend: this.kind === 'live' ? 'live' : 'sim',
      powerups: s.powerups,
      victory: s.survival ? 'survival' : 'kills',
      games: this.rounds,
    };
  }

  // ------------------------------------------------------------------ getting ready
  private first: string | null = null;
  private prepareKey = '';
  private prepareNo = 0;
  private prepareTimer = 0;

  /** While the menu is up: the server loads the chosen bots, and the first map is loaded and compiled out of sight. */
  private prepare(again = false): void {
    window.clearTimeout(this.prepareTimer);
    if (!this.bots.length || this.ws) return;
    const { seats, maps } = this.setup;
    const bots = [...new Set(seats.map((x) => x.bot))].filter((b) => b !== HUMAN);
    const key = JSON.stringify([bots, seats.length, maps]);
    if (key === this.prepareKey && !again) return;
    this.prepareKey = key;
    this.first = null;
    const no = ++this.prepareNo;
    this.prepareTimer = window.setTimeout(async () => {
      try {
        // the map that is already there stays the first one for as long as it is among those picked
        const have = this.arena && maps.includes(this.arena.id) ? [this.arena.id] : maps;
        const q = new URLSearchParams({ n: String(seats.length), bots: bots.join('|'), arenas: have.join('|') });
        const j = (await (await fetch(`/api/prepare?${q}`)).json()) as { arena: ArenaData; frame: FrameSnapshot };
        if (no !== this.prepareNo || this.ws) return;
        [this.arena, this.frame, this.first] = [j.arena, j.frame, j.arena.id];
        this.host.onPreview(j.frame);
      } catch { /* the match loads when it starts */ }
    }, again ? 0 : 500);
  }

  hold(on: boolean): void {
    this.send({ type: on ? 'pause' : 'resume' });
  }

  /** The rest of the round goes this many times as fast; Infinity: on to the scores at once. */
  speed(x: number): void {
    if (x === Infinity) this.send({ type: 'skip' });
    else if (x > 1) this.send({ type: 'speed', times: x });
  }

  /** The same again, from the start. */
  restart(): void {
    if (this.running && this.kind === 'sim') this.start('sim');
  }

  private start(kind: 'sim' | 'live' | 'stats'): void {
    let { seats, maps } = this.setup;
    const human = seats.findIndex((x) => x.bot === HUMAN);
    if (!this.bots.length) return this.menu.error('No server', 'Start it with: python scripts/playtest_server.py');
    if (seats.length < 2 && (kind !== 'sim' || human < 0)) return this.menu.error('Too few players', 'Add at least one more.');
    if (kind === 'stats' && human >= 0) return this.menu.error('Only for bots', 'Give your place to a bot to run stats.');
    const people = seats.flatMap((x, seat) => (x.bot === HUMAN ? [{ seat, by: x.by ?? null }] : []));
    const without = people.length > 1 && kind === 'sim' ? people.find((p) => p.by === null || (typeof p.by === 'number' && !padAt(p.by))) : null;
    if (without && this.menu.shown) return this.menu.error(`Player ${without.seat + 1} has no controller`, 'Press a button on it, or click the player to change it.');
    if (kind === 'live') {
      const own = maps.filter((id) => !this.maps.find((m) => m.id === id)?.pack || ownsMap(id));
      if (!own.length) return this.menu.error('Not in the real game', 'All the maps you picked are from packs this PC does not have. Pick another one too.');
      if (own.length < maps.length) this.host.toast(`Playing ${own.length} of the maps: the others need packs this PC does not have`, 6000);
      maps = own;
    }
    this.disconnect();
    window.clearTimeout(this.prepareTimer);
    this.prepareNo++;
    this.kind = kind;
    this.applyChars();
    const msg = this.startMsg(seats, maps);
    if (kind === 'sim') {
      msg.first = this.first;
      this.host.screens.close();
      void this.host.screens.closed().then(() => { if (this.running) this.menu.close(); });
      this.humans.start(people);
    } else if (kind === 'live') {
      this.host.screens.leave(true);
      this.menu.waiting('Getting the game ready…');
      this.liveActive = true;
    } else {
      this.rounds = Math.max(10, Math.min(100000, Math.round(Number(this.statsBar.querySelector('input')!.value)) || 1000));
      msg.games = this.rounds;
      this.host.screens.leave();
      this.menu.close();
      this.statsView.classList.remove('hidden');
      this.renderStats(null);
    }
    this.first = null;
    this.resumeDeadline = 0;
    this.openSocket(msg);
  }

  /** A real-game match is running: if the server drops us (restart), reconnect and resume it. */
  private liveActive = false;
  private resumeDeadline = 0;

  private openSocket(first: Record<string, unknown>): void {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${location.host}/ws/${this.kind === 'stats' ? 'batch' : 'botmatch'}`);
    this.ws = ws;
    ws.onopen = () => ws.send(JSON.stringify(first));
    ws.onmessage = (ev) => {
      if (this.ws !== ws) return;
      this.resumeDeadline = 0; // the server is back
      this.onMessage(JSON.parse(ev.data));
    };
    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.ws = null;
      if (this.liveActive) {
        // The server went away mid-match (e.g. restarted): the game keeps the match, so keep trying
        // to reconnect for a minute and ask the new server to take it back over.
        if (!this.resumeDeadline) this.resumeDeadline = Date.now() + 60_000;
        if (Date.now() < this.resumeDeadline) {
          this.host.toast('Lost the server, reconnecting to resume the match…', 3000);
          window.setTimeout(() => {
            if (this.liveActive && !this.ws) this.openSocket({ type: 'resume' });
          }, 1500);
          return;
        }
      }
      if (this.kind === 'stats') this.showRunning(false);
      // a finished match stays on show; anything else cannot go on
      else if (this.host.screens.phase !== 'end') this.failed('Lost the server', 'It may have been restarted. Try again.');
    };
  }

  private failed(title: string, text: string): void {
    this.quit();
    this.menu.error(title, text);
  }

  private disconnect(): void {
    this.liveActive = false;
    this.stopLive.classList.add('hidden');
    this.humans.stop();
    const { ws } = this;
    this.ws = null;
    if (ws) {
      if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'stop' }));
      ws.close();
    }
    if (this.kind === 'stats') this.showRunning(false);
  }

  private send(o: Record<string, unknown>): void {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(o));
  }

  // ------------------------------------------------------------------ messages
  private onMessage(m: any): void {
    switch (m.type) {
      case 'error':
        if (this.kind === 'stats') {
          this.disconnect();
          this.host.toast(m.message, 6000);
        } else this.failed('That did not work', m.message);
        break;
      case 'round_init':
        void this.roundStart(m);
        break;
      case 'status':
        if (this.menu.shown) this.menu.waiting(m.text);
        else this.host.toast(m.text, 8000);
        break;
      case 'frame':
        if (this.host.screens.speed < Infinity) this.humans.frame(m.frame, m.input_seq, m.pad_seq); // else a minute of rumble at once
        this.frame = m.frame;
        this.host.onFrame(m.frame);
        break;
      case 'pad':
        this.humans.pad(m);
        break;
      case 'pad_restart':
        if (!this.host.screens.press(true)) this.host.screens.toggle();
        break;
      case 'round_end':
        // the server saved this round to the shared game history; refresh the list once it's written
        window.setTimeout(() => window.dispatchEvent(new Event('bfu-history-changed')), 1500);
        void this.roundEnd(m);
        break;
      case 'match_end':
        this.liveActive = false; // the last round_end already said who won
        break;
      case 'progress':
        this.renderStats(m);
        break;
    }
  }

  // ------------------------------------------------------------------ round flow
  /** The real game only tells the scores: gains count as points, losses as suicides. */
  private tally = { points: [] as number[], suicides: [] as number[] };
  private sheet(m: any): { points: number[]; suicides: number[] } {
    if (m.points) return { points: m.points, suicides: m.suicides };
    const t = this.tally;
    m.scores.forEach((s: number, i: number) => {
      const d = s - ((t.points[i] ??= 0) - (t.suicides[i] ??= 0));
      if (d > 0) t.points[i] += d;
      else t.suicides[i] -= d;
    });
    return { points: [...t.points], suicides: [...t.suicides] };
  }

  private async roundStart(m: any): Promise<void> {
    const live = m.backend === 'live';
    const { ws } = this;
    await this.host.screens.closed();
    if (this.ws !== ws) return;
    this.menu.close();
    this.stopLive.classList.toggle('hidden', !live);
    if (Array.isArray(m.characters) && m.characters.some((c: unknown) => c)) {
      // real game: show the characters the game actually gave each slot (humans pick their own)
      setSlotCharacters(m.characters.map((c: string | null, i: number) => (c ? gameCharToId(c) : this.setup.seats[i]?.char)));
    }
    this.arena = m.arena;
    this.frame = m.frame;
    if (m.round <= 1) this.tally = { points: [], suicides: [] };
    this.host.onRoundInit(m.arena, m.frame);
    this.humans.round(m.frame, Number(m.arena?.box_rot_deg ?? 0) || 0);
    const { screens } = this.host;
    if ((await screens.begin({ ...m, ...this.sheet(m), names: m.names, humans: m.humans ?? [], mirror: live })) && !live) {
      this.host.onGo();
      this.send({ type: 'go' });
      this.speed(screens.speed); // chosen while the players dropped in, when the server was not listening yet
    }
  }

  private async roundEnd(m: any): Promise<void> {
    const { screens } = this.host;
    const end: RoundResult = { ...m, ...this.sheet(m) };
    if (!(await screens.finish(end))) return;
    if (m.match_over || (m.match_winner !== null && m.match_winner !== undefined)) {
      this.stopLive.classList.add('hidden');
      if (await screens.matchEnd(end, () => this.quit())) this.start(this.kind);
    } else if (this.kind === 'sim') this.send({ type: 'next' });
  }

  // ------------------------------------------------------------------ many rounds
  private showRunning(on: boolean): void {
    this.statsBar.querySelector<HTMLButtonElement>('[data-do=run]')!.disabled = on;
    this.statsBar.querySelector<HTMLButtonElement>('[data-do=stop]')!.disabled = !on;
  }

  private renderStats(p: any): void {
    if (!p) {
      this.showRunning(true);
      this.statsBody.innerHTML = `<div class="bm-b-head"><h2>Stats</h2><div class="bm-b-sub">Starting workers…</div></div>`;
      return;
    }
    const n = p.names.length;
    const g = Math.max(1, p.games);
    const rate = p.elapsed > 0 ? p.games / p.elapsed : 0;
    const eta = rate > 0 ? (p.total - p.games) / rate : 0;
    const chance = 1 / n;
    const pct = (x: number): string => `${(x * 100).toFixed(1)}%`;
    const ci = (k: number): [number, number] => {
      // Wilson 95% interval
      const z = 1.96, ph = k / g;
      const den = 1 + (z * z) / g;
      const c = (ph + (z * z) / (2 * g)) / den;
      const h = (z * Math.sqrt((ph * (1 - ph)) / g + (z * z) / (4 * g * g))) / den;
      return [Math.max(0, c - h), Math.min(1, c + h)];
    };
    const maxRate = Math.max(chance * 1.5, ...p.wins.map((w: number) => ci(w)[1]));
    const order = [...Array(n).keys()].sort((a, b) => p.wins[b] - p.wins[a]);

    const winRows = order
      .map((i) => {
        const r = p.wins[i] / g;
        const [lo, hi] = ci(p.wins[i]);
        const ch = getCharacter(i);
        const tip = `${esc(p.names[i])}: ${p.wins[i]} wins / ${p.games} games = ${pct(r)} (95% CI ${pct(lo)}–${pct(hi)})`;
        return `<div class="bm-b-row" title="${tip}">
          <div class="bm-b-label"><span class="bm-chip sm" style="background:${ch.body}">${ch.emoji}</span>${hatImg(i)}${esc(p.names[i])}</div>
          <div class="bm-b-track">
            <div class="bm-b-bar" style="width:${(r / maxRate) * 100}%;background:${SERIES[i]}"></div>
            ${p.games > 0 ? `<div class="bm-b-ci" style="left:${(lo / maxRate) * 100}%;width:${((hi - lo) / maxRate) * 100}%"></div>` : ''}
          </div>
          <div class="bm-b-val">${pct(r)}</div></div>`;
      })
      .join('');
    const chanceLine = `<div class="bm-b-chance" style="left:calc(var(--lab) + (100% - var(--lab) - var(--val)) * ${chance / maxRate})" title="Chance: ${pct(chance)}"><span>chance ${pct(chance)}</span></div>`;

    const placeRows = order
      .map((i) => {
        const h: number[] = p.place_hist[i];
        const tot = Math.max(1, h.reduce((a, b) => a + b, 0));
        const segs = h
          .map((c, k) => {
            const s = c / tot;
            return s > 0
              ? `<div class="bm-b-seg" style="flex:${s};background:${PLACE_RAMP[k]}" title="${esc(p.names[i])}: ${ordinal(k + 1)} in ${c} games (${pct(s)})">${s > 0.09 ? ordinal(k + 1) : ''}</div>`
              : '';
          })
          .join('');
        const avg = h.reduce((a, c, k) => a + c * (k + 1), 0) / tot;
        return `<div class="bm-b-row"><div class="bm-b-label">${esc(p.names[i])}</div><div class="bm-b-stack">${segs}</div><div class="bm-b-val">avg ${avg.toFixed(2)}</div></div>`;
      })
      .join('');
    const legend = Array.from({ length: n }, (_, k) => `<span><i style="background:${PLACE_RAMP[k]}"></i>${ordinal(k + 1)}</span>`).join('');

    const arenaRows = Object.entries(p.by_arena as Record<string, { games: number; wins: number[] }>)
      .sort((a, b) => b[1].games - a[1].games)
      .map(
        ([a, v]) =>
          `<tr><td>${esc(a)}</td><td class="num">${v.games}</td>${v.wins
            .map((w) => {
              const s = w / Math.max(1, v.games);
              return `<td class="num heat" style="--a:${Math.min(1, s * 1.6).toFixed(2)}" title="${pct(s)} on ${esc(a)}">${pct(s)}</td>`;
            })
            .join('')}</tr>`,
      )
      .join('');

    const kpg = (i: number): string => (p.kills[i] / g).toFixed(2);
    this.statsBody.innerHTML = `
      <div class="bm-b-head">
        <h2>Stats · ${p.games.toLocaleString()} / ${p.total.toLocaleString()} rounds</h2>
        <div class="bm-b-sub">${p.done ? 'Done' : `${rate.toFixed(1)} rounds/s · ~${Math.ceil(eta)} s left`} · ${p.elapsed.toFixed(0)} s · ${n === 2 ? "1v1" : `${n}-player FFA`} · ${p.draws} draws · avg ${(p.ticks_sum / g / 60).toFixed(1)} s per round</div>
        <div class="bm-b-progress"><div style="width:${(p.games / p.total) * 100}%"></div></div>
      </div>
      <section><h3>Win rate <span class="hint">bars = share of rounds won · whiskers = 95% interval</span></h3>
        <div class="bm-b-chart">${winRows}${chanceLine}</div></section>
      <section><h3>Finishing place <span class="hint">share of rounds at each place</span></h3>
        <div class="bm-b-legend">${legend}</div><div class="bm-b-chart">${placeRows}</div></section>
      <section class="bm-b-grid">
        <div><h3>Per player</h3><table class="bm-b-table"><tr><th>Bot</th><th class="num">Wins</th><th class="num">Kills / round</th></tr>
          ${order.map((i) => `<tr><td>${esc(p.names[i])}</td><td class="num">${p.wins[i]}</td><td class="num">${kpg(i)}</td></tr>`).join('')}</table></div>
        <div><h3>Win rate by map</h3><table class="bm-b-table"><tr><th>Map</th><th class="num">Rounds</th>${p.names.map((nm: string) => `<th class="num">${esc(nm)}</th>`).join('')}</tr>${arenaRows}</table></div>
      </section>`;
    this.showRunning(!p.done);
  }
}

function ordinal(k: number): string {
  return k === 1 ? '1st' : k === 2 ? '2nd' : k === 3 ? '3rd' : `${k}th`;
}
