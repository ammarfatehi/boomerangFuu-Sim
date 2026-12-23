// Bot Match tab: pick 2-6 players and a bot for each, then
//  - Watch (sim): a first-to-N FFA streamed from the sim, with the real game's start, score and win screens
//    (roundScreens.ts, docs/real_game_match_flow.md).
//  - Real game: the same, but the Steam game (BfuBridge) plays it; the viewer mirrors it.
//  - Batch: many fast sim rounds on every CPU core, with a win/placement distribution.
import type { ArenaData, FrameSnapshot } from './types';
import { getCharacter, setSlotCharacters } from './types';
import { SELECTABLE_CHARACTERS } from './characterCatalog';
import { HumanInput } from './humanInput';
import type { RoundResult, RoundScreens } from './roundScreens';

export interface BotInfo {
  name: string;
  spec: string;
  source: string;
}

// (the old 'live' tab is gone: Watch's "Play in real game" button does the same)
type Sub = 'watch' | 'batch';

export interface BotMatchHost {
  onRoundInit(arena: ArenaData, frame: FrameSnapshot): void;
  onFrame(frame: FrameSnapshot): void;
  /** A map to look at before the match starts. */
  onPreview(frame: FrameSnapshot): void;
  toast(msg: string, ms?: number): void;
  /** Play begins: frames come from here on. */
  onGo(): void;
  screens: RoundScreens;
}

// Dark-mode categorical slots 1-6 of the validated default palette (dataviz skill), checked against
// --panel #1b222e: lightness band, chroma, CVD and contrast all pass. Charts only; the scoreboard
// uses character colours like the real game.
const SERIES = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23'];
// Ordinal blue ramp for placements (1st = lightest = most prominent on the dark surface).
const PLACE_RAMP = ['#84b9f3', '#519ced', '#338ced', '#257de0', '#1b64be', '#1757ac'];

const READ_SCORES_S = 2.5; // with nobody at the controls the match goes on by itself

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls = '', html = ''): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html) e.innerHTML = html;
  return e;
}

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

const MAIN_MAPS = ['enclosed', 'rooms', 'maze'];

export class BotMatchController {
  public arena: ArenaData | null = null;
  public frame: FrameSnapshot | null = null;
  public sub: Sub = 'watch';

  private bots: BotInfo[] = [];
  private arenas: string[] = [];
  private nPlayers = 2;
  private picks: string[] = ['bot:chaser', 'bot:spammer', 'bot:chaser', 'bot:spammer', 'bot:chaser', 'bot:spammer'];
  /** Maps in the playlist (empty = every map). */
  /** The tournament's 3 main maps (the sim's validated levels: LevelEnclosed, LevelRooms, LevelMaze). */
  private mapPicks: string[] = [...MAIN_MAPS];
  // character per slot (catalog ids); always unique among the active slots
  private chars: string[] = SELECTABLE_CHARACTERS.slice(0, 6).map((c) => c.id);
  private ws: WebSocket | null = null;
  private names: string[] = [];
  private scoreGoal = 5;

  // DOM
  readonly sidebar = el('div', 'sidebar-group bm-sidebar hidden');
  private readonly batchView = el('div', 'bm-batch hidden');
  private readonly statusEl = el('div', 'bm-status');
  private playersEl!: HTMLDivElement;
  private startBtn!: HTMLButtonElement;
  private realBtn!: HTMLButtonElement;
  /** Watch tab's "Play in real game": run this setup in Boomerang Fu instead of the sim */
  private runLive = false;
  private human = new HumanInput((a) => {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify({ type: 'input', action: a }));
  }, (start) => {
    if (!this.host.screens.press(start) && start) this.host.screens.toggle();
  });

  private isLive(): boolean {
    return this.sub === 'watch' && this.runLive;
  }
  private stopBtn!: HTMLButtonElement;

  constructor(
    private host: BotMatchHost,
    canvasWrap: HTMLElement,
    aside: HTMLElement,
  ) {
    canvasWrap.append(this.batchView);
    aside.prepend(this.sidebar);
    try {
      const saved = JSON.parse(localStorage.getItem('bfu.botmatch') ?? 'null');
      if (saved) {
        if (Array.isArray(saved.picks)) saved.picks.forEach((p: string, i: number) => (this.picks[i] = p));
        if (Array.isArray(saved.chars)) saved.chars.slice(0, 6).forEach((c: string, i: number) => (this.chars[i] = c));
        if (saved.sub === 'watch' || saved.sub === 'batch') this.sub = saved.sub;
        if (saved.goal) this.scoreGoal = saved.goal;
        if (Array.isArray(saved.maps) && saved.maps.length) this.mapPicks = saved.maps.map(String);
      }
    } catch {
      /* ignore */
    }
    this.buildSidebar();
  }

  // ------------------------------------------------------------------ sidebar
  private buildSidebar(): void {
    const p = el('div', 'panel bm-panel');
    p.innerHTML = `
      <div class="panel-header"><h2>Bot Match</h2><span class="hint">1v1 · FFA</span></div>
      <div class="bm-subtabs" role="tablist">
        <button data-sub="watch" class="subtab-btn">👀 Watch (sim)</button>
        <button data-sub="batch" class="subtab-btn">📊 Batch</button>
      </div>
      <div class="bm-sub-hint"></div>
      <label class="field-label">Players</label>
      <div class="bm-players"></div>
      <button class="btn btn-secondary bm-add">＋ Add player</button>
      <div class="bm-maps-head"><label class="field-label">Maps <span class="bm-maps-count"></span></label>
        <span class="bm-maps-tools"><button class="bm-link" data-maps="main">main 3</button> · <button class="bm-link" data-maps="all">all</button> · <button class="bm-link" data-maps="none">none</button></span></div>
      <div class="bm-maps"></div>
      <div class="bm-row">
        <div class="bm-goal-wrap"><label class="field-label" for="bm-goal">First to</label><input id="bm-goal" type="number" min="1" max="20" class="select-input"></div>
        <div class="bm-games-wrap hidden"><label class="field-label" for="bm-games">Games</label><input id="bm-games" type="number" min="10" max="100000" step="100" value="1000" class="select-input"></div>
      </div>
      <div class="bm-row bm-victory-wrap"><div><label class="field-label" for="bm-victory">Points for</label>
        <select id="bm-victory" class="select-input"><option value="kills">Each kill (game default)</option><option value="survival">Last one standing</option></select></div></div>
      <label class="bm-check"><input id="bm-powerups" type="checkbox"> Powerups</label>
      <div class="bm-actions"><button class="btn btn-accent bm-start">▶ Start</button><button class="btn btn-accent bm-real" title="Run this setup in Boomerang Fu (needs the game running with the BfuBridge mod)">🎮 Play in real game</button><button class="btn btn-secondary bm-stop" disabled>■ Stop</button></div>`;
    p.append(this.statusEl);
    this.sidebar.append(p);
    this.playersEl = p.querySelector('.bm-players') as HTMLDivElement;
    this.startBtn = p.querySelector('.bm-start') as HTMLButtonElement;
    this.realBtn = p.querySelector('.bm-real') as HTMLButtonElement;
    this.stopBtn = p.querySelector('.bm-stop') as HTMLButtonElement;
    const goal = p.querySelector('#bm-goal') as HTMLInputElement;
    goal.value = String(this.scoreGoal);
    goal.addEventListener('change', () => {
      this.scoreGoal = Math.max(1, Math.min(20, Number(goal.value) || 5));
      this.save();
    });
    p.querySelectorAll<HTMLButtonElement>('.bm-subtabs button').forEach((b) =>
      b.addEventListener('click', () => this.setSub(b.dataset.sub as Sub)),
    );
    (p.querySelector('.bm-add') as HTMLButtonElement).addEventListener('click', () => {
      if (this.nPlayers >= 6) return;
      this.nPlayers++;
      this.save();
      this.renderPlayers();
    });
    p.querySelectorAll<HTMLButtonElement>('[data-maps]').forEach((b) =>
      b.addEventListener('click', () => {
        this.mapPicks = b.dataset.maps === 'all' ? [...this.arenas] : b.dataset.maps === 'main' ? [...MAIN_MAPS] : [];
        this.save();
        this.renderArenaSelect();
        this.prepare();
      }),
    );
    this.startBtn.addEventListener('click', () => {
      this.runLive = false;
      this.start();
    });
    this.realBtn.addEventListener('click', () => {
      this.runLive = true;
      this.start();
    });
    this.stopBtn.addEventListener('click', () => this.quit());
    this.setSub(this.sub);
  }

  private save(): void {
    try {
      localStorage.setItem('bfu.botmatch', JSON.stringify({ n: this.nPlayers, picks: this.picks, chars: this.chars, sub: this.sub, goal: this.scoreGoal, maps: this.mapPicks }));
    } catch {
      /* ignore */
    }
  }

  private setSub(sub: Sub): void {
    if (this.ws) this.stop();
    this.sub = sub;
    this.save();
    this.sidebar.querySelectorAll<HTMLButtonElement>('.bm-subtabs button').forEach((b) =>
      b.classList.toggle('active', b.dataset.sub === sub),
    );
    this.realBtn?.classList.toggle('hidden', sub !== 'watch');
    // e.g. Batch has no human seat (only once the roster is loaded: an empty one would reset the picks)
    if (this.playersEl && this.bots.length) this.renderPlayers();
    const hint = this.sidebar.querySelector('.bm-sub-hint') as HTMLDivElement;
    hint.textContent =
      sub === 'watch'
        ? 'A full match in the sim, with the game’s round flow: scores, next map, spawn, READY/GO.'
        : 'Runs lots of single rounds in the sim on every CPU core and shows who wins how often.';
    (this.sidebar.querySelector('.bm-goal-wrap') as HTMLElement).classList.toggle('hidden', sub === 'batch');
    (this.sidebar.querySelector('.bm-victory-wrap') as HTMLElement).classList.toggle('hidden', sub === 'batch');
    (this.sidebar.querySelector('.bm-games-wrap') as HTMLElement).classList.toggle('hidden', sub !== 'batch');
    this.batchView.classList.toggle('hidden', sub !== 'batch');
    this.renderArenaSelect();
    this.prepare();
  }

  /** Map checklist: tick the maps the playlist uses (none ticked = every map). */
  private renderArenaSelect(): void {
    const box = this.sidebar.querySelector('.bm-maps') as HTMLDivElement;
    this.mapPicks = this.mapPicks.filter((m) => !this.arenas.length || this.arenas.includes(m));
    box.innerHTML = this.arenas
      .map((a) => `<label class="bm-map"><input type="checkbox" value="${esc(a)}"${this.mapPicks.includes(a) ? ' checked' : ''}> ${esc(a.replace(/_/g, ' '))}</label>`)
      .join('');
    box.querySelectorAll<HTMLInputElement>('input').forEach((cb) =>
      cb.addEventListener('change', () => {
        this.mapPicks = [...box.querySelectorAll<HTMLInputElement>('input:checked')].map((x) => x.value);
        this.save();
        this.updateMapCount();
        this.prepare();
      }),
    );
    this.updateMapCount();
  }

  private updateMapCount(): void {
    const n = this.mapPicks.length;
    (this.sidebar.querySelector('.bm-maps-count') as HTMLElement).textContent =
      n === 0 ? '(none ticked: all maps)' : n === 1 ? '(1 map)' : `(${n} maps, random order)`;
  }

  private renderPlayers(): void {
    (this.sidebar.querySelector('.bm-add') as HTMLButtonElement).classList.toggle('hidden', this.nPlayers >= 6);
    // one human seat for now: only the first human slot keeps the option
    const humanAt = this.sub === 'batch' ? -1 : this.picks.slice(0, this.nPlayers).indexOf('human');
    const opts = (cur: string, i: number): string =>
      (this.sub !== 'batch' && (humanAt < 0 || humanAt === i)
        ? `<option value="human"${cur === 'human' ? ' selected' : ''}>🧑 Human (keyboard / controller)</option>`
        : '') +
      this.pickable()
        .map((b) => `<option value="${esc(b.spec)}"${b.spec === cur ? ' selected' : ''}>${esc(b.name)}</option>`)
        .join('');
    this.fixChars();
    this.playersEl.innerHTML = '';
    for (let i = 0; i < this.nPlayers; i++) {
      const bots = this.pickable();
      if (!bots.some((b) => b.spec === this.picks[i]) && !(this.picks[i] === 'human' && humanAt === i)) this.picks[i] = bots[i % Math.max(1, bots.length)]?.spec ?? 'bot:chaser';
      const ch = getCharacter(i);
      const row = el('div', 'bm-player');
      row.innerHTML = `<button class="bm-chip bm-chip-btn" title="${esc(ch.name)}: click to change character" style="background:${ch.body}">${ch.emoji}</button><span class="bm-pname">P${i + 1}</span><select class="select-input bm-bot">${opts(this.picks[i], i)}</select><button class="bm-del" title="Remove player"${this.nPlayers <= 2 ? ' disabled' : ''}>✕</button>`;
      (row.querySelector('.bm-del') as HTMLButtonElement).addEventListener('click', () => this.removePlayer(i));
      const s = row.querySelector('.bm-bot') as HTMLSelectElement;
      s.addEventListener('change', () => {
        this.picks[i] = s.value;
        this.save();
        this.renderPlayers(); // the Human option comes and goes on the other rows
      });
      const chip = row.querySelector('.bm-chip-btn') as HTMLButtonElement;
      chip.addEventListener('click', (ev) => {
        ev.stopPropagation();
        this.openCharGrid(i, chip);
      });
      this.playersEl.append(row);
    }
    this.prepare();
  }

  /** Bots offered in the player menus: the trained models plus Chaser/Spammer (Random is just noise). */
  private pickable(): BotInfo[] {
    return this.bots.filter((b) => b.spec !== 'bot:random');
  }

  private removePlayer(i: number): void {
    if (this.nPlayers <= 2) return;
    const [p] = this.picks.splice(i, 1);
    const [c] = this.chars.splice(i, 1);
    this.picks.push(p);
    this.chars.push(c);
    this.nPlayers--;
    this.save();
    this.renderPlayers();
  }

  async activate(): Promise<void> {
    if (this.bots.length) {
      this.fixChars();
      this.prepare(true);
      return;
    }
    try {
      const r = await fetch('/api/bots');
      const j = await r.json();
      this.bots = j.bots ?? [];
      this.arenas = j.arenas ?? [];
    } catch {
      this.statusEl.textContent = 'Could not reach the server (python scripts/playtest_server.py).';
    }
    this.renderArenaSelect();
    this.renderPlayers();
  }

  deactivate(): void {
    this.stop();
    window.clearTimeout(this.prepareTimer);
    this.prepareNo++;
    setSlotCharacters(null);
  }

  /** Keep the active slots' characters unique (fills clashes/unknowns with unused ones) and apply them. */
  private fixChars(): void {
    const ids = SELECTABLE_CHARACTERS.map((c) => c.id);
    const used = new Set<string>();
    for (let i = 0; i < 6; i++) {
      let c = this.chars[i];
      if (!ids.includes(c) || used.has(c)) c = ids.find((x) => !used.has(x) && !this.chars.slice(i + 1).includes(x)) ?? ids.find((x) => !used.has(x))!;
      this.chars[i] = c;
      used.add(c);
    }
    setSlotCharacters(this.chars.slice(0, this.nPlayers));
  }

  /** Grid of every character under a player's icon; click one to pick it (a taken one swaps). */
  private openCharGrid(i: number, anchor: HTMLElement): void {
    const open = document.querySelector('.bm-char-grid');
    const same = open && (open as HTMLElement).dataset.slot === String(i);
    open?.remove();
    if (same) return;
    const grid = el('div', 'bm-char-grid');
    grid.dataset.slot = String(i);
    const active = this.chars.slice(0, this.nPlayers);
    for (const c of SELECTABLE_CHARACTERS) {
      const owner = active.indexOf(c.id);
      const b = el('button', 'bm-char-cell' + (c.id === this.chars[i] ? ' current' : owner >= 0 ? ' taken' : ''), c.emoji);
      b.title = owner >= 0 && owner !== i ? `${c.name} (P${owner + 1}: swaps)` : c.name;
      if (owner >= 0 && owner !== i) b.append(el('span', 'bm-char-tag', `P${owner + 1}`));
      b.addEventListener('click', (ev) => {
        ev.stopPropagation();
        grid.remove();
        this.pickChar(i, c.id);
      });
      grid.append(b);
    }
    const r = anchor.getBoundingClientRect();
    grid.style.left = `${Math.max(8, Math.min(r.left, window.innerWidth - 260))}px`;
    grid.style.top = `${r.bottom + 6}px`;
    document.body.append(grid);
    const close = (ev: Event): void => {
      if (ev instanceof KeyboardEvent && ev.key !== 'Escape') return;
      if (ev.type === 'mousedown' && grid.contains(ev.target as Node)) return;
      grid.remove();
      document.removeEventListener('mousedown', close, true);
      document.removeEventListener('keydown', close, true);
    };
    document.addEventListener('mousedown', close, true);
    document.addEventListener('keydown', close, true);
  }

  /** Choosing a character another player has swaps the two. */
  private pickChar(i: number, id: string): void {
    const j = this.chars.indexOf(id);
    if (j >= 0 && j !== i) this.chars[j] = this.chars[i];
    this.chars[i] = id;
    this.save();
    this.renderPlayers();
  }

  private botName(spec: string): string {
    if (spec === 'human') return 'You';
    return this.bots.find((b) => b.spec === spec)?.name ?? spec;
  }

  // ------------------------------------------------------------------ connection
  private startMsg(): Record<string, unknown> {
    const players = this.picks.slice(0, this.nPlayers);
    // Bots repeat across seats: suffix duplicates so every scoreboard row is distinct.
    const seen: Record<string, number> = {};
    const names = players.map((s) => {
      const base = this.botName(s);
      seen[base] = (seen[base] ?? 0) + 1;
      return base;
    });
    const counter: Record<string, number> = {};
    const finalNames = names.map((b) => (seen[b] > 1 ? `${b} ${(counter[b] = (counter[b] ?? 0) + 1)}` : b));
    return {
      type: 'start',
      players,
      characters: this.chars.slice(0, this.nPlayers),
      names: finalNames,
      arenas: [...this.mapPicks],
      score_goal: this.scoreGoal,
      backend: this.isLive() ? 'live' : 'sim',
      powerups: (this.sidebar.querySelector('#bm-powerups') as HTMLInputElement).checked,
      victory: (this.sidebar.querySelector('#bm-victory') as HTMLSelectElement).value,
      games: Number((this.sidebar.querySelector('#bm-games') as HTMLInputElement).value) || 1000,
    };
  }

  // ------------------------------------------------------------------ getting ready
  private first: string | null = null;
  private prepareKey = '';
  private prepareNo = 0;
  private prepareTimer = 0;

  /** Before Start is pressed: the server loads the chosen bots, and the first map is shown (and so loaded and compiled). */
  private prepare(again = false): void {
    window.clearTimeout(this.prepareTimer);
    if (this.sub === 'batch' || !this.bots.length || this.ws) return;
    const bots = [...new Set(this.picks.slice(0, this.nPlayers))].filter((s) => s !== 'human');
    const key = JSON.stringify([bots, this.nPlayers, this.mapPicks]);
    if (key === this.prepareKey && !again) return;
    this.prepareKey = key;
    const no = ++this.prepareNo;
    this.prepareTimer = window.setTimeout(async () => {
      try {
        const q = new URLSearchParams({ n: String(this.nPlayers), bots: bots.join('|'), arenas: this.mapPicks.join('|') });
        const j = (await (await fetch(`/api/prepare?${q}`)).json()) as { arena: ArenaData; frame: FrameSnapshot };
        if (no !== this.prepareNo || this.ws) return;
        [this.arena, this.frame, this.first] = [j.arena, j.frame, j.arena.id];
        this.host.onPreview(j.frame);
      } catch { /* an older server: the match loads when it starts */ }
    }, 200);
  }

  /** A match is on, or about to be. */
  get running(): boolean {
    return !!this.ws && this.sub !== 'batch';
  }

  hold(on: boolean): void {
    this.send({ type: on ? 'pause' : 'resume' });
  }

  /** Ends the match and gets the next one ready. */
  quit(): void {
    this.stop();
    this.prepare(true);
  }

  private start(): void {
    this.stop();
    window.clearTimeout(this.prepareTimer);
    this.prepareNo++;
    this.fixChars(); // a previous real-game match may have shown the game's own characters
    const msg = this.startMsg();
    const players = msg.players as string[];
    const nh = players.filter((s) => s === 'human').length;
    const err =
      nh === players.length ? 'Add at least one bot.'
      : msg.backend === 'sim' && nh > 1 ? 'The sim takes one human player (keyboard or controller).'
      : nh > 4 ? 'At most 4 humans.'
      : '';
    if (err) {
      this.statusEl.textContent = `⚠ ${err}`;
      this.host.toast(err, 5000);
      return;
    }
    this.humanSlot = msg.backend === 'sim' ? players.indexOf('human') : -1;
    if (msg.backend === 'sim' && this.sub !== 'batch') {
      msg.first = this.first;
      this.host.screens.close();
    }
    this.first = null;
    if (this.humanSlot >= 0) this.human.start();
    this.startBtn.disabled = true;
    this.stopBtn.disabled = false;
    this.statusEl.textContent = 'Connecting…';
    this.liveActive = this.sub !== 'batch' && msg.backend === 'live';
    this.resumeDeadline = 0;
    this.openSocket(msg);
    if (this.sub === 'batch') this.renderBatch(null);
  }

  /** A real-game match is running: if the server drops us (restart), reconnect and resume it. */
  private liveActive = false;
  private resumeDeadline = 0;

  private openSocket(first: Record<string, unknown>): void {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${location.host}/ws/${this.sub === 'batch' ? 'batch' : 'botmatch'}`);
    this.ws = ws;
    ws.onopen = () => ws.send(JSON.stringify(first));
    ws.onmessage = (ev) => {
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
          this.statusEl.textContent = 'Lost the server, reconnecting to resume the match…';
          window.setTimeout(() => {
            if (this.liveActive && !this.ws) this.openSocket({ type: 'resume' });
          }, 1500);
          return;
        }
        this.liveActive = false;
        this.statusEl.textContent = '⚠ Lost the server and could not reconnect.';
      }
      if (this.host.screens.phase === 'starting') this.host.screens.leave();
      this.startBtn.disabled = false;
      this.stopBtn.disabled = true;
    };
  }

  humanSlot = -1;

  stop(): void {
    this.liveActive = false;
    this.host.screens.leave();
    this.human.stop();
    if (this.ws) {
      try {
        this.ws.send(JSON.stringify({ type: 'stop' }));
      } catch {
        /* closed */
      }
      this.ws.close();
      this.ws = null;
    }
    this.startBtn && (this.startBtn.disabled = false);
    this.stopBtn && (this.stopBtn.disabled = true);
  }

  private send(o: Record<string, unknown>): void {
    this.ws?.send(JSON.stringify(o));
  }

  // ------------------------------------------------------------------ messages
  private onMessage(m: any): void {
    switch (m.type) {
      case 'hello':
        this.statusEl.textContent = this.sub === 'batch' ? 'Running…' : 'Starting match…';
        break;
      case 'error':
        this.liveActive = false;
        this.host.screens.leave();
        this.statusEl.textContent = `⚠ ${m.message}`;
        this.host.toast(m.message, 6000);
        this.startBtn.disabled = false;
        break;
      case 'round_init':
        void this.roundStart(m);
        break;
      case 'status':
        this.statusEl.textContent = m.text;
        this.host.toast(m.text, 8000);
        break;
      case 'frame':
        if (this.humanSlot >= 0) {
          const me = m.frame.players.find((p: any) => p.id === this.humanSlot);
          if (me) {
            this.human.facing = me.facing;
            this.human.discs = me.boomerangs_held;
          }
        }
        this.frame = m.frame;
        this.host.onFrame(m.frame);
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
        this.renderBatch(m);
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
    this.human.boxRotDeg = Number(m.arena?.box_rot_deg ?? 0) || 0;
    if (Array.isArray(m.characters) && m.characters.some((c: unknown) => c)) {
      // real game: show the characters the game actually gave each slot (humans pick their own)
      setSlotCharacters(m.characters.map((c: string | null, i: number) => (c ? gameCharToId(c) : this.chars[i])));
    }
    this.names = m.names;
    this.scoreGoal = m.score_goal;
    this.arena = m.arena;
    this.frame = m.frame;
    this.statusEl.textContent = `Round ${m.round} · ${m.arena.name ?? m.arena.id ?? ''}`;
    if (m.round <= 1) this.tally = { points: [], suicides: [] };
    this.host.onRoundInit(m.arena, m.frame);
    const { screens } = this.host;
    screens.auto = this.humanSlot >= 0 ? null : READ_SCORES_S;
    if ((await screens.begin({ ...m, ...this.sheet(m), names: m.names, humans: m.humans ?? [], mirror: live })) && !live) {
      this.host.onGo();
      this.send({ type: 'go' });
    }
  }

  private async roundEnd(m: any): Promise<void> {
    const { screens } = this.host;
    const end: RoundResult = { ...m, ...this.sheet(m) };
    if (!(await screens.finish(end))) return;
    if (m.match_over || (m.match_winner !== null && m.match_winner !== undefined)) {
      this.statusEl.textContent = m.match_winner != null ? `Match over · ${this.names[m.match_winner]} wins` : 'Match over · draw';
      if (await screens.matchEnd(end, () => this.quit())) this.start();
    } else if (!this.isLive()) this.send({ type: 'next' });
  }

  // ------------------------------------------------------------------ batch view
  private renderBatch(p: any): void {
    if (!p) {
      this.batchView.innerHTML = `<div class="bm-b-head"><h2>Batch</h2><div class="bm-b-sub">Starting workers…</div></div>`;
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
          <div class="bm-b-label"><span class="bm-chip sm" style="background:${ch.body}">${ch.emoji}</span>${esc(p.names[i])}</div>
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
    this.batchView.innerHTML = `
      <div class="bm-b-head">
        <h2>Batch · ${p.games.toLocaleString()} / ${p.total.toLocaleString()} rounds</h2>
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
    if (p.done) {
      this.statusEl.textContent = `Batch done: ${p.games} rounds in ${p.elapsed.toFixed(0)} s`;
      this.startBtn.disabled = false;
      this.stopBtn.disabled = true;
    } else {
      this.statusEl.textContent = `Running… ${p.games}/${p.total}`;
    }
  }
}

function ordinal(k: number): string {
  return k === 1 ? '1st' : k === 2 ? '2nd' : k === 3 ? '3rd' : `${k}th`;
}
