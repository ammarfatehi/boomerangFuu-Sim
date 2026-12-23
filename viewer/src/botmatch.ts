// Bot Match tab: pick 2-6 players and a bot for each, then
//  - Watch (sim): a first-to-N FFA streamed from the sim, with the real game's between-round sequence
//    (docs/real_game_match_flow.md): iris onto the winner -> scoreboard tally + crown -> next map ->
//    iris opens -> players spawn one by one (leader first) -> READY -> GO.
//  - Real game: the same, but the Steam game (BfuBridge) plays it; the viewer mirrors it.
//  - Batch: many fast sim rounds on every CPU core, with a win/placement distribution.
import type { ArenaData, FrameSnapshot } from './types';
import { getCharacter, setSlotCharacters } from './types';
import { SELECTABLE_CHARACTERS } from './characterCatalog';
import { HumanInput } from './humanInput';

export interface BotInfo {
  name: string;
  spec: string;
  source: string;
}

// (the old 'live' tab is gone: Watch's "Play in real game" button does the same)
type Sub = 'watch' | 'batch';
type Phase = 'idle' | 'intro' | 'playing' | 'roundover' | 'scores' | 'matchend';

export interface BotMatchHost {
  onRoundInit(arena: ArenaData, frame: FrameSnapshot): void;
  onFrame(frame: FrameSnapshot): void;
  toast(msg: string, ms?: number): void;
  /** Is the map's art still loading? */
  covered(): boolean;
}

// Dark-mode categorical slots 1-6 of the validated default palette (dataviz skill), checked against
// --panel #1b222e: lightness band, chroma, CVD and contrast all pass. Charts only; the scoreboard
// uses character colours like the real game.
const SERIES = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23'];
// Ordinal blue ramp for placements (1st = lightest = most prominent on the dark surface).
const PLACE_RAMP = ['#84b9f3', '#519ced', '#338ced', '#257de0', '#1b64be', '#1757ac'];

const SPAWN_GAP_S = (n: number): number => (n > 4 ? 0.35 : 0.4);
const READY_S = 1.0;
const GO_S = 0.7;
const ROUND_SLACK_S = 1.6; // last death -> iris closed (1.45 s in game + the wipe)
const TALLY_POINT_S = 0.4;

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls = '', html = ''): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html) e.innerHTML = html;
  return e;
}

const sleep = (ms: number): Promise<void> => new Promise((r) => window.setTimeout(r, ms));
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
  public winnerId: number | null = null;
  public phase: Phase = 'idle';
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
  private scores: number[] = [];
  private shownScores: number[] = [];
  private scoreGoal = 5;
  private revealed = new Set<number>();
  private seqToken = 0;

  // DOM
  readonly sidebar = el('div', 'sidebar-group bm-sidebar hidden');
  private readonly stageOverlay = el('div', 'bm-stage hidden');
  private readonly batchView = el('div', 'bm-batch hidden');
  private readonly titleEl = el('div', 'bm-title hidden');
  private readonly wipeEl = el('div', 'bm-wipe hidden');
  private readonly boardEl = el('div', 'bm-board hidden');
  private readonly endEl = el('div', 'bm-end hidden');
  private readonly statusEl = el('div', 'bm-status');
  private playersEl!: HTMLDivElement;
  private startBtn!: HTMLButtonElement;
  private realBtn!: HTMLButtonElement;
  /** Watch tab's "Play in real game": run this setup in Boomerang Fu instead of the sim */
  private runLive = false;
  private human = new HumanInput((a) => {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify({ type: 'input', action: a }));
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
    this.stageOverlay.append(this.wipeEl, this.titleEl, this.boardEl, this.endEl);
    canvasWrap.append(this.stageOverlay, this.batchView);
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
    this.stopBtn.addEventListener('click', () => this.stop());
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
    if (this.phase !== 'idle' || this.ws) this.stop();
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
    this.stageOverlay.classList.toggle('hidden', sub === 'batch');
    this.renderArenaSelect();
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

  private start(): void {
    this.stop();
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
      this.startBtn.disabled = false;
      this.stopBtn.disabled = true;
    };
  }

  humanSlot = -1;

  stop(): void {
    this.liveActive = false;
    this.seqToken++;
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
    this.phase = 'idle';
    this.winnerId = null;
    this.startBtn && (this.startBtn.disabled = false);
    this.stopBtn && (this.stopBtn.disabled = true);
    [this.titleEl, this.wipeEl, this.boardEl, this.endEl].forEach((e) => e.classList.add('hidden'));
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
        this.statusEl.textContent = `⚠ ${m.message}`;
        this.host.toast(m.message, 6000);
        this.startBtn.disabled = false;
        break;
      case 'round_init':
        void this.roundIntro(m);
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
        this.frame = this.filterSpawned(m.frame);
        this.host.onFrame(this.frame);
        break;
      case 'round_end':
        // the server saved this round to the shared game history; refresh the list once it's written
        window.setTimeout(() => window.dispatchEvent(new Event('bfu-history-changed')), 1500);
        void this.roundEnd(m);
        break;
      case 'match_end':
        this.liveActive = false;
        // handled at the end of the scoreboard sequence (needs the last tally first)
        this.pendingMatchEnd = m;
        if (this.phase === 'idle') void this.showMatchEnd(m);
        break;
      case 'progress':
        this.renderBatch(m);
        break;
    }
  }

  private pendingMatchEnd: any = null;

  private filterSpawned(f: FrameSnapshot): FrameSnapshot {
    if (this.phase !== 'intro') return f;
    return { ...f, players: f.players.filter((p) => this.revealed.has(p.id)) };
  }

  // ------------------------------------------------------------------ round flow
  private async roundIntro(m: any): Promise<void> {
    const tok = ++this.seqToken;
    const live = m.backend === 'live';
    this.human.boxRotDeg = Number(m.arena?.box_rot_deg ?? 0) || 0;
    if (Array.isArray(m.characters) && m.characters.some((c: unknown) => c)) {
      // real game: show the characters the game actually gave each slot (humans pick their own)
      setSlotCharacters(m.characters.map((c: string | null, i: number) => (c ? gameCharToId(c) : this.chars[i])));
    }
    this.names = m.names;
    this.scores = [...m.scores];
    this.shownScores = [...m.scores];
    this.scoreGoal = m.score_goal;
    this.arena = m.arena;
    this.winnerId = null;
    this.pendingMatchEnd = null;
    this.endEl.classList.add('hidden');
    this.statusEl.textContent = `Round ${m.round} · ${m.arena.name ?? m.arena.id ?? ''}`;
    const n = this.names.length;
    this.revealed = new Set(live ? [...Array(n).keys()] : []);
    this.phase = live ? 'playing' : 'intro';
    this.frame = this.filterSpawned(m.frame);
    this.host.onRoundInit(m.arena, this.frame);
    this.boardEl.classList.add('hidden');
    if (live) {
      this.wipeEl.classList.add('hidden');
      return; // the real game runs its own intro; we just mirror ticks
    }
    // iris opens from the centre, once there is something to see
    do await sleep(50);
    while (tok === this.seqToken && this.host.covered());
    if (tok !== this.seqToken) return;
    await this.wipe('open');
    if (tok !== this.seqToken) return;
    // spawn one at a time, score leader first
    const order = [...Array(n).keys()];
    if (m.leader !== null && m.leader !== undefined) {
      order.splice(order.indexOf(m.leader), 1);
      order.unshift(m.leader);
    }
    await sleep(100);
    for (const id of order) {
      if (tok !== this.seqToken) return;
      this.revealed.add(id);
      this.frame = { ...m.frame, players: m.frame.players.filter((p: any) => this.revealed.has(p.id)) };
      this.host.onFrame(this.frame!);
      await sleep(SPAWN_GAP_S(n) * 1000);
    }
    if (tok !== this.seqToken) return;
    await this.showTitle('READY', READY_S * 1000);
    if (tok !== this.seqToken) return;
    this.phase = 'playing';
    this.send({ type: 'go' });
    void this.showTitle('GO!', GO_S * 1000, true);
  }

  private async roundEnd(m: any): Promise<void> {
    const tok = ++this.seqToken;
    this.phase = 'roundover';
    this.scores = [...m.scores];
    this.winnerId = m.winner;
    const live = this.isLive();
    // The renderer closes its iris onto the winner ~1.0-1.5 s after winnerId is set. On a draw, close
    // a centred iris ourselves.
    if (m.winner === null) {
      await sleep(1000);
      if (tok !== this.seqToken) return;
      await this.wipe('close');
    } else {
      await sleep(ROUND_SLACK_S * 1000);
    }
    if (tok !== this.seqToken) return;
    this.phase = 'scores';
    await this.showScoreboard(m, tok);
    if (tok !== this.seqToken) return;
    if ((m.match_winner !== null && m.match_winner !== undefined) || m.match_over) {
      this.boardEl.classList.add('hidden');
      await this.showMatchEnd(this.pendingMatchEnd ?? { scores: m.scores, kills: m.kills, winner: m.match_winner });
      return;
    }
    if (!live) {
      this.wipeEl.className = 'bm-wipe closed';
      this.boardEl.classList.add('hidden');
      this.winnerId = null;
      this.send({ type: 'next' });
    }
  }

  private wipe(kind: 'open' | 'close'): Promise<void> {
    this.wipeEl.className = `bm-wipe ${kind === 'open' ? 'opening' : 'closing'}`;
    return sleep(kind === 'open' ? 650 : 550).then(() => {
      if (kind === 'open') this.wipeEl.className = 'bm-wipe hidden';
      else this.wipeEl.className = 'bm-wipe closed';
    });
  }

  private async showTitle(text: string, ms: number, last = false): Promise<void> {
    this.titleEl.textContent = text;
    this.titleEl.className = 'bm-title pop';
    void this.titleEl.offsetWidth;
    await sleep(ms);
    if (last) this.titleEl.className = 'bm-title hidden';
  }

  // Real game UIMenuRoundEnd: fade in 0.4 s, rows tally in player order (0.4 s per point, pip pops,
  // row punch-rotates, particle burst), winner of the match fades the others, then the crown moves.
  private async showScoreboard(m: any, tok: number): Promise<void> {
    const n = this.names.length;
    const goal = this.scoreGoal;
    this.boardEl.innerHTML = '';
    const rows: HTMLDivElement[] = [];
    for (let i = 0; i < n; i++) {
      const ch = getCharacter(i);
      const row = el('div', 'bm-row-score');
      row.style.setProperty('--c', ch.body);
      row.innerHTML = `<div class="bm-portrait" style="background:${ch.body}">${ch.emoji}<span class="bm-crown hidden">👑</span></div>
        <div class="bm-rowname">${esc(this.names[i])}</div><div class="bm-pips"></div>`;
      const pips = row.querySelector('.bm-pips') as HTMLDivElement;
      for (let k = 0; k < goal; k++) {
        const pip = el('span', 'bm-pip' + (k < this.shownScores[i] ? ' on' : ''));
        pips.append(pip);
      }
      if (this.leaders(this.shownScores).includes(i)) row.querySelector('.bm-crown')!.classList.remove('hidden');
      rows.push(row);
      this.boardEl.append(row);
    }
    this.boardEl.className = 'bm-board show';
    await sleep(400 + 200);
    for (let i = 0; i < n; i++) {
      while (this.shownScores[i] < this.scores[i]) {
        await sleep(TALLY_POINT_S * 1000);
        if (tok !== this.seqToken) return;
        this.shownScores[i]++;
        const pip = rows[i].querySelectorAll('.bm-pip')[this.shownScores[i] - 1] as HTMLElement | undefined;
        pip?.classList.add('on', 'pop');
        rows[i].classList.remove('punch');
        void rows[i].offsetWidth;
        rows[i].classList.add('punch');
        if (pip) this.burst(pip, getCharacter(i).body);
        if (m.match_winner === i && this.shownScores[i] >= goal) {
          rows.forEach((r, k) => k !== i && r.classList.add('faded'));
        }
      }
    }
    await sleep(400);
    // crown moves to the leader(s); none when more than half the rows tie
    const leaders = this.leaders(this.shownScores);
    rows.forEach((r, k) => {
      const crown = r.querySelector('.bm-crown') as HTMLElement;
      const want = leaders.includes(k);
      if (want && crown.classList.contains('hidden')) crown.className = 'bm-crown in';
      if (!want && !crown.classList.contains('hidden')) crown.className = 'bm-crown out';
    });
    await sleep(600 + 1400); // crown move + a beat to read the board (replaces the Continue button)
  }

  private leaders(s: number[]): number[] {
    const top = Math.max(...s);
    if (top <= 0) return [];
    const l = s.map((v, i) => (v === top ? i : -1)).filter((i) => i >= 0);
    return l.length > s.length / 2 ? [] : l;
  }

  private burst(at: HTMLElement, color: string): void {
    const r = at.getBoundingClientRect();
    const host = this.stageOverlay.getBoundingClientRect();
    for (let k = 0; k < 10; k++) {
      const d = el('span', 'bm-spark');
      const a = (k / 10) * Math.PI * 2;
      d.style.left = `${r.left - host.left + r.width / 2}px`;
      d.style.top = `${r.top - host.top + r.height / 2}px`;
      d.style.background = color;
      d.style.setProperty('--dx', `${Math.cos(a) * 34}px`);
      d.style.setProperty('--dy', `${Math.sin(a) * 34}px`);
      this.stageOverlay.append(d);
      window.setTimeout(() => d.remove(), 600);
    }
  }

  // Real game UIMenuMatchEnd: title pops, holds, slides up; players pop in one by one, winner last.
  private async showMatchEnd(m: any): Promise<void> {
    const tok = ++this.seqToken;
    this.phase = 'matchend';
    this.wipeEl.className = 'bm-wipe closed';
    const n = this.names.length;
    const w = m.winner as number;
    this.endEl.innerHTML = `<div class="bm-end-title">${esc(this.names[w] ?? '?')} WINS!</div><div class="bm-end-players"></div>
      <div class="bm-end-actions"><button class="btn btn-accent">↻ Rematch</button></div>`;
    this.endEl.className = 'bm-end show';
    this.statusEl.textContent = `Match over · ${this.names[w]} wins`;
    (this.endEl.querySelector('button') as HTMLButtonElement).addEventListener('click', () => this.start());
    const list = this.endEl.querySelector('.bm-end-players') as HTMLDivElement;
    const order = [...Array(n).keys()].sort((a, b) => m.scores[a] - m.scores[b]);
    await sleep(1800);
    for (const i of order) {
      if (tok !== this.seqToken) return;
      const ch = getCharacter(i);
      const card = el('div', 'bm-end-card pop' + (i === w ? ' winner' : ''));
      card.innerHTML = `<div class="bm-portrait" style="background:${ch.body}">${ch.emoji}</div>
        <div class="bm-rowname">${esc(this.names[i])}</div>
        <div class="bm-end-stat">${m.scores[i]} pts${this.isLive() ? '' : ` · ${m.kills?.[i] ?? 0} kills`}</div>`;
      list.append(card);
      await sleep(i === w ? 400 : 200);
    }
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
