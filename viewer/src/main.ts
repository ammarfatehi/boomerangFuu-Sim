import { BotMatchController } from './botmatch';
import { blendFrames, LiveClock } from './liveClock';
import { ArenaRenderer3D, suddenDeathRect } from './renderer3d';
import { RoundScreens } from './roundScreens';
import {
  getCharacter,
  POWERUP_META,
  type ArenaData,
  type FrameSnapshot,
  type ReplayData,
  type SimEvent,
  slotCharacterKey } from './types';

interface FeedItem {
  id: number;
  type: string;
  html: string;
  expiresAt: number;
}

type AppMode = 'replay' | 'botmatch';

class SpectatorApp {
  private canvas3d = document.getElementById('arena-canvas-3d') as HTMLCanvasElement;
  private renderer: ArenaRenderer3D;
  /** The game's start, score and win screens. */
  private screens: RoundScreens;

  private mode: AppMode = 'replay';
  private replay: ReplayData | null = null;
  /** Smooths what the server sends; see liveClock.ts. */
  private clock = new LiveClock();

  private frameIdx = 0;
  private frameAccumulator = 0;
  private playing = true;
  private speed = 1;

  private feed: FeedItem[] = [];
  private nextFeedId = 1;
  private lastFeedTick = -1;
  private lastRosterKey = '';
  private toastTimer: number | null = null;

  // DOM refs
  private tabReplay = document.getElementById('tab-replay') as HTMLButtonElement;
  private tabBotMatch = document.getElementById('tab-botmatch') as HTMLButtonElement;
  private botMatch!: BotMatchController;
  private replayControls = document.getElementById('replay-controls') as HTMLDivElement;
  private replayEmptyEl = document.getElementById('replay-empty') as HTMLDivElement;

  private btnPlay = document.getElementById('btn-play') as HTMLButtonElement;
  private btnStepBack = document.getElementById('btn-step-back') as HTMLButtonElement;
  private btnStepFwd = document.getElementById('btn-step-fwd') as HTMLButtonElement;
  private btnReplayAgain = document.getElementById('btn-replay-again') as HTMLButtonElement;
  private fileInput = document.getElementById('file-input') as HTMLInputElement;

  private historyList = document.getElementById('history-list') as HTMLDivElement;
  private historyCount = document.getElementById('history-count') as HTMLSpanElement;

  private renderHistoryPanel(rows: Array<Record<string, unknown>>): void {
    if (!this.historyList) return;
    this.historyCount.textContent = String(rows.length);
    if (!rows.length) {
      this.historyList.innerHTML = '<div class="history-empty">Play a match — it saves here automatically.</div>';
      return;
    }
    this.historyList.innerHTML = rows
      .slice(0, 100)
      .map((h) => {
        const kills = (h.kills as number[] | undefined) ?? [];
        const id0 = String(h.file).split('/').pop()?.replace(/\.json$/, '') ?? '';
        if (h.source === 'botmatch') {
          const names = (h.names as string[] | undefined) ?? [];
          const rk = (h.round_kills as number[] | undefined) ?? kills;
          const secsB = (Number(h.ticks) / 60).toFixed(1);
          return `<div class="history-item" data-file="${h.file}" data-id="${id0}">
          <div class="history-row">
            <span class="history-res other">BOT</span>
            <span class="history-who">${names.join(' vs ')}</span>
            <span class="history-meta">${secsB}s</span>
          </div>
          <div class="history-details">
            <div>${String(h.time).slice(5, 16)} · ${h.arena} · round ${h.round}</div>
            <div>winner: ${h.winner ?? 'none'} · KOs ${names.map((n, i) => `${n} ${rk[i] ?? 0}`).join(', ')}</div>
            <div class="history-id">${id0}</div>
            <div class="history-actions">
              <button class="btn btn-xs btn-secondary" data-act="play">▶ Replay</button>
              <button class="btn btn-xs btn-secondary" data-act="copy">📋 Copy ID</button>
            </div>
          </div>
        </div>`;
        }
        const [cls, res] = h.human_won
          ? ['win', 'WIN']
          : h.end === 'finished'
            ? ['loss', 'LOSS']
            : ['other', String(h.end).toUpperCase()];
        const secs = (Number(h.ticks) / 60).toFixed(1);
        const vs = h.bot_mode === 'solo' ? 'solo' : `${h.bot_mode}${h.bot_model && h.bot_model !== '-' ? ` · ${h.bot_model}` : ''}`;
        const id = String(h.file).split('/').pop()?.replace(/\.json$/, '') ?? '';
        const who = h.bot_mode === 'solo' ? 'solo' : `vs ${h.bot_model && h.bot_model !== '-' ? h.bot_model : h.bot_mode}`;
        return `<div class="history-item" data-file="${h.file}" data-id="${id}">
          <div class="history-row">
            <span class="history-res ${cls}">${res}</span>
            <span class="history-who">${who}</span>
            <span class="history-meta">${secs}s</span>
          </div>
          <div class="history-details">
            <div>${String(h.time).slice(5, 16)} · ${h.arena} · ${vs}</div>
            <div>${kills[0] ?? 0} KO · ${h.ticks} ticks · ended: ${h.end}</div>
            <div class="history-id">${id}</div>
            <div class="history-actions">
              <button class="btn btn-xs btn-secondary" data-act="play">▶ Replay</button>
              <button class="btn btn-xs btn-secondary" data-act="copy">📋 Copy ID</button>
            </div>
          </div>
        </div>`;
      })
      .join('');
  }

  private async refreshHistory(): Promise<void> {
    try {
      const rows = (await fetch('/api/history').then((r) => r.json())) as Array<Record<string, unknown>>;
      this.renderHistoryPanel(rows);
    } catch {
      /* no history endpoint */
    }
  }
  private scrubber = document.getElementById('scrubber') as HTMLInputElement;
  private tickReadout = document.getElementById('tick-readout') as HTMLSpanElement;
  private arenaBadge = document.getElementById('arena-badge') as HTMLDivElement;
  private clockBadge = document.getElementById('clock-badge') as HTMLDivElement;
  private zoneBadge = document.getElementById('zone-badge') as HTMLDivElement;
  private killFeedEl = document.getElementById('kill-feed') as HTMLDivElement;
  private rosterListEl = document.getElementById('roster-list') as HTMLDivElement;
  private winnerBannerEl = document.getElementById('winner-banner') as HTMLDivElement;
  private winnerTitleEl = document.getElementById('winner-title') as HTMLDivElement;
  private winnerSubEl = document.getElementById('winner-sub') as HTMLDivElement;
  private dropOverlayEl = document.getElementById('drop-overlay') as HTMLDivElement;
  private statusToastEl = document.getElementById('status-toast') as HTMLDivElement;

  private soundBox = document.getElementById('sound-box') as HTMLDivElement;
  private btnSound = document.getElementById('btn-sound') as HTMLButtonElement;
  private btnMusic = document.getElementById('btn-music') as HTMLButtonElement;
  private soundLevel = document.getElementById('sound-level') as HTMLInputElement;

  constructor() {
    // WebGL is required (the 2D canvas fallback was removed: it lagged far behind the 3D view).
    this.renderer = new ArenaRenderer3D(this.canvas3d);
    this.screens = new RoundScreens(document.getElementById('canvas-wrap') as HTMLElement, this.canvas3d, this.renderer);
    this.botMatch = new BotMatchController(
      {
        onRoundInit: (_arena, frame) => {
          this.readyFor = '';
          this.renderer.resetEffects();
          this.clearFeed();
          this.lastRosterKey = '';
          this.clock.reset();
          this.clock.push(frame);
          this.renderer.ingestFrame(frame);
        },
        onFrame: (frame) => {
          this.clock.push(frame);
          this.renderer.ingestFrame(frame);
          this.ingestFeedEvents(frame);
          this.screens.frame(frame);
        },
        onGo: () => this.clock.reset(),
        onPreview: (frame) => {
          // the same players on the same map have nothing left to load
          const key = [this.botMatch.arena?.id, ...frame.players.map((p) => slotCharacterKey(p.id))].join();
          if (key !== this.readyFor) this.renderer.cover();
          this.readyFor = key;
          this.settled = 0;
          this.renderer.resetEffects();
          this.clearFeed();
          this.lastRosterKey = '';
          this.clock.reset();
          this.clock.push(frame);
        },
        screens: this.screens,
        sound: (event, value) => void this.renderer.sound.screen(event, value),
        toast: (msg, ms) => this.showToast(msg, ms),
      },
      document.getElementById('canvas-wrap') as HTMLElement,
    );
    this.screens.onHold = (on) => {
      this.frozen = null;
      this.clock.reset(); // the time it stood still is no delay
      if (this.botMatch.frame) this.clock.push(this.botMatch.frame);
      this.botMatch.hold(on);
    };
    this.screens.other = () => [['ui_quit_match', () => this.botMatch.quit()], ['ui_restart', () => this.botMatch.restart()]];
    this.bindEvents();
    this.bindSound();
    void this.bootstrap();
    requestAnimationFrame(this.loop);
  }

  /** What was on screen when the game was paused. */
  private frozen: FrameSnapshot | null = null;

  private async bootstrap(): Promise<void> {
    const params = new URLSearchParams(window.location.search);
    const replayUrl = params.get('replay');
    const mode = params.get('mode'); // "playtest" was a tab of its own: now you are one of the players
    let savedMode: string | null = null;
    try {
      savedMode = localStorage.getItem('bfu.mode');
    } catch {
      /* storage blocked */
    }
    if (mode === 'botmatch' || mode === 'playtest' || (mode !== 'replay' && !replayUrl && savedMode !== 'replay')) {
      const books = params.get('powerups_enabled') ?? params.get('powerups');
      this.botMatch.ask(mode === 'playtest', params.get('arena'), books === null ? null : !['0', 'false', 'off', 'no'].includes(books.trim().toLowerCase()));
      await this.setMode('botmatch');
      return;
    }

    if (replayUrl) {
      const ok = await this.loadReplayFromUrl(replayUrl);
      if (ok) return;
    }
    // Replay tab with nothing loaded: pick a game from history, Open Replay, or drop a file.
    await this.setMode('replay');
  }

  private bindEvents(): void {
    this.tabReplay.addEventListener('click', () => void this.setMode('replay'));
    this.tabBotMatch.addEventListener('click', () => void this.setMode('botmatch'));

    this.btnPlay.addEventListener('click', () => this.togglePlay());
    this.btnStepBack.addEventListener('click', () => this.stepFrame(-1));
    this.btnStepFwd.addEventListener('click', () => this.stepFrame(1));
    this.btnReplayAgain.addEventListener('click', () => {
      this.seekTo(0);
      this.setPlaying(true);
    });

    document.querySelectorAll<HTMLButtonElement>('.speed-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const s = Number(btn.dataset.speed ?? '1');
        this.speed = s;
        document.querySelectorAll('.speed-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    // Dragging the slider freezes playback, so the frame stays where you hold it (playback was still
    // advancing frameIdx underneath the drag, which made the slider and the scene jump around).
    this.scrubber.addEventListener('pointerdown', () => this.setPlaying(false));
    this.scrubber.addEventListener('keydown', () => this.setPlaying(false));
    this.scrubber.addEventListener('input', () => {
      this.setPlaying(false);
      this.seekTo(Number(this.scrubber.value));
    });

    this.fileInput.addEventListener('change', async () => {
      const file = this.fileInput.files?.[0];
      if (!file) return;
      await this.setMode('replay');
      await this.loadReplayFile(file);
      this.fileInput.value = '';
    });

    void this.refreshHistory();
    window.addEventListener('bfu-history-changed', () => void this.refreshHistory());
    this.historyList?.addEventListener('click', (e) => {
      const btn = (e.target as HTMLElement).closest('button') as HTMLButtonElement | null;
      const item = (e.target as HTMLElement).closest('.history-item') as HTMLElement | null;
      const url = item?.dataset.file;
      if (!url || !item) return;
      if (!btn) {
        const open = item.classList.contains('open');
        this.historyList.querySelectorAll('.history-item.open').forEach((el) => el.classList.remove('open'));
        item.classList.toggle('open', !open);
        return;
      }
      if (btn.dataset.act === 'copy') {
        const id = item.dataset.id ?? '';
        const done = (ok: boolean) => {
          btn.textContent = ok ? '✓ Copied' : '✗ Select ID above';
          setTimeout(() => (btn.textContent = '📋 Copy ID'), 1400);
        };
        const legacy = () => {
          const ta = document.createElement('textarea');
          ta.value = id;
          ta.style.position = 'fixed';
          ta.style.opacity = '0';
          document.body.appendChild(ta);
          ta.select();
          let ok = false;
          try {
            ok = document.execCommand('copy');
          } catch {
            ok = false;
          }
          ta.remove();
          done(ok);
        };
        if (navigator.clipboard?.writeText) {
          navigator.clipboard.writeText(id).then(() => done(true), legacy);
        } else {
          legacy();
        }
        return;
      }
      this.historyList.querySelectorAll('.history-item').forEach((el) => el.classList.toggle('active', el === item));
      void this.setMode('replay');
      void this.loadReplayFromUrl(url);
    });
    // Drag & drop a replay JSON onto the stage
    const wrap = document.getElementById('canvas-wrap') as HTMLDivElement;
    wrap.addEventListener('dragover', (e) => {
      e.preventDefault();
      this.dropOverlayEl.classList.remove('hidden');
    });
    wrap.addEventListener('dragleave', (e) => {
      if (e.target === this.dropOverlayEl) {
        this.dropOverlayEl.classList.add('hidden');
      }
    });
    wrap.addEventListener('drop', async (e) => {
      e.preventDefault();
      this.dropOverlayEl.classList.add('hidden');
      const file = e.dataTransfer?.files?.[0];
      if (file) {
        await this.setMode('replay');
        await this.loadReplayFile(file);
      }
    });

    // Never leave a clicked button focused: Space/Enter would re-trigger it mid-game.
    document.addEventListener('click', (e) => {
      const btn = (e.target as HTMLElement | null)?.closest('button');
      if (btn) btn.blur();
    });

    // Keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      const target = e.target as HTMLElement | null;
      const typing =
        target instanceof HTMLInputElement && !['checkbox', 'range', 'button', 'radio'].includes(target.type);
      if (typing) return;
      if (this.mode !== 'replay' && e.code === 'Escape' && !e.repeat) {
        this.screens.toggle();
        return;
      }
      // the screens around a round: Enter skips ahead or presses the button on show, Space only presses it
      if (this.mode !== 'replay' && !e.repeat && (e.code === 'Enter' || e.code === 'NumpadEnter' || e.code === 'Space') && this.screens.press(e.code !== 'Space')) {
        e.preventDefault();
        if (e.code !== 'Space') return;
      }
      if (this.mode === 'botmatch') {
        // all other keys belong to whoever plays (humanInput.ts), never to the replay hotkeys
        if (!this.botMatch.humans.running || e.repeat || e.ctrlKey || e.metaKey) return;
        if (e.code === 'KeyR') this.botMatch.restart();
        if (e.code === 'KeyP') this.togglePerfHud();
        return;
      }
      if (target && (target.tagName === 'INPUT' || target.tagName === 'SELECT')) return;

      // Replay mode hotkeys
      if (e.code === 'Space') {
        e.preventDefault();
        this.togglePlay();
      } else if (e.code === 'BracketLeft' || e.code === 'ArrowLeft') {
        e.preventDefault();
        this.stepFrame(-1);
      } else if (e.code === 'BracketRight' || e.code === 'ArrowRight') {
        e.preventDefault();
        this.stepFrame(1);
      }
    });

  }

  private async setMode(next: AppMode): Promise<void> {
    this.mode = next;
    try {
      localStorage.setItem('bfu.mode', next);
    } catch {
      /* storage blocked */
    }
    this.tabReplay.classList.toggle('active', next === 'replay');
    this.tabReplay.setAttribute('aria-selected', String(next === 'replay'));
    this.tabBotMatch.classList.toggle('active', next === 'botmatch');
    this.tabBotMatch.setAttribute('aria-selected', String(next === 'botmatch'));
    // the menu and the match have the whole page to themselves
    document.querySelector('.workspace')?.classList.toggle('whole', next === 'botmatch');

    this.replayControls.classList.toggle('hidden', next !== 'replay');
    this.winnerBannerEl.classList.add('hidden');
    this.syncReplayEmpty();

    if (next === 'botmatch') await this.botMatch.activate();
    else this.botMatch.deactivate();
  }


  /** Replay tab with nothing loaded shows how to get a game in. */
  private syncReplayEmpty(): void {
    const empty = this.mode === 'replay' && this.replay === null;
    this.replayEmptyEl.classList.toggle('hidden', !empty);
    // The canvas and roster still hold the last Live or Bot Match frame; hide them too.
    document.getElementById('hud-overlay-top')?.classList.toggle('hidden', empty);
    document.getElementById('roster-panel')?.classList.toggle('hidden', empty);
  }

  private togglePlay(): void {
    if (!this.replay) return;
    if (this.frameIdx >= this.replay.frames.length - 1) {
      this.seekTo(0);
      this.setPlaying(true);
    } else {
      this.setPlaying(!this.playing);
    }
  }

  /** Speaker button and volume; both appear only if the game's sounds have been exported. */
  private bindSound(): void {
    const s = this.renderer.sound;
    const show = (): void => {
      this.soundBox.classList.toggle('hidden', !s.available);
      this.btnSound.textContent = s.muted || s.volume === 0 ? '🔇' : '🔊';
      this.btnSound.setAttribute('aria-pressed', String(s.muted));
      this.soundLevel.value = String(Math.round(s.volume * 100));
      this.btnMusic.classList.toggle('hidden', !s.music.available);
      this.btnMusic.setAttribute('aria-pressed', String(s.music.muted));
    };
    s.onChange = show;
    let started = false;
    for (const press of ['pointerdown', 'keydown'] as const) this.btnSound.addEventListener(press, (e) => (started = !s.muted && e.timeStamp === s.wokenBy));
    this.btnSound.addEventListener('click', () => {
      if (!started) s.set(s.volume || 0.7, !s.muted);
      started = false;
      this.btnSound.blur(); // the keyboard goes on driving the fighter
    });
    this.btnMusic.addEventListener('click', () => {
      s.music.mute(!s.music.muted);
      show();
      this.btnMusic.blur();
    });
    this.soundLevel.addEventListener('input', () => s.set(Number(this.soundLevel.value) / 100, false));
    this.soundLevel.addEventListener('change', () => this.soundLevel.blur());
    show();
  }

  private setPlaying(val: boolean): void {
    this.playing = val;
    this.btnPlay.textContent = val ? '⏸' : '▶';
  }

  private stepFrame(delta: number): void {
    if (!this.replay) return;
    this.setPlaying(false);
    this.seekTo(Math.max(0, Math.min(this.replay.frames.length - 1, this.frameIdx + delta)));
  }

  private seekTo(idx: number): void {
    if (!this.replay) return;
    this.frameIdx = Math.max(0, Math.min(this.replay.frames.length - 1, idx));
    this.scrubber.value = String(this.frameIdx);
    this.frameAccumulator = 0;
    this.clearFeed();
    this.winnerBannerEl.classList.add('hidden');
    const frame = this.replay.frames[this.frameIdx];
    if (frame) {
      this.renderer.ingestFrame(frame);
    }
  }


  private async loadReplayFile(file: File): Promise<void> {
    try {
      const text = await file.text();
      const parsed = JSON.parse(text) as ReplayData;
      this.validateReplay(parsed);
      this.setReplay(parsed, `Loaded ${file.name}`);
    } catch (err) {
      this.showToast(`Failed to load replay: ${String(err)}`, 4500);
    }
  }

  private async loadReplayFromUrl(url: string): Promise<boolean> {
    try {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const parsed = (await resp.json()) as ReplayData;
      this.validateReplay(parsed);
      this.setReplay(parsed, `Loaded ${url}`);
      return true;
    } catch (err) {
      this.showToast(`Could not load ${url}: ${String(err)}`, 4500);
      return false;
    }
  }

  private validateReplay(data: ReplayData): void {
    if (!data || data.schema_version !== 1 || !data.arena || !Array.isArray(data.frames) || data.frames.length === 0) {
      throw new Error('Expected Replay JSON v1 with non-empty frames[] and arena');
    }
  }

  private setReplay(data: ReplayData, toastMsg: string): void {
    this.replay = data;
    this.frameIdx = 0;
    this.frameAccumulator = 0;
    this.scrubber.max = String(Math.max(0, data.frames.length - 1));
    this.scrubber.value = '0';
    this.renderer.resetEffects();
    this.clearFeed();
    this.winnerBannerEl.classList.add('hidden');
    this.setPlaying(true);
    this.syncReplayEmpty();
    this.showToast(toastMsg);
  }

  private clearFeed(): void {
    this.feed = [];
    this.lastFeedTick = -1;
    this.killFeedEl.innerHTML = '';
  }

  private ingestFeedEvents(frame: FrameSnapshot): void {
    if (frame.tick === this.lastFeedTick) return;
    this.lastFeedTick = frame.tick;

    const now = performance.now();
    for (const ev of frame.events) {
      const html = this.formatFeedEvent(ev);
      if (!html) continue;
      this.feed.unshift({
        id: this.nextFeedId++,
        type: ev.type,
        html,
        expiresAt: now + 4500,
      });
      if (this.feed.length > 6) this.feed.pop();
    }
  }

  private formatFeedEvent(ev: SimEvent): string | null {
    const killer = ev.killer_id !== null ? getCharacter(ev.killer_id) : null;
    const victim = ev.victim_id !== null ? getCharacter(ev.victim_id) : null;

    if (ev.type === 'kill' && victim) {
      const causeIcon =
        ev.cause === 'slash'
          ? '⚔️'
          : ev.cause === 'explosion'
            ? '💥'
            : ev.cause === 'water' || ev.cause === 'cliff'
              ? '🌊'
              : ev.cause === 'sudden_death'
                ? '⚡'
                : '🪃';
      if (killer) {
        return `<span style="color:${killer.accent}">${killer.emoji} ${killer.name}</span> ${causeIcon} <span style="color:${victim.accent}">${victim.emoji} ${victim.name}</span>`;
      }
      return `${causeIcon} <span style="color:${victim.accent}">${victim.emoji} ${victim.name}</span> eliminated (${ev.cause ?? 'hazard'})`;
    }
    if (ev.type === 'parry' && killer) {
      return `✨ <span style="color:${killer.accent}">${killer.emoji} ${killer.name}</span> PARRIED a boomerang!`;
    }
    if (ev.type === 'shield_break' && victim) {
      return `🛡️ <span style="color:${victim.accent}">${victim.emoji} ${victim.name}</span> shield shattered!`;
    }
    if (ev.type === 'orbit_shield' && killer) {
      return `🛡️✨ <span style="color:${killer.accent}">${killer.emoji} ${killer.name}</span> earned an ORBIT SHIELD!`;
    }
    if (ev.type === 'orbiter_launch' && killer) {
      return `⚡ <span style="color:${killer.accent}">${killer.emoji} ${killer.name}</span> fired an ORBITAL THROW!`;
    }
    if (ev.type === 'explosion') {
      return `💥 Explosive boomerang detonated!`;
    }
    return null;
  }

  private renderFeedDom(): void {
    const now = performance.now();
    let changed = false;
    for (let i = this.feed.length - 1; i >= 0; i--) {
      if (this.feed[i].expiresAt < now) {
        this.feed.splice(i, 1);
        changed = true;
      }
    }
    if (changed || this.killFeedEl.childElementCount !== this.feed.length) {
      this.killFeedEl.innerHTML = this.feed
        .map((item) => `<div class="kill-entry event-${item.type}">${item.html}</div>`)
        .join('');
    }
  }

  private showWinner(winnerId: number | null, subText: string): void {
    if (winnerId !== null) {
      const ch = getCharacter(winnerId);
      this.winnerTitleEl.textContent = `${ch.emoji} ${ch.name.toUpperCase()} WINS!`;
      this.winnerTitleEl.style.color = ch.accent;
    } else {
      this.winnerTitleEl.textContent = 'DRAW ROUND!';
      this.winnerTitleEl.style.color = '#f8fafc';
    }
    this.winnerSubEl.textContent = subText;
    this.btnReplayAgain.textContent = '↻ Watch again';
    this.winnerBannerEl.classList.remove('hidden');
  }

  private showToast(msg: string, ms = 2600): void {
    this.statusToastEl.textContent = msg;
    this.statusToastEl.classList.remove('hidden');
    if (this.toastTimer !== null) window.clearTimeout(this.toastTimer);
    this.toastTimer = window.setTimeout(() => {
      this.statusToastEl.classList.add('hidden');
    }, ms);
  }

  private updateHud(
    arena: ArenaData,
    frame: FrameSnapshot,
    hz: number,
    activePlayers = frame.players.length,
  ): void {
    this.arenaBadge.textContent = `Arena: ${arena.name}`;
    const sec = frame.tick / hz;
    const mins = Math.floor(sec / 60);
    const rem = (sec % 60).toFixed(1).padStart(4, '0');
    this.clockBadge.textContent = `${String(mins).padStart(2, '0')}:${rem}`;

    // Sudden death is the game's shrinking live_bounds rectangle (as the renderer draws it).
    this.zoneBadge.classList.toggle('hidden', suddenDeathRect(arena, frame.live_bounds) === null);

    if (this.mode === 'replay' && this.replay) {
      this.scrubber.value = String(this.frameIdx);
      this.tickReadout.textContent = `Tick ${frame.tick} / ${this.replay.duration_ticks} (${hz} Hz)`;
    }

    const visiblePlayers = frame.players.filter((p) => p.id < activePlayers);

    // Update fighter roster cards only when state changes (preserves DOM click stability)
    const rosterKey =
      `${activePlayers}|` +
      visiblePlayers
        .map((p) => `${p.id}:${p.alive ? 1 : 0}:${p.kills}:${p.boomerangs_held}:${p.shield ? 1 : 0}:${p.powerups.join(',')}`)
        .join(';');
    if (rosterKey !== this.lastRosterKey) {
      this.lastRosterKey = rosterKey;
      this.rosterListEl.innerHTML = visiblePlayers
        .map((p) => {
          const ch = getCharacter(p.id);
          const dead = p.alive ? '' : 'dead';
          const puChips = p.powerups
            .map((pu) => {
              const m = POWERUP_META[pu];
              return m ? `<span class="pu-chip" title="${m.label}">${m.emoji}</span>` : '';
            })
            .join('');
          const rangs = '🪃'.repeat(Math.max(0, p.boomerangs_held)) || '—';
          return `
            <div class="roster-card ${dead}" data-pid="${p.id}">
              <div class="roster-left">
                <div class="avatar-dot" style="background:${ch.body}">${ch.emoji}</div>
                <div>
                  <div class="roster-name">${ch.name} <span style="opacity:0.6;font-size:11px">P${p.id}</span></div>
                  <div class="roster-meta">
                    <span>${p.alive ? rangs : 'KO'}</span>
                    ${p.shield ? '<span>🛡️</span>' : ''}
                  </div>
                </div>
              </div>
              <div class="roster-right">
                <div class="kills-badge">${p.kills} KO</div>
                <div class="pu-row">${puChips}</div>
              </div>
            </div>
          `;
        })
        .join('');
    }

  }

  private lastRafTime = performance.now();

  private perfEl: HTMLDivElement | null = null;
  /** Diagnostics overlay (fps, render cost, input latency); off by default, P toggles it while you play. */
  private perfVisible = false;

  private togglePerfHud(): void {
    this.perfVisible = !this.perfVisible;
    this.perfEl?.classList.toggle('hidden', !this.perfVisible);
    this.showToast(this.perfVisible ? 'Performance readout on (P)' : 'Performance readout off (P)', 1400);
  }

  private perfFrames = 0;
  private perfRenderMs = 0;
  private perfMaxGap = 0;
  private perfLastFrame = 0;
  private perfWindowStart = 0;

  /** Small latency/perf overlay for whoever plays: FPS, render cost, input->draw latency. */
  private updatePerfHud(now: number, renderMs: number): void {
    if (!this.perfEl) {
      const el = document.createElement('div');
      el.id = 'perf-hud';
      el.style.cssText =
        'position:fixed;left:8px;bottom:8px;z-index:50;font:11px/1.35 ui-monospace,monospace;' +
        'color:#e8ffe0;background:rgba(0,0,0,.55);padding:4px 7px;border-radius:6px;pointer-events:none;white-space:pre';
      document.body.appendChild(el);
      this.perfEl = el;
      this.perfWindowStart = now;
    }
    if (this.perfLastFrame) this.perfMaxGap = Math.max(this.perfMaxGap, now - this.perfLastFrame);
    this.perfLastFrame = now;
    this.perfFrames++;
    this.perfRenderMs += renderMs;
    const span = now - this.perfWindowStart;
    if (span < 500) return;
    const lat = this.botMatch.humans.latencyReport();
    this.perfEl.textContent =
      `${((this.perfFrames * 1000) / span).toFixed(0)} fps · render ${(this.perfRenderMs / this.perfFrames).toFixed(1)}ms · worst gap ${this.perfMaxGap.toFixed(0)}ms\n` +
      `input→draw p50 ${lat.p50.toFixed(1)}ms p90 ${lat.p90.toFixed(1)}ms · ${lat.source}`;
    this.perfFrames = 0;
    this.perfRenderMs = 0;
    this.perfMaxGap = 0;
    this.perfWindowStart = now;
  }

  private settled = 0;
  private readyFor = '';
  /** A map that is not on show still needs drawing until all it takes is loaded, and a few pictures more. */
  private settling(): boolean {
    this.settled = this.renderer.covered || this.screens.phase !== 'off' ? 0 : this.settled + 1;
    return this.settled < 10;
  }

  /** One picture of a match, with the screens around it. */
  private drawRound(arena: ArenaData, smooth: () => FrameSnapshot | null, frame: FrameSnapshot, activePlayers: number, dt: number): void {
    const { screens } = this;
    if (!screens.covers) {
      let now = this.frozen;
      if (!now || !screens.held) now = screens.phase === 'intro' ? screens.cast(frame) : smooth() ?? frame;
      if (screens.held) this.frozen = now;
      this.renderer.render(arena, now, { activePlayers, winnerId: screens.happy, hidden: screens.hidden() });
      screens.drawn();
    }
    screens.update(dt);
  }

  private loop = (now: number): void => {
    requestAnimationFrame(this.loop); // first, so that an error in one picture does not stop all the others
    const dt = Math.min(0.1, (now - this.lastRafTime) / 1000);
    this.lastRafTime = now;

    this.renderer.stepVfx(this.screens.held ? 0 : dt * this.screens.timeScale);
    const bm = this.botMatch;
    const bmOn = this.mode === 'botmatch' && bm.running && !bm.inMenu;
    this.perfEl?.classList.toggle('hidden', !this.perfVisible || !bmOn || !bm.humans.running);
    document.getElementById('hud-overlay-top')!.classList.toggle('hidden', this.mode === 'botmatch' ? bm.inMenu : this.replay === null);
    this.renderer.updateSound(!this.screens.held && (bmOn || (this.mode === 'replay' && this.playing)));

    if (this.mode === 'replay' && this.replay && this.replay.frames.length > 0) {
      const hz = this.replay.hz || 60;
      if (this.playing) {
        if (!this.renderer.isHitstopped()) {
          this.frameAccumulator += dt * hz * this.speed;
          while (this.frameAccumulator >= 1) {
            this.frameAccumulator -= 1;
            if (this.frameIdx < this.replay.frames.length - 1) {
              this.frameIdx++;
              const f = this.replay.frames[this.frameIdx];
              this.renderer.ingestFrame(f);
              this.ingestFeedEvents(f);
            } else {
              this.setPlaying(false);
              this.showWinner(
                this.replay.winner_id,
                `Seed ${this.replay.seed} · ${(this.replay.duration_ticks / hz).toFixed(1)}s`,
              );
              break;
            }
          }
        }
      }

      const frame = this.replay.frames[this.frameIdx];
      // Draw between this tick and the next by the leftover accumulator, so motion is smooth on
      // displays faster than the replay's tick rate instead of snapping tick to tick.
      const next = this.replay.frames[this.frameIdx + 1];
      const drawn = this.playing && next ? blendFrames(frame, next, this.frameAccumulator, frame) : frame;
      this.renderer.render(this.replay.arena, drawn, {
        winnerId: this.frameIdx >= this.replay.frames.length - 1 ? this.replay.winner_id : null,
      });
      this.updateHud(this.replay.arena, frame, hz);
    } else if (this.mode === 'botmatch') {
      // behind the menu the first map gets ready, and is not drawn any longer once it is
      this.renderer.patient = bm.inMenu && !bm.running;
      if (bm.arena && bm.frame && !bm.inStats && (!bm.inMenu || this.settling())) {
        const me = bm.humans;
        me.pump(); // right before drawing
        const from = performance.now();
        this.drawRound(bm.arena, () => {
          const f = this.clock.at(me.seats, now);
          return f && me.predict(f);
        }, bm.frame, bm.frame.players.length, dt);
        if (me.running) {
          const to = performance.now();
          me.noteRendered(to);
          this.updatePerfHud(now, to - from);
        }
        if (!bm.inMenu) this.updateHud(bm.arena, bm.frame, 60);
      } else this.screens.update(dt);
      bm.updateMenu(dt, now);
    }

    this.renderFeedDom();
  };
}

const app = new SpectatorApp();
if ((import.meta as { env?: { DEV?: boolean } }).env?.DEV) Object.assign(window, { bfu: app }); // for the browser console and measuring scripts
