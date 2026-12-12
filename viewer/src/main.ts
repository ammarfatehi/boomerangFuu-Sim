import { generateDemoReplay } from './demoReplay';
import { BOT_MODE_LABELS, PlaytestClient, type BotMode } from './playtest';
import { ArenaRenderer, type RenderOptions } from './renderer';
import { ArenaRenderer3D } from './renderer3d';
import type { LidarRayResult } from './lidar';
import {
  getCharacter,
  POWERUP_META,
  type ArenaData,
  type FrameSnapshot,
  type ReplayData,
  type SimEvent,
} from './types';

interface FeedItem {
  id: number;
  type: string;
  html: string;
  expiresAt: number;
}

interface StageRenderer {
  lastLidar: LidarRayResult[];
  resetEffects(): void;
  isHitstopped(): boolean;
  screenToWorld(clientX: number, clientY: number): { x: number; y: number };
  ingestFrame(frame: FrameSnapshot): void;
  stepVfx(dt: number): void;
  render(arena: ArenaData, frame: FrameSnapshot, opts: RenderOptions): void;
}

class SpectatorApp {
  private canvas3d = document.getElementById('arena-canvas-3d') as HTMLCanvasElement;
  private canvas2d = document.getElementById('arena-canvas-2d') as HTMLCanvasElement;
  private renderer2d = new ArenaRenderer(this.canvas2d);
  private renderer3d: ArenaRenderer3D | null = null;
  private viewMode: '3d' | '2d' = '3d';
  private webglAvailable = false;

  private mode: 'replay' | 'playtest' = 'replay';
  private replay: ReplayData | null = null;
  private liveArena: ArenaData | null = null;
  private liveFrame: FrameSnapshot | null = null;
  private liveWinner: number | null = null;
  private liveActivePlayers = 1;
  private liveBotMode: BotMode = 'solo';

  private frameIdx = 0;
  private frameAccumulator = 0;
  private playing = true;
  private speed = 1;
  private debug = false;
  private selectedPlayerId = 0;

  private feed: FeedItem[] = [];
  private nextFeedId = 1;
  private lastFeedTick = -1;
  private lastRosterKey = '';
  private toastTimer: number | null = null;

  private playtest: PlaytestClient;

  // DOM refs
  private tabReplay = document.getElementById('tab-replay') as HTMLButtonElement;
  private tabPlaytest = document.getElementById('tab-playtest') as HTMLButtonElement;
  private replayControls = document.getElementById('replay-controls') as HTMLDivElement;
  private playtestControls = document.getElementById('playtest-controls') as HTMLDivElement;
  private btnPlay = document.getElementById('btn-play') as HTMLButtonElement;
  private btnStepBack = document.getElementById('btn-step-back') as HTMLButtonElement;
  private btnStepFwd = document.getElementById('btn-step-fwd') as HTMLButtonElement;
  private btnDemo = document.getElementById('btn-demo') as HTMLButtonElement;
  private btnViewMode = document.getElementById('btn-view-mode') as HTMLButtonElement;
  private btnDebug = document.getElementById('btn-debug') as HTMLButtonElement;
  private btnReplayAgain = document.getElementById('btn-replay-again') as HTMLButtonElement;
  private fileInput = document.getElementById('file-input') as HTMLInputElement;
  private urlInput = document.getElementById('url-input') as HTMLInputElement;
  private btnLoadUrl = document.getElementById('btn-load-url') as HTMLButtonElement;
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
  private debugPanelEl = document.getElementById('debug-panel') as HTMLDivElement;
  private debugTargetEl = document.getElementById('debug-target-label') as HTMLSpanElement;
  private debugStatsEl = document.getElementById('debug-stats') as HTMLDivElement;
  private statusToastEl = document.getElementById('status-toast') as HTMLDivElement;

  private arenaSelect = document.getElementById('arena-select') as HTMLSelectElement;
  private botModeSelect = document.getElementById('bot-mode-select') as HTMLSelectElement;
  private btnWsConnect = document.getElementById('btn-ws-connect') as HTMLButtonElement;
  private btnWsRestart = document.getElementById('btn-ws-restart') as HTMLButtonElement;
  private btnWsDisconnect = document.getElementById('btn-ws-disconnect') as HTMLButtonElement;
  private wsStatusEl = document.getElementById('ws-status') as HTMLDivElement;

  constructor() {
    this.init3D();
    this.playtest = new PlaytestClient({
      onStatus: (state, text) => {
        this.wsStatusEl.textContent = text;
        this.wsStatusEl.className =
          'pill ' + (state === 'connected' ? 'pill-good' : state === 'error' ? 'pill-warn' : 'pill-dark');
        this.btnWsRestart.disabled = state !== 'connected';
        this.btnWsDisconnect.classList.toggle('hidden', state !== 'connected');
      },
      onInit: (arena, frame, activePlayers, botMode) => {
        this.liveArena = arena;
        this.liveFrame = frame;
        this.liveWinner = null;
        this.liveActivePlayers = activePlayers;
        this.liveBotMode = botMode;
        this.lastRosterKey = '';
        this.renderer.resetEffects();
        this.clearFeed();
        this.winnerBannerEl.classList.add('hidden');
        this.showToast(`Live match (${BOT_MODE_LABELS[botMode] ?? botMode}) on ${arena.name}`);
      },
      onFrame: (frame, winnerId, done) => {
        this.liveFrame = frame;
        this.renderer.ingestFrame(frame);
        this.ingestFeedEvents(frame);
        if (done) {
          this.liveWinner = winnerId;
          const subtitle =
            this.liveBotMode === 'solo'
              ? 'Solo run ended — press R to respawn!'
              : 'Press R for instant rematch!';
          this.showWinner(winnerId, subtitle);
        } else {
          this.winnerBannerEl.classList.add('hidden');
        }
      },
      onError: (msg) => {
        this.showToast(msg, 5000);
      },
    });

    this.bindEvents();
    this.bootstrap();
    requestAnimationFrame(this.loop);
  }

  private init3D(): void {
    if (ArenaRenderer3D.isWebGLAvailable()) {
      try {
        this.renderer3d = new ArenaRenderer3D(this.canvas3d);
        this.webglAvailable = true;
        this.setViewMode('3d', false);
        return;
      } catch {
        this.renderer3d = null;
      }
    }
    this.webglAvailable = false;
    this.btnViewMode.disabled = true;
    this.btnViewMode.title = 'WebGL unavailable — running 2D Canvas fallback';
    this.setViewMode('2d', false);
  }

  private get renderer(): StageRenderer {
    return this.viewMode === '3d' && this.renderer3d ? this.renderer3d : this.renderer2d;
  }

  private setViewMode(next: '3d' | '2d', notify = true): void {
    if (next === '3d' && !this.renderer3d) {
      next = '2d';
    }
    this.viewMode = next;
    const is3d = next === '3d';
    this.canvas3d.classList.toggle('hidden', !is3d);
    this.canvas2d.classList.toggle('hidden', is3d);
    this.btnViewMode.classList.toggle('active', is3d);
    this.btnViewMode.textContent = is3d ? '🧊 3D [3]' : '🗺️ 2D [3]';
    this.renderer.resetEffects();
    if (notify) {
      this.showToast(is3d ? 'Switched to 3D Isometric WebGL view' : 'Switched to 2D Top-Down Canvas view', 1800);
    }
  }

  private toggleViewMode(): void {
    if (!this.webglAvailable) {
      this.showToast('WebGL unavailable — using 2D Canvas fallback', 2500);
      return;
    }
    this.setViewMode(this.viewMode === '3d' ? '2d' : '3d');
  }

  private async bootstrap(): Promise<void> {
    const params = new URLSearchParams(window.location.search);
    const replayUrl = params.get('replay');
    if (replayUrl) {
      this.urlInput.value = replayUrl;
      const ok = await this.loadReplayFromUrl(replayUrl);
      if (ok) return;
    }
    this.loadDemo();
  }

  private bindEvents(): void {
    this.tabReplay.addEventListener('click', () => this.setMode('replay'));
    this.tabPlaytest.addEventListener('click', () => this.setMode('playtest'));

    this.btnDemo.addEventListener('click', () => {
      this.setMode('replay');
      this.loadDemo();
    });

    this.btnViewMode.addEventListener('click', () => this.toggleViewMode());
    this.btnDebug.addEventListener('click', () => this.toggleDebug());

    this.rosterListEl.addEventListener('click', (e) => {
      const card = (e.target as HTMLElement | null)?.closest<HTMLDivElement>('.roster-card');
      if (card) {
        this.selectedPlayerId = Number(card.dataset.pid ?? '0');
        this.lastRosterKey = '';
      }
    });

    this.btnPlay.addEventListener('click', () => this.togglePlay());
    this.btnStepBack.addEventListener('click', () => this.stepFrame(-1));
    this.btnStepFwd.addEventListener('click', () => this.stepFrame(1));
    this.btnReplayAgain.addEventListener('click', () => {
      if (this.mode === 'playtest') {
        this.playtest.restart(this.arenaSelect.value, this.getSelectedBotMode());
      } else {
        this.seekTo(0);
        this.setPlaying(true);
      }
    });

    document.querySelectorAll<HTMLButtonElement>('.speed-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const s = Number(btn.dataset.speed ?? '1');
        this.speed = s;
        document.querySelectorAll('.speed-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    this.scrubber.addEventListener('input', () => {
      this.seekTo(Number(this.scrubber.value));
    });

    this.fileInput.addEventListener('change', async () => {
      const file = this.fileInput.files?.[0];
      if (!file) return;
      await this.loadReplayFile(file);
      this.fileInput.value = '';
    });

    this.btnLoadUrl.addEventListener('click', () => {
      const url = this.urlInput.value.trim();
      if (url) {
        this.setMode('replay');
        void this.loadReplayFromUrl(url);
      }
    });

    this.urlInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') this.btnLoadUrl.click();
    });

    // Drag & drop replay JSON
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
        this.setMode('replay');
        await this.loadReplayFile(file);
      }
    });

    // Playtest UI buttons & dropdowns
    this.btnWsConnect.addEventListener('click', () => {
      this.playtest.connect(this.arenaSelect.value, this.getSelectedBotMode());
    });
    this.btnWsRestart.addEventListener('click', () => {
      this.playtest.restart(this.arenaSelect.value, this.getSelectedBotMode());
    });
    this.btnWsDisconnect.addEventListener('click', () => {
      this.playtest.disconnect();
    });
    this.arenaSelect.addEventListener('change', () => {
      if (this.playtest.connected) {
        this.playtest.restart(this.arenaSelect.value, this.getSelectedBotMode());
      }
    });
    this.botModeSelect.addEventListener('change', () => {
      if (this.playtest.connected) {
        this.playtest.restart(this.arenaSelect.value, this.getSelectedBotMode());
      }
    });

    // Canvas mouse events (aiming & throwing/slashing in playtest — works in both 3D & 2D)
    for (const c of [this.canvas3d, this.canvas2d]) {
      c.addEventListener('mousemove', (e) => {
        if (this.mode === 'playtest') {
          this.playtest.mouseWorld = this.renderer.screenToWorld(e.clientX, e.clientY);
        }
      });
      c.addEventListener('mousedown', (e) => {
        if (this.mode === 'playtest') {
          e.preventDefault();
          this.playtest.handleMouseDown(e.button);
        }
      });
      c.addEventListener('contextmenu', (e) => {
        if (this.mode === 'playtest') e.preventDefault();
      });
    }
    window.addEventListener('mouseup', (e) => {
      if (this.mode === 'playtest') {
        this.playtest.handleMouseUp(e.button);
      }
    });

    // Keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'SELECT')) return;

      if (e.code === 'Digit3') {
        e.preventDefault();
        this.toggleViewMode();
        return;
      }

      if (e.code === 'KeyD' && this.mode === 'replay') {
        e.preventDefault();
        this.toggleDebug();
        return;
      }

      if (this.mode === 'playtest') {
        if (e.code === 'KeyR') {
          e.preventDefault();
          this.playtest.restart(this.arenaSelect.value, this.getSelectedBotMode());
          return;
        }
        if (e.code === 'KeyB' || (e.code === 'KeyD' && e.ctrlKey)) {
          e.preventDefault();
          this.toggleDebug();
          return;
        }
        if (this.playtest.handleKeyDown(e.code)) {
          e.preventDefault();
        }
        return;
      }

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

    window.addEventListener('keyup', (e) => {
      if (this.mode === 'playtest') {
        this.playtest.handleKeyUp(e.code);
      }
    });
  }

  private getSelectedBotMode(): BotMode {
    const val = this.botModeSelect.value as BotMode;
    return val in BOT_MODE_LABELS ? val : 'solo';
  }

  private async setMode(next: 'replay' | 'playtest'): Promise<void> {
    this.mode = next;
    this.tabReplay.classList.toggle('active', next === 'replay');
    this.tabPlaytest.classList.toggle('active', next === 'playtest');
    this.tabReplay.setAttribute('aria-selected', String(next === 'replay'));
    this.tabPlaytest.setAttribute('aria-selected', String(next === 'playtest'));
    this.replayControls.classList.toggle('hidden', next !== 'replay');
    this.playtestControls.classList.toggle('hidden', next !== 'playtest');
    this.winnerBannerEl.classList.add('hidden');

    if (next === 'playtest') {
      const prev = this.arenaSelect.value;
      const arenas = await this.playtest.fetchArenas();
      const selected = arenas.includes(prev) ? prev : arenas[0] ?? 'rooms';
      this.arenaSelect.innerHTML = arenas
        .map((a) => `<option value="${a}"${a === selected ? ' selected' : ''}>${a}</option>`)
        .join('');
      this.arenaSelect.value = selected;
    } else {
      this.playtest.disconnect();
    }
  }

  private toggleDebug(): void {
    this.debug = !this.debug;
    this.btnDebug.classList.toggle('active', this.debug);
    this.debugPanelEl.classList.toggle('hidden', !this.debug);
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

  private loadDemo(): void {
    const demo = generateDemoReplay(2026);
    this.setReplay(demo, 'Loaded built-in 6-player demo');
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

    const halfDiag =
      Math.hypot(arena.bounds.max_x - arena.bounds.min_x, arena.bounds.max_y - arena.bounds.min_y) *
      0.5;
    this.zoneBadge.classList.toggle('hidden', frame.zone_radius >= halfDiag + 0.5);

    if (this.mode === 'replay' && this.replay) {
      this.scrubber.value = String(this.frameIdx);
      this.tickReadout.textContent = `Tick ${frame.tick} / ${this.replay.duration_ticks} (${hz} Hz)`;
    }

    const visiblePlayers = frame.players.filter((p) => p.id < activePlayers);

    // Update fighter roster cards only when state changes (preserves DOM click stability)
    const rosterKey =
      `${this.selectedPlayerId}|${activePlayers}|` +
      visiblePlayers
        .map((p) => `${p.id}:${p.alive ? 1 : 0}:${p.kills}:${p.boomerangs_held}:${p.shield ? 1 : 0}:${p.powerups.join(',')}`)
        .join(';');
    if (rosterKey !== this.lastRosterKey) {
      this.lastRosterKey = rosterKey;
      this.rosterListEl.innerHTML = visiblePlayers
        .map((p) => {
          const ch = getCharacter(p.id);
          const sel = p.id === this.selectedPlayerId ? 'selected' : '';
          const dead = p.alive ? '' : 'dead';
          const puChips = p.powerups
            .map((pu) => {
              const m = POWERUP_META[pu];
              return m ? `<span class="pu-chip" title="${m.label}">${m.emoji}</span>` : '';
            })
            .join('');
          const rangs = '🪃'.repeat(Math.max(0, p.boomerangs_held)) || '—';
          return `
            <div class="roster-card ${sel} ${dead}" data-pid="${p.id}">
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

    // Update debug stats panel
    if (this.debug) {
      const target = frame.players.find((p) => p.id === this.selectedPlayerId) ?? frame.players[0];
      if (target) {
        const ch = getCharacter(target.id);
        this.debugTargetEl.textContent = `P${target.id} ${ch.name}`;
        const minWall = this.renderer.lastLidar.reduce((m, r) => Math.min(m, r.wallDist), Infinity);
        const minHaz = this.renderer.lastLidar.reduce((m, r) => Math.min(m, r.hazardDist), Infinity);
        this.debugStatsEl.textContent = [
          `pos:    (${target.x.toFixed(2)}, ${target.y.toFixed(2)})`,
          `vel:    (${target.vx.toFixed(2)}, ${target.vy.toFixed(2)})`,
          `facing: ${((target.facing * 180) / Math.PI).toFixed(1)} deg`,
          `rangs:  ${target.boomerangs_held} | chg: ${(target.charge_level * 100).toFixed(0)}%`,
          `zone_r: ${frame.zone_radius.toFixed(2)}`,
          `lidar16 min_wall: ${Number.isFinite(minWall) ? minWall.toFixed(2) : '—'}`,
          `lidar16 min_haz:  ${Number.isFinite(minHaz) && minHaz < 50 ? minHaz.toFixed(2) : 'clear'}`,
        ].join('\n');
      }
    }
  }

  private lastRafTime = performance.now();

  private loop = (now: number): void => {
    const dt = Math.min(0.05, (now - this.lastRafTime) / 1000);
    this.lastRafTime = now;

    this.renderer.stepVfx(dt);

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
      this.renderer.render(this.replay.arena, frame, {
        debug: this.debug,
        selectedPlayerId: this.selectedPlayerId,
        playtestMode: false,
      });
      this.updateHud(this.replay.arena, frame, hz);
    } else if (this.mode === 'playtest' && this.liveArena && this.liveFrame) {
      this.renderer.render(this.liveArena, this.liveFrame, {
        debug: this.debug,
        selectedPlayerId: 0,
        activePlayers: this.liveActivePlayers,
        mouseWorld: this.playtest.mouseWorld,
        playtestMode: true,
      });
      this.updateHud(this.liveArena, this.liveFrame, 60, this.liveActivePlayers);
      if (this.liveWinner !== null) {
        // Banner managed by onFrame
      }
    }

    this.renderFeedDom();
    requestAnimationFrame(this.loop);
  };
}

new SpectatorApp();
