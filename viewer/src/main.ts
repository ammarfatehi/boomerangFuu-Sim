import * as THREE from 'three';
import { BIOME_LIST, getBiomeById } from './biomes';
import { CHARACTER_CATALOG, HAT_CATALOG } from './characterCatalog';
import { createDemoArena, generateDemoReplay } from './demoReplay';
import {
  createFighterRig,
  createShowcaseBiomeDiorama,
} from './meshes3d';
import { BOT_MODE_LABELS, PlaytestClient, type BotMode } from './playtest';
import {
  createReplicaHazardMesh,
  createReplicaPowerupMesh,
  createReplicaPropMesh,
  HAZARD_CATALOG,
  POWERUP_CATALOG,
  PROP_CATALOG,
} from './props3d';
import { ArenaRenderer, type RenderOptions } from './renderer';
import { ArenaRenderer3D } from './renderer3d';
import type { LidarRayResult } from './lidar';
import {
  getCharacter,
  POWERUP_META,
  type ArenaData,
  type ArenaManifestEntry,
  type FrameSnapshot,
  type ReplicaAssetCategory,
  type ReplicaAssetDef,
  type ReplicaCharacterDef,
  type ReplicaHatDef,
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
  ingestFrame(frame: FrameSnapshot): void;
  stepVfx(dt: number): void;
  render(arena: ArenaData, frame: FrameSnapshot, opts: RenderOptions): void;
}

type AppMode = 'replay' | 'playtest' | 'gallery';
type GalleryTab = 'characters' | 'assets' | 'maps';

function getAllCharacters(): ReplicaCharacterDef[] {
  return CHARACTER_CATALOG;
}

function getAllHats(): ReplicaHatDef[] {
  return [
    { id: 'none', name: 'No Hat (Default)', emoji: '✨', color: '#94a3b8' },
    ...HAT_CATALOG,
  ];
}

function getAllAssets(): ReplicaAssetDef[] {
  const biomes: ReplicaAssetDef[] = BIOME_LIST.map((b) => ({
    id: b.id,
    name: b.name,
    category: 'biome' as const,
    emoji: b.emoji,
    color: b.palette.floorHex,
    accent: b.palette.wallTopHex,
    description: b.description,
    gameplayRole: b.dlc ? `Biome (${b.dlc})` : 'Arena Biome',
  }));
  return [...POWERUP_CATALOG, ...HAZARD_CATALOG, ...PROP_CATALOG, ...biomes];
}

function buildPreviewFrameForArena(arena: ArenaData): FrameSnapshot {
  const midX = (arena.bounds.min_x + arena.bounds.max_x) * 0.5;
  const midY = (arena.bounds.min_y + arena.bounds.max_y) * 0.5;
  const spawns = arena.player_spawns.length > 0 ? arena.player_spawns : [{ x: midX, y: midY }];
  const players = spawns.slice(0, 6).map((sp, idx) => ({
    id: idx,
    x: sp.x,
    y: sp.y,
    vx: 0,
    vy: 0,
    facing: Math.atan2(midY - sp.y, midX - sp.x),
    alive: true,
    dashing: false,
    slashing: false,
    slash_timer: 0,
    charging: false,
    charge_level: 0,
    boomerangs_held: 1,
    shield: idx === 0,
    powerups: idx === 0 ? ['shield'] : [],
    kills: 0,
  }));

  const puKinds = POWERUP_CATALOG.map((p) => p.id);
  const powerups = (arena.powerup_spawns ?? []).slice(0, 8).map((sp, idx) => ({
    id: idx + 1,
    x: sp.x,
    y: sp.y,
    kind: puKinds[idx % puKinds.length] ?? 'shield',
  }));

  const halfDiag = Math.hypot(
    arena.bounds.max_x - arena.bounds.min_x,
    arena.bounds.max_y - arena.bounds.min_y,
  );

  return {
    tick: 0,
    zone_radius: halfDiag + 10,
    players,
    boomerangs: [],
    powerups,
    broken_prop_ids: [],
    events: [],
  };
}

class SpectatorApp {
  private canvas3d = document.getElementById('arena-canvas-3d') as HTMLCanvasElement;
  private canvas2d = document.getElementById('arena-canvas-2d') as HTMLCanvasElement;
  private renderer2d = new ArenaRenderer(this.canvas2d);
  private renderer3d: ArenaRenderer3D | null = null;
  private viewMode: '3d' | '2d' = '3d';
  private webglAvailable = false;

  private mode: AppMode = 'replay';
  private replay: ReplayData | null = null;
  private liveArena: ArenaData | null = null;
  private liveFrame: FrameSnapshot | null = null;
  // Previous server frame + arrival time, used to interpolate positions between 60 Hz ticks so
  // motion stays smooth on 120 Hz displays and when WebSocket frames arrive unevenly.
  private livePrevFrame: FrameSnapshot | null = null;
  private liveFrameAt = 0;
  private liveFrameGapMs = 1000 / 60;
  private liveWinner: number | null = null;
  private liveActivePlayers = 1;
  private liveBotMode: BotMode = 'solo';
  private livePowerupsEnabled = false;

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

  // Replica Gallery state
  private galleryTab: GalleryTab = 'characters';
  private galleryCharacters: ReplicaCharacterDef[] = getAllCharacters();
  private galleryHats: ReplicaHatDef[] = getAllHats();
  private galleryAssets: ReplicaAssetDef[] = getAllAssets();
  private galleryManifest: ArenaManifestEntry[] = [];
  private galleryArenaCache = new Map<string, ArenaData>();
  private galleryLoadedArena: ArenaData | null = null;
  private galleryLoadedFrame: FrameSnapshot | null = null;

  private galSelectedCharId = 'avocado';
  private galSelectedHatId = 'none';
  private galShowRang = true;
  private galSelectedAssetId = 'shield';
  private galAssetCat: 'all' | ReplicaAssetCategory = 'all';
  private galSelectedMapId = 'rooms';
  private galMapBiomeFilter = 'all';
  private galMapSourceFilter = 'all';
  private galSearchQuery = '';
  private galAutoSpin = true;
  private galLineupMode = false;
  private galArenaOrbitYaw = 0;
  private isDraggingStage = false;
  private dragLastX = 0;
  private dragLastY = 0;

  private playtest: PlaytestClient;

  // DOM refs
  private tabReplay = document.getElementById('tab-replay') as HTMLButtonElement;
  private tabPlaytest = document.getElementById('tab-playtest') as HTMLButtonElement;
  private tabGallery = document.getElementById('tab-gallery') as HTMLButtonElement;
  private replayControls = document.getElementById('replay-controls') as HTMLDivElement;
  private playtestControls = document.getElementById('playtest-controls') as HTMLDivElement;
  private galleryControls = document.getElementById('gallery-controls') as HTMLDivElement;
  private matchSidebar = document.getElementById('match-sidebar') as HTMLDivElement;
  private gallerySidebar = document.getElementById('gallery-sidebar') as HTMLDivElement;
  private hudOverlayTop = document.getElementById('hud-overlay-top') as HTMLDivElement;
  private galleryStageBadge = document.getElementById('gallery-stage-badge') as HTMLDivElement;
  private galleryStageTitle = document.getElementById('gallery-stage-title') as HTMLDivElement;
  private galleryStageSub = document.getElementById('gallery-stage-sub') as HTMLDivElement;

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
  private historySelect = document.getElementById('history-select') as HTMLSelectElement;

  private historyRefreshPending = false;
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
        const [cls, res] = h.human_won
          ? ['win', 'WIN']
          : h.end === 'finished'
            ? ['loss', 'LOSS']
            : ['other', String(h.end).toUpperCase()];
        const secs = (Number(h.ticks) / 60).toFixed(1);
        const vs = h.bot_mode === 'solo' ? 'solo' : `${h.bot_mode} · ${h.bot_model}`;
        const id = String(h.file).split('/').pop()?.replace(/\.json$/, '') ?? '';
        const who = h.bot_mode === 'solo' ? 'solo' : `vs ${h.bot_model}`;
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
      const opts = rows.map((h) => {
        const kills = (h.kills as number[] | undefined) ?? [];
        const res = h.human_won ? 'WIN' : h.end === 'finished' ? 'loss' : String(h.end);
        const label = `${String(h.time).slice(5, 16)} · ${h.bot_model} · ${h.bot_mode} · ${h.arena} · ${res} · ${kills[0] ?? 0}K`;
        return `<option value="${h.file}">${label}</option>`;
      });
      this.historySelect.innerHTML = `<option value="">📜 Game history (${rows.length})…</option>` + opts.join('');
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
  private debugPanelEl = document.getElementById('debug-panel') as HTMLDivElement;
  private debugTargetEl = document.getElementById('debug-target-label') as HTMLSpanElement;
  private debugStatsEl = document.getElementById('debug-stats') as HTMLDivElement;
  private statusToastEl = document.getElementById('status-toast') as HTMLDivElement;

  private arenaSelect = document.getElementById('arena-select') as HTMLSelectElement;
  private botModeSelect = document.getElementById('bot-mode-select') as HTMLSelectElement;
  private botModelSelect = document.getElementById('bot-model-select') as HTMLSelectElement;
  private powerupsToggle = document.getElementById('powerups-toggle') as HTMLInputElement;
  private powerupsToggleState = document.getElementById('powerups-toggle-state') as HTMLSpanElement;
  private powerupLegendBadge = document.getElementById('powerup-legend-badge') as HTMLSpanElement;
  private powerupLegendGrid = document.getElementById('powerup-legend-grid') as HTMLDivElement;
  private btnWsRestart = document.getElementById('btn-ws-restart') as HTMLButtonElement;
  private wsStatusEl = document.getElementById('ws-status') as HTMLDivElement;

  // Gallery DOM refs
  private gtabCharacters = document.getElementById('gtab-characters') as HTMLButtonElement;
  private gtabAssets = document.getElementById('gtab-assets') as HTMLButtonElement;
  private gtabMaps = document.getElementById('gtab-maps') as HTMLButtonElement;
  private btnGalPrev = document.getElementById('btn-gal-prev') as HTMLButtonElement;
  private btnGalNext = document.getElementById('btn-gal-next') as HTMLButtonElement;
  private btnGalSpin = document.getElementById('btn-gal-spin') as HTMLButtonElement;
  private btnGalLayout = document.getElementById('btn-gal-layout') as HTMLButtonElement;
  private galCharTools = document.getElementById('gal-char-tools') as HTMLDivElement;
  private galAssetTools = document.getElementById('gal-asset-tools') as HTMLDivElement;
  private galMapTools = document.getElementById('gal-map-tools') as HTMLDivElement;
  private galHatSelect = document.getElementById('gal-hat-select') as HTMLSelectElement;
  private btnGalHatCycle = document.getElementById('btn-gal-hat-cycle') as HTMLButtonElement;
  private btnGalRang = document.getElementById('btn-gal-rang') as HTMLButtonElement;
  private galAssetFilters = document.getElementById('gal-asset-filters') as HTMLDivElement;
  private galBiomeFilter = document.getElementById('gal-biome-filter') as HTMLSelectElement;
  private galSourceFilter = document.getElementById('gal-source-filter') as HTMLSelectElement;
  private btnGalPlayMap = document.getElementById('btn-gal-play-map') as HTMLButtonElement;
  private galCounter = document.getElementById('gal-counter') as HTMLDivElement;
  private galDetailHeading = document.getElementById('gal-detail-heading') as HTMLHeadingElement;
  private galDetailTag = document.getElementById('gal-detail-tag') as HTMLSpanElement;
  private galDetailBody = document.getElementById('gal-detail-body') as HTMLDivElement;
  private galListHeading = document.getElementById('gal-list-heading') as HTMLHeadingElement;
  private galListCount = document.getElementById('gal-list-count') as HTMLSpanElement;
  private galSearch = document.getElementById('gal-search') as HTMLInputElement;
  private galItemList = document.getElementById('gal-item-list') as HTMLDivElement;

  constructor() {
    this.init3D();
    this.playtest = new PlaytestClient({
      onStatus: (state, text) => {
        this.wsStatusEl.textContent = text;
        this.wsStatusEl.className =
          'pill ' + (state === 'connected' ? 'pill-good' : state === 'error' ? 'pill-warn' : 'pill-dark');
        this.btnWsRestart.disabled = state !== 'connected';
        // No connect/disconnect buttons: while the Live tab is open, a dropped or failed
        // connection (e.g. the server restarted) retries by itself.
        if ((state === 'disconnected' || state === 'error') && this.mode === 'playtest') {
          window.clearTimeout(this.reconnectTimer);
          this.reconnectTimer = window.setTimeout(() => {
            if (this.mode === 'playtest' && !this.playtest.connected) this.connectPlaytest();
          }, 1000);
        }
      },
      onInit: (arena, frame, activePlayers, botMode, powerupsEnabled) => {
        this.liveArena = arena;
        this.liveFrame = frame;
        this.livePrevFrame = null;
        this.liveWinner = null;
        this.liveActivePlayers = activePlayers;
        this.liveBotMode = botMode;
        this.syncPowerupsUI(powerupsEnabled);
        this.lastRosterKey = '';
        this.renderer.resetEffects();
        this.clearFeed();
        this.winnerBannerEl.classList.add('hidden');
        const puSuffix = powerupsEnabled ? '' : ' · Powerups Off';
        this.showToast(`Live match (${BOT_MODE_LABELS[botMode] ?? botMode}${puSuffix}) on ${arena.name}`);
      },
      onModels: (models, selected) => {
        this.botModelSelect.innerHTML = models
          .map((m) => `<option value="${m}"${m === selected ? ' selected' : ''}>${m}</option>`)
          .join('');
      },
      onSettings: (powerupsEnabled) => {
        this.syncPowerupsUI(powerupsEnabled);
        this.showToast(`Powerups ${powerupsEnabled ? 'enabled' : 'disabled'}`, 1800);
      },
      onFrame: (frame, winnerId, done) => {
        if (done && !this.historyRefreshPending) {
          this.historyRefreshPending = true;
          setTimeout(() => {
            this.historyRefreshPending = false;
            void this.refreshHistory();
          }, 800);
        }
        const now = performance.now();
        if (this.liveFrame) {
          // Smoothed arrival gap; clamp so a stall doesn't freeze the blend for long.
          const gap = Math.min(50, Math.max(8, now - this.liveFrameAt));
          this.liveFrameGapMs += (gap - this.liveFrameGapMs) * 0.1;
        }
        this.livePrevFrame = this.liveFrame;
        this.liveFrameAt = now;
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
        } else if (this.liveWinner !== null || !this.winnerBannerEl.classList.contains('hidden')) {
          this.liveWinner = null;
          this.winnerBannerEl.classList.add('hidden');
        }
      },
      onError: (msg) => {
        this.showToast(msg, 5000);
      },
    });
    this.playtest.setViewMode(this.viewMode);

    this.populateHatSelect();
    this.bindEvents();
    void this.bootstrap();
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
    this.playtest?.setViewMode(next);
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
    const urlMode = params.get('mode');

    if (urlMode === 'gallery') {
      const tab = params.get('tab');
      if (tab === 'characters' || tab === 'assets' || tab === 'maps') {
        this.galleryTab = tab;
      }
      const cat = params.get('cat');
      if (cat === 'all' || cat === 'powerup' || cat === 'hazard' || cat === 'prop' || cat === 'biome') {
        this.galAssetCat = cat;
      }
      if (params.get('lineup') === '1') {
        this.galLineupMode = true;
      }
      const hat = params.get('hat');
      if (hat && this.galleryHats.some((h) => h.id === hat)) {
        this.galSelectedHatId = hat;
      }
      this.galHatSelect.value = this.galSelectedHatId;
      const spinParam = params.get('spin');
      if (spinParam === '0' || spinParam === 'false') {
        this.galAutoSpin = false;
        this.btnGalSpin.classList.remove('active');
      } else if (spinParam === '1' || spinParam === 'true') {
        this.galAutoSpin = true;
        this.btnGalSpin.classList.add('active');
      }
      const item = params.get('item') ?? params.get('arena');
      if (item) {
        if (this.galleryTab === 'characters') this.galSelectedCharId = item;
        else if (this.galleryTab === 'assets') this.galSelectedAssetId = item;
        else if (this.galleryTab === 'maps') this.galSelectedMapId = item;
      }
      await this.setMode('gallery');
      return;
    }

    let savedMode: string | null = null;
    try {
      savedMode = localStorage.getItem('bfu.mode');
    } catch {
      /* storage blocked */
    }
    if (urlMode === 'playtest' || (!urlMode && !replayUrl && savedMode === 'playtest')) {
      await this.setMode('playtest', false);
      const arenaParam = params.get('arena');
      if (arenaParam && [...this.arenaSelect.options].some((o) => o.value === arenaParam)) {
        this.arenaSelect.value = arenaParam;
      }
      const puParam = params.get('powerups_enabled') ?? params.get('powerups');
      if (puParam !== null) {
        const low = puParam.trim().toLowerCase();
        this.syncPowerupsUI(!['0', 'false', 'off', 'no'].includes(low));
      }
      this.connectPlaytest();
      return;
    }

    if (replayUrl) {
      this.urlInput.value = replayUrl;
      const ok = await this.loadReplayFromUrl(replayUrl);
      if (ok) return;
    }
    this.loadDemo();
  }

  private bindEvents(): void {
    this.tabReplay.addEventListener('click', () => void this.setMode('replay'));
    this.tabPlaytest.addEventListener('click', () => void this.setMode('playtest'));
    this.tabGallery.addEventListener('click', () => void this.setMode('gallery'));

    this.btnDemo.addEventListener('click', () => {
      void this.setMode('replay');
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
        this.playtest.restart(
          this.arenaSelect.value,
          this.getSelectedBotMode(),
          this.livePowerupsEnabled,
        );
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
      await this.setMode('replay');
      await this.loadReplayFile(file);
      this.fileInput.value = '';
    });

    void this.refreshHistory();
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
      this.urlInput.value = url;
      void this.setMode('replay');
      void this.loadReplayFromUrl(url);
    });
    this.historySelect.addEventListener('pointerenter', () => void this.refreshHistory());
    this.historySelect.addEventListener('change', () => {
      const url = this.historySelect.value;
      this.historySelect.blur();
      if (url) {
        this.urlInput.value = url;
        void this.setMode('replay');
        void this.loadReplayFromUrl(url);
      }
    });

    this.btnLoadUrl.addEventListener('click', () => {
      const url = this.urlInput.value.trim();
      if (url) {
        void this.setMode('replay');
        void this.loadReplayFromUrl(url);
      }
    });

    this.urlInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') this.btnLoadUrl.click();
    });

    // Drag & drop replay JSON + 3D Showcase Orbit controls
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

    this.canvas3d.addEventListener('pointerdown', (e) => {
      if (this.mode !== 'gallery') return;
      this.isDraggingStage = true;
      this.dragLastX = e.clientX;
      this.dragLastY = e.clientY;
      this.canvas3d.setPointerCapture(e.pointerId);
    });
    this.canvas3d.addEventListener('pointermove', (e) => {
      if (!this.isDraggingStage || this.mode !== 'gallery' || !this.renderer3d) return;
      const dx = e.clientX - this.dragLastX;
      const dy = e.clientY - this.dragLastY;
      this.dragLastX = e.clientX;
      this.dragLastY = e.clientY;
      if (this.galleryTab === 'maps') {
        this.galArenaOrbitYaw -= dx * 0.008;
        this.renderer3d.setArenaOrbit(this.galArenaOrbitYaw);
      } else {
        this.renderer3d.adjustShowcaseOrbit(-dx * 0.01, dy * 0.008);
      }
    });
    const endDrag = () => {
      this.isDraggingStage = false;
    };
    this.canvas3d.addEventListener('pointerup', endDrag);
    this.canvas3d.addEventListener('pointercancel', endDrag);
    this.canvas3d.addEventListener(
      'wheel',
      (e) => {
        if (this.mode !== 'gallery' || this.galleryTab === 'maps' || !this.renderer3d) return;
        e.preventDefault();
        const factor = e.deltaY > 0 ? 1.09 : 0.92;
        this.renderer3d.adjustShowcaseZoom(factor);
      },
      { passive: false },
    );

    // Gallery controls
    this.gtabCharacters.addEventListener('click', () => this.setGalleryTab('characters'));
    this.gtabAssets.addEventListener('click', () => this.setGalleryTab('assets'));
    this.gtabMaps.addEventListener('click', () => this.setGalleryTab('maps'));

    this.btnGalPrev.addEventListener('click', () => this.stepGalleryItem(-1));
    this.btnGalNext.addEventListener('click', () => this.stepGalleryItem(1));
    this.btnGalSpin.addEventListener('click', () => {
      this.galAutoSpin = !this.galAutoSpin;
      this.btnGalSpin.classList.toggle('active', this.galAutoSpin);
    });
    this.btnGalLayout.addEventListener('click', () => {
      this.galLineupMode = !this.galLineupMode;
      this.btnGalLayout.classList.toggle('active', this.galLineupMode);
      this.btnGalLayout.textContent = this.galLineupMode ? '🔄 Close-Up' : '👥 Lineup';
      this.refreshGalleryStage();
    });

    this.galHatSelect.addEventListener('change', () => {
      this.galSelectedHatId = this.galHatSelect.value;
      this.refreshGalleryStage();
      this.renderGalleryDetail();
    });
    this.btnGalHatCycle.addEventListener('click', () => {
      if (this.galleryHats.length === 0) return;
      const idx = this.galleryHats.findIndex((h) => h.id === this.galSelectedHatId);
      const next = this.galleryHats[(idx + 1) % this.galleryHats.length];
      this.galSelectedHatId = next.id;
      this.galHatSelect.value = next.id;
      this.refreshGalleryStage();
      this.renderGalleryDetail();
    });
    this.btnGalRang.addEventListener('click', () => {
      this.galShowRang = !this.galShowRang;
      this.btnGalRang.classList.toggle('active', this.galShowRang);
      this.refreshGalleryStage();
    });

    this.galAssetFilters.addEventListener('click', (e) => {
      const btn = (e.target as HTMLElement | null)?.closest<HTMLButtonElement>('.filter-chip');
      if (!btn) return;
      const cat = btn.dataset.cat as 'all' | ReplicaAssetCategory;
      this.galAssetCat = cat;
      this.syncAssetFilterChips();
      this.renderGalleryList();
      const visible = this.getFilteredAssets();
      if (visible.length > 0 && !visible.some((a) => a.id === this.galSelectedAssetId)) {
        this.galSelectedAssetId = visible[0].id;
      }
      this.refreshGalleryStage();
      this.renderGalleryDetail();
    });

    this.galBiomeFilter.addEventListener('change', () => {
      this.galMapBiomeFilter = this.galBiomeFilter.value;
      this.renderGalleryList();
      const visible = this.getFilteredMaps();
      if (visible.length > 0 && !visible.some((m) => m.id === this.galSelectedMapId)) {
        void this.selectGalleryMap(visible[0].id);
      }
    });
    this.galSourceFilter.addEventListener('change', () => {
      this.galMapSourceFilter = this.galSourceFilter.value;
      this.renderGalleryList();
      const visible = this.getFilteredMaps();
      if (visible.length > 0 && !visible.some((m) => m.id === this.galSelectedMapId)) {
        void this.selectGalleryMap(visible[0].id);
      }
    });
    this.btnGalPlayMap.addEventListener('click', async () => {
      const targetId = this.galSelectedMapId;
      await this.setMode('playtest', false);
      if ([...this.arenaSelect.options].some((o) => o.value === targetId)) {
        this.arenaSelect.value = targetId;
      }
      this.playtest.connect(
        this.arenaSelect.value,
        this.getSelectedBotMode(),
        this.livePowerupsEnabled,
      );
    });

    this.galSearch.addEventListener('input', () => {
      this.galSearchQuery = this.galSearch.value.trim().toLowerCase();
      this.renderGalleryList();
    });

    this.galItemList.addEventListener('click', (e) => {
      const card = (e.target as HTMLElement | null)?.closest<HTMLButtonElement>('.gal-card');
      if (!card) return;
      const id = card.dataset.id;
      if (!id) return;
      if (this.galleryTab === 'characters') {
        this.galSelectedCharId = id;
        this.refreshGalleryStage();
        this.renderGalleryDetail();
        this.renderGalleryList();
      } else if (this.galleryTab === 'assets') {
        this.galSelectedAssetId = id;
        this.refreshGalleryStage();
        this.renderGalleryDetail();
        this.renderGalleryList();
      } else {
        void this.selectGalleryMap(id);
      }
    });

    // Playtest UI buttons & dropdowns (blur after interaction so Space/Arrows control the fighter cleanly)
    this.btnWsRestart.addEventListener('click', () => {
      this.btnWsRestart.blur();
      this.playtest.restart(
        this.arenaSelect.value,
        this.getSelectedBotMode(),
        this.livePowerupsEnabled,
      );
    });
    this.arenaSelect.addEventListener('change', () => {
      this.arenaSelect.blur();
      if (this.playtest.connected) {
        this.playtest.restart(
          this.arenaSelect.value,
          this.getSelectedBotMode(),
          this.livePowerupsEnabled,
        );
      }
    });
    this.botModelSelect.addEventListener('change', () => {
      this.botModelSelect.blur();
      this.playtest.botModel = this.botModelSelect.value;
      if (this.playtest.connected) {
        this.playtest.restart(this.arenaSelect.value, this.getSelectedBotMode(), this.livePowerupsEnabled);
      }
    });
    this.botModeSelect.addEventListener('change', () => {
      this.botModeSelect.blur();
      if (this.playtest.connected) {
        this.playtest.restart(
          this.arenaSelect.value,
          this.getSelectedBotMode(),
          this.livePowerupsEnabled,
        );
      }
    });
    this.powerupsToggle.addEventListener('change', () => {
      this.powerupsToggle.blur();
      this.syncPowerupsUI(this.powerupsToggle.checked);
      if (this.playtest.connected) {
        this.playtest.restart(
          this.arenaSelect.value,
          this.getSelectedBotMode(),
          this.livePowerupsEnabled,
        );
      } else {
        this.showToast(
          `Powerups ${this.livePowerupsEnabled ? 'enabled' : 'disabled'} for next match`,
          1800,
        );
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
      // In Live Playtest the keyboard always drives the fighter: a dropdown, toggle or button
      // that kept focus after a click used to swallow every key (or re-trigger on Space).
      if (this.mode === 'playtest' && target && target !== document.body) {
        (document.activeElement as HTMLElement | null)?.blur?.();
      } else if (target && (target.tagName === 'INPUT' || target.tagName === 'SELECT')) {
        return;
      }

      if (e.code === 'Digit3') {
        e.preventDefault();
        this.toggleViewMode();
        return;
      }

      if (e.code === 'KeyD' && this.mode !== 'playtest') {
        e.preventDefault();
        this.toggleDebug();
        return;
      }

      if (this.mode === 'gallery') {
        if (e.code === 'ArrowLeft' || e.code === 'BracketLeft') {
          e.preventDefault();
          this.stepGalleryItem(-1);
        } else if (e.code === 'ArrowRight' || e.code === 'BracketRight') {
          e.preventDefault();
          this.stepGalleryItem(1);
        } else if (e.code === 'Space') {
          e.preventDefault();
          this.btnGalSpin.click();
        }
        return;
      }

      if (this.mode === 'playtest') {
        if (e.code === 'KeyR') {
          e.preventDefault();
          this.playtest.restart(
            this.arenaSelect.value,
            this.getSelectedBotMode(),
            this.livePowerupsEnabled,
          );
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
      const upTarget = e.target as HTMLElement | null;
      if (this.mode === 'playtest' && upTarget?.tagName === 'BUTTON') e.preventDefault();
      if (this.mode === 'playtest') {
        this.playtest.handleKeyUp(e.code);
      }
    });
  }

  private populateHatSelect(): void {
    this.galHatSelect.innerHTML = this.galleryHats
      .map(
        (h) =>
          `<option value="${h.id}"${h.id === this.galSelectedHatId ? ' selected' : ''}>${h.emoji} ${h.name}</option>`,
      )
      .join('');
    this.galHatSelect.value = this.galSelectedHatId;
  }

  private syncAssetFilterChips(): void {
    this.galAssetFilters.querySelectorAll<HTMLButtonElement>('.filter-chip').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.cat === this.galAssetCat);
    });
  }

  private getSelectedBotMode(): BotMode {
    const val = this.botModeSelect.value as BotMode;
    return val in BOT_MODE_LABELS ? val : 'solo';
  }

  private syncPowerupsUI(enabled: boolean): void {
    this.livePowerupsEnabled = enabled;
    this.powerupsToggle.checked = enabled;
    this.powerupsToggleState.textContent = enabled ? 'On' : 'Off';
    this.powerupsToggleState.classList.toggle('on', enabled);
    this.syncPowerupLegendIndicator();
  }

  private syncPowerupLegendIndicator(): void {
    const showDisabled = this.mode === 'playtest' && !this.livePowerupsEnabled;
    this.powerupLegendBadge.classList.toggle('hidden', !showDisabled);
    this.powerupLegendGrid.classList.toggle('legend-disabled', showDisabled);
  }

  private reconnectTimer = 0;

  private connectPlaytest(): void {
    this.playtest.connect(this.arenaSelect.value, this.getSelectedBotMode(), this.livePowerupsEnabled);
  }

  private async setMode(next: AppMode, autoConnect = true): Promise<void> {
    this.mode = next;
    try {
      localStorage.setItem('bfu.mode', next);
    } catch {
      /* storage blocked */
    }
    this.tabReplay.classList.toggle('active', next === 'replay');
    this.tabPlaytest.classList.toggle('active', next === 'playtest');
    this.tabGallery.classList.toggle('active', next === 'gallery');
    this.tabReplay.setAttribute('aria-selected', String(next === 'replay'));
    this.tabPlaytest.setAttribute('aria-selected', String(next === 'playtest'));
    this.tabGallery.setAttribute('aria-selected', String(next === 'gallery'));

    this.replayControls.classList.toggle('hidden', next !== 'replay');
    this.playtestControls.classList.toggle('hidden', next !== 'playtest');
    this.galleryControls.classList.toggle('hidden', next !== 'gallery');
    this.matchSidebar.classList.toggle('hidden', next === 'gallery');
    this.gallerySidebar.classList.toggle('hidden', next !== 'gallery');
    this.hudOverlayTop.classList.toggle('hidden', next === 'gallery' && this.galleryTab !== 'maps');
    this.galleryStageBadge.classList.toggle('hidden', next !== 'gallery');
    this.winnerBannerEl.classList.add('hidden');
    this.syncPowerupLegendIndicator();

    if (next !== 'playtest') {
      this.playtest.disconnect();
    }
    if (next !== 'gallery') {
      this.renderer3d?.setArenaOrbit(0);
    }

    if (next === 'playtest') {
      const prev = this.arenaSelect.value;
      const arenas = await this.playtest.fetchArenas();
      const selected = arenas.includes(prev) ? prev : arenas[0] ?? 'rooms';
      this.arenaSelect.innerHTML = arenas
        .map((a) => `<option value="${a}"${a === selected ? ' selected' : ''}>${a}</option>`)
        .join('');
      this.arenaSelect.value = selected;
      // Start a match straight away; there is no connect button.
      if (autoConnect && !this.playtest.connected) this.connectPlaytest();
    } else if (next === 'gallery') {
      if (this.webglAvailable && this.galleryTab !== 'maps') {
        this.setViewMode('3d', false);
      }
      await this.ensureGalleryManifestLoaded();
      this.setGalleryTab(this.galleryTab);
    }
  }

  private async ensureGalleryManifestLoaded(): Promise<void> {
    if (this.galleryManifest.length > 0) return;
    this.galleryManifest = await this.playtest.fetchArenaManifest();
    const biomes = [...new Set(this.galleryManifest.map((m) => m.biome).filter(Boolean))].sort();
    this.galBiomeFilter.innerHTML =
      `<option value="all">All Biomes (${this.galleryManifest.length})</option>` +
      biomes
        .map((b) => `<option value="${b}">${b.charAt(0).toUpperCase() + b.slice(1)}</option>`)
        .join('');
  }

  private setGalleryTab(tab: GalleryTab): void {
    this.galleryTab = tab;
    this.gtabCharacters.classList.toggle('active', tab === 'characters');
    this.gtabAssets.classList.toggle('active', tab === 'assets');
    this.gtabMaps.classList.toggle('active', tab === 'maps');

    this.galCharTools.classList.toggle('hidden', tab !== 'characters');
    this.galAssetTools.classList.toggle('hidden', tab !== 'assets');
    this.galMapTools.classList.toggle('hidden', tab !== 'maps');
    this.btnGalLayout.classList.toggle('hidden', tab === 'maps');
    this.btnGalLayout.classList.toggle('active', this.galLineupMode);
    this.btnGalLayout.textContent = this.galLineupMode ? '🔄 Close-Up' : '👥 Lineup';
    this.hudOverlayTop.classList.toggle('hidden', tab !== 'maps');

    this.galSearchQuery = '';
    this.galSearch.value = '';
    this.syncAssetFilterChips();

    if (tab === 'characters') {
      this.galListHeading.textContent = 'Replica Characters';
      this.galHatSelect.value = this.galSelectedHatId;
      if (this.webglAvailable) this.setViewMode('3d', false);
      this.renderGalleryList();
      this.refreshGalleryStage();
      this.renderGalleryDetail();
    } else if (tab === 'assets') {
      this.galListHeading.textContent = 'Power-Ups, Hazards & Props';
      if (this.webglAvailable) this.setViewMode('3d', false);
      this.renderGalleryList();
      this.refreshGalleryStage();
      this.renderGalleryDetail();
    } else {
      this.galListHeading.textContent = 'Maps & Arenas';
      this.galArenaOrbitYaw = 0;
      this.renderer3d?.setArenaOrbit(0);
      this.renderGalleryList();
      const maps = this.getFilteredMaps();
      const targetId = maps.some((m) => m.id === this.galSelectedMapId)
        ? this.galSelectedMapId
        : maps[0]?.id ?? 'rooms';
      void this.selectGalleryMap(targetId);
    }
  }

  private getFilteredCharacters(): ReplicaCharacterDef[] {
    if (!this.galSearchQuery) return this.galleryCharacters;
    return this.galleryCharacters.filter(
      (c) =>
        c.name.toLowerCase().includes(this.galSearchQuery) ||
        c.id.toLowerCase().includes(this.galSearchQuery) ||
        c.dlc.toLowerCase().includes(this.galSearchQuery),
    );
  }

  private getFilteredAssets(): ReplicaAssetDef[] {
    return this.galleryAssets.filter((a) => {
      if (this.galAssetCat !== 'all' && a.category !== this.galAssetCat) return false;
      if (!this.galSearchQuery) return true;
      return (
        a.name.toLowerCase().includes(this.galSearchQuery) ||
        a.id.toLowerCase().includes(this.galSearchQuery) ||
        a.category.toLowerCase().includes(this.galSearchQuery) ||
        a.description.toLowerCase().includes(this.galSearchQuery)
      );
    });
  }

  private getFilteredMaps(): ArenaManifestEntry[] {
    return this.galleryManifest.filter((m) => {
      if (this.galMapBiomeFilter !== 'all' && m.biome !== this.galMapBiomeFilter) return false;
      if (this.galMapSourceFilter !== 'all' && m.source !== this.galMapSourceFilter) return false;
      if (!this.galSearchQuery) return true;
      const hay = `${m.id} ${m.name} ${m.wikiName ?? ''} ${m.biome} ${(m.tags ?? []).join(' ')}`.toLowerCase();
      return hay.includes(this.galSearchQuery);
    });
  }

  private stepGalleryItem(delta: number): void {
    if (this.galleryTab === 'characters') {
      const list = this.getFilteredCharacters();
      if (list.length === 0) return;
      const idx = Math.max(0, list.findIndex((c) => c.id === this.galSelectedCharId));
      const next = list[(idx + delta + list.length) % list.length];
      this.galSelectedCharId = next.id;
      this.refreshGalleryStage();
      this.renderGalleryDetail();
      this.renderGalleryList();
    } else if (this.galleryTab === 'assets') {
      const list = this.getFilteredAssets();
      if (list.length === 0) return;
      const idx = Math.max(0, list.findIndex((a) => a.id === this.galSelectedAssetId));
      const next = list[(idx + delta + list.length) % list.length];
      this.galSelectedAssetId = next.id;
      this.refreshGalleryStage();
      this.renderGalleryDetail();
      this.renderGalleryList();
    } else {
      const list = this.getFilteredMaps();
      if (list.length === 0) return;
      const idx = Math.max(0, list.findIndex((m) => m.id === this.galSelectedMapId));
      const next = list[(idx + delta + list.length) % list.length];
      void this.selectGalleryMap(next.id);
    }
  }

  private buildCharacterShowcaseObject(charDef: ReplicaCharacterDef, hatId: string, showRang: boolean): THREE.Group {
    const group = new THREE.Group();
    const rig = createFighterRig(charDef.id, {
      hatId: hatId && hatId !== 'none' ? hatId : null,
    });
    rig.contactShadow.visible = false;
    rig.heldRangs[0].visible = showRang;
    rig.heldRangs[1].visible = false;
    // Rotate so character (+X front) faces +Z turntable camera
    rig.root.rotation.y = -Math.PI / 2;
    rig.bodyGroup.userData.bobPhase = charDef.index * 0.7;
    group.add(rig.root);
    return group;
  }

  private buildAssetShowcaseObject(asset: ReplicaAssetDef, maxExtent?: number): THREE.Group {
    let raw: THREE.Group;
    if (asset.category === 'powerup') {
      raw = createReplicaPowerupMesh(asset.id);
    } else if (asset.category === 'hazard') {
      raw = createReplicaHazardMesh(asset.id, { scale: 1.0 });
    } else if (asset.category === 'prop') {
      raw = createReplicaPropMesh(asset.id, { scale: 1.0 });
    } else {
      const palette = getBiomeById(asset.id);
      raw = createShowcaseBiomeDiorama(palette);
    }

    if (maxExtent && asset.category !== 'powerup') {
      const box = new THREE.Box3().setFromObject(raw);
      const size = new THREE.Vector3();
      box.getSize(size);
      const maxDim = Math.max(size.x, size.y, size.z);
      if (maxDim > maxExtent && maxDim > 0.01) {
        const s = maxExtent / maxDim;
        raw.scale.multiplyScalar(s);
      }
      // Keep resting cleanly on y = 0
      const box2 = new THREE.Box3().setFromObject(raw);
      if (Number.isFinite(box2.min.y) && box2.min.y < -0.02) {
        raw.position.y -= box2.min.y;
      }
    }
    return raw;
  }

  private refreshGalleryStage(): void {
    if (!this.renderer3d || this.galleryTab === 'maps') return;

    if (this.galleryTab === 'characters') {
      const list = this.galleryCharacters;
      const selected = list.find((c) => c.id === this.galSelectedCharId) ?? list[0];
      if (!selected) return;
      this.galSelectedCharId = selected.id;
      const idx = list.findIndex((c) => c.id === selected.id);
      this.galCounter.textContent = `${idx + 1} / ${list.length}`;

      if (this.galLineupMode) {
        const group = new THREE.Group();
        const cols = Math.min(6, Math.max(3, Math.ceil(Math.sqrt(list.length * 1.4))));
        const rows = Math.ceil(list.length / cols);
        const spacingX = 1.9;
        const spacingZ = 2.0;
        list.forEach((ch, i) => {
          const r = Math.floor(i / cols);
          const c = i % cols;
          const rowCount = Math.min(cols, list.length - r * cols);
          const x = (c - (rowCount - 1) * 0.5) * spacingX;
          const z = (r - (rows - 1) * 0.5) * spacingZ;
          const obj = this.buildCharacterShowcaseObject(ch, this.galSelectedHatId, this.galShowRang);
          obj.position.set(x, 0, z);
          group.add(obj);
        });
        const span = Math.max(cols * spacingX, rows * spacingZ);
        this.renderer3d.setShowcaseContent(group, {
          isLineup: true,
          bgHex: '#93db9d',
          pedestalScale: Math.max(3.6, span * 0.48),
          floatAnim: true,
          targetY: 0.65,
          defaultDist: Math.max(10, span * 1.15),
          defaultPitch: 0.46,
          defaultYaw: 0.0,
        });
        this.galleryStageTitle.textContent = `All ${list.length} Replica Characters`;
        this.galleryStageSub.textContent = `Drag to orbit · Scroll to zoom · Hat: ${this.galSelectedHatId}`;
      } else {
        const obj = this.buildCharacterShowcaseObject(selected, this.galSelectedHatId, this.galShowRang);
        this.renderer3d.setShowcaseContent(obj, {
          isLineup: false,
          bgHex: '#93db9d',
          pedestalScale: 1.0,
          floatAnim: true,
          targetY: 0.66,
          defaultDist: 3.7,
          defaultPitch: 0.28,
          defaultYaw: -0.35,
        });
        this.galleryStageTitle.textContent = `${selected.emoji} ${selected.name}`;
        this.galleryStageSub.textContent = `${selected.dlc} · Drag to orbit · Scroll to zoom`;
      }
      return;
    }

    if (this.galleryTab === 'assets') {
      const list = this.getFilteredAssets();
      const selected = list.find((a) => a.id === this.galSelectedAssetId) ?? list[0];
      if (!selected) return;
      this.galSelectedAssetId = selected.id;
      const idx = list.findIndex((a) => a.id === selected.id);
      this.galCounter.textContent = `${idx + 1} / ${list.length}`;

      if (this.galLineupMode) {
        const group = new THREE.Group();
        const shown = list.slice(0, 24);
        const cols = Math.min(6, Math.max(3, Math.ceil(Math.sqrt(shown.length * 1.4))));
        const rows = Math.ceil(shown.length / cols);
        const spacing = selected.category === 'biome' ? 4.4 : 2.3;
        shown.forEach((asset, i) => {
          const r = Math.floor(i / cols);
          const c = i % cols;
          const rowCount = Math.min(cols, shown.length - r * cols);
          const x = (c - (rowCount - 1) * 0.5) * spacing;
          const z = (r - (rows - 1) * 0.5) * spacing;
          const obj = this.buildAssetShowcaseObject(asset, asset.category === 'biome' ? 3.4 : 1.75);
          obj.position.set(x, 0, z);
          group.add(obj);
        });
        const span = Math.max(cols * spacing, rows * spacing);
        this.renderer3d.setShowcaseContent(group, {
          isLineup: true,
          bgHex: '#8bcbe0',
          pedestalScale: Math.max(4.0, span * 0.48),
          floatAnim: true,
          targetY: 0.7,
          defaultDist: Math.max(11, span * 1.15),
          defaultPitch: 0.5,
          defaultYaw: 0.0,
        });
        this.galleryStageTitle.textContent = `Replica Assets Showcase (${shown.length} shown)`;
        this.galleryStageSub.textContent = 'Drag to orbit · Scroll to zoom';
      } else {
        const isBiome = selected.category === 'biome';
        const obj = this.buildAssetShowcaseObject(selected, isBiome ? undefined : 2.6);
        this.renderer3d.setShowcaseContent(obj, {
          isLineup: false,
          bgHex: isBiome ? '#7dc6d6' : '#8bcbe0',
          pedestalScale: isBiome ? 0 : 1.15,
          floatAnim: selected.category === 'powerup',
          targetY: isBiome ? 0.65 : 0.72,
          defaultDist: isBiome ? 5.2 : 4.0,
          defaultPitch: isBiome ? 0.46 : 0.3,
          defaultYaw: -0.35,
        });
        this.galleryStageTitle.textContent = `${selected.emoji} ${selected.name}`;
        this.galleryStageSub.textContent = `${selected.category.toUpperCase()} · Drag to orbit · Scroll to zoom`;
      }
    }
  }

  private async selectGalleryMap(arenaId: string): Promise<void> {
    this.galSelectedMapId = arenaId;
    const entry = this.galleryManifest.find((m) => m.id === arenaId);
    this.renderGalleryList();
    this.renderGalleryDetail();

    let arena = this.galleryArenaCache.get(arenaId) ?? null;
    if (!arena) {
      arena = await this.playtest.fetchArenaData(entry ?? arenaId);
      if (arena) {
        if (entry?.biome) arena.biome = entry.biome;
        this.galleryArenaCache.set(arenaId, arena);
      }
    }

    if (!arena) {
      this.showToast(`Could not load arena ${arenaId} (start playtest_server.py)`, 3200);
      arena = createDemoArena();
    }

    this.galleryLoadedArena = arena;
    this.galleryLoadedFrame = buildPreviewFrameForArena(arena);
    this.renderer.resetEffects();

    const list = this.getFilteredMaps();
    const idx = Math.max(0, list.findIndex((m) => m.id === arenaId));
    this.galCounter.textContent = `${idx + 1} / ${Math.max(1, list.length)}`;
    this.arenaBadge.textContent = `Arena: ${arena.name}`;
    this.clockBadge.textContent = `Biome: ${entry?.biome ?? arena.biome ?? 'meadow'}`;
    this.zoneBadge.classList.add('hidden');
    this.galleryStageTitle.textContent = `🗺️ ${entry?.name ?? arena.name}`;
    this.galleryStageSub.textContent = `${entry?.biome ?? 'meadow'} · ${entry?.source ?? 'extracted'} · Drag to orbit · [3] 3D/2D`;
    this.renderGalleryDetail();
  }

  private renderGalleryList(): void {
    if (this.galleryTab === 'characters') {
      const list = this.getFilteredCharacters();
      this.galListCount.textContent = `${list.length} characters`;
      this.galItemList.innerHTML = list
        .map(
          (c) => `
          <button class="gal-card ${c.id === this.galSelectedCharId ? 'selected' : ''}" data-id="${c.id}">
            <div class="gal-card-left">
              <div class="avatar-dot" style="background:${c.body}">${c.emoji}</div>
              <div style="min-width:0">
                <div class="gal-card-name">${c.name}</div>
                <div class="gal-card-sub">${c.dlc}</div>
              </div>
            </div>
            <span class="gal-badge">#${c.index + 1}</span>
          </button>`,
        )
        .join('');
      return;
    }

    if (this.galleryTab === 'assets') {
      const list = this.getFilteredAssets();
      this.galListCount.textContent = `${list.length} items`;
      this.galItemList.innerHTML = list
        .map(
          (a) => `
          <button class="gal-card ${a.id === this.galSelectedAssetId ? 'selected' : ''}" data-id="${a.id}">
            <div class="gal-card-left">
              <div class="avatar-dot" style="background:${a.color}">${a.emoji}</div>
              <div style="min-width:0">
                <div class="gal-card-name">${a.name}</div>
                <div class="gal-card-sub">${a.gameplayRole ?? a.category}</div>
              </div>
            </div>
            <span class="gal-badge">${a.category}</span>
          </button>`,
        )
        .join('');
      return;
    }

    const list = this.getFilteredMaps();
    this.galListCount.textContent = `${list.length} maps`;
    this.galItemList.innerHTML = list
      .map(
        (m) => `
        <button class="gal-card ${m.id === this.galSelectedMapId ? 'selected' : ''}" data-id="${m.id}">
          <div class="gal-card-left">
            <div class="avatar-dot" style="background:#334155">🗺️</div>
            <div style="min-width:0">
              <div class="gal-card-name">${m.name}</div>
              <div class="gal-card-sub">${m.biome}${m.wikiName && m.wikiName !== m.name ? ` · ${m.wikiName}` : ''}</div>
            </div>
          </div>
          <span class="gal-badge src-${m.source}">${m.source}</span>
        </button>`,
      )
      .join('');
  }

  private renderGalleryDetail(): void {
    if (this.galleryTab === 'characters') {
      const c = this.galleryCharacters.find((x) => x.id === this.galSelectedCharId) ?? this.galleryCharacters[0];
      if (!c) return;
      this.galDetailHeading.textContent = 'Replica Fighter';
      this.galDetailTag.textContent = c.dlc;
      const hat = this.galleryHats.find((h) => h.id === this.galSelectedHatId);
      this.galDetailBody.innerHTML = `
        <div class="gal-detail-title"><span>${c.emoji}</span><span>${c.name}</span></div>
        <p class="gal-detail-desc">${c.description ?? 'Procedural 3D replica fighter.'}</p>
        <div class="gal-swatches">
          <span class="gal-swatch"><span class="gal-swatch-dot" style="background:${c.body}"></span>Body</span>
          <span class="gal-swatch"><span class="gal-swatch-dot" style="background:${c.accent}"></span>Accent</span>
          <span class="gal-swatch"><span class="gal-swatch-dot" style="background:${c.blade}"></span>Blade</span>
        </div>
        <div class="gal-tags">
          <span class="gal-tag">Hat: ${hat ? `${hat.emoji} ${hat.name}` : 'None'}</span>
          <span class="gal-tag">ID: ${c.id}</span>
        </div>
      `;
      return;
    }

    if (this.galleryTab === 'assets') {
      const a = this.galleryAssets.find((x) => x.id === this.galSelectedAssetId) ?? this.galleryAssets[0];
      if (!a) return;
      const catLabels: Record<ReplicaAssetCategory, string> = {
        powerup: 'Power-Up',
        hazard: 'Hazard',
        prop: 'Prop',
        biome: 'Biome',
      };
      this.galDetailHeading.textContent = `Replica ${catLabels[a.category] ?? a.category}`;
      this.galDetailTag.textContent = catLabels[a.category] ?? a.category;
      this.galDetailBody.innerHTML = `
        <div class="gal-detail-title"><span>${a.emoji}</span><span>${a.name}</span></div>
        <p class="gal-detail-desc">${a.description}</p>
        ${a.gameplayRole ? `<div class="gal-role-box"><strong>Role:</strong> ${a.gameplayRole}</div>` : ''}
        <div class="gal-swatches">
          <span class="gal-swatch"><span class="gal-swatch-dot" style="background:${a.color}"></span>${a.color}</span>
          ${a.accent ? `<span class="gal-swatch"><span class="gal-swatch-dot" style="background:${a.accent}"></span>${a.accent}</span>` : ''}
        </div>
      `;
      return;
    }

    const m = this.galleryManifest.find((x) => x.id === this.galSelectedMapId);
    const arena = this.galleryLoadedArena;
    this.galDetailHeading.textContent = 'Replica Arena';
    this.galDetailTag.textContent = m?.biome ?? arena?.biome ?? 'meadow';
    const walls = arena?.solid_walls.length ?? 0;
    const props = arena?.breakable_props.length ?? 0;
    const haz = arena?.lethal_hazards.length ?? 0;
    const spawns = arena?.player_spawns.length ?? 0;
    const tags = (m?.tags ?? []).map((t) => `<span class="gal-tag">${t}</span>`).join('');
    this.galDetailBody.innerHTML = `
      <div class="gal-detail-title"><span>🗺️</span><span>${m?.name ?? arena?.name ?? this.galSelectedMapId}</span></div>
      <p class="gal-detail-desc">${m?.description ?? `Source: ${arena?.source_scene ?? 'arena'}`}</p>
      <div class="gal-meta-grid">
        <div class="gal-meta-cell">Walls<strong>${walls}</strong></div>
        <div class="gal-meta-cell">Props<strong>${props}</strong></div>
        <div class="gal-meta-cell">Hazards<strong>${haz}</strong></div>
        <div class="gal-meta-cell">Spawns<strong>${spawns}</strong></div>
      </div>
      ${tags ? `<div class="gal-tags">${tags}</div>` : ''}
    `;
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

  /** Blend the last two server frames' positions by time since the newest arrived. Everything
   *  else (state flags, events) comes from the newest frame, so gameplay reads are unchanged. */
  private interpolatedLiveFrame(): FrameSnapshot {
    const cur = this.liveFrame!;
    const prev = this.livePrevFrame;
    if (!prev || prev.tick >= cur.tick) return cur;
    const t = Math.min(1, (performance.now() - this.liveFrameAt) / this.liveFrameGapMs);
    // Your own fighter (P0) always shows the newest server state, so its response to
    // input isn't delayed by the one-tick interpolation buffer.
    return blendFrames(prev, cur, t, 0);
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

  private perfEl: HTMLDivElement | null = null;
  private perfFrames = 0;
  private perfRenderMs = 0;
  private perfMaxGap = 0;
  private perfLastFrame = 0;
  private perfWindowStart = 0;

  /** Small latency/perf overlay for playtest: FPS, render cost, input->draw latency. */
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
    const lat = this.playtest.latencyReport();
    this.perfEl.textContent =
      `${((this.perfFrames * 1000) / span).toFixed(0)} fps · render ${(this.perfRenderMs / this.perfFrames).toFixed(1)}ms · worst gap ${this.perfMaxGap.toFixed(0)}ms\n` +
      `input→draw p50 ${lat.p50.toFixed(1)}ms p90 ${lat.p90.toFixed(1)}ms · ${lat.source}`;
    this.perfFrames = 0;
    this.perfRenderMs = 0;
    this.perfMaxGap = 0;
    this.perfWindowStart = now;
  }

  private loop = (now: number): void => {
    const dt = Math.min(0.1, (now - this.lastRafTime) / 1000);
    this.lastRafTime = now;

    if (this.mode === 'gallery') {
      if (this.galleryTab === 'maps') {
        if (this.galleryLoadedArena && this.galleryLoadedFrame) {
          this.renderer.stepVfx(dt);
          if (this.galAutoSpin && !this.isDraggingStage && this.renderer3d) {
            this.galArenaOrbitYaw += dt * 0.16;
            this.renderer3d.setArenaOrbit(this.galArenaOrbitYaw);
          }
          this.renderer.render(this.galleryLoadedArena, this.galleryLoadedFrame, {
            debug: this.debug,
            selectedPlayerId: 0,
            activePlayers: this.galleryLoadedFrame.players.length,
            playtestMode: false,
          });
        }
      } else if (this.renderer3d) {
        this.renderer3d.renderShowcase(dt, this.galAutoSpin && !this.isDraggingStage);
      }
      requestAnimationFrame(this.loop);
      return;
    }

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
      // Draw between this tick and the next by the leftover accumulator, so motion is smooth on
      // displays faster than the replay's tick rate instead of snapping tick to tick.
      const next = this.replay.frames[this.frameIdx + 1];
      const drawn = this.playing && next ? blendFrames(frame, next, this.frameAccumulator, -1) : frame;
      this.renderer.render(this.replay.arena, drawn, {
        debug: this.debug,
        selectedPlayerId: this.selectedPlayerId,
        playtestMode: false,
        winnerId: this.frameIdx >= this.replay.frames.length - 1 ? this.replay.winner_id : null,
      });
      this.updateHud(this.replay.arena, frame, hz);
    } else if (this.mode === 'playtest' && this.liveArena && this.liveFrame) {
      // Sample input right before rendering. Other players are smoothed between server frames;
      // player_0 is drawn from the newest frame plus local prediction.
      this.playtest.pumpInput();
      const renderStart = performance.now();
      this.renderer.render(this.liveArena, this.playtest.predictFrame(this.interpolatedLiveFrame()), {
        debug: this.debug,
        selectedPlayerId: 0,
        activePlayers: this.liveActivePlayers,
        playtestMode: true,
        winnerId: this.liveWinner,
      });
      const renderEnd = performance.now();
      this.playtest.noteRendered(renderEnd);
      this.updatePerfHud(now, renderEnd - renderStart);
      this.updateHud(this.liveArena, this.liveFrame, 60, this.liveActivePlayers);
      if (this.liveWinner !== null) {
        // Banner managed by onFrame
      }
    }

    this.renderFeedDom();
    requestAnimationFrame(this.loop);
  };
}

function lerpAngle(a: number, b: number, t: number): number {
  let d = b - a;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  return a + d * t;
}

new SpectatorApp();

/** Blend positions and facing from frame a to frame b by t. Everything else (state flags,
 *  events) comes from b, so gameplay reads are unchanged. Large jumps (respawns) are not blended. */
function blendFrames(a: FrameSnapshot, b: FrameSnapshot, t: number, keepId: number): FrameSnapshot {
  if (t >= 1) return b;
  if (t <= 0 && keepId < 0) return a;
  const prevPlayers = new Map(a.players.map((p) => [p.id, p]));
  const prevRangs = new Map(a.boomerangs.map((r) => [r.id, r]));
  const mix = (x: number, y: number) => x + (y - x) * t;
  return {
    ...b,
    players: b.players.map((p) => {
      if (p.id === keepId) return p;
      const q = prevPlayers.get(p.id);
      if (!q || Math.hypot(p.x - q.x, p.y - q.y) > 3) return p;
      return { ...p, x: mix(q.x, p.x), y: mix(q.y, p.y), facing: lerpAngle(q.facing, p.facing, t) };
    }),
    boomerangs: b.boomerangs.map((r) => {
      const q = prevRangs.get(r.id);
      if (!q || Math.hypot(r.x - q.x, r.y - q.y) > 3) return r;
      return { ...r, x: mix(q.x, r.x), y: mix(q.y, r.y) };
    }),
  };
}
