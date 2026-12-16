import { GamepadController } from './gamepad';
import type { ArenaData, ArenaManifest, ArenaManifestEntry, FrameSnapshot } from './types';

export type BotMode = 'solo' | 'dummies' | '1bot' | '3bots' | '5bots';

export const BOT_MODE_LABELS: Record<BotMode, string> = {
  solo: 'Solo',
  dummies: 'Dummies (5)',
  '1bot': '1v1 Bot',
  '3bots': '3 Bots',
  '5bots': '5 Bots',
};

export interface PlaytestCallbacks {
  onStatus: (state: 'disconnected' | 'connecting' | 'connected' | 'error', text: string) => void;
  onInit: (
    arena: ArenaData,
    frame: FrameSnapshot,
    activePlayers: number,
    botMode: BotMode,
    powerupsEnabled: boolean,
  ) => void;
  onSettings?: (powerupsEnabled: boolean) => void;
  onModels?: (models: string[], selected: string) => void;
  onFrame: (frame: FrameSnapshot, winnerId: number | null, done: boolean) => void;
  onError: (message: string) => void;
}

const INPUT_POLL_MS = 4;
const NO_PAD = {
  connected: false,
  name: '',
  isSwitchPro: false,
  stickX: 0,
  stickY: 0,
  stickActive: false,
  dpadX: 0,
  dpadY: 0,
  throwHold: false,
  dashHeld: false,
  dashPressed: false,
  slashHeld: false,
  slashPressed: false,
  restartPressed: false,
};
const HEARTBEAT_MS = 50;

// Movement constants mirrored from sim_core (data/game_constants.json, Actor.cs) for
// client-side prediction of the local player's response to not-yet-simulated input.
const SIM_DT = 1 / 60;
const WORLD_SCALE = 1.7556;
const WALK_FORCE_ARMED = 200 / WORLD_SCALE;
const WALK_FORCE_UNARMED = 230 / WORLD_SCALE;
const BASE_DRAG = 11.0;
const TURN_RATE = 12.0;
const MAX_PREDICT_S = 0.1;
export const AIM_ROTATE_RAD_S = 7.0;

export function normalizeAngle(rad: number): number {
  let a = rad % (Math.PI * 2);
  if (a > Math.PI) a -= Math.PI * 2;
  if (a <= -Math.PI) a += Math.PI * 2;
  return a;
}

/**
 * Advance the keyboard boomerang charge-aim angle smoothly by dt seconds.
 * turnDir = +1 rotates CCW (Left / A), -1 rotates CW (Right / D), 0 holds current angle.
 */
export function stepChargeAimAngle(currentAngle: number, turnDir: number, dt: number): number {
  if (turnDir === 0 || dt <= 0) return normalizeAngle(currentAngle);
  return normalizeAngle(currentAngle + turnDir * AIM_ROTATE_RAD_S * dt);
}

export class PlaytestClient {
  private ws: WebSocket | null = null;
  private cb: PlaytestCallbacks;
  private sendTimer: number | null = null;

  private keys = new Set<string>();
  private dashLatch = false;
  private slashLatch = false;

  private currentArenaId = 'rooms';
  private currentArenaBoxRotDeg = 0;
  private viewMode: '3d' | '2d' = '3d';
  private currentBotMode: BotMode = 'solo';
  public botModel = '';
  private currentPowerupsEnabled = false;

  public connected = false;

  // Live player_0 snapshot tracking for continuous 360-degree charge aiming
  private p0Facing: number | null = null;
  private p0BoomerangsHeld = 1;
  private p0Charging = false;
  private lastMoveAngle = 0;
  private chargeAimAngle: number | null = null;
  private lastInputTimeMs = 0;

  // Low-latency input streaming + local movement prediction for player_0.
  private inputSeq = 0;
  private lastSentKey = '';
  private lastSentAt = 0;
  private ackSeq = -1;
  private inputHistory: Array<{ seq: number; t: number; mx: number; my: number }> = [];
  public predictionEnabled = true;

  // Native HID gamepad streamed from the server (bypasses browser Gamepad API sampling).
  private padActive = false;
  private padSeq = -1;
  private padAck = -1;
  private padHistory: Array<{ seq: number; t: number; mx: number; my: number }> = [];
  private padHz = 0;

  // Latency instrumentation: time from an input change arriving in JS to the end of the
  // render call that first drew it (excludes OS compositor/display scan-out).
  private pendingInputAt: number | null = null;
  private latencySamples: number[] = [];

  // Switch Pro Controller / standard W3C Gamepad API support
  private gamepad: GamepadController;
  private gamepadBadgeEl: HTMLDivElement | null = null;
  private gamepadIdleTimer: number | null = null;
  private lastHapticTick = -1;

  constructor(callbacks: PlaytestCallbacks) {
    this.cb = callbacks;
    this.gamepad = new GamepadController((connected, label, fullId) => {
      this.updateGamepadBadge(connected, label, fullId);
    });
    this.mountGamepadBadge();
  }

  private mountGamepadBadge(): void {
    if (typeof document === 'undefined') return;
    const row = document.querySelector('#playtest-controls .playtest-row');
    if (!row) return;
    let badge = document.getElementById('gamepad-status') as HTMLDivElement | null;
    if (!badge) {
      badge = document.createElement('div');
      badge.id = 'gamepad-status';
      badge.className = 'pill pill-dark';
      badge.style.marginLeft = 'auto';
      badge.style.marginRight = '8px';
      const wsStatus = document.getElementById('ws-status');
      if (wsStatus && wsStatus.parentElement === row) {
        row.insertBefore(badge, wsStatus);
      } else {
        row.appendChild(badge);
      }
    }
    this.gamepadBadgeEl = badge;
    const st = this.gamepad.refreshConnectionState();
    this.updateGamepadBadge(st.connected, st.label, st.fullId);

    // Lightweight 4 Hz discovery poll so already-paired Bluetooth controllers light up immediately
    if (this.gamepadIdleTimer === null && typeof window !== 'undefined') {
      this.gamepadIdleTimer = window.setInterval(() => {
        if (!this.connected) {
          this.gamepad.refreshConnectionState();
        }
      }, 250);
    }
  }

  private updateGamepadBadge(connected: boolean, label: string, fullId: string): void {
    const el = this.gamepadBadgeEl;
    if (!el) return;
    if (connected) {
      el.textContent = `🎮 ${label || 'Pro Controller'}`;
      el.className = 'pill pill-good';
      el.style.opacity = '1';
      el.title = `${fullId || label} — Stick: 360° Move/Aim | A/X/R/ZR: Throw/Charge | B/Y/L/ZL: Dash/Slash | +: Restart`;
    } else {
      el.textContent = '🎮 Press any button';
      el.className = 'pill pill-dark';
      el.style.opacity = '0.72';
      el.title = 'Pair Nintendo Switch Pro Controller via Bluetooth and press any button to activate';
    }
  }

  public async fetchArenas(): Promise<string[]> {
    const fallback = ['rooms', 'crate_yard', 'temple', 'pinball', 'toaster'];
    try {
      const resp = await fetch('/api/arenas');
      if (!resp.ok) return fallback;
      const data = (await resp.json()) as { arenas?: string[] };
      return data.arenas && data.arenas.length > 0 ? data.arenas : fallback;
    } catch {
      return fallback;
    }
  }

  public async fetchArenaManifest(): Promise<ArenaManifestEntry[]> {
    const fallback: ArenaManifestEntry[] = [
      { id: 'rooms', name: 'Rooms', file: 'rooms.json', biome: 'meadow', source: 'extracted' },
      { id: 'crate_yard', name: 'Crate Yard', file: 'crate_yard.json', biome: 'meadow', source: 'extracted' },
      { id: 'temple', name: 'Temple', file: 'temple.json', biome: 'temple', source: 'extracted' },
      { id: 'pinball', name: 'Pinball', file: 'pinball.json', biome: 'island', source: 'extracted' },
      { id: 'toaster', name: 'Toaster', file: 'toaster.json', biome: 'kitchen', source: 'extracted' },
    ];
    try {
      const resp = await fetch('/api/arenas/manifest');
      if (resp.ok) {
        const data = (await resp.json()) as ArenaManifest | ArenaManifestEntry[];
        const list = Array.isArray(data) ? data : data.arenas;
        if (Array.isArray(list) && list.length > 0) return list;
      }
    } catch {
      // fall through
    }
    try {
      const resp = await fetch('/api/arenas');
      if (resp.ok) {
        const data = (await resp.json()) as { arenas?: string[]; manifest?: ArenaManifestEntry[] };
        if (Array.isArray(data.manifest) && data.manifest.length > 0) return data.manifest;
        if (Array.isArray(data.arenas) && data.arenas.length > 0) {
          return data.arenas.map((id) => ({
            id,
            name: id.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase()),
            file: `${id}.json`,
            biome: id.includes('temple') ? 'temple' : id.includes('toaster') ? 'kitchen' : id.includes('pinball') ? 'island' : 'meadow',
            source: 'extracted',
          }));
        }
      }
    } catch {
      // fall through
    }
    return fallback;
  }

  public async fetchArenaData(entry: ArenaManifestEntry | string): Promise<ArenaData | null> {
    const id = typeof entry === 'string' ? entry : entry.id;
    const file = typeof entry === 'string' ? `${entry}.json` : entry.file || `${entry.id}.json`;
    const urls = [`/api/arenas/${encodeURIComponent(id)}`, `/arenas/${encodeURIComponent(file)}`];
    for (const url of urls) {
      try {
        const resp = await fetch(url);
        if (!resp.ok) continue;
        const data = (await resp.json()) as ArenaData;
        if (data && data.bounds && Array.isArray(data.solid_walls)) {
          if (typeof entry !== 'string' && entry.biome) {
            data.biome = entry.biome;
          }
          return data;
        }
      } catch {
        // try next url
      }
    }
    return null;
  }

  private formatLiveStatus(arenaId: string, botMode: BotMode, powerupsEnabled: boolean): string {
    const modeLabel = BOT_MODE_LABELS[botMode] ?? botMode;
    return `Live · ${arenaId} · ${modeLabel}${powerupsEnabled ? '' : ' · No Powerups'}`;
  }

  public connect(arenaId: string, botMode: BotMode = 'solo', powerupsEnabled = false): void {
    this.disconnect();
    this.currentArenaId = arenaId;
    this.currentBotMode = botMode;
    this.currentPowerupsEnabled = powerupsEnabled;

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host || '127.0.0.1:8765';
    const wsUrl =
      `${proto}//${host}/ws/playtest?arena=${encodeURIComponent(arenaId)}` +
      `&bot_mode=${encodeURIComponent(botMode)}` +
      (this.botModel ? `&bot_model=${encodeURIComponent(this.botModel)}` : '') +
      `&powerups_enabled=${powerupsEnabled ? '1' : '0'}` +
      `&view_mode=${encodeURIComponent(this.viewMode)}`;

    this.cb.onStatus('connecting', 'Connecting...');
    const ws = new WebSocket(wsUrl);
    this.ws = ws;

    ws.onopen = () => {
      this.connected = true;
      this.cb.onStatus(
        'connected',
        this.formatLiveStatus(this.currentArenaId, this.currentBotMode, this.currentPowerupsEnabled),
      );
      this.startInputLoop();
    };

    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(String(ev.data)) as {
          type: string;
          arena?: ArenaData;
          frame?: FrameSnapshot;
          active_players?: number;
          bot_mode?: BotMode;
          bot_models?: string[];
          bot_model?: string;
          powerups_enabled?: boolean;
          winner_id?: number | null;
          done?: boolean;
          message?: string;
          input_seq?: number;
          pad_seq?: number;
          seq?: number;
          connected?: boolean;
          name?: string;
          hz?: number;
          action?: number[];
        };
        if (msg.type === 'error') {
          this.cb.onError(msg.message ?? 'Playtest server error');
          this.cb.onStatus('error', 'Server Error');
          return;
        }
        if ((msg.type === 'init' || msg.type === 'restarted') && msg.arena && msg.frame) {
          this.chargeAimAngle = null;
          this.inputHistory = [];
          this.padHistory = [];
          this.ackSeq = -1;
          this.padAck = -1;
          this.lastSentKey = '';
          this.currentArenaBoxRotDeg = Number(msg.arena.box_rot_deg ?? 0) || 0;
          this.syncPlayer0State(msg.frame);
          const resolvedMode = msg.bot_mode ?? this.currentBotMode;
          const resolvedPowerups =
            typeof msg.powerups_enabled === 'boolean'
              ? msg.powerups_enabled
              : this.currentPowerupsEnabled;
          const activePlayers =
            typeof msg.active_players === 'number'
              ? msg.active_players
              : resolvedMode === 'solo'
                ? 1
                : resolvedMode === '1bot'
                  ? 2
                  : resolvedMode === '3bots'
                    ? 4
                    : 6;
          this.currentArenaId = msg.arena.id;
          this.currentBotMode = resolvedMode;
          if (msg.bot_models) this.cb.onModels?.(msg.bot_models, msg.bot_model ?? '');
          if (msg.bot_model) this.botModel = msg.bot_model;
          this.currentPowerupsEnabled = resolvedPowerups;
          this.cb.onStatus(
            'connected',
            this.formatLiveStatus(msg.arena.id, resolvedMode, resolvedPowerups),
          );
          this.cb.onInit(msg.arena, msg.frame, activePlayers, resolvedMode, resolvedPowerups);
          // Re-send any held keys rotated for the new arena's box_rot_deg immediately
          this.pumpInput();
          return;
        }
        if (msg.type === 'settings' && typeof msg.powerups_enabled === 'boolean') {
          this.currentPowerupsEnabled = msg.powerups_enabled;
          this.cb.onStatus(
            'connected',
            this.formatLiveStatus(this.currentArenaId, this.currentBotMode, this.currentPowerupsEnabled),
          );
          this.cb.onSettings?.(msg.powerups_enabled);
          return;
        }
        if (msg.type === 'pad') {
          this.handleNativePad(msg);
          return;
        }
        if (msg.type === 'frame' && msg.frame) {
          if (typeof msg.input_seq === 'number') this.acknowledgeInput(msg.input_seq);
          if (typeof msg.pad_seq === 'number' && msg.pad_seq >= 0) {
            this.padAck = msg.pad_seq;
            PlaytestClient.pruneHistory(this.padHistory, msg.pad_seq);
          }
          this.syncPlayer0State(msg.frame);
          this.triggerFrameHaptics(msg.frame);
          this.cb.onFrame(msg.frame, msg.winner_id ?? null, Boolean(msg.done));
        }
      } catch (err) {
        this.cb.onError(`Invalid server frame: ${String(err)}`);
      }
    };

    ws.onerror = () => {
      this.cb.onStatus('error', 'Connection failed (run scripts/playtest_server.py)');
    };

    ws.onclose = () => {
      this.connected = false;
      this.stopInputLoop();
      this.cb.onStatus('disconnected', 'Disconnected');
    };
  }

  public restart(arenaId?: string, botMode?: BotMode, powerupsEnabled?: boolean): void {
    this.chargeAimAngle = null;
    if (typeof powerupsEnabled === 'boolean') {
      this.currentPowerupsEnabled = powerupsEnabled;
    }
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.ws.send(
      JSON.stringify({
        type: 'restart',
        arena_id: arenaId,
        arena: arenaId,
        bot_mode: botMode,
        bot_model: this.botModel || undefined,
        powerups_enabled: powerupsEnabled,
        view_mode: this.viewMode,
      }),
    );
  }

  public setViewMode(mode: '3d' | '2d'): void {
    if (this.viewMode === mode) return;
    this.viewMode = mode;
    this.chargeAimAngle = null;
    this.lastSentKey = '';
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(
        JSON.stringify({
          type: 'set_settings',
          view_mode: mode,
        }),
      );
      this.pumpInput();
    }
  }

  /** Rotate a screen-space direction (+X right, +Y up) into arena-local sim coordinates. */
  private screenToArenaDir(sx: number, sy: number): [number, number] {
    if (this.viewMode !== '3d' || Math.abs(this.currentArenaBoxRotDeg) < 1e-4) {
      return [sx, sy];
    }
    const rad = (this.currentArenaBoxRotDeg * Math.PI) / 180;
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    return [sx * c + sy * s, -sx * s + sy * c];
  }

  public setSettings(powerupsEnabled: boolean, restart = false): void {
    this.currentPowerupsEnabled = powerupsEnabled;
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.ws.send(
      JSON.stringify({
        type: 'set_settings',
        powerups_enabled: powerupsEnabled,
        restart,
      }),
    );
  }

  public disconnect(): void {
    this.stopInputLoop();
    this.keys.clear();
    this.dashLatch = false;
    this.chargeAimAngle = null;
    this.lastInputTimeMs = 0;
    this.p0Facing = null;
    this.p0BoomerangsHeld = 1;
    this.p0Charging = false;
    this.lastHapticTick = -1;
    this.padActive = false;
    this.padHistory = [];
    this.padAck = -1;
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // ignore
      }
      this.ws = null;
    }
    this.connected = false;
  }

  public handleKeyDown(code: string): boolean {
    if (!this.connected) return false;
    const relevant = [
      'KeyW',
      'KeyA',
      'KeyS',
      'KeyD',
      'ArrowUp',
      'ArrowDown',
      'ArrowLeft',
      'ArrowRight',
      'Space',
      'ShiftLeft',
      'ShiftRight',
      'KeyE',
      'KeyJ',
    ];
    if (!relevant.includes(code)) return false;

    this.keys.add(code);
    if (code === 'ShiftLeft' || code === 'ShiftRight') this.dashLatch = true;
    if (code === 'KeyE' || code === 'KeyJ') this.slashLatch = true;
    this.pumpInput();
    return true;
  }

  public handleKeyUp(code: string): void {
    this.keys.delete(code);
    if (this.connected) this.pumpInput();
  }

  private syncPlayer0State(frame: FrameSnapshot): void {
    const p0 = frame.players.find((p) => p.id === 0);
    if (!p0) return;
    this.p0Facing = p0.facing;
    this.p0BoomerangsHeld = p0.boomerangs_held;
    this.p0Charging = p0.charging;
    if (p0.boomerangs_held <= 0) {
      this.chargeAimAngle = null;
    }
  }

  private triggerFrameHaptics(frame: FrameSnapshot): void {
    if (frame.tick === this.lastHapticTick) return;
    this.lastHapticTick = frame.tick;
    if (!frame.events || frame.events.length === 0) return;

    for (const ev of frame.events) {
      const involvesP0 = ev.killer_id === 0 || ev.victim_id === 0;
      if (ev.type === 'explosion') {
        this.gamepad.rumble(0.75, 0.85, 140, true);
        return;
      }
      if (ev.type === 'kill' && involvesP0) {
        this.gamepad.rumble(0.72, 0.8, 130, true);
        return;
      }
      if (ev.type === 'parry' && involvesP0) {
        this.gamepad.rumble(0.45, 0.78, 95, true);
        return;
      }
      if (ev.type === 'shield_break' && involvesP0) {
        this.gamepad.rumble(0.5, 0.7, 110, true);
        return;
      }
      if (ev.type === 'orbit_shield' && ev.killer_id === 0) {
        this.gamepad.rumble(0.6, 0.85, 130, true);
        return;
      }
      if (ev.type === 'orbiter_launch' && ev.killer_id === 0) {
        this.gamepad.rumble(0.45, 0.72, 90, true);
        return;
      }
      if (ev.type === 'orbit_charged' && ev.killer_id === 0) {
        this.gamepad.rumble(0.22, 0.48, 55, true);
      } else if (ev.type === 'dash' && ev.killer_id === 0) {
        this.gamepad.rumble(0.2, 0.35, 60);
      } else if (ev.type === 'throw' && ev.killer_id === 0) {
        this.gamepad.rumble(0.12, 0.25, 45);
      }
    }
  }

  private startInputLoop(): void {
    this.stopInputLoop();
    this.lastInputTimeMs = performance.now();
    this.inputHistory = [];
    this.ackSeq = -1;
    this.lastSentKey = '';
    // Poll as fast as the browser allows (~4 ms) and transmit immediately on change instead
    // of a fixed 60 Hz cadence: removes up to a full frame of input sampling delay.
    this.sendTimer = window.setInterval(() => this.pumpInput(), INPUT_POLL_MS);
  }

  /** Sample keyboard + gamepad and send to the server if the action changed (or as a heartbeat). */
  public pumpInput(): void {
    {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;

      const now = performance.now();
      const dt =
        this.lastInputTimeMs > 0
          ? Math.min(0.05, Math.max(0, (now - this.lastInputTimeMs) / 1000))
          : 0;
      this.lastInputTimeMs = now;

      // When the server streams the controller natively, don't double-read it via the
      // (16 ms sampled) browser Gamepad API.
      const gp = this.padActive ? NO_PAD : this.gamepad.poll();
      if (gp.restartPressed) {
        this.restart();
      }

      const leftHeld = this.keys.has('KeyA') || this.keys.has('ArrowLeft');
      const rightHeld = this.keys.has('KeyD') || this.keys.has('ArrowRight');
      const upHeld = this.keys.has('KeyW') || this.keys.has('ArrowUp');
      const downHeld = this.keys.has('KeyS') || this.keys.has('ArrowDown');

      const throwHold = this.keys.has('Space') || gp.throwHold ? 1.0 : 0.0;
      const dash =
        this.keys.has('ShiftLeft') ||
        this.keys.has('ShiftRight') ||
        this.dashLatch ||
        gp.dashHeld ||
        gp.dashPressed
          ? 1.0
          : 0.0;

      let mx = 0;
      let my = 0;

      if (gp.stickActive) {
        // True continuous 360-degree analog stick movement & boomerang aiming/curving (screen -> arena)
        this.chargeAimAngle = null;
        [mx, my] = this.screenToArenaDir(gp.stickX, gp.stickY);
        this.lastMoveAngle = Math.atan2(my, mx);
      } else if (throwHold >= 0.5 && (this.p0BoomerangsHeld > 0 || this.p0Charging)) {
        // Continuous 360-degree rotational aiming while holding Space and armed:
        // In Y-up sim coords (+X right, +Y up), +rad rotates CCW (Left/A) and -rad rotates CW (Right/D).
        // Pure rotation is invariant under arena box_rot_deg. With no turn key held, hold current aim.
        if (this.chargeAimAngle === null) {
          this.chargeAimAngle = this.p0Facing !== null ? this.p0Facing : this.lastMoveAngle;
        }
        const turnLeft = leftHeld || gp.dpadX < -0.5;
        const turnRight = rightHeld || gp.dpadX > 0.5;
        const turnDir = (turnLeft ? 1 : 0) - (turnRight ? 1 : 0);
        if (turnDir !== 0) {
          this.chargeAimAngle = stepChargeAimAngle(this.chargeAimAngle, turnDir, dt);
        }
        this.lastMoveAngle = this.chargeAimAngle;
        mx = Math.cos(this.chargeAimAngle);
        my = Math.sin(this.chargeAimAngle);
      } else {
        this.chargeAimAngle = null;
        let sx = 0;
        let sy = 0;
        if (rightHeld) sx += 1;
        if (leftHeld) sx -= 1;
        if (upHeld) sy += 1;
        if (downHeld) sy -= 1;
        if (sx === 0 && sy === 0 && (gp.dpadX !== 0 || gp.dpadY !== 0)) {
          sx = gp.dpadX;
          sy = gp.dpadY;
        }
        const len = Math.hypot(sx, sy);
        if (len > 0) {
          if (len > 1) {
            sx /= len;
            sy /= len;
          }
          [mx, my] = this.screenToArenaDir(sx, sy);
          this.lastMoveAngle = Math.atan2(my, mx);
        }
      }

      // Separate slash button (env runs merged_dash_slash=False, like the real game).
      const slash = this.keys.has('KeyE') || this.keys.has('KeyJ') || this.slashLatch || gp.slashHeld || gp.slashPressed ? 1.0 : 0.0;
      this.dashLatch = false;
      this.slashLatch = false;

      const key = `${mx.toFixed(3)},${my.toFixed(3)},${throwHold},${dash},${slash}`;
      if (key === this.lastSentKey && now - this.lastSentAt < HEARTBEAT_MS) return;
      this.lastSentKey = key;
      this.lastSentAt = now;
      const seq = ++this.inputSeq;
      if (!this.padActive && this.pendingInputAt === null) this.pendingInputAt = now;
      this.inputHistory.push({ seq, t: now, mx, my });
      if (this.inputHistory.length > 256) this.inputHistory.splice(0, this.inputHistory.length - 256);

      this.ws.send(
        JSON.stringify({
          type: 'input',
          seq,
          action: [mx, my, throwHold, dash, slash],
        }),
      );
    }
  }

  /** Call right after rendering a frame. */
  public noteRendered(now: number): void {
    if (this.pendingInputAt === null) return;
    this.latencySamples.push(now - this.pendingInputAt);
    if (this.latencySamples.length > 120) this.latencySamples.shift();
    this.pendingInputAt = null;
  }

  public latencyReport(): { source: string; p50: number; p90: number; n: number } {
    const xs = [...this.latencySamples].sort((x, y) => x - y);
    const q = (p: number) => (xs.length ? xs[Math.min(xs.length - 1, Math.floor(xs.length * p))] : 0);
    const source = this.padActive ? `native HID ${this.padHz ? this.padHz.toFixed(0) + 'Hz' : ''}` : 'browser input';
    return { source, p50: q(0.5), p90: q(0.9), n: xs.length };
  }

  private acknowledgeInput(seq: number): void {
    this.ackSeq = seq;
    PlaytestClient.pruneHistory(this.inputHistory, seq);
  }

  /** Keep the newest acknowledged entry as the baseline; drop older ones. */
  private static pruneHistory(hist: Array<{ seq: number }>, seq: number): void {
    let firstKeep = 0;
    for (let i = 0; i < hist.length; i++) {
      if (hist[i].seq <= seq) firstKeep = i;
      else break;
    }
    if (firstKeep > 0) hist.splice(0, firstKeep);
  }

  private handleNativePad(msg: { seq?: number; connected?: boolean; name?: string; hz?: number; action?: number[] }): void {
    const wasActive = this.padActive;
    this.padActive = Boolean(msg.connected);
    if (!this.padActive) {
      this.padHistory = [];
      this.padAck = -1;
      if (wasActive) this.gamepad.refreshConnectionState();
      return;
    }
    if (!wasActive) {
      this.cb.onStatus('connected', `Native HID controller: ${msg.name ?? 'Gamepad'}`);
    }
    const seq = typeof msg.seq === 'number' ? msg.seq : this.padSeq + 1;
    if (seq === this.padSeq) return;
    this.padSeq = seq;
    const a = msg.action ?? [0, 0];
    const t = performance.now();
    if (typeof msg.hz === 'number' && msg.hz > 0) this.padHz = msg.hz;
    if (this.pendingInputAt === null) this.pendingInputAt = t;
    this.padHistory.push({ seq, t, mx: a[0] ?? 0, my: a[1] ?? 0 });
    if (this.padHistory.length > 256) this.padHistory.splice(0, this.padHistory.length - 256);
  }

  /**
   * Client-side prediction for player_0. The server only reflects an input after it reaches
   * the next 60 Hz tick and the frame comes back. We integrate the *difference* between the
   * local (unacknowledged) input and the input the server last applied using the sim's own
   * walk-force/drag/turn equations, and add it on top of the authoritative state. When the
   * inputs agree the offset is exactly zero, so there is no drift or wall overlap; as soon as
   * the server acknowledges the input the offset collapses into the authoritative position.
   */
  public predictFrame(frame: FrameSnapshot): FrameSnapshot {
    if (!this.predictionEnabled || !this.connected) return frame;
    const usePad = this.padActive && this.padAck >= 0;
    const hist = usePad ? this.padHistory : this.inputHistory;
    const ack = usePad ? this.padAck : this.ackSeq;
    if (ack < 0 || hist.length < 2 || hist[0].seq > ack) return frame;
    const base = hist[0];
    const idx = frame.players.findIndex((p) => p.id === 0);
    if (idx < 0) return frame;
    const p0 = frame.players[idx];
    if (!p0.alive || p0.dashing || p0.falling || p0.slashing) return frame;

    const now = performance.now();
    const t0 = hist[1].t;
    let horizon = Math.min(MAX_PREDICT_S, Math.max(0, (now - t0) / 1000));
    if (horizon <= 0) return frame;

    const force = p0.charging ? 0 : p0.boomerangs_held > 0 ? WALK_FORCE_ARMED : WALK_FORCE_UNARMED;
    let dvx = 0;
    let dvy = 0;
    let dx = 0;
    let dy = 0;
    let fA = p0.facing;
    let fB = p0.facing;
    const baseMag = Math.hypot(base.mx, base.my);
    const baseAng = Math.atan2(base.my, base.mx);
    let j = 1;
    let t = t0;
    while (horizon > 1e-6) {
      const h = Math.min(SIM_DT, horizon);
      horizon -= h;
      while (j + 1 < hist.length && hist[j + 1].t <= t) j++;
      const cur = hist[j];
      const k = Math.max(0, 1 - BASE_DRAG * h);
      dvx = (dvx + (cur.mx - base.mx) * force * h) * k;
      dvy = (dvy + (cur.my - base.my) * force * h) * k;
      dx += dvx * h;
      dy += dvy * h;
      const s = Math.min(1, h * TURN_RATE);
      if (Math.hypot(cur.mx, cur.my) > 1e-6) {
        fA = normalizeAngle(fA + normalizeAngle(Math.atan2(cur.my, cur.mx) - fA) * s);
      }
      if (baseMag > 1e-6) {
        fB = normalizeAngle(fB + normalizeAngle(baseAng - fB) * s);
      }
      t += h * 1000;
    }

    const players = frame.players.slice();
    players[idx] = {
      ...p0,
      x: p0.x + dx,
      y: p0.y + dy,
      facing: normalizeAngle(p0.facing + normalizeAngle(fA - fB)),
    };
    return { ...frame, players };
  }

  private stopInputLoop(): void {
    if (this.sendTimer !== null) {
      window.clearInterval(this.sendTimer);
      this.sendTimer = null;
    }
  }
}
