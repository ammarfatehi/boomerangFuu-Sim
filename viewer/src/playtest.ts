import type { ArenaData, FrameSnapshot } from './types';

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
  onInit: (arena: ArenaData, frame: FrameSnapshot, activePlayers: number, botMode: BotMode) => void;
  onFrame: (frame: FrameSnapshot, winnerId: number | null, done: boolean) => void;
  onError: (message: string) => void;
}

export class PlaytestClient {
  private ws: WebSocket | null = null;
  private cb: PlaytestCallbacks;
  private sendTimer: number | null = null;

  private keys = new Set<string>();
  private mouseLeft = false;
  private mouseRight = false;
  private dashLatch = false;
  private slashLatch = false;

  public mouseWorld: { x: number; y: number } | null = null;
  public currentPlayerPos: { x: number; y: number } | null = null;
  public connected = false;

  constructor(callbacks: PlaytestCallbacks) {
    this.cb = callbacks;
  }

  public async fetchArenas(): Promise<string[]> {
    try {
      const resp = await fetch('/api/arenas');
      if (!resp.ok) return ['bamboo_courtyard', 'stone_temple', 'island_bridge'];
      const data = (await resp.json()) as { arenas?: string[] };
      return data.arenas && data.arenas.length > 0
        ? data.arenas
        : ['bamboo_courtyard', 'stone_temple', 'island_bridge'];
    } catch {
      return ['bamboo_courtyard', 'stone_temple', 'island_bridge'];
    }
  }

  public connect(arenaId: string, botMode: BotMode = 'solo'): void {
    this.disconnect();
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host || '127.0.0.1:8765';
    const wsUrl = `${proto}//${host}/ws/playtest?arena=${encodeURIComponent(arenaId)}&bot_mode=${encodeURIComponent(botMode)}`;

    this.cb.onStatus('connecting', 'Connecting...');
    const ws = new WebSocket(wsUrl);
    this.ws = ws;

    ws.onopen = () => {
      this.connected = true;
      this.cb.onStatus('connected', `Live · ${arenaId} · ${BOT_MODE_LABELS[botMode]}`);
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
          winner_id?: number | null;
          done?: boolean;
          message?: string;
        };
        if (msg.type === 'error') {
          this.cb.onError(msg.message ?? 'Playtest server error');
          this.cb.onStatus('error', 'Server Error');
          return;
        }
        if (msg.type === 'init' && msg.arena && msg.frame) {
          this.updateP0Pos(msg.frame);
          const resolvedMode = msg.bot_mode ?? botMode;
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
          this.cb.onStatus(
            'connected',
            `Live · ${msg.arena.id} · ${BOT_MODE_LABELS[resolvedMode] ?? resolvedMode}`,
          );
          this.cb.onInit(msg.arena, msg.frame, activePlayers, resolvedMode);
          return;
        }
        if (msg.type === 'frame' && msg.frame) {
          this.updateP0Pos(msg.frame);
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

  public restart(arenaId?: string, botMode?: BotMode): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;
    this.ws.send(
      JSON.stringify({
        type: 'restart',
        arena_id: arenaId,
        arena: arenaId,
        bot_mode: botMode,
      }),
    );
  }

  public disconnect(): void {
    this.stopInputLoop();
    this.keys.clear();
    this.mouseLeft = false;
    this.mouseRight = false;
    this.dashLatch = false;
    this.slashLatch = false;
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
    return true;
  }

  public handleKeyUp(code: string): void {
    this.keys.delete(code);
  }

  public handleMouseDown(button: number): void {
    if (!this.connected) return;
    if (button === 0) this.mouseLeft = true;
    if (button === 2) {
      this.mouseRight = true;
      this.slashLatch = true;
    }
  }

  public handleMouseUp(button: number): void {
    if (button === 0) this.mouseLeft = false;
    if (button === 2) this.mouseRight = false;
  }

  private updateP0Pos(frame: FrameSnapshot): void {
    const p0 = frame.players.find((p) => p.id === 0);
    if (p0) {
      this.currentPlayerPos = { x: p0.x, y: p0.y };
    }
  }

  private startInputLoop(): void {
    this.stopInputLoop();
    this.sendTimer = window.setInterval(() => {
      if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;

      let mx = 0;
      let my = 0;
      if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) mx += 1;
      if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) mx -= 1;
      if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) my += 1;
      if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) my -= 1;

      const throwHold = this.keys.has('Space') || this.mouseLeft ? 1.0 : 0.0;
      const dash =
        this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') || this.dashLatch ? 1.0 : 0.0;
      const slash =
        this.keys.has('KeyE') || this.keys.has('KeyJ') || this.mouseRight || this.slashLatch
          ? 1.0
          : 0.0;

      // If no movement key is pressed while aiming with mouse and throwing/slashing,
      // gently bias aim vector toward mouse pointer.
      if (mx === 0 && my === 0 && (throwHold > 0 || slash > 0) && this.mouseWorld && this.currentPlayerPos) {
        const dx = this.mouseWorld.x - this.currentPlayerPos.x;
        const dy = this.mouseWorld.y - this.currentPlayerPos.y;
        const dist = Math.hypot(dx, dy);
        if (dist > 0.25) {
          mx = (dx / dist) * 0.25;
          my = (dy / dist) * 0.25;
        }
      } else {
        const len = Math.hypot(mx, my);
        if (len > 1) {
          mx /= len;
          my /= len;
        }
      }

      this.dashLatch = false;
      this.slashLatch = false;

      this.ws.send(
        JSON.stringify({
          type: 'input',
          action: [mx, my, throwHold, dash, slash],
        }),
      );
    }, 1000 / 60);
  }

  private stopInputLoop(): void {
    if (this.sendTimer !== null) {
      window.clearInterval(this.sendTimer);
      this.sendTimer = null;
    }
  }
}
