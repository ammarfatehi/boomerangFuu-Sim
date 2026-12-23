/**
 * The keyboard and controller of whoever plays in a sim match: WASD or arrows move, Space held throws (charge, aim),
 * Shift dashes, E or J slashes; on a controller the stick, A, B and Y.
 *
 * What is pressed goes out the moment it changes, and the own fighter is drawn ahead by what the server has not
 * answered yet, so playing feels immediate.
 */
import { type Device, GamepadController, padAt, padInUse, pads } from './gamepad';
import type { FrameSnapshot } from './types';

const INPUT_POLL_MS = 4;
const KEYS = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space', 'ShiftLeft', 'ShiftRight', 'KeyE', 'KeyJ'];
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
  confirmHeld: false,
  backHeld: false,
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

function normalizeAngle(rad: number): number {
  let a = rad % (Math.PI * 2);
  if (a > Math.PI) a -= Math.PI * 2;
  if (a <= -Math.PI) a += Math.PI * 2;
  return a;
}

type Send = (msg: { type: 'input'; seat: number; seq: number; action: number[] }) => void;

/**
 * Everybody who plays at this screen. One alone may use the keyboard and any controller, as they like; several have
 * one device each.
 */
export class Humans {
  private list: HumanInput[] = [];

  /** `lost`: a controller somebody plays with has gone. */
  constructor(private send: Send, private press: (start: boolean) => void, private lost: (seat: number) => void) {}

  get running(): boolean {
    return this.list.length > 0;
  }

  get seats(): number[] {
    return this.list.map((h) => h.seat);
  }

  start(who: { seat: number; by: Device }[]): void {
    this.stop();
    const alone = who.length === 1;
    this.list = who.map(({ seat, by }) => new HumanInput(seat, by, alone, this.send, this.press, () => this.lost(seat)));
    for (const h of this.list) h.start();
  }

  stop(): void {
    for (const h of this.list) h.stop();
    this.list = [];
  }

  round(frame: FrameSnapshot, boxRotDeg: number): void {
    for (const h of this.list) h.round(frame, boxRotDeg);
  }

  /** Each frame of the match, and the newest inputs that went into it. */
  frame(frame: FrameSnapshot, inputSeq?: Record<string, number>, padSeq?: number): void {
    for (const h of this.list) h.frame(frame, inputSeq?.[h.seat], padSeq);
  }

  /** What a controller does that the server reads by itself; it only does for one player alone. */
  pad(msg: Parameters<HumanInput['pad']>[0]): void {
    this.list[0]?.pad(msg);
  }

  pump(): void {
    // whoever lost their controller goes on with the next one that nobody has
    const without = this.list.find((h) => h.missing);
    if (without) {
      const free = pads().find((g) => !this.list.some((h) => h.by === g.index) && g.buttons.some((b) => b.pressed));
      if (free) without.by = free.index;
    }
    for (const h of this.list) h.pump();
  }

  predict(frame: FrameSnapshot): FrameSnapshot {
    return this.list.reduce((f, h) => h.predict(f), frame);
  }

  noteRendered(now: number): void {
    for (const h of this.list) h.noteRendered(now);
  }

  latencyReport(): ReturnType<HumanInput['latencyReport']> {
    return this.list[0].latencyReport();
  }
}

class HumanInput {
  private on = false;
  private sendTimer: number | null = null;

  private keys = new Set<string>();
  private dashLatch = false;
  private slashLatch = false;

  private boxRotDeg = 0;

  // Live tracking of the own fighter for continuous 360-degree charge aiming
  private ownFacing: number | null = null;
  private ownDiscs = 1;
  private ownCharging = false;
  private lastMoveAngle = 0;
  private chargeAimAngle: number | null = null;

  // Low-latency input streaming + local movement prediction for the own fighter.
  private inputSeq = 0;
  private lastSentKey = '';
  private lastSentAt = 0;
  private ackSeq = -1;
  private inputHistory: Array<{ seq: number; t: number; mx: number; my: number }> = [];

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
  private hadPad = false;
  private lastHapticTick = -1;

  /**
   * `press`: a controller button that also works the screens around a round; true for + or Start, which pauses otherwise.
   */
  constructor(readonly seat: number, public by: Device, private alone: boolean, private send: Send, private press: (start: boolean) => void, private lost: () => void) {
    this.gamepad = new GamepadController(() => (this.alone ? padInUse() : typeof this.by === 'number' ? padAt(this.by) : null));
  }

  /** Has no device to play with. */
  get missing(): boolean {
    return !this.alone && (this.by === null || (typeof this.by === 'number' && !padAt(this.by)));
  }

  private get running(): boolean {
    return this.on;
  }

  start(): void {
    this.on = true;
    if (this.alone || this.by === 'keys') {
      window.addEventListener('keydown', this.onDown);
      window.addEventListener('keyup', this.onUp);
    }
    window.addEventListener('blur', this.onBlur);
    (document.activeElement as HTMLElement | null)?.blur?.();
    // Poll as fast as the browser allows (~4 ms) and transmit immediately on change instead
    // of a fixed 60 Hz cadence: removes up to a full frame of input sampling delay.
    this.sendTimer = window.setInterval(() => this.pump(), INPUT_POLL_MS);
  }

  stop(): void {
    if (this.sendTimer !== null) window.clearInterval(this.sendTimer);
    this.sendTimer = null;
    window.removeEventListener('keydown', this.onDown);
    window.removeEventListener('keyup', this.onUp);
    window.removeEventListener('blur', this.onBlur);
    this.on = false;
    this.gamepad.dispose();
    this.keys.clear();
    this.dashLatch = this.slashLatch = false;
    this.padActive = false;
    this.pendingInputAt = null;
    this.latencySamples = [];
    this.forget();
  }

  private forget(): void {
    this.chargeAimAngle = null;
    this.ownFacing = null;
    this.ownDiscs = 1;
    this.ownCharging = false;
    this.lastHapticTick = -1;
    this.inputHistory = [];
    this.padHistory = [];
    this.ackSeq = this.padAck = -1;
    this.lastSentKey = '';
  }

  /** A new round, on a map whose camera is turned by so much. */
  round(frame: FrameSnapshot, boxRotDeg: number): void {
    if (!this.running) return;
    this.forget();
    this.boxRotDeg = boxRotDeg;
    this.sync(frame);
    this.pump(); // held keys count at once, turned for the new map
  }

  /** Each frame of the match, and the newest inputs that went into it. */
  frame(frame: FrameSnapshot, inputSeq?: number, padSeq?: number): void {
    if (!this.running) return;
    if (typeof inputSeq === 'number') {
      this.ackSeq = inputSeq;
      HumanInput.pruneHistory(this.inputHistory, inputSeq);
    }
    if (typeof padSeq === 'number' && padSeq >= 0) {
      this.padAck = padSeq;
      HumanInput.pruneHistory(this.padHistory, padSeq);
    }
    this.sync(frame);
    this.triggerFrameHaptics(frame);
  }

  private onDown = (e: KeyboardEvent): void => {
    const t = e.target as HTMLElement | null;
    if (t && (t.tagName === 'TEXTAREA' || (t instanceof HTMLInputElement && !['checkbox', 'range', 'button', 'radio'].includes(t.type)))) return; // typing in a text field
    // a dropdown/button keeping focus after a click would eat arrows/Space (and Space would re-click it)
    if (t && t !== document.body) (document.activeElement as HTMLElement | null)?.blur?.();
    if (!KEYS.includes(e.code) || e.ctrlKey || e.metaKey) return;
    e.preventDefault();
    if (!this.keys.has(e.code)) {
      if (e.code === 'ShiftLeft' || e.code === 'ShiftRight') this.dashLatch = true;
      if (e.code === 'KeyE' || e.code === 'KeyJ') this.slashLatch = true;
    }
    this.keys.add(e.code);
    this.pump();
  };

  private onUp = (e: KeyboardEvent): void => {
    if (this.keys.delete(e.code)) this.pump();
  };

  private onBlur = (): void => this.keys.clear();

  private threw = false;
  private padThrow(held: boolean): void {
    if (held && !this.threw) this.press(false);
    this.threw = held;
  }

  /** Rotate a screen-space direction (+X right, +Y up) into arena-local sim coordinates. */
  private screenToArenaDir(sx: number, sy: number): [number, number] {
    if (Math.abs(this.boxRotDeg) < 1e-4) {
      return [sx, sy];
    }
    const rad = (this.boxRotDeg * Math.PI) / 180;
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    return [sx * c + sy * s, -sx * s + sy * c];
  }

  private sync(frame: FrameSnapshot): void {
    const p0 = frame.players.find((p) => p.id === this.seat);
    if (!p0) return;
    this.ownFacing = p0.facing;
    this.ownDiscs = p0.boomerangs_held;
    this.ownCharging = p0.charging;
    if (p0.boomerangs_held <= 0) {
      this.chargeAimAngle = null;
    }
  }

  private triggerFrameHaptics(frame: FrameSnapshot): void {
    if (frame.tick === this.lastHapticTick) return;
    this.lastHapticTick = frame.tick;
    if (!frame.events || frame.events.length === 0) return;

    for (const ev of frame.events) {
      const own = ev.killer_id === this.seat || ev.victim_id === this.seat;
      if (ev.type === 'explosion') {
        this.gamepad.rumble(0.75, 0.85, 140, true);
        return;
      }
      if (ev.type === 'kill' && own) {
        this.gamepad.rumble(0.72, 0.8, 130, true);
        return;
      }
      if (ev.type === 'parry' && own) {
        this.gamepad.rumble(0.45, 0.78, 95, true);
        return;
      }
      if (ev.type === 'shield_break' && own) {
        this.gamepad.rumble(0.5, 0.7, 110, true);
        return;
      }
      if (ev.type === 'orbit_shield' && ev.killer_id === this.seat) {
        this.gamepad.rumble(0.6, 0.85, 130, true);
        return;
      }
      if (ev.type === 'orbiter_launch' && ev.killer_id === this.seat) {
        this.gamepad.rumble(0.45, 0.72, 90, true);
        return;
      }
      if (ev.type === 'orbit_charged' && ev.killer_id === this.seat) {
        this.gamepad.rumble(0.22, 0.48, 55, true);
      } else if (ev.type === 'dash' && ev.killer_id === this.seat) {
        this.gamepad.rumble(0.2, 0.35, 60);
      } else if (ev.type === 'throw' && ev.killer_id === this.seat) {
        this.gamepad.rumble(0.12, 0.25, 45);
      }
    }
  }

  /** Sample keyboard + gamepad and send to the server if the action changed (or as a heartbeat). */
  pump(): void {
    if (!this.running) return;

    const now = performance.now();

    // When the server streams the controller natively, don't double-read it via the
    // (16 ms sampled) browser Gamepad API.
    const gp = this.padActive ? NO_PAD : this.gamepad.poll();
    if (this.hadPad && !gp.connected && !this.padActive) this.lost();
    this.hadPad = gp.connected;
    if (gp.restartPressed) this.press(true);
    if (!this.padActive) this.padThrow(gp.throwHold);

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
    } else if (throwHold >= 0.5 && (this.ownDiscs > 0 || this.ownCharging)) {
      // Charging with the keyboard: held direction keys aim straight that way on screen (8-way,
      // rotated into arena-local coords). With no key held, keep aiming where the fighter faced.
      let sx = (rightHeld ? 1 : 0) - (leftHeld ? 1 : 0);
      let sy = (upHeld ? 1 : 0) - (downHeld ? 1 : 0);
      if (sx === 0 && sy === 0) {
        sx = gp.dpadX;
        sy = gp.dpadY;
      }
      if (sx !== 0 || sy !== 0) {
        const [ax, ay] = this.screenToArenaDir(sx, sy);
        this.chargeAimAngle = Math.atan2(ay, ax);
      } else if (this.chargeAimAngle === null) {
        this.chargeAimAngle = this.ownFacing !== null ? this.ownFacing : this.lastMoveAngle;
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

    this.send({ type: 'input', seat: this.seat, seq, action: [mx, my, throwHold, dash, slash] });
  }

  /** Call right after rendering a frame. */
  noteRendered(now: number): void {
    if (this.pendingInputAt === null) return;
    this.latencySamples.push(now - this.pendingInputAt);
    if (this.latencySamples.length > 120) this.latencySamples.shift();
    this.pendingInputAt = null;
  }

  latencyReport(): { source: string; p50: number; p90: number; n: number } {
    const xs = [...this.latencySamples].sort((x, y) => x - y);
    const q = (p: number) => (xs.length ? xs[Math.min(xs.length - 1, Math.floor(xs.length * p))] : 0);
    const source = this.padActive ? `native HID ${this.padHz ? this.padHz.toFixed(0) + 'Hz' : ''}` : 'browser input';
    return { source, p50: q(0.5), p90: q(0.9), n: xs.length };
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

  /** What a controller does that the server reads by itself. */
  pad(msg: { seq?: number; connected?: boolean; name?: string; hz?: number; action?: number[] }): void {
    const wasActive = this.padActive;
    this.padActive = Boolean(msg.connected);
    if (!this.padActive) {
      this.padHistory = [];
      this.padAck = -1;
      if (wasActive) this.gamepad.refreshConnectionState();
      return;
    }
    const seq = typeof msg.seq === 'number' ? msg.seq : this.padSeq + 1;
    if (seq === this.padSeq) return;
    this.padSeq = seq;
    const a = msg.action ?? [0, 0];
    this.padThrow((a[2] ?? 0) > 0.5);
    const t = performance.now();
    if (typeof msg.hz === 'number' && msg.hz > 0) this.padHz = msg.hz;
    if (this.pendingInputAt === null) this.pendingInputAt = t;
    this.padHistory.push({ seq, t, mx: a[0] ?? 0, my: a[1] ?? 0 });
    if (this.padHistory.length > 256) this.padHistory.splice(0, this.padHistory.length - 256);
  }

  /**
   * Client-side prediction for the own fighter. The server only reflects an input after it reaches
   * the next 60 Hz tick and the frame comes back. We integrate the *difference* between the
   * local (unacknowledged) input and the input the server last applied using the sim's own
   * walk-force/drag/turn equations, and add it on top of the authoritative state. When the
   * inputs agree the offset is exactly zero, so there is no drift or wall overlap; as soon as
   * the server acknowledges the input the offset collapses into the authoritative position.
   */
  predict(frame: FrameSnapshot): FrameSnapshot {
    if (!this.running) return frame;
    const usePad = this.padActive && this.padAck >= 0;
    const hist = usePad ? this.padHistory : this.inputHistory;
    const ack = usePad ? this.padAck : this.ackSeq;
    if (ack < 0 || hist.length < 2 || hist[0].seq > ack) return frame;
    const base = hist[0];
    const idx = frame.players.findIndex((p) => p.id === this.seat);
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
}
