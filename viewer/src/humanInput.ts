// Keyboard + gamepad controls for a human seat in a sim Bot Match (same bindings as Playtest):
// WASD/arrows move, Space hold = throw (charge/aim), Shift = dash, E/J = slash; controller stick/A/B/Y.
import { GamepadController } from './gamepad';

const POLL_MS = 4;
const HEARTBEAT_MS = 100;

export class HumanInput {
  private keys = new Set<string>();
  private pad = new GamepadController();
  private timer: number | null = null;
  private lastKey = '';
  private lastAt = 0;
  private dashLatch = false;
  private slashLatch = false;
  private lastAngle = 0;
  private aimAngle: number | null = null;
  /** facing / discs of the human's fighter, from the latest frame */
  facing: number | null = null;
  discs = 1;
  boxRotDeg = 0;

  private padThrow = false;

  /** `press`: a controller button that also works the screens between rounds; true for the one that skips ahead. */
  constructor(private send: (action: number[]) => void, private press: (skip: boolean) => void = () => {}) {}

  private onDown = (e: KeyboardEvent): void => {
    const t = e.target as HTMLElement | null;
    if (t && (t.tagName === 'TEXTAREA' || (t instanceof HTMLInputElement && !['checkbox', 'range', 'button', 'radio'].includes(t.type))))
      return; // typing in a text field
    // a dropdown/button keeping focus after a click would eat arrows/Space (and Space would re-click it)
    if (t && t !== document.body) (document.activeElement as HTMLElement | null)?.blur?.();
    if (['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) e.preventDefault();
    if (!this.keys.has(e.code)) {
      if (e.code === 'ShiftLeft' || e.code === 'ShiftRight') this.dashLatch = true;
      if (e.code === 'KeyE' || e.code === 'KeyJ') this.slashLatch = true;
    }
    this.keys.add(e.code);
    this.pump();
  };

  private onUp = (e: KeyboardEvent): void => {
    this.keys.delete(e.code);
    this.pump();
  };

  private onBlur = (): void => this.keys.clear();

  start(): void {
    this.stop();
    window.addEventListener('keydown', this.onDown);
    window.addEventListener('keyup', this.onUp);
    window.addEventListener('blur', this.onBlur);
    (document.activeElement as HTMLElement | null)?.blur?.();
    this.timer = window.setInterval(() => this.pump(), POLL_MS);
  }

  stop(): void {
    if (this.timer !== null) window.clearInterval(this.timer);
    this.timer = null;
    window.removeEventListener('keydown', this.onDown);
    window.removeEventListener('keyup', this.onUp);
    window.removeEventListener('blur', this.onBlur);
    this.keys.clear();
  }

  get running(): boolean {
    return this.timer !== null;
  }

  private toArena(sx: number, sy: number): [number, number] {
    if (Math.abs(this.boxRotDeg) < 1e-4) return [sx, sy];
    const r = (this.boxRotDeg * Math.PI) / 180;
    const c = Math.cos(r);
    const s = Math.sin(r);
    return [sx * c + sy * s, -sx * s + sy * c];
  }

  private pump(): void {
    const now = performance.now();
    const gp = this.pad.poll();
    if (gp.restartPressed) this.press(true);
    if (gp.throwHold && !this.padThrow) this.press(false);
    this.padThrow = gp.throwHold;
    const k = (...c: string[]): boolean => c.some((x) => this.keys.has(x));
    let sx = (k('KeyD', 'ArrowRight') ? 1 : 0) - (k('KeyA', 'ArrowLeft') ? 1 : 0);
    let sy = (k('KeyW', 'ArrowUp') ? 1 : 0) - (k('KeyS', 'ArrowDown') ? 1 : 0);
    if (sx === 0 && sy === 0) {
      sx = gp.dpadX;
      sy = gp.dpadY;
    }
    const throwHold = k('Space') || gp.throwHold ? 1 : 0;
    const dash = k('ShiftLeft', 'ShiftRight') || this.dashLatch || gp.dashHeld || gp.dashPressed ? 1 : 0;
    const slash = k('KeyE', 'KeyJ') || this.slashLatch || gp.slashHeld || gp.slashPressed ? 1 : 0;
    this.dashLatch = this.slashLatch = false;

    let mx = 0;
    let my = 0;
    if (gp.stickActive) {
      this.aimAngle = null;
      [mx, my] = this.toArena(gp.stickX, gp.stickY);
      this.lastAngle = Math.atan2(my, mx);
    } else if (throwHold && this.discs > 0) {
      // charging: held keys aim; none held = keep aiming where the fighter faces
      if (sx !== 0 || sy !== 0) {
        const [ax, ay] = this.toArena(sx, sy);
        this.aimAngle = Math.atan2(ay, ax);
      } else if (this.aimAngle === null) {
        this.aimAngle = this.facing ?? this.lastAngle;
      }
      this.lastAngle = this.aimAngle;
      mx = Math.cos(this.aimAngle);
      my = Math.sin(this.aimAngle);
    } else {
      this.aimAngle = null;
      const len = Math.hypot(sx, sy);
      if (len > 0) {
        [mx, my] = this.toArena(sx / Math.max(1, len), sy / Math.max(1, len));
        this.lastAngle = Math.atan2(my, mx);
      }
    }
    const key = `${mx.toFixed(3)},${my.toFixed(3)},${throwHold},${dash},${slash}`;
    if (key === this.lastKey && now - this.lastAt < HEARTBEAT_MS) return;
    this.lastKey = key;
    this.lastAt = now;
    this.send([mx, my, throwHold, dash, slash]);
  }
}
