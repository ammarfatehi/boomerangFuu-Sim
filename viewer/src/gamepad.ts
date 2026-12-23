export interface GamepadSample {
  connected: boolean;
  name: string;
  isSwitchPro: boolean;
  stickX: number;
  stickY: number;
  stickActive: boolean;
  dpadX: number;
  dpadY: number;
  throwHold: boolean;
  dashHeld: boolean;
  dashPressed: boolean;
  slashHeld: boolean;
  slashPressed: boolean;
  restartPressed: boolean;
  /** In a menu: the button at the bottom confirms and the right one goes back; the other way round on Nintendo's. */
  confirmHeld: boolean;
  backHeld: boolean;
}

interface DualRumbleActuator {
  playEffect?: (
    type: 'dual-rumble',
    params: {
      startDelay?: number;
      duration: number;
      weakMagnitude: number;
      strongMagnitude: number;
    },
  ) => Promise<string> | void;
}

type GamepadWithHaptics = Gamepad & {
  vibrationActuator?: DualRumbleActuator | null;
};

const STICK_DEADZONE = 0.16;
const TRIGGER_THRESHOLD = 0.35;
const SWITCH_PRO_RE = /pro controller|nintendo|057e|2009/i;

function isButtonActive(gp: Gamepad, idx: number, threshold = TRIGGER_THRESHOLD): boolean {
  if (idx < 0 || idx >= gp.buttons.length) return false;
  const btn = gp.buttons[idx];
  return Boolean(btn && (btn.pressed || btn.value > threshold));
}

/** What a person plays with: the keyboard, a controller by its number in the browser, or one that is not there. */
export type Device = 'keys' | number | null;

/** The controllers there are. A browser only shows one once a button on it was pressed. */
export function pads(): Gamepad[] {
  if (typeof navigator === 'undefined' || typeof navigator.getGamepads !== 'function') return [];
  return [...navigator.getGamepads()].filter((g): g is Gamepad => !!g && g.connected && g.buttons.length >= 4 && g.axes.length >= 2);
}

export function padAt(i: number): Gamepad | null {
  return pads().find((g) => g.index === i) ?? null;
}

const busy = (g: Gamepad): boolean => g.buttons.some((b) => b.pressed) || Math.hypot(g.axes[0], g.axes[1]) > 0.5;
let lastUsed = -1;
/** For somebody who plays alone: whichever controller was touched last. */
export function padInUse(): Gamepad | null {
  const now = pads().find(busy);
  if (now) lastUsed = now.index;
  return padAt(lastUsed) ?? selectActiveGamepad();
}

function selectActiveGamepad(): Gamepad | null {
  if (typeof navigator === 'undefined' || typeof navigator.getGamepads !== 'function') {
    return null;
  }
  const rawList = navigator.getGamepads();
  let switchPro: Gamepad | null = null;
  let standard: Gamepad | null = null;
  let firstConnected: Gamepad | null = null;

  for (let i = 0; i < rawList.length; i++) {
    const gp = rawList[i];
    if (!gp || !gp.connected) continue;
    if (!firstConnected) firstConnected = gp;
    if (SWITCH_PRO_RE.test(gp.id)) {
      switchPro = gp;
      break;
    }
    if (!standard && gp.mapping === 'standard') {
      standard = gp;
    }
  }
  return switchPro ?? standard ?? firstConnected;
}

function decodeRawHatDpad(hat: number): { x: number; y: number } {
  // Common macOS/Firefox non-standard HID hat encoding in [-1, 1] (centered > 1.1 or NaN)
  if (!Number.isFinite(hat) || Math.abs(hat) > 1.05) return { x: 0, y: 0 };
  // 8-way hat steps: -1.0 (Up), -0.714 (UR), -0.429 (R), -0.143 (DR), 0.143 (D), 0.429 (DL), 0.714 (L), 1.0 (UL)
  const step = Math.round(((hat + 1) / 2) * 7);
  switch (step) {
    case 0:
      return { x: 0, y: 1 };
    case 1:
      return { x: 1, y: 1 };
    case 2:
      return { x: 1, y: 0 };
    case 3:
      return { x: 1, y: -1 };
    case 4:
      return { x: 0, y: -1 };
    case 5:
      return { x: -1, y: -1 };
    case 6:
      return { x: -1, y: 0 };
    case 7:
      return { x: -1, y: 1 };
    default:
      return { x: 0, y: 0 };
  }
}

export class GamepadController {
  private prevDash = false;
  private prevSlash = false;
  private prevRestart = false;
  private lastConnected = false;
  private lastLabel = '';
  private lastRumbleAt = 0;
  private onConnectionChange?: (connected: boolean, label: string, fullId: string) => void;

  private boundConnected: (e: GamepadEvent) => void;
  private boundDisconnected: (e: GamepadEvent) => void;

  /** `pick`: the controller it reads. */
  constructor(private pick: () => Gamepad | null = selectActiveGamepad, onConnectionChange?: (connected: boolean, label: string, fullId: string) => void) {
    this.onConnectionChange = onConnectionChange;
    this.boundConnected = () => this.refreshConnectionState();
    this.boundDisconnected = () => this.refreshConnectionState();

    if (typeof window !== 'undefined') {
      window.addEventListener('gamepadconnected', this.boundConnected);
      window.addEventListener('gamepaddisconnected', this.boundDisconnected);
    }
    this.refreshConnectionState();
  }

  public dispose(): void {
    if (typeof window !== 'undefined') {
      window.removeEventListener('gamepadconnected', this.boundConnected);
      window.removeEventListener('gamepaddisconnected', this.boundDisconnected);
    }
  }

  public refreshConnectionState(): { connected: boolean; label: string; fullId: string } {
    const gp = this.pick();
    const connected = Boolean(gp);
    const isSwitchPro = gp ? SWITCH_PRO_RE.test(gp.id) : false;
    const label = !gp ? '' : isSwitchPro ? 'Pro Controller' : 'Gamepad';
    const fullId = gp?.id ?? '';

    if (connected !== this.lastConnected || label !== this.lastLabel) {
      this.lastConnected = connected;
      this.lastLabel = label;
      if (!connected) {
        this.prevDash = false;
        this.prevSlash = false;
        this.prevRestart = false;
      }
      this.onConnectionChange?.(connected, label, fullId);
    }
    return { connected, label, fullId };
  }

  public poll(): GamepadSample {
    const gp = this.pick();
    if (!gp) {
      if (this.lastConnected) this.refreshConnectionState();
      this.prevDash = false;
      this.prevSlash = false;
      this.prevRestart = false;
      return {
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
    }

    const isSwitchPro = SWITCH_PRO_RE.test(gp.id);
    const label = isSwitchPro ? 'Pro Controller' : 'Gamepad';
    if (!this.lastConnected || this.lastLabel !== label) {
      this.lastConnected = true;
      this.lastLabel = label;
      this.onConnectionChange?.(true, label, gp.id);
    }

    // Left stick: axes[0] (+X right), -axes[1] (+Y up in sim coordinates)
    const rawX = gp.axes.length > 0 && Number.isFinite(gp.axes[0]) ? gp.axes[0] : 0;
    const rawY = gp.axes.length > 1 && Number.isFinite(gp.axes[1]) ? -gp.axes[1] : 0;
    const rawMag = Math.hypot(rawX, rawY);

    let stickX = 0;
    let stickY = 0;
    let stickActive = false;
    if (rawMag > STICK_DEADZONE) {
      const scaled = Math.min(1.0, (rawMag - STICK_DEADZONE) / (1.0 - STICK_DEADZONE));
      stickX = (rawX / rawMag) * scaled;
      stickY = (rawY / rawMag) * scaled;
      stickActive = true;
    }

    // D-Pad: standard W3C buttons[12..15], with raw HID hat fallback on non-standard profiles
    let dpadX = 0;
    let dpadY = 0;
    if (gp.buttons.length >= 16) {
      if (isButtonActive(gp, 15)) dpadX += 1;
      if (isButtonActive(gp, 14)) dpadX -= 1;
      if (isButtonActive(gp, 12)) dpadY += 1;
      if (isButtonActive(gp, 13)) dpadY -= 1;
    } else if (gp.mapping !== 'standard' && gp.axes.length >= 10) {
      const hat = decodeRawHatDpad(gp.axes[9]);
      dpadX = hat.x;
      dpadY = hat.y;
    }

    // Authentic Boomerang Fu Switch Pro Controller button layout (W3C standard mapping):
    //   Throw / Charge / Recall: A (1), X (3), R (5), ZR (7)
    //   Dash:                    B (0), ZL (6)
    //   Slash (separate button, like the real game): Y (2), L (4)
    //   Restart Round:           Plus / Start (9)
    const throwHold =
      isButtonActive(gp, 1) ||
      isButtonActive(gp, 3) ||
      isButtonActive(gp, 5) ||
      isButtonActive(gp, 7);

    const dashHeld = isButtonActive(gp, 0) || isButtonActive(gp, 6);
    const slashHeld = isButtonActive(gp, 2) || isButtonActive(gp, 4);

    const restartHeld = isButtonActive(gp, 9);

    const dashPressed = dashHeld && !this.prevDash;
    const restartPressed = restartHeld && !this.prevRestart;
    const slashPressed = slashHeld && !this.prevSlash;
    this.prevDash = dashHeld;
    this.prevSlash = slashHeld;
    this.prevRestart = restartHeld;

    return {
      connected: true,
      name: label,
      isSwitchPro,
      stickX,
      stickY,
      stickActive,
      dpadX,
      dpadY,
      throwHold,
      dashHeld,
      dashPressed,
      slashHeld,
      slashPressed,
      restartPressed,
      confirmHeld: isButtonActive(gp, isSwitchPro ? 1 : 0),
      backHeld: isButtonActive(gp, isSwitchPro ? 0 : 1),
    };
  }

  public rumble(
    strongMagnitude: number,
    weakMagnitude: number,
    durationMs: number,
    priority = false,
  ): void {
    const now = performance.now();
    if (!priority && now - this.lastRumbleAt < 45) return;
    const gp = this.pick() as GamepadWithHaptics | null;
    const actuator = gp?.vibrationActuator;
    if (!actuator || typeof actuator.playEffect !== 'function') return;
    this.lastRumbleAt = now;
    try {
      const result = actuator.playEffect('dual-rumble', {
        startDelay: 0,
        duration: durationMs,
        weakMagnitude: Math.max(0, Math.min(1, weakMagnitude)),
        strongMagnitude: Math.max(0, Math.min(1, strongMagnitude)),
      });
      if (result && typeof (result as Promise<string>).catch === 'function') {
        (result as Promise<string>).catch(() => {
          // ignore unsupported haptic errors
        });
      }
    } catch {
      // ignore unsupported browser haptic implementations
    }
  }
}
