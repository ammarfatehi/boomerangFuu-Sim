// Sanity checks for PlaytestClient continuous 360-degree charge aiming.
// Run: npx tsx src/playtest.check.ts
import { AIM_ROTATE_RAD_S, PlaytestClient, normalizeAngle, stepChargeAimAngle } from './playtest';

let bad = 0;
function check(name: string, cond: boolean, detail = ''): void {
  if (!cond) bad++;
  console.log(cond ? 'ok ' : 'BAD', name, detail);
}

// 1. Pure helper checks: continuous CCW / CW rotation & wrap-around
{
  let a = 0;
  const steps = 100;
  const dt = 0.02; // 2.0 s total -> 8.0 rad (> full 360° = 6.283 rad)
  let totalDelta = 0;
  for (let i = 0; i < steps; i++) {
    const next = stepChargeAimAngle(a, 1, dt);
    totalDelta += normalizeAngle(next - a);
    a = next;
  }
  const expected = AIM_ROTATE_RAD_S * steps * dt;
  check(
    'stepChargeAimAngle CCW full 360+',
    Math.abs(totalDelta - expected) < 1e-6,
    `delta=${totalDelta.toFixed(4)} expected=${expected.toFixed(4)}`,
  );

  // CW rotation
  let b = 0;
  let totalCw = 0;
  for (let i = 0; i < steps; i++) {
    const next = stepChargeAimAngle(b, -1, dt);
    totalCw += normalizeAngle(next - b);
    b = next;
  }
  check(
    'stepChargeAimAngle CW full 360+',
    Math.abs(totalCw + expected) < 1e-6,
    `delta=${totalCw.toFixed(4)} expected=${(-expected).toFixed(4)}`,
  );

  // Zero turnDir holds angle
  check(
    'stepChargeAimAngle holds when turnDir=0',
    Math.abs(stepChargeAimAngle(1.234, 0, 0.05) - 1.234) < 1e-9,
  );
}

// 2. End-to-end PlaytestClient input loop test with mocked WebSocket & clock
{
  let fakeNow = 1000;
  const origPerf = globalThis.performance;
  Object.defineProperty(globalThis, 'performance', {
    configurable: true,
    value: { now: () => fakeNow },
  });

  const sent: Array<{ type: string; action?: number[] }> = [];
  class FakeWS {
    static OPEN = 1;
    readyState = 1;
    onopen: (() => void) | null = null;
    onmessage: ((ev: { data: string }) => void) | null = null;
    onerror: (() => void) | null = null;
    onclose: (() => void) | null = null;
    constructor(_url: string) {}
    send(data: string): void {
      sent.push(JSON.parse(data));
    }
    close(): void {
      this.readyState = 3;
    }
  }
  const origWS = (globalThis as Record<string, unknown>).WebSocket;
  const origWin = (globalThis as Record<string, unknown>).window;
  (globalThis as Record<string, unknown>).WebSocket = FakeWS;
  (globalThis as Record<string, unknown>).window = {
    location: { protocol: 'http:', host: '127.0.0.1:8765' },
    setInterval: () => 1,
    clearInterval: () => {},
    addEventListener: () => {},
    removeEventListener: () => {},
  };

  try {
    const client = new PlaytestClient({
      onStatus: () => {},
      onInit: () => {},
      onFrame: () => {},
      onError: (m) => {
        throw new Error(m);
      },
    });
    client.connect('rooms', 'solo', false);
    const ws = (client as unknown as { ws: FakeWS }).ws;
    ws.onopen?.();
    ws.onmessage?.({
      data: JSON.stringify({
        type: 'init',
        arena: { id: 'rooms', box_rot_deg: 45, bounds: { width: 20, height: 12 }, solid_walls: [] },
        frame: {
          tick: 0,
          players: [{ id: 0, x: 0, y: 0, vx: 0, vy: 0, facing: 0, alive: true, boomerangs_held: 1, charging: false }],
          boomerangs: [],
          events: [],
        },
      }),
    });
    sent.length = 0;

    // Hold Space + ArrowLeft and advance clock for 1.8s (> full 360° turn)
    client.handleKeyDown('Space');
    client.handleKeyDown('ArrowLeft');
    // Simulate OS key-repeat at same timestamp (dt=0) - must NOT double-rotate
    client.handleKeyDown('ArrowLeft');
    client.handleKeyDown('ArrowLeft');

    const angles: number[] = [];
    for (let i = 0; i < 180; i++) {
      fakeNow += 10; // 10 ms per step -> 1.8s total = 7.2 rad
      client.pumpInput();
      const last = sent[sent.length - 1];
      if (last?.action) {
        angles.push(Math.atan2(last.action[1], last.action[0]));
      }
    }

    let unwrapped = 0;
    for (let i = 1; i < angles.length; i++) {
      const step = normalizeAngle(angles[i] - angles[i - 1]);
      unwrapped += step;
    }
    const expectedTurn = AIM_ROTATE_RAD_S * 1.8;
    check(
      'PlaytestClient Space+ArrowLeft rotates smoothly >360° (even with box_rot_deg=45)',
      Math.abs(unwrapped - expectedTurn) < 0.08,
      `unwrapped=${unwrapped.toFixed(3)} expected=${expectedTurn.toFixed(3)}`,
    );

    // Release ArrowLeft while still holding Space -> angle must stay constant
    const heldAngle = angles[angles.length - 1];
    client.handleKeyUp('ArrowLeft');
    fakeNow += 100;
    client.pumpInput();
    const afterRelease = sent[sent.length - 1]?.action;
    const afterAngle = afterRelease ? Math.atan2(afterRelease[1], afterRelease[0]) : NaN;
    check(
      'PlaytestClient holds aim angle when ArrowLeft released during charge',
      Math.abs(normalizeAngle(afterAngle - heldAngle)) < 0.01,
      `held=${heldAngle.toFixed(3)} after=${afterAngle.toFixed(3)}`,
    );

    // Hold ArrowRight while still holding Space -> rotates CW (-rad)
    client.handleKeyDown('ArrowRight');
    const cwAngles: number[] = [afterAngle];
    for (let i = 0; i < 50; i++) {
      fakeNow += 10; // 0.5s -> -2.0 rad
      client.pumpInput();
      const last = sent[sent.length - 1];
      if (last?.action) {
        cwAngles.push(Math.atan2(last.action[1], last.action[0]));
      }
    }
    let cwUnwrapped = 0;
    for (let i = 1; i < cwAngles.length; i++) {
      cwUnwrapped += normalizeAngle(cwAngles[i] - cwAngles[i - 1]);
    }
    check(
      'PlaytestClient Space+ArrowRight rotates CW smoothly',
      Math.abs(cwUnwrapped + AIM_ROTATE_RAD_S * 0.5) < 0.05,
      `cw=${cwUnwrapped.toFixed(3)} expected=${(-AIM_ROTATE_RAD_S * 0.5).toFixed(3)}`,
    );

    client.disconnect();
  } finally {
    Object.defineProperty(globalThis, 'performance', { configurable: true, value: origPerf });
    (globalThis as Record<string, unknown>).WebSocket = origWS;
    (globalThis as Record<string, unknown>).window = origWin;
  }
}

if (bad) throw new Error(`${bad} playtest aiming checks failed`);
console.log('All playtest aiming checks passed!');
