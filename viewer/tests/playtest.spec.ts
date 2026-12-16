import { expect, test, type Page, type WebSocket } from '@playwright/test';

interface FrameSample {
  t: number;
  x: number | null;
}

/** Records every WS frame message (timestamp + player 0 x) and every WebSocket opened. */
function instrument(page: Page) {
  const frames: FrameSample[] = [];
  const sockets: WebSocket[] = [];
  const restarts: number[] = [];
  page.on('websocket', (ws) => {
    if (!ws.url().includes('/ws/playtest')) return;
    sockets.push(ws);
    ws.on('framereceived', ({ payload }) => {
      if (typeof payload !== 'string') return;
      let msg: { type?: string; frame?: { players?: { id: number; x: number }[] } };
      try {
        msg = JSON.parse(payload);
      } catch {
        return;
      }
      if (msg.type === 'init' || msg.type === 'restarted') restarts.push(performance.now());
      if (msg.type !== 'frame' || !msg.frame) return;
      const p0 = msg.frame.players?.find((p) => p.id === 0) ?? msg.frame.players?.[0];
      frames.push({ t: performance.now(), x: p0 ? p0.x : null });
    });
  });
  const lastX = () => {
    for (let i = frames.length - 1; i >= 0; i--) if (frames[i].x !== null) return frames[i].x as number;
    return NaN;
  };
  return { frames, sockets, restarts, lastX };
}

async function openPlaytest(page: Page, botMode = 'solo') {
  const tel = instrument(page);
  await page.goto(process.env.BFU_PLAYTEST_URL!);
  await page.click('#tab-playtest'); // Live auto-connects when its tab opens
  await expect(page.locator('#ws-status')).toContainText('Live', { timeout: 15_000 });
  if (botMode !== 'solo') {
    await page.selectOption('#bot-mode-select', botMode); // restarts on the same socket
    await expect(page.locator('#ws-status')).toContainText('Live');
  }
  await expect.poll(() => tel.frames.length, { timeout: 10_000 }).toBeGreaterThan(10);
  return tel;
}

async function holdKey(page: Page, key: string, ms: number) {
  await page.keyboard.down(key);
  await page.waitForTimeout(ms);
  await page.keyboard.up(key);
}

/** Hold D (then A, in case D hits a wall) and assert player 0's x moves in the WS frames. */
async function assertMoves(page: Page, tel: ReturnType<typeof instrument>, label: string) {
  for (const key of ['d', 'a']) {
    const x0 = tel.lastX();
    await holdKey(page, key, 500);
    await page.waitForTimeout(150);
    const dx = Math.abs(tel.lastX() - x0);
    if (dx > 0.05) return;
  }
  throw new Error(`player 0 did not move after interacting with ${label}`);
}

test('game keys still reach the server after interacting with each control', async ({ page }) => {
  const tel = await openPlaytest(page);

  const controls: { label: string; sel: string; act: () => Promise<void> }[] = [
    { label: 'arena select', sel: '#arena-select', act: () => page.selectOption('#arena-select', 'crate_yard').then(() => {}) },
    { label: 'bot mode select', sel: '#bot-mode-select', act: () => page.selectOption('#bot-mode-select', 'dummies').then(() => {}) },
    { label: 'powerups toggle', sel: '#powerups-toggle', act: () => page.locator('label[for="powerups-toggle"]').click() },
    { label: 'Restart button', sel: '#btn-ws-restart', act: () => page.click('#btn-ws-restart') },
    { label: '3D/2D toggle', sel: '#btn-view-mode', act: () => page.click('#btn-view-mode') },
  ];

  for (const c of controls) {
    await c.act();
    await page.waitForTimeout(1000); // let any restart settle
    // Re-create the focus trap explicitly: the control has keyboard focus when keys arrive.
    await page.focus(c.sel);
    await assertMoves(page, tel, c.label);
    await expect(page.locator('#ws-status'), c.label).toContainText('Live');
  }
  expect(tel.sockets.length, 'controls must not reconnect').toBe(1);
});

test('Space x5 + Enter on a focused button do not re-click it (one WebSocket, no restart, stays Live)', async ({ page }) => {
  const tel = await openPlaytest(page);
  await page.click('#btn-ws-restart'); // a mouse click must not leave it holding focus
  await page.waitForTimeout(1000);
  const restartsBefore = tel.restarts.length;
  await page.focus('#btn-ws-restart'); // worst case: button focused when the player throws
  for (let i = 0; i < 5; i++) {
    await page.keyboard.press('Space');
    await page.waitForTimeout(120);
  }
  await page.keyboard.press('Enter');
  await page.waitForTimeout(1500);
  expect(tel.sockets.length, 'WebSockets opened').toBe(1);
  expect(tel.sockets[0].isClosed()).toBe(false);
  expect(tel.restarts.length, 'Space/Enter re-clicked Restart').toBe(restartsBefore);
  await expect(page.locator('#ws-status')).toContainText('Live');
});

test('Tab still moves focus between controls in playtest', async ({ page }) => {
  await openPlaytest(page);
  await page.focus('#arena-select');
  await page.keyboard.press('Tab');
  expect(await page.evaluate(() => document.activeElement?.id)).toBe('bot-mode-select');
});

test('lag soak: 5 bots for 10 s holds >= 55 fps with no gap > 100 ms', async ({ page }) => {
  // Timestamp frames via CDP as the browser receives them. Needs the real GPU
  // (playwright.config.ts): software WebGL stalls the page and batches frames.
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Network.enable');
  await page.addInitScript(() => {
    const lt: string[] = [];
    (window as unknown as { __longTasks: string[] }).__longTasks = lt;
    new PerformanceObserver((l) => {
      for (const e of l.getEntries()) lt.push(`${(e.startTime / 1000).toFixed(2)}s:${e.duration.toFixed(0)}ms`);
    }).observe({ type: 'longtask', buffered: true });
  });
  let seg: number[] = [];
  const segments: number[][] = [seg];
  let matchOver = false;
  cdp.on('Network.webSocketFrameReceived', (e) => {
    const data = e.response.payloadData;
    if (!data.startsWith('{"type":"frame"')) return;
    seg.push(e.timestamp * 1000);
    if (data.includes('"done":true')) matchOver = true;
  });
  await openPlaytest(page, '5bots');
  await page.waitForTimeout(3000); // warm-up: skip one-off startup cost (lazy 3D/effect init)
  seg = [];
  segments.length = 0;
  segments.push(seg);
  // Player 0 idles and can die, ending the match; restart (R) and soak on across matches,
  // never counting the intentional match-over pause.
  const t0 = Date.now();
  while (Date.now() - t0 < 10_000) {
    await page.waitForTimeout(100);
    if (matchOver) {
      matchOver = false;
      seg = [];
      segments.push(seg);
      await page.keyboard.press('r');
      await page.waitForTimeout(500);
      seg.length = 0; // drop frames from the restart handshake
    }
  }
  let frames = 0;
  let secs = 0;
  let maxGap = 0;
  for (const sg of segments) {
    if (sg.length < 2) continue;
    frames += sg.length - 1;
    secs += (sg[sg.length - 1] - sg[0]) / 1000;
    for (let i = 1; i < sg.length; i++) maxGap = Math.max(maxGap, sg[i] - sg[i - 1]);
  }
  const fps = frames / secs;
  const longTasks = await page.evaluate(() => (window as unknown as { __longTasks: string[] }).__longTasks);
  console.log(`page long tasks (>50 ms): ${longTasks.filter((x) => parseInt(x.split(':')[1]) > 80).join(' ') || 'none > 80 ms'}`);
  console.log(`soak: ${frames} frames over ${secs.toFixed(2)} s in ${segments.length} match(es) = ${fps.toFixed(1)} fps, max gap ${maxGap.toFixed(1)} ms`);
  expect(secs).toBeGreaterThan(8);
  expect(fps).toBeGreaterThanOrEqual(55);
  expect(maxGap).toBeLessThanOrEqual(100);
});
