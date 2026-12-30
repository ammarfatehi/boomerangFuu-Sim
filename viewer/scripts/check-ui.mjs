/**
 * Goes through the menu as a player would and fails on what looks or feels wrong: a highlight that does not fit what it
 * is around, text that is cut off or runs into something, a page that stops, keys that do not arrive.
 *
 *   node --experimental-websocket scripts/check-ui.mjs [http://localhost:8765] [folder for the pictures]
 *
 * Needs a running scripts/playtest_server.py (with viewer/dist built) and Chrome (or CHROME=path). It never presses
 * "Play in real game". Look at the pictures too: it finds what can be measured, not what is ugly.
 */
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const url = process.argv[2] ?? 'http://localhost:8765';
const out = process.argv[3] ?? join(tmpdir(), 'bfu-ui');
const FREEZE = 200; // ms the page may stop, on a busy PC; more right after it opens, when the sound card starts
const chrome = [process.env.CHROME, 'C:/Program Files/Google/Chrome/Application/chrome.exe', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/usr/bin/google-chrome', '/usr/bin/chromium'].find((p) => p && existsSync(p));
if (!chrome) throw new Error('no Chrome: set CHROME to its path');
mkdirSync(out, { recursive: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const bad = [];

/** In the page: everything about what is on show that can be measured. */
const LOOK = `window.look = (hovered) => {
  const bad = [], R = (e) => e.getBoundingClientRect(), page = document.querySelector('.gm-layer:not(.hidden)'), S = R(document.querySelector('.gm'));
  const u = S.width / parseFloat(getComputedStyle(document.querySelector('.gm')).getPropertyValue('--w')); // one of the page's units
  const name = (e) => '.' + e.className.toString().replace(/ /g, '.') + ' "' + e.textContent.trim().slice(0, 24) + '"';
  const seen = (e) => e.checkVisibility({ visibilityProperty: true, opacityProperty: true }) && R(e).width > 0;
  const clip = page.querySelector('.gm-scroll, .gm-bots');
  const inView = (e) => { if (!clip || !clip.contains(e)) return true; const a = R(e), c = R(clip); return a.top >= c.top - 1 && a.bottom <= c.bottom + 1; };
  const texts = [...page.querySelectorAll('*')].filter((e) => seen(e) && inView(e) && [...e.childNodes].some((n) => n.nodeType === 3 && n.data.trim()));
  // one range for all: the page has to look after every range there is each time it changes, and would seem slow
  const range = (window.RANGE ??= document.createRange());
  const box = (e) => { range.selectNodeContents(e); const b = range.getBoundingClientRect(); range.selectNodeContents(document.head); return b; };
  const boxes = texts.map(box);
  for (const [i, e] of texts.entries()) {
    if (e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).display !== 'inline') bad.push('cut off: ' + name(e));
    const b = boxes[i];
    if (b.left < S.left || b.right > S.right || b.top < S.top || b.bottom > S.bottom) bad.push('outside the page: ' + name(e));
  }
  for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) {
    const [p, q, a, b] = [texts[i], texts[j], boxes[i], boxes[j]];
    const w = Math.min(a.right, b.right) - Math.max(a.left, b.left), h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
    if (w > 1 && h > 8 * u && !p.contains(q) && !q.contains(p)) bad.push('text on text: ' + name(p) + ' and ' + name(q));
  }
  const on = [...document.querySelectorAll('.gm-f.on')];
  if (on.length !== 1) bad.push(on.length + ' things highlighted at once');
  if (hovered && on[0] !== hovered) bad.push('hovering ' + name(hovered) + ' highlights ' + (on[0] ? name(on[0]) : 'nothing'));
  for (const seat of page.querySelectorAll('.gm-seat.on:not(.empty)')) {
    const ring = seat.querySelector('.gm-ring'), disc = seat.querySelector('.gm-disc'), a = R(ring), b = R(disc);
    if (!seen(ring)) bad.push('no ring around ' + name(seat));
    if (Math.abs(a.left + a.right - b.left - b.right) > 2 || Math.abs(a.top + a.bottom - b.top - b.bottom) > 2) bad.push('ring off centre: ' + name(seat));
    if (ring.style.mask !== disc.style.mask) bad.push('ring of another shape: ' + name(seat));
    for (const t of seat.querySelectorAll('.gm-name, .gm-kind')) if (box(t).top < a.bottom - 6 * u) bad.push('ring over ' + name(t));
  }
  for (const c of page.querySelectorAll('.gm-pic canvas')) {
    const a = R(c), b = R(c.parentElement);
    if (Math.abs(a.left - b.left) > 1 || Math.abs(a.top - b.top) > 1 || Math.abs(a.width - b.width) > 2) bad.push('picture not in its frame: ' + name(c.closest('.gm-f')));
  }
  for (const e of on.filter((x) => x.classList.contains('gm-map'))) {
    const f = getComputedStyle(e, '::before'), bottom = R(e).top + (parseFloat(f.top) + parseFloat(f.height)) * u;
    if (box(e.querySelector('.gm-map-name')).top < bottom - 5 * u) bad.push('frame over the name: ' + name(e));
  }
  for (const seat of page.querySelectorAll('.gm-seat:not(.empty)')) if (!/^(bot|keyboard|controller( \\d)?|no controller)$/i.test(seat.querySelector('.gm-kind').textContent)) bad.push('human or bot? ' + name(seat));
  return bad;
};
window.STOPS = []; window.SHOTS = []; // taking a picture stops the page too: not its fault
 new PerformanceObserver((l) => l.getEntries().forEach((e) => STOPS.push([e.startTime, Math.round(e.duration)]))).observe({ entryTypes: ['longtask'] });
window.SOCKETS = []; { const W = WebSocket; window.WebSocket = class extends W { constructor(u) { super(u); SOCKETS.push(this); this.addEventListener('message', (e) => { const m = JSON.parse(e.data); if (m.type === 'frame') window.FRAME = m.frame; }); } send(d) { const m = JSON.parse(d); (window.SENT ??= []).push(m.type); if (m.type === 'input') window.INPUT = m.action; super.send(d); } }; }`;

async function run(port, w, h) {
  const at = `${w}x${h}`;
  const fail = (what) => { if (!bad.includes(`${at}: ${what}`)) bad.push(`${at}: ${what}`); };
  const proc = spawn(chrome, ['--headless=new', `--user-data-dir=${mkdtempSync(join(tmpdir(), 'bfu-ui-'))}`, `--window-size=${w},${h}`, `--remote-debugging-port=${port}`, '--ignore-gpu-blocklist', ...(process.platform === 'win32' ? ['--use-angle=d3d11'] : []), '--mute-audio', '--no-first-run', 'about:blank'], { stdio: 'ignore' });
  try {
    let tab;
    for (let i = 0; i < 40 && !tab; i++) {
      await sleep(250);
      tab = await fetch(`http://127.0.0.1:${port}/json`).then((r) => r.json()).then((l) => l.find((t) => t.type === 'page')).catch(() => null);
    }
    const ws = new WebSocket(tab.webSocketDebuggerUrl);
    await new Promise((r) => (ws.onopen = r));
    let id = 0;
    const waiting = {};
    ws.onmessage = (m) => {
      const d = JSON.parse(m.data);
      if (d.id) waiting[d.id](d.result);
      else if (d.method === 'Runtime.exceptionThrown') fail(`error: ${d.params.exceptionDetails.exception?.description?.slice(0, 200)}`);
      else if (d.method === 'Runtime.consoleAPICalled' && /error|warning/.test(d.params.type)) fail(`console: ${d.params.args.map((a) => a.value ?? a.description).join(' ').slice(0, 200)}`);
    };
    const send = (method, params = {}) => new Promise((r) => { waiting[++id] = r; ws.send(JSON.stringify({ id, method, params })); });
    const ev = async (expression) => {
      const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
      if (r.exceptionDetails) throw new Error(`${expression.slice(0, 80)}: ${r.exceptionDetails.exception?.description}`);
      return r.result.value;
    };
    const until = async (e, what, s = 20) => {
      for (const end = Date.now() + s * 1000; Date.now() < end; await sleep(30)) if (await ev(e)) return true;
      fail(`never happened: ${what}`);
      return false;
    };
    const shot = async (name) => {
      const t = await ev('performance.now()');
      writeFileSync(join(out, `${at}_${name}.png`), Buffer.from((await send('Page.captureScreenshot')).data, 'base64'));
      await ev(`SHOTS.push([${t}, performance.now()])`);
    };
    const KEYS = { Enter: 13, Escape: 27, ArrowDown: 40, ArrowUp: 38, ArrowLeft: 37, ArrowRight: 39, ' ': 32 };
    const key = async (k, hold = 0) => {
      const p = { key: k, code: k === ' ' ? 'Space' : k.length === 1 ? `Key${k.toUpperCase()}` : k, windowsVirtualKeyCode: KEYS[k] ?? k.toUpperCase().charCodeAt(0), ...(k.length === 1 ? { text: k } : {}) };
      await send('Input.dispatchKeyEvent', { type: 'keyDown', ...p });
      if (hold) await sleep(hold);
      await send('Input.dispatchKeyEvent', { type: 'keyUp', ...p, text: undefined });
    };
    const point = async (find) => ev(`(() => { const e = ${find}; if (!e) return null; e.scrollIntoView({ block: 'nearest' }); const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })()`);
    const move = async (find) => {
      const p = await point(find);
      if (!p) return fail(`not there: ${find}`), null;
      await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: p[0] - 4, y: p[1] });
      await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: p[0], y: p[1] });
      return p;
    };
    const click = async (find) => {
      const p = await move(find);
      if (p) for (const type of ['mousePressed', 'mouseReleased']) await send('Input.dispatchMouseEvent', { type, x: p[0], y: p[1], button: 'left', clickCount: 1 });
    };
    const q = (s) => `document.querySelector(${JSON.stringify(s)})`;
    const text = (cls, t) => `[...document.querySelectorAll('${cls}')].find((e) => e.checkVisibility() && e.textContent.includes('${t}'))`;
    const look = async (where, el = 'null') => { for (const b of await ev(`look(${el})`)) fail(`${where}: ${b}`); };
    /** Every single thing on a screen, one after another. */
    const hoverAll = async (where, most = 60) => {
      const items = `[...document.querySelectorAll('.gm-layer:not(.hidden) .gm-f')].filter((e) => e.checkVisibility() && !e.classList.contains('later'))`;
      const n = Math.min(most, await ev(`${items}.length`));
      const at = (i) => `(() => { const e = ${items}[${i}]; if (!e) return null; e.scrollIntoView({ block: 'nearest' }); const r = e.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })()`;
      await move(`${items}[${n - 1}]`); // so that the mouse has to move to the first
      let p = await ev(at(0));
      for (let i = 0; i < n; i++) {
        if (!p) { fail(`${where}: thing ${i} went away`); break; }
        // never twice at one place: in a list that scrolls, the next thing comes to the mouse, and that chooses nothing
        await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: p[0] + (i % 2) * 4, y: p[1] });
        const [wrong, next] = await ev(`new Promise((r) => requestAnimationFrame(() => setTimeout(r))).then(() => [look(${items}[${i}]), ${at(i + 1)}])`);
        for (const b of wrong) fail(`${where}: ${b}`);
        p = next;
      }
      return n;
    };
    const stops = async (where, most = FREEZE) => {
      const s = await ev('new Promise((r) => setTimeout(r, 100)).then(() => STOPS.splice(0).filter(([t, d]) => !SHOTS.some(([a, b]) => t < b && t + d > a)).map((x) => x[1]))');
      if (s.some((x) => x > most)) fail(`${where}: the page stopped for ${Math.max(...s)} ms`);
      return Math.max(0, ...s);
    };
    const quick = async (what, find, then) => {
      // timed in the page: the way there and back is not its fault
      await ev(`window.TOOK = null; addEventListener('mousedown', () => { const t = performance.now(), f = () => { if (${then}) TOOK = performance.now() - t; else requestAnimationFrame(f); }; f(); }, { once: true, capture: true })`);
      await click(find);
      if (await until('TOOK !== null', what, 5)) { const ms = Math.round(await ev('TOOK')); if (ms > 400) fail(`${what} took ${ms} ms`); }
      await sleep(260); // until it has faded in
    };

    await send('Page.enable');
    await send('Runtime.enable');
    await send('Page.addScriptToEvaluateOnNewDocument', { source: `${LOOK}
      localStorage.setItem('bfu.botmatch', JSON.stringify({ seats: [{ bot: 'human', char: 'avocado' }, { bot: 'bot:chaser', char: 'coffee' }], maps: ['enclosed', 'rooms', 'maze'], goal: 3, survival: false, powerups: true }));` });
    const t0 = Date.now();
    await send('Page.navigate', { url });
    await until(`document.querySelectorAll('.gm-thumb').length > 0`, 'the menu');
    const shown = Date.now() - t0;
    await ev('STOPS.length = 0');
    await sleep(3500);
    const settling = await stops('while the first map gets ready', 350);

    for (let n = 2; n < 6; n++) {
      await click(q('.gm-seat.empty'));
      await until(`document.querySelectorAll('.gm-seat:not(.empty)').length === ${n + 1}`, 'one more player');
      await sleep(230);
    }
    await sleep(1500);
    const adding = await stops('adding players');
    let things = await hoverAll('lobby');
    await move('document.querySelectorAll(".gm-seat")[2]');
    await sleep(250);
    await shot('lobby');

    const inSeat = `!document.querySelector('.gm-layer.seat').classList.contains('hidden')`;
    await quick('opening a player', 'document.querySelectorAll(".gm-seat")[1]', inSeat);
    things += await hoverAll('player');
    await shot('player');
    await stops('choosing a player');
    await click(q('.gm-find'));
    for (const c of 'dummy') await key(c);
    await sleep(80);
    const found = await ev(`[...document.querySelectorAll('.gm-bot-name')].map((e) => e.textContent).join()`);
    if (found !== 'Practice dummy') fail(`searching "dummy" finds: ${found}`);
    await shot('search');
    await key('Enter');
    if (await ev(`JSON.parse(localStorage.getItem('bfu.botmatch')).seats[1].bot`) !== 'bot:still') fail('Enter in the search does not pick the bot');
    await click(q('.gm-find'));
    await ev(`document.querySelector('.gm-find').select()`);
    for (const c of 'zzz') await key(c);
    await sleep(80);
    if (!(await ev(`!!document.querySelector('.gm-nobody')`))) fail('nothing says that no bot was found');
    await key('Escape');
    await key('Escape');
    if (!(await ev(inSeat))) fail('Escape in the search leaves the screen');
    if (await ev(`!!${text('.gm-bot', 'More bots')}`)) await click(text('.gm-bot', 'More bots'));
    await sleep(150);
    things += await hoverAll('all bots');
    await quick('back to the lobby', q('.gm-layer.seat .gm-back'), `!document.querySelector('.gm-layer.lobby').classList.contains('hidden')`);

    await stops('searching');
    const inMaps = `!document.querySelector('.gm-layer.maps').classList.contains('hidden')`;
    await quick('opening the maps', q('.gm-card'), inMaps);
    for (const tab of ['Original', 'Just Desserts', 'Street Food', 'Main 3']) {
      await click(text('.gm-tab', tab));
      await sleep(500);
      things += await hoverAll(tab, 24);
      await shot(tab.replace(' ', ''));
    }
    const menu = await stops('choosing maps');
    await quick('leaving the maps', q('.gm-layer.maps .gm-back'), `!document.querySelector('.gm-layer.lobby').classList.contains('hidden')`);

    // a match against a dummy: do the keys arrive, and does nothing else hear them?
    while (await ev(`document.querySelectorAll('.gm-seat:not(.empty)').length`) > 2) await click(`document.querySelectorAll('.gm-seat:not(.empty) .gm-x:not(.hidden)')[2]`);
    await sleep(900);
    const f0 = Date.now();
    await click(q('.gm-fight'));
    await until(`window.SENT?.includes('go')`, 'GO');
    const go = Date.now() - f0;
    const x = () => ev(`FRAME?.players[0].x + ',' + FRAME?.players[0].y`);
    await until('window.FRAME', 'a frame');
    const before = await x();
    for (const k of ['w', 'a', 's', 'd']) await key(k, 200);
    await key(' ');
    await key('Enter');
    if ((await x()) === before) fail('the keys do not move the player');
    if ((await ev('SOCKETS.length')) !== 1) fail('keys pressed in the match started another');
    const gaps = await ev(`new Promise((r) => { const g = []; let l = performance.now(); const f = () => { const n = performance.now(); g.push(n - l); l = n; n - s < 3000 ? requestAnimationFrame(f) : r(g.sort((a, b) => a - b)); }, s = l; requestAnimationFrame(f); })`);
    await shot('match');
    const play = await stops('in the match');
    // fast forward: 2x, 4x, then the scores and a new round at normal speed; the keys leave the button alone
    for (const [face, times, next] of [['2x', 2, 'Fast forward: 4x'], ['4x', 4, 'Skip to the scores']]) {
      await click(q('.rs-fast'));
      await key(' ');
      await key('Enter');
      await sleep(60);
      const shows = await ev(`document.querySelector('.rs-speed').textContent + ', ' + document.querySelector('.rs-fast').title`);
      if (shows !== `${face}, ${next}`) fail(`fast forward shows "${shows}" and not "${face}, ${next}"`);
      const per = await ev(`(async () => { const [t, l] = [FRAME.tick, performance.now()]; await new Promise((r) => setTimeout(r, 500)); return ((FRAME.tick - t) * 1000) / 60 / (performance.now() - l); })()`);
      if (per < times * 0.7 || per > times * 1.2) fail(`at ${face} the match runs ${per.toFixed(2)} times as fast`);
      await shot(face);
    }
    await click(q('.rs-fast'));
    await until(`window.SENT.includes('next')`, 'the scores after a skip');
    await until(`document.querySelector('.rs-fast').checkVisibility()`, 'fast forward before GO');
    if (await ev(`window.SENT.filter((x) => x === 'go').length`) !== 1) fail('fast forward only comes after GO');
    if (await ev(`document.querySelector('.rs-speed').checkVisibility()`)) fail('the new round does not start at normal speed');
    await click(q('.rs-fast'));
    await until(`window.SENT.filter((x) => x === 'go').length === 2 && FRAME.tick > 5 && FRAME.tick < 600`, 'the round after a skip');
    const early = await ev(`(async () => { const [t, l] = [FRAME.tick, performance.now()]; await new Promise((r) => setTimeout(r, 500)); return ((FRAME.tick - t) * 1000) / 60 / (performance.now() - l); })()`);
    if (early < 1.4 || early > 2.4) fail(`2x pressed before GO: the match runs ${early.toFixed(2)} times as fast`);
    await key('Escape');
    await until(`!!${text('button', 'Quit')}`, 'the pause menu', 5);
    await click(text('button', 'Quit'));
    await until(`!document.querySelector('.gm').classList.contains('hidden')`, 'the menu after quitting', 5);
    await sleep(400);
    await look('lobby after a match');
    console.log(`${at}: ${things} things hovered · menu after ${shown} ms · Fight to GO ${go} ms · longest stop: getting ready ${settling}, adding players ${adding}, maps ${menu}, match ${play} ms · a picture every ${gaps[gaps.length >> 1].toFixed(1)} ms, 1 in 100 over ${gaps[Math.floor(gaps.length * 0.99)].toFixed(0)}`);
    void send('Browser.close');
  } catch (e) {
    fail(`the check itself: ${e.stack}`);
  } finally {
    await sleep(300);
    proc.kill();
  }
}

await run(9461, 1600, 900);
await Promise.all([run(9462, 1280, 640), run(9463, 760, 620)]);
console.log(`pictures: ${out}`);
if (bad.length) {
  console.log(`\n${bad.length} wrong:\n` + bad.map((b) => `  ${b}`).join('\n'));
  process.exit(1);
}
console.log('nothing wrong');
process.exit(0);
