// Render a replay to an MP4, frame by frame (exact timing, no dropped frames), with the 3D viewer.
//   node record_clip.mjs <server> <replay url path> <out.mp4> <start_tick> <end_tick> [width] [height] [fps=30] [speed=1.5]
// e.g. node record_clip.mjs http://127.0.0.1:8790 /replays/recap/test/clips/x.json x.mp4 0 900 1120 900
import { spawn } from 'node:child_process';
import puppeteer from 'puppeteer-core';

const [server, replayArg, out, t0s, t1s, wArg, hArg, fpsArg, speedArg] = process.argv.slice(2);
// served path under /replays/; tolerate Git Bash rewriting "/replays/x" into "C:/Program Files/Git/replays/x"
const replay = '/replays/' + replayArg.replace(/\\/g, '/').split('replays/').slice(1).join('replays/');
const width = Number(wArg || 1120), height = Number(hArg || 900), fps = Number(fpsArg || 30);
const HZ = 60, speed = Number(speedArg || 1.5), step = Math.max(1, Math.round(HZ * speed / fps));
const chrome = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const HIDE = `header,.topbar,#replay-controls,#history-sidebar,#match-sidebar,#status-toast,#drop-overlay,#replay-empty,
  #winner-banner{display:none!important}
  .workspace{display:block!important;height:100vh!important;padding:0!important;margin:0!important}
  .stage-column{width:100vw!important;height:100vh!important;padding:0!important;margin:0!important}
  #canvas-wrap{width:100vw!important;height:100vh!important;border-radius:0!important;border:0!important}
  body{margin:0!important;overflow:hidden!important}`;

const browser = await puppeteer.launch({
  executablePath: chrome, headless: 'new', defaultViewport: { width, height, deviceScaleFactor: 1 },
  args: ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', '--hide-scrollbars', '--mute-audio'],
});
const page = await browser.newPage();
page.on('pageerror', e => console.error('pageerror:', e.message));
await page.goto(`${server}/?mode=replay&replay=${encodeURIComponent(replay)}`, { waitUntil: 'networkidle0', timeout: 60000 });
await page.addStyleTag({ content: HIDE });
await page.evaluate(() => window.dispatchEvent(new Event('resize')));
await new Promise(r => setTimeout(r, 1500));
await page.waitForFunction(() => Number(document.getElementById('scrubber').max) > 0, { timeout: 30000 });
const n = await page.evaluate(() => Number(document.getElementById('scrubber').max) + 1);
const start = Math.max(0, Math.min(n - 1, Number(t0s || 0)));
const end = Math.max(start + 1, Math.min(n - 1, Number(t1s || n - 1)));
// pause, then seek to the start tick
await page.evaluate(start => {
  const play = document.getElementById('btn-play');
  if (play.textContent.includes('⏸') || play.getAttribute('aria-pressed') === 'true' || play.classList.contains('playing')) play.click();
  const s = document.getElementById('scrubber');
  s.value = String(start); s.dispatchEvent(new Event('input', { bubbles: true }));
}, start);
// make sure we are paused: if the tick still advances, toggle once more
const tickNow = () => page.evaluate(() => Number(document.getElementById('scrubber').value));
const a = await tickNow(); await new Promise(r => setTimeout(r, 300));
if ((await tickNow()) !== a) await page.click('#btn-play');

const ff = spawn('ffmpeg', ['-loglevel', 'error', '-y', '-f', 'image2pipe', '-framerate', String(fps), '-i', '-',
  '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', '-preset', 'veryfast', out], { stdio: ['pipe', 'inherit', 'inherit'] });
const raf = () => page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))));
console.log('replay frames', n, 'start', start, 'end', end);
const frames = Math.floor((end - start) / step);
const tStart = Date.now();
for (let f = 0; f <= frames; f++) {
  if (f > 0) await page.evaluate(k => { for (let i = 0; i < k; i++) document.getElementById('btn-step-fwd').click(); }, step);
  await raf();
  const buf = await page.screenshot({ type: 'jpeg', quality: 90, optimizeForSpeed: true });
  if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
}
ff.stdin.end();
await new Promise(r => ff.on('close', r));
await browser.close();
console.log(`${frames + 1} frames (${((frames + 1) / fps).toFixed(1)}s of video) in ${((Date.now() - tStart) / 1000).toFixed(0)}s -> ${out}`);
