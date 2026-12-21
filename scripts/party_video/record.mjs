// Record a page (the recap deck or a bare viewer replay) to video with headless Chrome.
//   node record.mjs <url> <out.webm> <seconds> [width=1920] [height=1080]
// The page may set window.__done = true to stop early.
import puppeteer from 'puppeteer-core';

const [url, out, secsArg, wArg, hArg] = process.argv.slice(2);
const secs = Number(secsArg || 10), width = Number(wArg || 1920), height = Number(hArg || 1080);
const chrome = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';

const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: 'new',
  defaultViewport: { width, height, deviceScaleFactor: 1 },
  args: ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', '--autoplay-policy=no-user-gesture-required',
         `--window-size=${width},${height}`, '--hide-scrollbars', '--mute-audio'],
});
const page = await browser.newPage();
page.on('pageerror', e => console.error('pageerror:', e.message));
await page.goto(url, { waitUntil: 'networkidle0', timeout: 60000 });
await new Promise(r => setTimeout(r, 1500)); // let WebGL warm up
const rec = await page.screencast({ path: out, speed: 1, fps: 30 });
const t0 = Date.now();
while (Date.now() - t0 < secs * 1000) {
  if (await page.evaluate(() => window.__done === true).catch(() => false)) break;
  await new Promise(r => setTimeout(r, 200));
}
await rec.stop();
await browser.close();
console.log(`recorded ${((Date.now() - t0) / 1000).toFixed(1)}s -> ${out}`);
