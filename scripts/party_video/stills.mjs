// Screenshot every recap-deck slide (still mode) at 1920x1080 and record where each clip box sits.
//   node stills.mjs <deck url> <n_slides> <out_dir> [clear=comma-separated slide indices]
// Slides listed in clear= get a transparent background (composited over blurred gameplay later).
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';

const [deck, nArg, outDir, clearArg] = process.argv.slice(2);
const clear = new Set((clearArg || '').split(',').filter(Boolean).map(Number));
const chrome = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
fs.mkdirSync(outDir, { recursive: true });
const browser = await puppeteer.launch({ executablePath: chrome, headless: 'new',
  defaultViewport: { width: 1920, height: 1080, deviceScaleFactor: 1 }, args: ['--hide-scrollbars'] });
const page = await browser.newPage();
const rects = {}, arts = {};
for (let k = 0; k < Number(nArg); k++) {
  await page.goto(`${deck}?still=${k}${clear.has(k) ? '&clear=1' : ''}`, { waitUntil: 'networkidle0' });
  await page.waitForFunction(() => window.__ready === true);
  await page.evaluate(() => document.fonts.ready);
  rects[k] = await page.evaluate(() => window.__clipRect);
  arts[k] = await page.evaluate(() => window.__artRect);
  await page.screenshot({ path: `${outDir}/slide_${String(k).padStart(2, '0')}.png`, omitBackground: clear.has(k) });
}
fs.writeFileSync(`${outDir}/rects.json`, JSON.stringify(rects, null, 1));
fs.writeFileSync(`${outDir}/arts.json`, JSON.stringify(arts, null, 1));
await browser.close();
console.log(`${nArg} stills -> ${outDir}`);
