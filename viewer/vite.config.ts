import { createReadStream, createWriteStream, existsSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { join, normalize } from 'node:path';
import { defineConfig, type Plugin } from 'vite';

/** Dev server only: map visuals from this machine's copy of the game (scripts/extract/visuals.py). */
const visuals = (): Plugin => ({
  name: 'bfu-visuals',
  configureServer(server) {
    server.middlewares.use('/visuals', (req, res) => {
      const root = process.env.BFU_VISUALS ?? join(homedir(), '.bfu', 'visuals');
      const file = normalize(join(root, decodeURIComponent((req.url ?? '').split('?')[0])));
      if (!file.startsWith(root) || !existsSync(file)) {
        res.statusCode = 404;
        res.end();
        return;
      }
      res.setHeader('content-type', file.endsWith('.json') ? 'application/json' : file.endsWith('.png') ? 'image/png' : 'application/octet-stream');
      res.setHeader('content-length', statSync(file).size);
      res.setHeader('cache-control', 'no-store');
      createReadStream(file).pipe(res);
    });
    // compare.html: reads real/<Scene>.json (bridge ticks saved with photos) and writes sim/<Scene>.png there
    const cmp = process.env.BFU_COMPARE;
    if (!cmp) return;
    server.middlewares.use('/compare-data', (req, res) => {
      const file = normalize(join(cmp, decodeURIComponent((req.url ?? '').split('?')[0])));
      if (!file.startsWith(normalize(cmp))) res.statusCode = 403;
      else if (req.method === 'POST' && file.endsWith('.png')) {
        req.pipe(createWriteStream(file)).on('finish', () => res.end('ok'));
        return;
      } else if (existsSync(file)) {
        createReadStream(file).pipe(res);
        return;
      } else res.statusCode = 404;
      res.end();
    });
  },
});

/** The playtest server the dev page talks to. */
const SERVER = process.env.BFU_SERVER ?? '127.0.0.1:8765';

export default defineConfig({
  base: './',
  plugins: [visuals()],
  server: {
    fs: { allow: ['..'] },
    port: 5173,
    proxy: {
      '/api': `http://${SERVER}`,
      '/replays': `http://${SERVER}`,
      '/ws': {
        target: `ws://${SERVER}`,
        ws: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
    chunkSizeWarningLimit: 700,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ['three'],
        },
      },
    },
  },
});
