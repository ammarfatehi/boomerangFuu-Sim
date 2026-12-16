import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, '..', '..');

function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.listen(0, '127.0.0.1', () => {
      const port = (srv.address() as net.AddressInfo).port;
      srv.close(() => resolve(port));
    });
    srv.on('error', reject);
  });
}

function pythonExe(): string {
  if (process.env.BFU_PYTHON) return process.env.BFU_PYTHON;
  const win = path.join(repoRoot, '.venv', 'Scripts', 'python.exe');
  const nix = path.join(repoRoot, '.venv', 'bin', 'python');
  if (existsSync(win)) return win;
  if (existsSync(nix)) return nix;
  return 'python';
}

async function waitForHttp(url: string, ms: number): Promise<void> {
  const deadline = Date.now() + ms;
  while (Date.now() < deadline) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {
      /* not up yet */
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`playtest_server did not come up at ${url}`);
}

/** Starts scripts/playtest_server.py on a free port (expects `npm run build` already run). */
export default async function globalSetup(): Promise<() => void> {
  if (!existsSync(path.join(repoRoot, 'viewer', 'dist', 'index.html'))) {
    throw new Error('viewer/dist missing: run `npm run build` first (npm run test:e2e does this).');
  }
  const port = await freePort();
  const proc = spawn(pythonExe(), [path.join(repoRoot, 'scripts', 'playtest_server.py'), '--port', String(port)], {
    cwd: repoRoot,
    env: { ...process.env, BFU_NATIVE_GAMEPAD: '0', PYTHONUNBUFFERED: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let log = '';
  proc.stdout?.on('data', (d) => (log += d));
  proc.stderr?.on('data', (d) => (log += d));
  const base = `http://127.0.0.1:${port}`;
  try {
    await waitForHttp(`${base}/api/arenas`, 30_000);
  } catch (err) {
    proc.kill();
    throw new Error(`${(err as Error).message}\n${log}`);
  }
  process.env.BFU_PLAYTEST_URL = base;
  return () => {
    proc.kill();
  };
}
