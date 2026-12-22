/// <reference types="vite/client" />
/**
 * Dev page that draws maps the way a photo of the real game shows them, to hold the two side by side.
 *
 *   BFU_COMPARE=<dir> npm run dev      then /compare.html[?maps=LevelSquare,LevelMaze][&plain=1]
 *
 * <dir>/real/<Scene>.json is a bridge tick (players, moving parts) saved with a photo of the game and
 * <dir>/real/index.json lists [{scene, w, h}]; each map is written to <dir>/sim/<Scene>.png.
 */
import { ArenaRenderer3D } from '../renderer3d';
import { setSlotCharacters } from '../types';
import type { ArenaData, FrameSnapshot, PlayerSnapshot } from '../types';

const q = new URLSearchParams(location.search);
const arenas = import.meta.glob<{ default: ArenaData }>('../../../data/arenas/*.json');
const D = 1.7556;
interface Spot { pos: [number, number]; rot_z: number; state?: string; character?: string; boomerangs_held?: number }
interface Tick { scene: string; players: Spot[]; moving_obstacles?: Spot[]; moving_floors?: Spot[] }

async function main(): Promise<void> {
  const wrap = document.getElementById('w') as HTMLElement;
  const canvas = document.getElementById('c') as HTMLCanvasElement;
  const list = (await (await fetch('/compare-data/real/index.json')).json()) as { scene: string; w: number; h: number }[];
  const want = q.get('maps')?.split(',');
  const byScene = new Map<string, ArenaData>();
  for (const load of Object.values(arenas)) {
    const a = (await load()).default;
    byScene.set(String(a.source_scene).split('/').pop()!.replace('.unity', ''), a);
  }
  const r = new ArenaRenderer3D(canvas);
  Object.assign(window, { r });
  if (q.has('acts')) return acts(r, canvas, wrap, byScene.get(q.get('maps') ?? 'LevelMoving')!);
  let tick = 0;
  for (const it of list) {
    const arena = byScene.get(it.scene);
    if (!arena || (want && !want.includes(it.scene))) continue;
    wrap.style.width = `${it.w}px`;
    wrap.style.height = `${it.h}px`;
    const t = (await (await fetch(`/compare-data/real/${it.scene}.json`)).json()) as Tick;
    const rot = ((arena.box_rot_deg ?? 0) * Math.PI) / 180;
    const [cx, cy] = arena.box_center_wu ?? [0, 0];
    const spot = (s: Spot) => {
      const [dx, dy] = [s.pos[0] - cx, s.pos[1] - cy];
      return { x: (dx * Math.cos(rot) + dy * Math.sin(rot)) / D, y: (-dx * Math.sin(rot) + dy * Math.cos(rot)) / D, a: (s.rot_z * Math.PI) / 180 - rot };
    };
    const ids: Record<string, string> = { PaddlePop: 'ice_cream', Icecream: 'ice_cream', IceCream: 'ice_cream' };
    setSlotCharacters(t.players.map((p) => ids[p.character ?? ''] ?? (p.character ?? 'avocado').toLowerCase()));
    const players = t.players.map((p, id) => {
      const s = spot(p);
      return {
        id, x: s.x, y: s.y, vx: 0, vy: 0, facing: s.a + Math.PI / 2, alive: p.state !== 'Dead', dashing: false, slashing: false, slash_timer: 0,
        falling: false, fall_timer: 0, charging: false, charge_level: 0, boomerangs_held: p.boomerangs_held ?? 1, shield: false, powerups: [], kills: 0,
      } as unknown as PlayerSnapshot;
    });
    const floors = (t.moving_floors ?? []).map((f) => {
      const s = spot(f);
      return { x: s.x, y: s.y, angle: s.a };
    });
    const frame = {
      tick: 0, players, boomerangs: [], events: [], broken_prop_ids: [], powerups: [],
      moving_floors: floors.length === arena.moving_floors?.length ? floors : undefined,
    } as unknown as FrameSnapshot;
    tick += 1000;
    const draw = (): void => {
      frame.tick = ++tick;
      r.stepVfx(1 / 60);
      r.render(arena, frame, { activePlayers: players.length } as Parameters<typeof r.render>[2]);
    };
    const until = performance.now() + Number(q.get('ms') ?? 2500);
    while (performance.now() < until) {
      draw();
      await new Promise((ok) => setTimeout(ok, 12));
    }
    draw();
    const blob = await (await fetch(canvas.toDataURL('image/png'))).blob();
    await fetch(`/compare-data/sim/${it.scene}.png`, { method: 'POST', body: blob });
    document.title = it.scene;
  }
  document.title = 'done';
  await fetch('/compare-data/sim/done.png', { method: 'POST', body: 'done' });
}

/** ?acts=1: the twelve characters going through each action, one picture per moment (<dir>/sim/act_<name>_<n>.png). */
async function acts(r: ArenaRenderer3D, canvas: HTMLCanvasElement, wrap: HTMLElement, arena: ArenaData): Promise<void> {
  const chars = ['avocado', 'coffee', 'bacon', 'donut', 'sushi', 'eggplant', 'banana', 'milk', 'watermelon', 'ice_cream', 'bread', 'carrot'];
  setSlotCharacters(chars);
  wrap.style.width = '1600px';
  wrap.style.height = '700px';
  type P = Partial<PlayerSnapshot>;
  // each action: what the sim says at time t, when to take pictures, and the kill that starts it (if any)
  const list: Record<string, { at: number[]; f: (t: number) => P; kill?: string }> = {
    idle: { at: [0.5, 1.1], f: () => ({}) },
    walk: { at: [0.4, 0.55, 0.7], f: () => ({ vx: 0, vy: -6 }) },
    dash: { at: [0.05, 0.15, 0.3], f: (t) => ({ dashing: t < 0.2, vy: t < 0.2 ? -18 : 0 }) },
    slash: { at: [0.05, 0.12, 0.25], f: (t) => ({ slashing: t < 0.5, slash_timer: Math.max(0, 0.5 - t) }) },
    aim: { at: [0.1, 0.6], f: () => ({ is_aiming: true, charging: true, charge_level: 0.5 }) },
    throw: { at: [0.35, 0.45], f: (t) => ({ is_aiming: t < 0.3, boomerangs_held: t < 0.3 ? 1 : 0 }) },
    stunned: { at: [0.2, 0.5], f: () => ({ stunned: true }) },
    fall: { at: [0.2, 0.45, 0.6], f: (t) => ({ falling: true, fall_timer: t, fall_duration: 0.74, alive: t < 0.4 }) },
    sliced: { at: [0.1, 0.4, 2], f: () => ({ alive: false }), kill: 'slash' },
    burnt: { at: [0.2, 1.2], f: () => ({ alive: false }), kill: 'explosion' },
    squished: { at: [0.1, 0.6], f: () => ({ alive: false }), kill: 'squished' },
  };
  let tick = 0;
  let moved = 0;
  let more: Partial<FrameSnapshot> = {};
  const step = (f: P, events: unknown[] = []): void => {
    moved = f.vy ? moved + f.vy / 60 : f.dashing === undefined && !f.vy ? 0 : moved;
    const players = chars.map((_, id) => ({
      id, x: ((id % 6) - 2.5) * 2.6, y: (id < 6 ? 1.8 : -1.8) + moved, vx: 0, vy: 0, facing: -Math.PI / 2 + (Number(q.get('turn') ?? 0) * Math.PI) / 180, alive: true, dashing: false, slashing: false,
      slash_timer: 0, falling: false, fall_timer: 0, charging: false, charge_level: 0, boomerangs_held: 1, shield: false, powerups: [], kills: 0, ...f,
    })) as unknown as PlayerSnapshot[];
    const frame = { tick: ++tick, players, boomerangs: [], events, broken_prop_ids: [], powerups: [], ...more } as unknown as FrameSnapshot;
    r.ingestFrame(frame);
    r.stepVfx(1 / 60);
    r.render(arena, frame, { activePlayers: 12 } as Parameters<typeof r.render>[2]);
  };
  for (let i = 0; i < 150; i++) {
    step({});
    await new Promise((ok) => setTimeout(ok, 12));
  }
  // ?acts=0&fx=Splatter,Explosion: the game's effects by name, twelve per picture, at three moments
  const names = q.get('fx')?.split(',') ?? [];
  for (let k = 0; k < names.length; k += 12) {
    const fx = (r as unknown as { fx: import('../gameFx').GameFx }).fx;
    names.slice(k, k + 12).forEach((n, i) => fx.play(n, ((i % 6) - 2.5) * 2.6, 0, i < 6 ? -1.8 : 1.8, { color: /Splat|Slam|Burst|Teleport|Pop|Puff|Trail|PFX|Disarm|Hit/.test(n) ? [0.9, 0.25, 0.3, 1] : undefined }));
    for (let i = 1; i <= 60; i++) {
      step({ boomerangs_held: 0, disguised: true } as P);
      if (![6, 18, 42].includes(i)) continue;
      const blob = await (await fetch(canvas.toDataURL('image/png'))).blob();
      await fetch(`/compare-data/sim/act_fx${k / 12}_${[6, 18, 42].indexOf(i)}.png`, { method: 'POST', body: blob });
    }
    for (let i = 0; i < 200; i++) step({});
  }
  // ?acts=0&discs=1: discs flying, bouncing, pulled back, lying and floating; at 0.5 s every prop breaks
  if (q.has('discs')) {
    const b0 = arena.bounds;
    const shots = [3, 12, 24, 27, 33, 39, 48, 60, 90];
    for (let i = 0; i <= 90; i++) {
      const t = i / 60;
      const d = (id: number, x: number, y: number, vx: number, vy: number, state: string) => ({ id, owner_id: id, x, y, vx, vy, state, spin_angle: 0, explosive: false, returning: state === 'returning' });
      const v = 25.6;
      const hit = 0.3;
      more = {
        boomerangs: [
          t < hit ? d(0, -5 + v * t, 0, v, 0, 'flying') : d(0, -5 + v * hit - v * 0.6 * (t - hit), -v * 0.5 * (t - hit), -v * 0.6, -v * 0.5, 'flying'),
          d(1, -2, 3.4, 0, 0, 'dropped'), d(2, 2, 3.4, 0, 0, 'dropped'), d(3, (b0.min_x + b0.max_x) / 2, b0.max_y - 0.5, 0, 0, 'dropped'),
          d(4, 5 - 10 * t, -3.4, -10, 0, 'returning'),
        ],
        broken_prop_ids: t < 0.4 ? [] : arena.breakable_props.map((p) => p.id),
      } as Partial<FrameSnapshot>;
      step({ boomerangs_held: 0, ...({ retrieving: i > 40 } as P) });
      if (shots.includes(i)) {
        const blob = await (await fetch(canvas.toDataURL('image/png'))).blob();
        await fetch(`/compare-data/sim/act_discs_${shots.indexOf(i)}.png`, { method: 'POST', body: blob });
      }
    }
    more = {};
  }
  for (const [name, a] of Object.entries(list)) {
    if (q.get('acts') !== '1' && !q.get('acts')!.split(',').includes(name)) continue;
    let n = 0;
    for (let i = 0; i <= Math.max(...a.at) * 60 + 1; i++) {
      const ev = i === 0 && a.kill ? chars.map((_, id) => ({ type: 'kill', event_type: 'kill', cause: a.kill, victim_id: id, killer_id: null, x: ((id % 6) - 2.5) * 2.6, y: id < 6 ? 1.8 : -1.8 })) : [];
      step(a.f(i / 60), ev);
      if (q.has('dbg') && i < 14) {
        const af = (r as unknown as { actorFx: Map<number, Record<string, { emitters: { parts: unknown[]; time: number; on: boolean; wait: number }[] }>> }).actorFx.get(0)!;
        console.log(name, i, JSON.stringify(['right', 'left'].map((k) => af[k].emitters.map((e) => [e.parts.length, e.time, e.on, e.wait]))));
      }
      if (i === Math.round(a.at[n] * 60)) {
        const blob = await (await fetch(canvas.toDataURL('image/png'))).blob();
        await fetch(`/compare-data/sim/act_${name}_${n++}.png`, { method: 'POST', body: blob });
      }
    }
    for (let i = 0; i < 40; i++) step({});
  }
  await fetch('/compare-data/sim/done.png', { method: 'POST', body: 'done' });
}
void main();
