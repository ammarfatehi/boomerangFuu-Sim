/** The little picture of a map: the game's own (scripts/extract/ui.py) or, without one, a drawing of the map's data. */
import { pack } from './gameUi';

interface Shape { type: string; cx?: number; cy?: number; radius?: number; half_w?: number; half_h?: number; angle_rad?: number; vertices?: { x: number; y: number }[]; tag?: string | null }
interface MapData {
  box_rot_deg?: number;
  bounds: { min_x: number; max_x: number; min_y: number; max_y: number };
  solid_walls: Shape[];
  floor_shapes?: Shape[];
  wet_floor_shapes?: Shape[];
  lethal_hazards?: { kind: string; shape: Shape }[];
  breakable_props?: { shape: Shape }[];
}

const [W, H] = [480, 270]; // as the game's
const PAINT = {
  land: { ground: '#c3ee78', floor: '#a98a62', wall: ['#a39fe6', '#6a66b4'], abyss: '#e4ebdf' },
  city: { ground: '#eae3d6', floor: '#d3c8bb', wall: ['#e0705c', '#8d4a5c'], abyss: '#b9b4cf' },
};
const WATER = '#6da3b1';
const drawn = new Map<string, Promise<HTMLCanvasElement>>();
let queue: Promise<unknown> = Promise.resolve(); // one per picture on the screen, so that a whole tab of them does not stop it

/** Fills an element with the picture of a map. */
export function showMap(el: HTMLElement, id: string, biome: string): void {
  const own = pack?.maps?.[id];
  if (own) return void (el.style.background = `url('/visuals/ui/${own.file}') center / cover no-repeat`);
  let p = drawn.get(id);
  if (!p) {
    p = fetch(`/api/map?id=${encodeURIComponent(id)}`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(id))))
      .then((d: MapData) => {
        const mine = queue.then(() => new Promise(requestAnimationFrame)).then(() => draw(d, biome));
        queue = mine.catch(() => {});
        return mine;
      });
    p.catch(() => drawn.delete(id));
    drawn.set(id, p);
  }
  p.then((c) => {
    const copy = document.createElement('canvas');
    [copy.width, copy.height] = [W, H];
    copy.getContext('2d')!.drawImage(c, 0, 0);
    el.replaceChildren(copy);
  }, () => {});
}

function draw(d: MapData, biome: string): HTMLCanvasElement {
  const c = document.createElement('canvas');
  [c.width, c.height] = [W, H];
  const g = c.getContext('2d')!;
  const paint = biome === 'City' ? PAINT.city : PAINT.land;
  const rot = ((d.box_rot_deg ?? 0) * Math.PI) / 180;
  const [cos, sin] = [Math.cos(rot), Math.sin(rot)];
  const b = d.bounds;
  const reach = [[b.min_x, b.min_y], [b.max_x, b.min_y], [b.min_x, b.max_y], [b.max_x, b.max_y]].map(([x, y]) => [Math.abs(x * cos - y * sin), Math.abs(x * sin + y * cos)]);
  const k = Math.min(W / 2 / Math.max(...reach.map((r) => r[0])), H / 2 / 0.9 / Math.max(...reach.map((r) => r[1]))) * 1.02;
  const at = (x: number, y: number): [number, number] => [W / 2 + (x * cos - y * sin) * k, H / 2 - (x * sin + y * cos) * k * 0.9];

  const outline = (s: Shape): [number, number][] => {
    if (s.type === 'polygon') return s.vertices!.map((v) => at(v.x, v.y));
    if (s.type === 'circle') return Array.from({ length: 20 }, (_, i) => at(s.cx! + s.radius! * Math.cos((i * Math.PI) / 10), s.cy! + s.radius! * Math.sin((i * Math.PI) / 10)));
    const [ca, sa] = [Math.cos(s.angle_rad ?? 0), Math.sin(s.angle_rad ?? 0)];
    return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => at(s.cx! + i * s.half_w! * ca - j * s.half_h! * sa, s.cy! + i * s.half_w! * sa + j * s.half_h! * ca));
  };
  const fill = (s: Shape, color: string, up = 0): void => {
    g.beginPath();
    outline(s).forEach(([x, y], i) => (i ? g.lineTo(x, y - up) : g.moveTo(x, y - up)));
    g.closePath();
    g.fillStyle = color;
    g.fill();
  };
  /** Something that stands: its side, and its top that much higher. */
  const block = (s: Shape, top: string, side: string, up: number): void => {
    for (let h = 0; h < up; h++) fill(s, side, h);
    fill(s, top, up);
  };

  const wide = Math.max(b.max_x - b.min_x, b.max_y - b.min_y);
  const ground = (s: Shape): boolean => s.type === 'obb' && Math.min(s.half_w!, s.half_h!) * 2 >= wide * 0.95;
  const floors = d.floor_shapes ?? [];
  const hazards = d.lethal_hazards ?? [];
  g.fillStyle = floors.some(ground) || !floors.length ? paint.ground : hazards.some((h) => h.kind === 'cliff') ? paint.abyss : WATER;
  g.fillRect(0, 0, W, H);
  for (const h of hazards) fill(h.shape, h.kind === 'water' ? WATER : paint.abyss);
  for (const s of floors) if (!ground(s)) block(s, s.tag ? paint.floor : paint.ground, '#7d6a8c', 3);
  for (const s of d.wet_floor_shapes ?? []) fill(s, 'rgba(120,180,190,0.6)');

  const low = (s: Shape): number => Math.max(...outline(s).map((p) => p[1]));
  const things: { s: Shape; paint: () => void }[] = d.solid_walls.filter((s) => !/invisible|collider/.test(s.tag ?? '')).map((s) => {
    const t = s.tag ?? '';
    if (/tree|bush/.test(t)) return { s, paint: () => crown(s, /cypress|bush/.test(t) ? '#4f9d6a' : '#e2783f', /bush/.test(t) ? 1.1 : 2.6) };
    if (/bamboo|flag|torch|lantern/.test(t)) return { s, paint: () => block(s, '#8fd64a', '#4f9a44', 15) };
    if (/aircon|bench|cart|awning|streetcar|roller|mover|moving/.test(t)) return { s, paint: () => block(s, '#f3c46a', '#a8705a', 6) };
    return { s, paint: () => block(s, paint.wall[0], paint.wall[1], 9) };
  });
  for (const p of d.breakable_props ?? []) things.push({ s: p.shape, paint: () => block(p.shape, '#a55f68', '#6e3b51', 5) });
  const crown = (s: Shape, color: string, size: number): void => {
    const [x, y] = at(s.cx ?? 0, s.cy ?? 0);
    const r = Math.max(4, (s.radius ?? 0.5) * k * size);
    for (const [dx, dy, f] of [[0, 0, 1], [-0.7, 0.3, 0.6], [0.7, 0.35, 0.65], [0.1, -0.6, 0.7]]) {
      g.beginPath();
      g.arc(x + dx * r, y - r * 0.8 + dy * r, r * f, 0, 2 * Math.PI);
      g.fillStyle = color;
      g.fill();
    }
  };
  for (const t of things.sort((p, q) => low(p.s) - low(q.s))) t.paint();
  const shade = g.createRadialGradient(W / 2, H / 2, H * 0.45, W / 2, H / 2, W * 0.62);
  shade.addColorStop(0, 'rgba(20,30,60,0)');
  shade.addColorStop(1, 'rgba(20,30,60,0.28)');
  g.fillStyle = shade;
  g.fillRect(0, 0, W, H);
  return c;
}
