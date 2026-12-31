export interface Point2D {
  x: number;
  y: number;
}

export interface ObbShape {
  type: 'obb';
  cx: number;
  cy: number;
  half_w: number;
  half_h: number;
  angle_rad: number;
  tag?: string;
  is_interactive?: boolean;
  is_oob?: boolean;
}

export interface CircleShape {
  type: 'circle';
  cx: number;
  cy: number;
  radius: number;
  tag?: string;
  is_interactive?: boolean;
  is_oob?: boolean;
}

export interface PolygonShape {
  type: 'polygon';
  vertices: Point2D[];
  tag?: string;
  is_interactive?: boolean;
  is_oob?: boolean;
}

export type ArenaShape = ObbShape | CircleShape | PolygonShape;

export interface BreakableProp {
  id: string;
  kind: string;
  shape: ArenaShape;
  blocks_movement: boolean;
  blocks_boomerang: boolean;
  breaks_on: string[];
}

export interface LethalHazard {
  kind: 'water' | 'cliff' | 'pit';
  shape: ArenaShape;
  kills_player: boolean;
  blocks_boomerang: boolean;
}

export interface ArenaBounds {
  min_x: number;
  max_x: number;
  min_y: number;
  max_y: number;
}

export type BiomeId =
  | 'meadow'
  | 'temple'
  | 'island'
  | 'jungle'
  | 'dojo'
  | 'kitchen'
  | 'winter'
  | 'ruins'
  | 'desert'
  | 'volcano'
  | (string & {});

/** A floor that moves or drops, with the arena indices of everything riding on it. */
export interface FloorParts {
  floors: number[];
  walls: number[];
  props: number[];
  portals?: number[];
  switches?: number[];
  x: number;
  y: number;
}

export interface ArenaData {
  id: string;
  name: string;
  source_scene: string;
  bounds: ArenaBounds;
  solid_walls: ArenaShape[];
  breakable_props: BreakableProp[];
  lethal_hazards: LethalHazard[];
  floor_shapes?: ArenaShape[];
  wet_floor_shapes?: ArenaShape[];
  player_spawns: Point2D[];
  powerup_spawns: Point2D[];
  /** Rotation of the arena box in Unity world space (degrees). GameCamera rotates the 3D view by this angle. */
  box_rot_deg?: number;
  box_center_wu?: [number, number];
  /** Optional runtime-attached biome hint from data/arenas/manifest.json */
  biome?: BiomeId;
  /** Sliding walls: `wall_index` into solid_walls; the frame's `moving_walls` gives each one's live centre. */
  moving_walls?: { wall_index: number; positions: Point2D[]; move_dur?: number }[];
  /** Turning walls (whisk, turnstile, washer) and the point they turn about. */
  rotators?: { wall_index: number; cx: number; cy: number }[];
  moving_floors?: FloorParts[];
  /** Sections that turn all the time, with the walls and teleportals on them. `angle_deg`: the pose their shapes are stored in. */
  turntables?: { x: number; y: number; angle_deg: number; deg_per_s: number; walls: number[]; portals: number[] }[];
  falling?: { tiles: FloorParts[] };
  /** Trams, carts and the bull: the wall, and the pose (degrees) its shape is stored in. */
  path_movers?: { wall_index: number; x: number; y: number; rot_deg: number; bell?: ArenaShape; path?: [number, number, number][]; bull?: { x: number; y: number } }[];
  /** Floors that drop away after somebody steps on them and come back, `floor` into floor_shapes; size 0-2. */
  trap_floors?: { floor: number; size?: number }[];
  /** Floors that dip while someone stands on them: how deep (Unity units), and how fast down and up. */
  sink_floors?: { floor: number; depth: number; down: number; up: number }[];
  manholes?: { x: number; y: number; radius: number }[];
  /** Pressure switches (hit by a slash or disc) that toggle the moving walls. */
  switches?: { x: number; y: number; up_x: number; up_y: number; shape: ArenaShape; cooldown: number; targets: number[] }[];
  /** Teleportal gates: entering one shape puts you at the other's exit. */
  teleportals?: { shape: ArenaShape; exit_x: number; exit_y: number }[];
}

export interface ReplicaHatDef {
  id: string;
  name: string;
  emoji: string;
  color: string;
  accent?: string;
  description?: string;
}

export interface ReplicaCharacterDef {
  id: string;
  index: number;
  name: string;
  emoji: string;
  dlc: string;
  body: string;
  accent: string;
  outline: string;
  blade: string;
  defaultHat?: string;
  description?: string;
  wikiUrl?: string;
}

export interface CharacterMeshOptions {
  hatId?: string | null;
  scale?: number;
}

export type ReplicaAssetCategory = 'powerup' | 'hazard' | 'prop' | 'biome';

export interface ReplicaAssetDef {
  id: string;
  name: string;
  category: ReplicaAssetCategory;
  emoji: string;
  color: string;
  accent?: string;
  description: string;
  gameplayRole?: string;
  wikiUrl?: string;
}

export type PowerupKind =
  | 'shield'
  | 'caffeinated'
  | 'extra_boomerang'
  | 'explosive'
  | 'dash_through_walls';

export interface PlayerSnapshot {
  id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  facing: number;
  alive: boolean;
  dashing: boolean;
  slashing: boolean;
  slash_timer: number;
  falling?: boolean;
  fall_timer?: number;
  fall_duration?: number;
  /** Sim is playing the spawn (Appear) animation; optional, older sims omit it. */
  spawning?: boolean;
  lunging?: boolean;
  stunned?: boolean;
  charging: boolean;
  charge_level: number;
  aim_timer?: number;
  /** Actor.IsAiming: holding throw for >= 0.10 s. */
  is_aiming?: boolean;
  /** Unarmed slash (Disarm jump-shove). */
  is_disarming?: boolean;
  /** Pulling a disc back (Telekinesis): retrieve_charge > 0. */
  retrieving?: boolean;
  boomerangs_held: number;
  shield: boolean;
  powerups: string[];
  kills: number;
  /** Disguise powerup: shown as a piece of scenery. */
  disguised?: boolean;
  /** Going down a manhole (1) or coming up (2), for how long, and which one. */
  manhole?: [number, number, number];
  on_fire?: boolean;
  frozen?: boolean;
  out_of_bounds?: boolean;
}

/** The running copy the Decoy powerup leaves behind. */
export interface DecoySnapshot {
  owner_id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  facing: number;
  dashing: boolean;
  is_falling: boolean;
  fall_timer: number;
  boomerangs_held: number;
}

export interface BoomerangSnapshot {
  id: number;
  owner_id: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  spin_angle: number;
  state: string;
  explosive: boolean;
  returning: boolean;
  /** True once returning near owner for > 1.0 s (Stage 1 orbit charged / Orbital Throw ready). */
  orbit_charged?: boolean;
  /** Normalized 0..1 progress toward Stage 2 free orbit Shield (0.5 = Stage 1 charged, 1.0 = Shield). */
  orbit_progress?: number;
  /** Disc.movement by name: throwing, returning, free, dropped, controlled. */
  movement?: string;
  is_mini?: boolean;
  drilling?: boolean;
  sliming?: boolean;
  /** Times it has bounced off a wall, a disc, a blade or a shield so far; absent in old replays. */
  bounces?: number;
  aim_power?: number;
  speed_limit?: number;
}

export interface PowerupBookSnapshot {
  id: number;
  x: number;
  y: number;
  kind: string;
  /** Picked up; it is on its way to the player. */
  collected?: boolean;
}

export interface SimEvent {
  type:
    | 'kill'
    | 'shield_break'
    | 'parry'
    | 'explosion'
    | 'powerup_pickup'
    | 'prop_break'
    | 'tram_hit'
    | 'bull_hit'
    | 'dash'
    | 'slash'
    | 'throw'
    | 'recall'
    | 'orbit_charged'
    | 'orbit_shield'
    | 'orbiter_launch'
    | string;
  tick: number;
  killer_id: number | null;
  victim_id: number | null;
  cause: string | null;
  x: number;
  y: number;
}

export interface FrameSnapshot {
  tick: number;
  zone_radius: number;
  /** Sudden-death safe rectangle [min_x, min_y, max_x, max_y] (Unity's shrinking bounds). Absent in old replays. */
  live_bounds?: [number, number, number, number];
  players: PlayerSnapshot[];
  boomerangs: BoomerangSnapshot[];
  powerups: PowerupBookSnapshot[];
  broken_prop_ids: string[];
  events: SimEvent[];
  /** Live centre of each sliding wall (same order as arena.moving_walls). */
  moving_walls?: { wall_index: number; x: number; y: number; state?: string; move_percent?: number }[];
  /** Pose of each arena.rotators / moving_floors entry; `angle` is radians since the stored pose. */
  rotators?: { wall_index: number; x: number; y: number; angle: number }[];
  moving_floors?: { x: number; y: number; angle: number; vx?: number; vy?: number; state?: string }[];
  /** Angle of each arena.turntables entry in degrees, counting on past 360; 0 is the pose the game's scene is drawn in. */
  turntables?: number[];
  /** [phase, seconds in it] per arena.falling.tiles entry: 0 still, 1 shaking, 2 dropping, 3 gone. */
  falling_tiles?: [number, number][];
  /** Pose of each arena.path_movers entry; `angle` is radians since the stored pose. */
  path_movers?: { wall_index: number; x: number; y: number; angle: number }[];
  /** [phase, seconds in it] per arena.trap_floors entry: 0 still, 1 about to go, 2 dropping, 3 gone, 4 coming back. */
  trap_floors?: [number, number][];
  decoys?: DecoySnapshot[];
  /** Seconds left on each switch's re-trigger cooldown (> 0 right after it was hit). */
  switch_cooldowns?: number[];
  /** The rectangle is closing in. */
  boundary_shrinking?: boolean;
  explosions?: { x: number; y: number; radius: number; kind: string }[];
  /** Burning and frozen floor: x, y, 1 fire or 2 ice, seconds left, owner. */
  cells?: number[][];
}

export interface ReplayData {
  schema_version: number;
  hz: number;
  seed: number;
  arena_id: string;
  arena: ArenaData;
  frames: FrameSnapshot[];
  winner_id: number | null;
  duration_ticks: number;
  /** Who the players look like, catalog ids by slot ("coffee", "carrot"); without it slot i is character i. */
  characters?: string[];
}

export interface CharacterTheme {
  id: number;
  name: string;
  emoji: string;
  body: string;
  accent: string;
  outline: string;
  blade: string;
}

export const CHARACTERS: CharacterTheme[] = [
  {
    id: 0,
    name: 'Avocado',
    emoji: '🥑',
    body: '#65a30d',
    accent: '#d9f99d',
    outline: '#365314',
    blade: '#bef264',
  },
  {
    id: 1,
    name: 'Coffee',
    emoji: '☕',
    body: '#92400e',
    accent: '#fde68a',
    outline: '#451a03',
    blade: '#fbbf24',
  },
  {
    id: 2,
    name: 'Bacon',
    emoji: '🥓',
    body: '#dc2626',
    accent: '#fecaca',
    outline: '#7f1d1d',
    blade: '#fb7185',
  },
  {
    id: 3,
    name: 'Donut',
    emoji: '🍩',
    body: '#ec4899',
    accent: '#fbcfe8',
    outline: '#831843',
    blade: '#f472b6',
  },
  {
    id: 4,
    name: 'Sushi',
    emoji: '🍣',
    body: '#f97316',
    accent: '#ffedd5',
    outline: '#7c2d12',
    blade: '#fb923c',
  },
  {
    id: 5,
    name: 'Eggplant',
    emoji: '🍆',
    body: '#7c3aed',
    accent: '#ddd6fe',
    outline: '#3b0764',
    blade: '#c084fc',
  },
];

export const POWERUP_META: Record<
  string,
  { label: string; emoji: string; color: string; short: string }
> = {
  shield: { label: 'Shield', emoji: '🛡️', color: '#38bdf8', short: 'SHD' },
  caffeinated: { label: 'Caffeinated', emoji: '☕', color: '#f59e0b', short: 'CAF' },
  extra_boomerang: { label: 'Extra Boomerang', emoji: '🪃', color: '#a3e635', short: '+1' },
  explosive: { label: 'Explosive', emoji: '💥', color: '#f97316', short: 'EXP' },
  dash_through_walls: { label: 'Dash Walls', emoji: '👻', color: '#c084fc', short: 'PHS' },
};

// Optional per-slot character choice (Bot Match): slot -> catalog id/index. null = slot i is character i.
let slotChars: (string | number)[] | null = null;
let slotHats: (string | null)[] = [];
const themeCache = new Map<string, CharacterTheme>();
let themeFromCatalog: ((idOrIndex: string | number) => Omit<CharacterTheme, 'id'>) | null = null;

/** characterCatalog.ts registers this (avoids an import cycle). */
export function registerCatalogTheme(fn: (idOrIndex: string | number) => Omit<CharacterTheme, 'id'>): void {
  themeFromCatalog = fn;
}

export function setSlotCharacters(chars: (string | number)[] | null): void {
  slotChars = chars && chars.length ? [...chars] : null;
  slotHats = hatsFor(slotChars ?? []);
}

/** The hats that tell players with the same character apart: six of the base game's that all its characters may wear. */
export const HATS = ['top_hat', 'sombrero', 'wizard', 'hard_hat', 'fez', 'halo'];

/** Hats the game does not let a character wear (its art would clip), of those above. */
const NOT_FOR: Record<string, string[]> = { grapes: ['sombrero'], fish: ['sombrero'], coconut: ['wizard'], ramen: ['hard_hat'], hot_sauce: ['fez'], boba_tea: ['fez'] };

/** Who wears which: the first of a kind goes without, every later one has a hat of its own. */
export function hatsFor(chars: (string | number)[]): (string | null)[] {
  return chars.map((c, i) => {
    const before = chars.slice(0, i).filter((o) => o === c).length;
    const own = HATS.filter((h) => !NOT_FOR[c]?.includes(h));
    return before ? own[(before - 1) % own.length] : null;
  });
}

export function slotHat(id: number): string | null {
  return slotHats[id] ?? null;
}

/** Everything that decides how the player of slot `id` looks. */
export function slotLook(id: number): string {
  return `${slotCharacterKey(id)}|${slotHat(id) ?? ''}`;
}

/** What the 3D rig should be built from for player slot `id` (catalog id, or the slot index). */
export function slotCharacterKey(id: number): string | number {
  return slotChars?.[id] ?? id;
}

export function getCharacter(id: number): CharacterTheme {
  const key = slotChars?.[id];
  if (key !== undefined && themeFromCatalog) {
    const k = `${id}:${key}`;
    let t = themeCache.get(k);
    if (!t) themeCache.set(k, (t = { id, ...themeFromCatalog(key) }));
    return t;
  }
  return CHARACTERS[((id % CHARACTERS.length) + CHARACTERS.length) % CHARACTERS.length];
}
