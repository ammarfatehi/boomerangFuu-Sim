import type { ArenaData, ArenaShape, BiomeId } from './types';

export type BiomeKind =
  | 'meadow'
  | 'red_forest'
  | 'cliffs'
  | 'temple'
  | 'island'
  | 'water'
  | 'mountain'
  | 'jungle'
  | 'city'
  | 'kitchen'
  | 'winter'
  | 'desert'
  | 'volcano';

export type FloorStyle = 'meadow' | 'stone' | 'cobble' | 'wood' | 'jungle' | 'cloud' | 'snow' | 'sand';
export type HazardVisualStyle = 'water' | 'cloud' | 'canal' | 'lava' | 'ice';

export interface BiomePalette {
  kind: BiomeKind;
  bgHex: string;
  outerGroundHex: string;
  floorHex: string;
  floorAltHex: string;
  floorPatchHex: string;
  gridLineRgba: string;
  rimHex: string;
  cliffUnderHex: string;
  waterHex: string;
  waterDeepHex: string;
  wallTopHex: string;
  wallSideHex: string;
  grassCapHex: string;
  tuftHex: string;
  treePrimaryHex: string;
  treeSecondaryHex: string;
  hasOuterMeadowBorder: boolean;
  isStoneTiled: boolean;
  // Extended biome metadata & styling hooks
  id?: string;
  name?: string;
  emoji?: string;
  dlc?: string;
  description?: string;
  floorStyle?: FloorStyle;
  hazardStyle?: HazardVisualStyle;
  hemiGroundHex?: string;
  bushHex?: string;
  bushAccentHex?: string;
  crateFrameHex?: string;
  cratePanelHex?: string;
  isElevatedPlatform?: boolean;
  outerGroundRoughness?: number;
  outerGroundY?: number;
}

export interface BiomeListItem {
  id: string;
  name: string;
  emoji: string;
  dlc?: string;
  description: string;
  palette: BiomePalette;
}

const MEADOW_PALETTE: BiomePalette = {
  id: 'meadow',
  kind: 'meadow',
  name: 'Forest (Meadow)',
  emoji: '🎋',
  dlc: 'base',
  description:
    'Sunlit pastel lime-green meadow clearings bordered by bamboo groves, periwinkle-slate rock mesas with grass caps, and coral/sakura trees.',
  bgHex: '#9fd96c',
  outerGroundHex: '#99d668',
  floorHex: '#bce97c',
  floorAltHex: '#c5f088',
  floorPatchHex: '#e0ee9c',
  gridLineRgba: 'rgba(91, 145, 86, 0.12)',
  rimHex: '#8c96df',
  cliffUnderHex: '#5f68b2',
  waterHex: '#5bc6d8',
  waterDeepHex: '#45acc2',
  wallTopHex: '#8c96df',
  wallSideHex: '#5f68b2',
  grassCapHex: '#97e676',
  tuftHex: '#5b9156',
  treePrimaryHex: '#f27999',
  treeSecondaryHex: '#de604c',
  hasOuterMeadowBorder: true,
  isStoneTiled: false,
  floorStyle: 'meadow',
  hazardStyle: 'water',
  hemiGroundHex: '#b8e878',
  bushHex: '#5da84e',
  bushAccentHex: '#8ce06c',
  crateFrameHex: '#7a546d',
  cratePanelHex: '#9c7182',
  isElevatedPlatform: false,
  outerGroundRoughness: 0.94,
  outerGroundY: -0.02,
};

const RED_FOREST_PALETTE: BiomePalette = {
  id: 'red_forest',
  kind: 'red_forest',
  name: 'Red Forest (Autumn)',
  emoji: '🍁',
  dlc: 'base',
  description:
    'Warm autumn woodland carpeted in golden-olive grass and crimson-coral birch trees dropping red leaf litter around wooden stalls and piers.',
  bgHex: '#b8c968',
  outerGroundHex: '#aec05d',
  floorHex: '#d4e178',
  floorAltHex: '#dfe88b',
  floorPatchHex: '#f2de96',
  gridLineRgba: 'rgba(138, 108, 56, 0.14)',
  rimHex: '#a37b6c',
  cliffUnderHex: '#755447',
  waterHex: '#5bc6d8',
  waterDeepHex: '#439eb3',
  wallTopHex: '#9c8db8',
  wallSideHex: '#6d5e8c',
  grassCapHex: '#cde06c',
  tuftHex: '#8c7238',
  treePrimaryHex: '#de604c',
  treeSecondaryHex: '#e5a938',
  hasOuterMeadowBorder: true,
  isStoneTiled: false,
  floorStyle: 'meadow',
  hazardStyle: 'water',
  hemiGroundHex: '#d8cb74',
  bushHex: '#c87c3c',
  bushAccentHex: '#de604c',
  crateFrameHex: '#7d4e38',
  cratePanelHex: '#b0744f',
  isElevatedPlatform: false,
  outerGroundRoughness: 0.92,
  outerGroundY: -0.02,
};

const CLIFFS_PALETTE: BiomePalette = {
  id: 'cliffs',
  kind: 'cliffs',
  name: 'Cliffs (Dojo Plateau)',
  emoji: '⛰️',
  dlc: 'base',
  description:
    'Elevated pastel-lime cliffside stone courtyards framed by layered lavender-indigo cliff rims, sakura trees, and sunlit chasm drop-offs.',
  bgHex: '#7fb5c9',
  outerGroundHex: '#72a8bd',
  floorHex: '#bce97c',
  floorAltHex: '#c7f08c',
  floorPatchHex: '#e4f2a6',
  gridLineRgba: 'rgba(84, 138, 78, 0.14)',
  rimHex: '#7880c4',
  cliffUnderHex: '#535b9e',
  waterHex: '#5bc6d8',
  waterDeepHex: '#429eb5',
  wallTopHex: '#949ee6',
  wallSideHex: '#636cb8',
  grassCapHex: '#97e676',
  tuftHex: '#5b9156',
  treePrimaryHex: '#f27999',
  treeSecondaryHex: '#de604c',
  hasOuterMeadowBorder: false,
  isStoneTiled: false,
  floorStyle: 'meadow',
  hazardStyle: 'water',
  hemiGroundHex: '#b2e37d',
  bushHex: '#5da84e',
  bushAccentHex: '#97e676',
  crateFrameHex: '#7a546d',
  cratePanelHex: '#9c7182',
  isElevatedPlatform: true,
  outerGroundRoughness: 0.34,
  outerGroundY: -1.6,
};

const TEMPLE_PALETTE: BiomePalette = {
  id: 'temple',
  kind: 'temple',
  name: 'Red Cliffs (Temple)',
  emoji: '⛩️',
  dlc: 'base',
  description:
    'Elevated autumn-tinted temple stone plazas tiled in muted periwinkle-indigo pavers, framed by coral trees, stone lanterns, and turquoise water basins.',
  bgHex: '#6b93a0',
  outerGroundHex: '#658b97',
  floorHex: '#959ac9',
  floorAltHex: '#8a8fbe',
  floorPatchHex: '#a3a8d6',
  gridLineRgba: 'rgba(65, 70, 118, 0.30)',
  rimHex: '#6b72b4',
  cliffUnderHex: '#505796',
  waterHex: '#5bc6d8',
  waterDeepHex: '#4b8698',
  wallTopHex: '#9aa3e8',
  wallSideHex: '#656eb8',
  grassCapHex: '#97e676',
  tuftHex: '#5b9156',
  treePrimaryHex: '#de604c',
  treeSecondaryHex: '#f27999',
  hasOuterMeadowBorder: false,
  isStoneTiled: true,
  floorStyle: 'stone',
  hazardStyle: 'water',
  hemiGroundHex: '#8b90c4',
  bushHex: '#5aa64e',
  bushAccentHex: '#de604c',
  crateFrameHex: '#7a546d',
  cratePanelHex: '#9c7182',
  isElevatedPlatform: true,
  outerGroundRoughness: 0.28,
  outerGroundY: -1.6,
};

const ISLAND_PALETTE: BiomePalette = {
  id: 'island',
  kind: 'island',
  name: 'Island',
  emoji: '🏝️',
  dlc: 'base',
  description:
    'Bright green grassy islands surrounded by sparkling turquoise water, wooden plank bridges, lily pads, and sunny golden-canopy trees.',
  bgHex: '#5cb7ca',
  outerGroundHex: '#50acc0',
  floorHex: '#bce97c',
  floorAltHex: '#c7f089',
  floorPatchHex: '#efe6a3',
  gridLineRgba: 'rgba(91, 145, 86, 0.13)',
  rimHex: '#d8bf8a',
  cliffUnderHex: '#8e7d63',
  waterHex: '#48c9db',
  waterDeepHex: '#2f9eb3',
  wallTopHex: '#8c96df',
  wallSideHex: '#5f68b2',
  grassCapHex: '#9be878',
  tuftHex: '#5b9156',
  treePrimaryHex: '#e5a938',
  treeSecondaryHex: '#de604c',
  hasOuterMeadowBorder: false,
  isStoneTiled: false,
  floorStyle: 'meadow',
  hazardStyle: 'water',
  hemiGroundHex: '#a4e08a',
  bushHex: '#59ab4d',
  bushAccentHex: '#e5a938',
  crateFrameHex: '#8c6239',
  cratePanelHex: '#c69c6d',
  isElevatedPlatform: true,
  outerGroundRoughness: 0.22,
  outerGroundY: -1.6,
};

const WATER_PALETTE: BiomePalette = {
  id: 'water',
  kind: 'water',
  name: 'Water (Pond & Rafts)',
  emoji: '🌊',
  dlc: 'base',
  description:
    'Expansive crystal-teal lagoon dominated by floating bamboo rafts, spinning turntables, and fragile stepping tiles ringed by lotus pads.',
  bgHex: '#4ebad0',
  outerGroundHex: '#45afc7',
  floorHex: '#cca778',
  floorAltHex: '#d6b487',
  floorPatchHex: '#bd9564',
  gridLineRgba: 'rgba(116, 78, 42, 0.24)',
  rimHex: '#966c42',
  cliffUnderHex: '#6c4b2b',
  waterHex: '#5bc6d8',
  waterDeepHex: '#3c9cb2',
  wallTopHex: '#8c96df',
  wallSideHex: '#5d67ae',
  grassCapHex: '#8ee06e',
  tuftHex: '#4f8c4a',
  treePrimaryHex: '#f27999',
  treeSecondaryHex: '#64b84e',
  hasOuterMeadowBorder: false,
  isStoneTiled: true,
  floorStyle: 'wood',
  hazardStyle: 'water',
  hemiGroundHex: '#7ad1df',
  bushHex: '#4fad52',
  bushAccentHex: '#f472b6',
  crateFrameHex: '#825632',
  cratePanelHex: '#c49662',
  isElevatedPlatform: true,
  outerGroundRoughness: 0.18,
  outerGroundY: -1.5,
};

const MOUNTAIN_PALETTE: BiomePalette = {
  id: 'mountain',
  kind: 'mountain',
  name: 'Mountain (Clouds)',
  emoji: '☁️',
  dlc: 'base',
  description:
    'High-altitude sky sanctuaries floating above soft mint-white clouds and alpine mist with pale stone platforms and dramatic sky drop-offs.',
  bgHex: '#a5d4ee',
  outerGroundHex: '#dcf2e4',
  floorHex: '#d3d9eb',
  floorAltHex: '#e1e6f5',
  floorPatchHex: '#c2cbe3',
  gridLineRgba: 'rgba(105, 114, 158, 0.26)',
  rimHex: '#8e98cc',
  cliffUnderHex: '#6771a8',
  waterHex: '#93c5fd',
  waterDeepHex: '#60a5fa',
  wallTopHex: '#aeb7eb',
  wallSideHex: '#7680bd',
  grassCapHex: '#a6e89b',
  tuftHex: '#649e6b',
  treePrimaryHex: '#f27999',
  treeSecondaryHex: '#e5a938',
  hasOuterMeadowBorder: false,
  isStoneTiled: true,
  floorStyle: 'cloud',
  hazardStyle: 'cloud',
  hemiGroundHex: '#d4ebf7',
  bushHex: '#66b576',
  bushAccentHex: '#e0f2fe',
  crateFrameHex: '#78688c',
  cratePanelHex: '#a394b5',
  isElevatedPlatform: true,
  outerGroundRoughness: 0.85,
  outerGroundY: -1.8,
};

const JUNGLE_PALETTE: BiomePalette = {
  id: 'jungle',
  kind: 'jungle',
  name: 'Forgotten Jungle',
  emoji: '🌴',
  dlc: 'Just Desserts DLC',
  description:
    'Lush emerald-and-moss ruined jungle temples shrouded in warm mist, carved Mayan rock slabs, vibrant orange/green shrubs, and trap-laden rivers.',
  bgHex: '#98c499',
  outerGroundHex: '#78a87b',
  floorHex: '#8cb865',
  floorAltHex: '#9bc673',
  floorPatchHex: '#b4cf7e',
  gridLineRgba: 'rgba(56, 94, 48, 0.24)',
  rimHex: '#6f8064',
  cliffUnderHex: '#4f5e48',
  waterHex: '#46b8b0',
  waterDeepHex: '#2f8c87',
  wallTopHex: '#8d9980',
  wallSideHex: '#5e6b54',
  grassCapHex: '#6ec44d',
  tuftHex: '#3f7a34',
  treePrimaryHex: '#f97316',
  treeSecondaryHex: '#4ade80',
  hasOuterMeadowBorder: false,
  isStoneTiled: true,
  floorStyle: 'jungle',
  hazardStyle: 'water',
  hemiGroundHex: '#9bc77d',
  bushHex: '#43a047',
  bushAccentHex: '#f97316',
  crateFrameHex: '#6d4c2c',
  cratePanelHex: '#a67a48',
  isElevatedPlatform: true,
  outerGroundRoughness: 0.42,
  outerGroundY: -1.6,
};

const CITY_PALETTE: BiomePalette = {
  id: 'city',
  kind: 'city',
  name: 'Coastal City (Street Food)',
  emoji: '🏙️',
  dlc: 'Street Food DLC',
  description:
    'Sun-drenched Mediterranean coastal town under bright azure skies with terracotta roofs, cobblestone squares, sparkling canals, cafés, and streetcars.',
  bgHex: '#45b6e6',
  outerGroundHex: '#3da8d8',
  floorHex: '#e2ccb0',
  floorAltHex: '#ebd8be',
  floorPatchHex: '#d6bc9c',
  gridLineRgba: 'rgba(138, 108, 78, 0.26)',
  rimHex: '#c29b76',
  cliffUnderHex: '#8f6c4f',
  waterHex: '#45b6e6',
  waterDeepHex: '#2c8eb8',
  wallTopHex: '#e07a5f',
  wallSideHex: '#b85a43',
  grassCapHex: '#7ed169',
  tuftHex: '#5a944d',
  treePrimaryHex: '#52b768',
  treeSecondaryHex: '#e5a938',
  hasOuterMeadowBorder: false,
  isStoneTiled: true,
  floorStyle: 'cobble',
  hazardStyle: 'canal',
  hemiGroundHex: '#e8d4b7',
  bushHex: '#4caf50',
  bushAccentHex: '#f43f5e',
  crateFrameHex: '#8d5b34',
  cratePanelHex: '#c98e54',
  isElevatedPlatform: true,
  outerGroundRoughness: 0.22,
  outerGroundY: -1.6,
};

const KITCHEN_PALETTE: BiomePalette = {
  id: 'kitchen',
  kind: 'kitchen',
  name: 'Kitchen Counter',
  emoji: '🍳',
  dlc: 'custom',
  description: 'Sunlit pastel-cream tiled kitchen arena with chrome trim and warm terracotta accents.',
  bgHex: '#f2d9b8',
  outerGroundHex: '#e6c8a3',
  floorHex: '#f5e8d3',
  floorAltHex: '#fcf4e6',
  floorPatchHex: '#ebd5b5',
  gridLineRgba: 'rgba(148, 114, 82, 0.22)',
  rimHex: '#d6836c',
  cliffUnderHex: '#a35b49',
  waterHex: '#5bc6d8',
  waterDeepHex: '#3b9eb3',
  wallTopHex: '#e07a5f',
  wallSideHex: '#b5563e',
  grassCapHex: '#97e676',
  tuftHex: '#5b9156',
  treePrimaryHex: '#e5a938',
  treeSecondaryHex: '#de604c',
  hasOuterMeadowBorder: false,
  isStoneTiled: true,
  floorStyle: 'cobble',
  hazardStyle: 'water',
  hemiGroundHex: '#f2dec0',
  bushHex: '#5da84e',
  bushAccentHex: '#ef4444',
  crateFrameHex: '#8c5a3c',
  cratePanelHex: '#c68b59',
  isElevatedPlatform: true,
  outerGroundRoughness: 0.45,
  outerGroundY: -1.6,
};

const WINTER_PALETTE: BiomePalette = {
  id: 'winter',
  kind: 'winter',
  name: 'Frozen Frostpeak',
  emoji: '❄️',
  dlc: 'custom',
  description: 'Crisp glacier-blue snow plateau rimmed by frosted slate cliffs and icy turquoise waters.',
  bgHex: '#bae6fd',
  outerGroundHex: '#a5d8f3',
  floorHex: '#e0f2fe',
  floorAltHex: '#f0f9ff',
  floorPatchHex: '#bae6fd',
  gridLineRgba: 'rgba(56, 130, 184, 0.20)',
  rimHex: '#7ea8d8',
  cliffUnderHex: '#567cb0',
  waterHex: '#38bdf8',
  waterDeepHex: '#0284c7',
  wallTopHex: '#93c5fd',
  wallSideHex: '#608fd4',
  grassCapHex: '#f0f9ff',
  tuftHex: '#7dd3fc',
  treePrimaryHex: '#38bdf8',
  treeSecondaryHex: '#818cf8',
  hasOuterMeadowBorder: false,
  isStoneTiled: true,
  floorStyle: 'snow',
  hazardStyle: 'ice',
  hemiGroundHex: '#dbeafe',
  bushHex: '#67b3c9',
  bushAccentHex: '#e0f2fe',
  crateFrameHex: '#6b7280',
  cratePanelHex: '#9ca3af',
  isElevatedPlatform: true,
  outerGroundRoughness: 0.24,
  outerGroundY: -1.6,
};

const DESERT_PALETTE: BiomePalette = {
  id: 'desert',
  kind: 'desert',
  name: 'Sunlit Oasis',
  emoji: '🏜️',
  dlc: 'custom',
  description: 'Warm sandstone desert mesa accented with terracotta ruins, palm groves, and turquoise oasis pools.',
  bgHex: '#f0c98d',
  outerGroundHex: '#e4b876',
  floorHex: '#f3d5a0',
  floorAltHex: '#fae2b8',
  floorPatchHex: '#e6bd7c',
  gridLineRgba: 'rgba(154, 106, 52, 0.20)',
  rimHex: '#c98850',
  cliffUnderHex: '#996034',
  waterHex: '#48c9db',
  waterDeepHex: '#2f9eb3',
  wallTopHex: '#d98a5b',
  wallSideHex: '#ad633b',
  grassCapHex: '#8bd165',
  tuftHex: '#7fa148',
  treePrimaryHex: '#64b84e',
  treeSecondaryHex: '#e5a938',
  hasOuterMeadowBorder: false,
  isStoneTiled: true,
  floorStyle: 'sand',
  hazardStyle: 'water',
  hemiGroundHex: '#f3d5a0',
  bushHex: '#65a30d',
  bushAccentHex: '#f59e0b',
  crateFrameHex: '#8c5328',
  cratePanelHex: '#c68b4b',
  isElevatedPlatform: true,
  outerGroundRoughness: 0.85,
  outerGroundY: -1.4,
};

const VOLCANO_PALETTE: BiomePalette = {
  id: 'volcano',
  kind: 'volcano',
  name: 'Ember Caldera',
  emoji: '🌋',
  dlc: 'custom',
  description: 'Carved basalt stone sanctuary perched above glowing pastel-amber lava rivers.',
  bgHex: '#7a5256',
  outerGroundHex: '#694348',
  floorHex: '#6e6878',
  floorAltHex: '#7d7787',
  floorPatchHex: '#5c5766',
  gridLineRgba: 'rgba(249, 115, 22, 0.22)',
  rimHex: '#8c5a50',
  cliffUnderHex: '#593733',
  waterHex: '#f97316',
  waterDeepHex: '#dc2626',
  wallTopHex: '#827b8f',
  wallSideHex: '#595366',
  grassCapHex: '#de604c',
  tuftHex: '#f97316',
  treePrimaryHex: '#f97316',
  treeSecondaryHex: '#facc15',
  hasOuterMeadowBorder: false,
  isStoneTiled: true,
  floorStyle: 'stone',
  hazardStyle: 'lava',
  hemiGroundHex: '#9e685c',
  bushHex: '#9c4c38',
  bushAccentHex: '#f97316',
  crateFrameHex: '#5c3c34',
  cratePanelHex: '#85584b',
  isElevatedPlatform: true,
  outerGroundRoughness: 0.32,
  outerGroundY: -1.6,
};

/** Full biome catalog keyed by canonical biome ID and common aliases */
export const BIOME_CATALOG: Record<string, BiomePalette> = {
  // 9 canonical Boomerang Fu wiki biomes
  meadow: MEADOW_PALETTE,
  forest: MEADOW_PALETTE,
  red_forest: RED_FOREST_PALETTE,
  cliffs: CLIFFS_PALETTE,
  dojo: CLIFFS_PALETTE,
  temple: TEMPLE_PALETTE,
  red_cliffs: TEMPLE_PALETTE,
  island: ISLAND_PALETTE,
  water: WATER_PALETTE,
  mountain: MOUNTAIN_PALETTE,
  jungle: JUNGLE_PALETTE,
  ruins: JUNGLE_PALETTE,
  city: CITY_PALETTE,
  // Extra supported BiomeId themes
  kitchen: KITCHEN_PALETTE,
  winter: WINTER_PALETTE,
  desert: DESERT_PALETTE,
  volcano: VOLCANO_PALETTE,
};

/** Ordered list of the 9 official Boomerang Fu biomes for UI pickers & Asset Gallery */
export const BIOME_LIST: BiomeListItem[] = [
  {
    id: 'meadow',
    name: MEADOW_PALETTE.name!,
    emoji: MEADOW_PALETTE.emoji!,
    dlc: 'base',
    description: MEADOW_PALETTE.description!,
    palette: MEADOW_PALETTE,
  },
  {
    id: 'red_forest',
    name: RED_FOREST_PALETTE.name!,
    emoji: RED_FOREST_PALETTE.emoji!,
    dlc: 'base',
    description: RED_FOREST_PALETTE.description!,
    palette: RED_FOREST_PALETTE,
  },
  {
    id: 'cliffs',
    name: CLIFFS_PALETTE.name!,
    emoji: CLIFFS_PALETTE.emoji!,
    dlc: 'base',
    description: CLIFFS_PALETTE.description!,
    palette: CLIFFS_PALETTE,
  },
  {
    id: 'temple',
    name: TEMPLE_PALETTE.name!,
    emoji: TEMPLE_PALETTE.emoji!,
    dlc: 'base',
    description: TEMPLE_PALETTE.description!,
    palette: TEMPLE_PALETTE,
  },
  {
    id: 'island',
    name: ISLAND_PALETTE.name!,
    emoji: ISLAND_PALETTE.emoji!,
    dlc: 'base',
    description: ISLAND_PALETTE.description!,
    palette: ISLAND_PALETTE,
  },
  {
    id: 'water',
    name: WATER_PALETTE.name!,
    emoji: WATER_PALETTE.emoji!,
    dlc: 'base',
    description: WATER_PALETTE.description!,
    palette: WATER_PALETTE,
  },
  {
    id: 'mountain',
    name: MOUNTAIN_PALETTE.name!,
    emoji: MOUNTAIN_PALETTE.emoji!,
    dlc: 'base',
    description: MOUNTAIN_PALETTE.description!,
    palette: MOUNTAIN_PALETTE,
  },
  {
    id: 'jungle',
    name: JUNGLE_PALETTE.name!,
    emoji: JUNGLE_PALETTE.emoji!,
    dlc: 'Just Desserts DLC',
    description: JUNGLE_PALETTE.description!,
    palette: JUNGLE_PALETTE,
  },
  {
    id: 'city',
    name: CITY_PALETTE.name!,
    emoji: CITY_PALETTE.emoji!,
    dlc: 'Street Food DLC',
    description: CITY_PALETTE.description!,
    palette: CITY_PALETTE,
  },
];

/** Exact map ID -> biome lookup covering all 79 Boomerang Fu wiki/Unity maps */
const MAP_ID_TO_BIOME: Record<string, BiomeKind> = {
  // Forest (Meadow)
  bamboo_grove: 'meadow',
  enclosed: 'meadow',
  maze: 'meadow',
  pinball: 'island', // Preserve classic Pinball island contrast while supporting override
  // Red Forest (Autumn)
  forest: 'red_forest',
  marketplace: 'red_forest',
  pier: 'red_forest',
  // Cliffs (Dojo Plateau)
  henge: 'cliffs',
  moving: 'cliffs',
  plants: 'cliffs',
  ring: 'cliffs',
  rooms: 'meadow', // Preserve classic Rooms sunlit meadow look
  teleportals: 'cliffs',
  tracks: 'cliffs',
  tutorial: 'cliffs',
  // Red Cliffs (Temple)
  onsen: 'temple',
  pools: 'temple',
  slide_traps: 'temple',
  temple: 'temple',
  temple_garden: 'temple',
  toaster: 'temple',
  washer: 'temple',
  whisk: 'temple',
  // Island
  bridges: 'island',
  island: 'island',
  mini_island: 'island',
  // Water (Pond & Rafts)
  drift: 'water',
  falling: 'water',
  falling_2: 'water',
  spin: 'water',
  split: 'water',
  // Mountain (Clouds)
  cloud_sweep: 'mountain',
  clouds: 'mountain',
  mist: 'mountain',
  square: 'mountain',
  turnstile: 'mountain',
  wheel: 'mountain',
  // Forgotten Jungle (Just Desserts DLC - 21 maps)
  big_raft: 'jungle',
  circle_maze: 'jungle',
  courtyard: 'jungle',
  crate_yard: 'meadow', // Preserve classic Crate Yard sunlit meadow look unless overridden
  donut: 'jungle',
  four_cogs: 'jungle',
  island_pair: 'jungle',
  jungle_ruins: 'jungle',
  maze_2: 'jungle',
  pincer: 'jungle',
  raft_crusher: 'jungle',
  raft_pair: 'jungle',
  raft_switches: 'jungle',
  raft_switches_2: 'jungle',
  river_crossing: 'jungle',
  roller_sweep: 'jungle',
  shrine: 'jungle',
  trap: 'jungle',
  trap_islands: 'jungle',
  trap_maze_2: 'jungle',
  turn_teleportals: 'jungle',
  // Coastal City (Street Food DLC - 21 maps)
  city_aqueduct: 'city',
  city_bullring: 'city',
  city_canals: 'city',
  city_castle: 'city',
  city_chateau: 'city',
  city_crossroads: 'city',
  city_docks: 'city',
  city_frogger: 'city',
  city_marketplace: 'city',
  city_parapet: 'city',
  city_park: 'city',
  city_ruins: 'city',
  city_streetcar: 'city',
  city_tramlines: 'city',
  city_venice: 'city',
  city_waterworks: 'city',
  manhole_circle: 'city',
  rooftop_aircon: 'city',
  rooftop_manholes: 'city',
  rooftop_water: 'city',
  wide_canal: 'city',
};

export function getBiomeById(biomeId: string): BiomePalette {
  const norm = (biomeId || '').toLowerCase().trim().replace(/[\s-]+/g, '_');
  if (norm && BIOME_CATALOG[norm]) {
    return BIOME_CATALOG[norm];
  }
  if (norm.includes('red_cliff') || norm.includes('temple') || norm.includes('onsen')) return TEMPLE_PALETTE;
  if (norm.includes('red_forest') || norm.includes('autumn')) return RED_FOREST_PALETTE;
  if (norm.includes('jungle') || norm.includes('ruin')) return JUNGLE_PALETTE;
  if (norm.includes('city') || norm.includes('street') || norm.includes('rooftop') || norm.includes('canal')) {
    return CITY_PALETTE;
  }
  if (norm.includes('mountain') || norm.includes('cloud')) return MOUNTAIN_PALETTE;
  if (norm.includes('water') || norm.includes('pond') || norm.includes('raft')) return WATER_PALETTE;
  if (norm.includes('island') || norm.includes('beach')) return ISLAND_PALETTE;
  if (norm.includes('cliff') || norm.includes('dojo')) return CLIFFS_PALETTE;
  if (norm.includes('winter') || norm.includes('ice') || norm.includes('snow')) return WINTER_PALETTE;
  if (norm.includes('desert') || norm.includes('sand')) return DESERT_PALETTE;
  if (norm.includes('volcano') || norm.includes('lava')) return VOLCANO_PALETTE;
  if (norm.includes('kitchen')) return KITCHEN_PALETTE;
  return MEADOW_PALETTE;
}

export function getArenaBiome(arena: ArenaData, biomeOverride?: BiomeId): BiomePalette {
  if (biomeOverride) {
    return getBiomeById(biomeOverride);
  }
  if (arena.biome) {
    return getBiomeById(arena.biome);
  }

  const id = (arena.id || '').toLowerCase().trim().replace(/[\s-]+/g, '_');
  const exact = MAP_ID_TO_BIOME[id];
  if (exact) {
    if (id === 'crate_yard') {
      return {
        ...MEADOW_PALETTE,
        treePrimaryHex: '#de604c',
        treeSecondaryHex: '#f27999',
      };
    }
    return BIOME_CATALOG[exact] ?? MEADOW_PALETTE;
  }

  const hint = `${id} ${(arena.name || '').toLowerCase()} ${(arena.source_scene || '').toLowerCase()}`;
  if (hint.includes('city') || hint.includes('rooftop') || hint.includes('manhole') || hint.includes('canal') || hint.includes('streetcar') || hint.includes('bullring')) {
    return CITY_PALETTE;
  }
  if (hint.includes('jungle') || hint.includes('raft') || hint.includes('roller') || hint.includes('shrine') || hint.includes('cog') || hint.includes('pincer')) {
    return JUNGLE_PALETTE;
  }
  if (hint.includes('cloud') || hint.includes('mist') || hint.includes('mountain') || hint.includes('turnstile')) {
    return MOUNTAIN_PALETTE;
  }
  if (hint.includes('temple') || hint.includes('onsen') || hint.includes('toaster') || hint.includes('whisk') || hint.includes('washer') || hint.includes('red_cliff')) {
    return TEMPLE_PALETTE;
  }
  if (hint.includes('red_forest') || hint.includes('autumn') || hint.includes('marketplace') || hint.includes('pier')) {
    return RED_FOREST_PALETTE;
  }
  if (hint.includes('falling') || hint.includes('drift') || hint.includes('split')) {
    return WATER_PALETTE;
  }
  if (hint.includes('island') || hint.includes('bridge') || hint.includes('pinball')) {
    return ISLAND_PALETTE;
  }
  if (hint.includes('cliff') || hint.includes('henge') || hint.includes('teleportal') || hint.includes('dojo')) {
    return CLIFFS_PALETTE;
  }
  if (hint.includes('winter') || hint.includes('frozen') || hint.includes('snow')) {
    return WINTER_PALETTE;
  }
  if (hint.includes('desert') || hint.includes('oasis')) {
    return DESERT_PALETTE;
  }
  if (hint.includes('volcano') || hint.includes('lava')) {
    return VOLCANO_PALETTE;
  }
  if (hint.includes('kitchen')) {
    return KITCHEN_PALETTE;
  }

  return MEADOW_PALETTE;
}

export type WallVisualKind =
  | 'stone_wall'
  | 'rock_mesa'
  | 'garden_bed'
  | 'stone_pillar'
  | 'stone_lantern'
  | 'statue'
  | 'bamboo'
  | 'tree_autumn'
  | 'tree_sakura'
  | 'tree_yellow'
  | 'tree_green'
  | 'bush'
  | 'pole'
  | 'gong'
  | 'bumper'
  | 'moving_wall'
  | 'rotating_sweeper'
  | 'roller_crusher'
  | 'streetcar'
  | 'cafe_parasol'
  | 'park_bench'
  | 'rooftop_aircon'
  | 'tiki_torch'
  | 'teapot_statue'
  | 'onsen_stool';

function getShapeApproxFootprint(shape: ArenaShape): { minDim: number; area: number } {
  if (shape.type === 'obb') {
    const w = shape.half_w * 2;
    const h = shape.half_h * 2;
    return { minDim: Math.min(w, h), area: w * h };
  }
  if (shape.type === 'circle') {
    return { minDim: shape.radius * 2, area: Math.PI * shape.radius * shape.radius };
  }
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const v of shape.vertices) {
    minX = Math.min(minX, v.x);
    maxX = Math.max(maxX, v.x);
    minY = Math.min(minY, v.y);
    maxY = Math.max(maxY, v.y);
  }
  const w = Math.max(0.1, maxX - minX);
  const h = Math.max(0.1, maxY - minY);
  return { minDim: Math.min(w, h), area: w * h * 0.72 };
}

export function classifyWallShape(shape: ArenaShape, biome: BiomeKind): WallVisualKind {
  const tag = (shape.tag ?? '').toLowerCase();

  // Interactive / themed props & obstacles first
  if (tag.includes('teapot')) return 'teapot_statue';
  if (tag.includes('gong')) return 'gong';
  if (tag.includes('tiki') || tag.includes('torch')) return 'tiki_torch';
  if (tag.includes('parasol') || tag.includes('umbrella')) return 'cafe_parasol';
  if (tag.includes('bench')) return 'park_bench';
  if (tag.includes('aircon') || tag.includes('hvac') || tag.includes('whirlybird')) return 'rooftop_aircon';
  if (tag.includes('streetcar') || tag.includes('tram')) return 'streetcar';
  if (tag.includes('roller') || tag.includes('crusher_log')) return 'roller_crusher';
  if (tag.includes('sweeper') || tag.includes('turnstile') || tag.includes('whisk') || tag.includes('cog')) {
    return 'rotating_sweeper';
  }
  if (tag.includes('moving') || tag.includes('slider') || tag.includes('crusher')) return 'moving_wall';
  if (tag.includes('stool')) return 'onsen_stool';
  if (tag.includes('stone_lantern') || tag.includes('lantern') || tag.includes('toro')) return 'stone_lantern';
  if (tag.includes('statue')) return 'statue';

  // Flora & natural landmarks
  if (tag.includes('bamboo')) return 'bamboo';
  if (tag.includes('garden_bed') || tag.includes('gardenbed') || tag.includes('planter')) return 'garden_bed';
  if (tag.includes('stone_pillar') || tag.includes('pillar') || tag.includes('column')) {
    return 'stone_pillar';
  }
  if (tag.includes('tree_yellow') || tag.includes('yellow') || tag.includes('golden') || tag.includes('orange')) {
    return tag.includes('shrub') || tag.includes('bush') ? 'bush' : 'tree_yellow';
  }
  if (tag.includes('tree_green') || tag.includes('palm') || tag.includes('pine')) return 'tree_green';
  if (tag.includes('tree_autumn') || tag.includes('autumn') || tag.includes('coral') || tag.includes('red')) {
    return 'tree_autumn';
  }
  if (tag.includes('tree_sakura') || tag.includes('sakura') || tag.includes('pink') || tag.includes('blossom')) {
    return 'tree_sakura';
  }
  if (tag.includes('tree_birch') || tag.includes('birch') || tag.includes('tree')) {
    if (biome === 'island') return 'tree_yellow';
    if (biome === 'city' || biome === 'jungle') return 'tree_green';
    if (biome === 'cliffs') return 'tree_sakura';
    return 'tree_autumn';
  }
  if (tag.includes('bush') || tag.includes('shrub') || tag.includes('hedge') || tag.includes('hex_plant') || tag.includes('grass')) {
    return 'bush';
  }
  if (tag.includes('pole') || tag.includes('bunting') || tag.includes('banner') || tag.includes('flag')) {
    return 'pole';
  }
  if (tag.includes('bumper')) {
    return 'bumper';
  }
  if (tag.includes('stone_wall') || tag.includes('cracked_stonewall') || tag.includes('perimeter_wall') || tag.includes('parapet') || tag.includes('building')) {
    return 'stone_wall';
  }

  // Rock mesas, perimeter cliffs -> beveled rock with raised grass cap!
  if (tag.includes('rock_mesa') || tag.includes('cliff_rim') || tag.includes('rock') || tag.includes('cliff') || tag.includes('shrine')) {
    if (biome === 'temple' || biome === 'city') {
      return tag.includes('rock_mesa') ? 'rock_mesa' : 'stone_wall';
    }
    return 'rock_mesa';
  }

  if (biome !== 'temple' && biome !== 'city' && biome !== 'mountain' && shape.type === 'polygon') {
    const { minDim, area } = getShapeApproxFootprint(shape);
    if (minDim >= 1.5 && area >= 2.8) {
      return 'rock_mesa';
    }
  }
  return 'stone_wall';
}
