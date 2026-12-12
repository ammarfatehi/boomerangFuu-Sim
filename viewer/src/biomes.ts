import type { ArenaData, ArenaShape } from './types';

export type BiomeKind = 'meadow' | 'temple' | 'island';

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
}

export function getArenaBiome(arena: ArenaData): BiomePalette {
  const id = (arena.id || '').toLowerCase();
  if (id.includes('temple')) {
    return {
      kind: 'temple',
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
      treePrimaryHex: '#f27999',
      treeSecondaryHex: '#de604c',
      hasOuterMeadowBorder: false,
      isStoneTiled: true,
    };
  }
  if (id.includes('toaster') || id.includes('pinball')) {
    return {
      kind: 'island',
      bgHex: '#6595a3',
      outerGroundHex: '#6292a1',
      floorHex: '#bce97c',
      floorAltHex: '#c4ef86',
      floorPatchHex: '#e0ee9c',
      gridLineRgba: 'rgba(91, 145, 86, 0.14)',
      rimHex: '#7d87cf',
      cliffUnderHex: '#5b64ab',
      waterHex: '#5bc6d8',
      waterDeepHex: '#4f899c',
      wallTopHex: '#8c96df',
      wallSideHex: '#5f68b2',
      grassCapHex: '#97e676',
      tuftHex: '#5b9156',
      treePrimaryHex: '#e5a938',
      treeSecondaryHex: '#de604c',
      hasOuterMeadowBorder: false,
      isStoneTiled: false,
    };
  }
  // rooms, crate_yard, and built-in demo: sunny pastel lime-green meadow!
  return {
    kind: 'meadow',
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
    treePrimaryHex: id.includes('crate') ? '#de604c' : '#f27999',
    treeSecondaryHex: id.includes('crate') ? '#f27999' : '#de604c',
    hasOuterMeadowBorder: true,
    isStoneTiled: false,
  };
}

export type WallVisualKind =
  | 'stone_wall'
  | 'rock_mesa'
  | 'garden_bed'
  | 'stone_pillar'
  | 'bamboo'
  | 'tree_autumn'
  | 'tree_sakura'
  | 'tree_yellow'
  | 'tree_green'
  | 'bush'
  | 'pole';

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

  if (tag.includes('bamboo')) return 'bamboo';
  if (tag.includes('garden_bed') || tag.includes('gardenbed')) return 'garden_bed';
  if (tag.includes('stone_pillar') || tag.includes('stone_lantern') || tag.includes('statue') || tag.includes('pillar')) {
    return 'stone_pillar';
  }
  if (tag.includes('tree_yellow') || tag.includes('yellow') || tag.includes('orange')) {
    return tag.includes('shrub') ? 'bush' : 'tree_yellow';
  }
  if (tag.includes('tree_green')) return 'tree_green';
  if (tag.includes('tree_autumn') || tag.includes('autumn') || tag.includes('coral') || tag.includes('red')) {
    return 'tree_autumn';
  }
  if (tag.includes('tree_sakura') || tag.includes('sakura') || tag.includes('pink')) {
    return 'tree_sakura';
  }
  if (tag.includes('tree_birch') || tag.includes('birch') || tag.includes('tree')) {
    return biome === 'island' ? 'tree_yellow' : 'tree_autumn';
  }
  if (tag.includes('bush') || tag.includes('shrub') || tag.includes('hedge') || tag.includes('grass')) {
    return 'bush';
  }
  if (tag.includes('pole') || tag.includes('bunting')) {
    return 'pole';
  }
  if (tag.includes('stone_wall') || tag.includes('cracked_stonewall') || tag.includes('perimeter_wall')) {
    return 'stone_wall';
  }

  // Rock mesas, perimeter cliffs, bumpers -> beveled periwinkle rock with raised mint-lime grass cap!
  if (tag.includes('rock_mesa') || tag.includes('bumper') || tag.includes('cliff_rim') || tag.includes('rock') || tag.includes('cliff') || tag.includes('shrine')) {
    if (biome === 'temple') {
      return tag.includes('rock_mesa') ? 'rock_mesa' : 'stone_wall';
    }
    return 'rock_mesa';
  }

  if (biome !== 'temple' && shape.type === 'polygon') {
    const { minDim, area } = getShapeApproxFootprint(shape);
    if (minDim >= 1.5 && area >= 2.8) {
      return 'rock_mesa';
    }
  }
  return 'stone_wall';
}
