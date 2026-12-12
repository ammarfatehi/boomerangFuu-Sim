import * as THREE from 'three';
import type { ReplicaAssetDef } from './types';

export interface PropMeshOptions {
  width?: number;
  depth?: number;
  radius?: number;
  height?: number;
  scale?: number;
}

export interface HazardMeshOptions {
  width?: number;
  depth?: number;
  radius?: number;
  scale?: number;
}

// ============================================================================
// CATALOG DEFINITIONS (Reconciled 1:1 with data/catalog/assets.json)
// ============================================================================

export const POWERUP_CATALOG: ReplicaAssetDef[] = [
  {
    id: 'caffeinated',
    name: 'Caffeinated',
    category: 'powerup',
    emoji: '☕',
    color: '#f59e0b',
    accent: '#fef3c7',
    description:
      'Floating golden-amber spellbook bearing a steaming white coffee cup icon radiating electric energy sparks.',
    gameplayRole: 'Increases movement speed by 1.4x, speeds up dash velocity, and eliminates dash cooldown.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Caffeinated',
  },
  {
    id: 'dash_through_walls',
    name: 'Dash Through Walls',
    category: 'powerup',
    emoji: '🧱',
    color: '#92400e',
    accent: '#fde68a',
    description:
      'Warm earthy-brown powerup book depicting a figure phasing cleanly through a brick wall with motion lines.',
    gameplayRole: 'Allows the player to dash straight through solid walls and cross narrow gaps.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Dash_Through_Walls',
  },
  {
    id: 'teleport_boomerang',
    name: 'Teleport Boomerang',
    category: 'powerup',
    emoji: '🌀',
    color: '#9333ea',
    accent: '#e879f9',
    description: 'Vibrant violet-purple mystical book adorned with a swirling portal-warp boomerang glyph.',
    gameplayRole: "Pressing dash after throwing teleports you instantaneously to your thrown boomerang's spot.",
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Teleport_Boomerang',
  },
  {
    id: 'explosive_boomerang',
    name: 'Explosive Boomerang',
    category: 'powerup',
    emoji: '💥',
    color: '#ef4444',
    accent: '#fef08a',
    description: 'Fiery red-orange powerup tome marked with a jagged cartoon bomb and starburst explosion crest.',
    gameplayRole: 'Thrown boomerangs detonate in a lethal blast radius that shatters props and eliminates foes.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Explosive_Boomerang',
  },
  {
    id: 'multi_boomerang',
    name: 'Multi Boomerang',
    category: 'powerup',
    emoji: '✨',
    color: '#eab308',
    accent: '#fef08a',
    description: 'Bright sunlit-yellow powerup book displaying a radial fan of five miniature splitting boomerangs.',
    gameplayRole: 'Splits your thrown boomerang into a 5-boomerang fan volley at apex or on wall bounce.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Multi_Boomerang',
  },
  {
    id: 'fire_boomerang',
    name: 'Fire Boomerang',
    category: 'powerup',
    emoji: '🔥',
    color: '#f97316',
    accent: '#fde047',
    description: 'Blazing tangerine-orange powerup book topped with a curling flame emblem and glowing ember aura.',
    gameplayRole: 'Leaves a burning trail of fire cells that ignite bushes and incinerate players.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Fire_Boomerang',
  },
  {
    id: 'ice_boomerang',
    name: 'Ice Boomerang',
    category: 'powerup',
    emoji: '❄️',
    color: '#38bdf8',
    accent: '#bae6fd',
    description: 'Frosty crystalline cyan-blue powerup book engraved with a six-pointed snowflake and frost rim.',
    gameplayRole: 'Leaves a slick frost trail that freezes foes solid into sliding ice cubes.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Ice_Boomerang',
  },
  {
    id: 'disguise',
    name: 'Disguise',
    category: 'powerup',
    emoji: '🎭',
    color: '#22c55e',
    accent: '#bbf7d0',
    description: 'Leafy emerald-green powerup book featuring a playful camouflage stealth mask icon.',
    gameplayRole: 'Standing still transforms the player into the nearest arena prop for surprise ambushes.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Disguise',
  },
  {
    id: 'shield',
    name: 'Shield',
    category: 'powerup',
    emoji: '🛡️',
    color: '#38bdf8',
    accent: '#e0f2fe',
    description: 'Radiant sky-blue powerup book displaying a glossy heraldic shield crest and shimmering bubble.',
    gameplayRole: 'Surrounds the player with a protective bubble absorbing one lethal boomerang hit.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Shield',
  },
  {
    id: 'battle_royale',
    name: 'Battle Royale',
    category: 'powerup',
    emoji: '🎯',
    color: '#e11d48',
    accent: '#fda4af',
    description: 'Crimson-magenta powerup book stamped with four inward-pointing shrinking arena arrows.',
    gameplayRole: 'Triggers shrinking sudden-death bounds centered on the collector.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Battle_Royale',
  },
  {
    id: 'telekinesis',
    name: 'Telekinesis Boomerang',
    category: 'powerup',
    emoji: '🔮',
    color: '#ec4899',
    accent: '#fbcfe8',
    description: 'Psychic fuchsia-pink powerup book showing concentric mind-wave rings around a boomerang.',
    gameplayRole: 'Holding recall lets you steer your thrown boomerang mid-flight with psychic control.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Telekinesis_Boomerang',
  },
  {
    id: 'bamboozled',
    name: 'Bamboozled',
    category: 'powerup',
    emoji: '😵',
    color: '#a855f7',
    accent: '#bef264',
    description: 'Chaotic dizzying lime-purple swirl anti-powerup book covered in hypnotic spirals.',
    gameplayRole: 'Debuff that temporarily inverts movement and aiming controls.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Bamboozled',
  },
  {
    id: 'extra_boomerang',
    name: 'Extra Boomerang',
    category: 'powerup',
    emoji: '🪃',
    color: '#84cc16',
    accent: '#ecfccb',
    description: 'Fresh spring-lime powerup book featuring twin crossed golden-edged boomerangs.',
    gameplayRole: 'Grants a second boomerang for rapid-fire slashes and dual throws.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Extra_Boomerang',
  },
  {
    id: 'decoy',
    name: 'Decoy',
    category: 'powerup',
    emoji: '🤖',
    color: '#14b8a6',
    accent: '#99f6e4',
    description: 'Teal-turquoise powerup book illustrating twin silhouette clones stepping apart.',
    gameplayRole: 'Spawns an autonomous clone decoy on dash to bait enemy throws.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Decoy',
  },
  {
    id: 'drill_boomerang',
    name: 'Drill Boomerang',
    category: 'powerup',
    emoji: '🔩',
    color: '#854d0e',
    accent: '#cbd5e1',
    description: 'Earthy bronze-brown powerup book emblazoned with a spiraling steel drill-bit boomerang.',
    gameplayRole: 'Street Food DLC: thrown boomerangs drill straight through solid walls and crates.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Drill_Boomerang',
  },
];

export const HAZARD_CATALOG: ReplicaAssetDef[] = [
  {
    id: 'water_pond',
    name: 'Deep Water / Pond',
    category: 'hazard',
    emoji: '🌊',
    color: '#5bc6d8',
    accent: '#e0f7fa',
    description: 'Crystal-clear pastel turquoise water basin with white shoreline foam ripples.',
    gameplayRole: 'Drowns players who fall in while allowing boomerangs to fly overhead.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Arenas',
  },
  {
    id: 'cliff_chasm',
    name: 'Cliff Void / Sky Drop',
    category: 'hazard',
    emoji: '⛰️',
    color: '#6b72b4',
    accent: '#dbeafe',
    description: 'Sheer stepped periwinkle-lavender cliff drop plunging into airy clouds or canyon fog.',
    gameplayRole: 'Lethal drop-off around island, mountain, and rooftop edges.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Arenas',
  },
  {
    id: 'floor_switch',
    name: 'Floor Switch',
    category: 'hazard',
    emoji: '🔘',
    color: '#f59e0b',
    accent: '#fef08a',
    description: 'Circular recessed stone socket housing a raised glowing coral-gold pressure button.',
    gameplayRole: 'Triggers linked moving walls, crushers, rafts, or turnstiles when pressed.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Arenas',
  },
  {
    id: 'moving_wall',
    name: 'Sliding Wall / Crusher',
    category: 'hazard',
    emoji: '🧱',
    color: '#8c96df',
    accent: '#f59e0b',
    description: 'Heavy beveled stone-and-brass block mounted on sunken metallic rail grooves with hazard chevrons.',
    gameplayRole: 'Slides along rails when switched or timed, blocking blades and crushing pinned players.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Arenas',
  },
  {
    id: 'teleportal',
    name: 'Teleportal',
    category: 'hazard',
    emoji: '🌀',
    color: '#8b5cf6',
    accent: '#38bdf8',
    description: 'Ornate circular stone portal ring framing a luminous swirling violet-cyan vortex.',
    gameplayRole: 'Instantly warps players and thrown boomerangs to its linked pair.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Arenas',
  },
  {
    id: 'falling_floor',
    name: 'Falling Floor Tile',
    category: 'hazard',
    emoji: '🟨',
    color: '#cbd5e1',
    accent: '#f97316',
    description: 'Cracked weathered stone slab inlaid with glowing amber warning seams before collapsing.',
    gameplayRole: 'Progressively shakes and falls into the water below, shrinking safe ground.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Arenas',
  },
  {
    id: 'moving_raft',
    name: 'Moving Raft / Platform',
    category: 'hazard',
    emoji: '🛶',
    color: '#c69c6d',
    accent: '#5bc6d8',
    description: 'Bound bamboo-and-timber floating raft lashed with hemp ropes gliding over turquoise water.',
    gameplayRole: 'Ferries players across water chasms automatically or on switch activation.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Arenas',
  },
  {
    id: 'rotating_sweeper',
    name: 'Rotating Whisk / Turnstile',
    category: 'hazard',
    emoji: '⚙️',
    color: '#78716c',
    accent: '#d97706',
    description: 'Central stone-and-iron axle hub extending long wooden/stone sweeping arms or gear cogs.',
    gameplayRole: 'Rotates continuously or when switched, sweeping players and deflecting boomerangs.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Arenas',
  },
  {
    id: 'pinball_bumper',
    name: 'Pinball Bumper',
    category: 'hazard',
    emoji: '🔴',
    color: '#f43f5e',
    accent: '#fde047',
    description: 'Rounded beveled stone-and-coral rebound pillar capped with painted bumper bands and grass crown.',
    gameplayRole: 'High-angle ricochet island pillar bouncing boomerangs into trick-shot angles.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Arenas',
  },
  {
    id: 'floor_trap',
    name: 'Jungle Floor Trap',
    category: 'hazard',
    emoji: '⚠️',
    color: '#64748b',
    accent: '#ef4444',
    description: 'Mossy carved stone grate inset into the jungle floor hiding spring-loaded metallic spikes.',
    gameplayRole: 'Just Desserts DLC: snaps shut or fires spikes eliminating players caught on top.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Just_Desserts_DLC',
  },
  {
    id: 'roller_crusher',
    name: 'Jungle Stone Roller',
    category: 'hazard',
    emoji: '🪵',
    color: '#78716c',
    accent: '#65a30d',
    description: 'Massive carved cylindrical mossy temple stone log rolling relentlessly down recessed channels.',
    gameplayRole: 'Just Desserts DLC: sweeps across lanes, shattering crates and flattening players.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Just_Desserts_DLC',
  },
  {
    id: 'manhole',
    name: 'City Tunnel Manhole',
    category: 'hazard',
    emoji: '🕳️',
    color: '#475569',
    accent: '#38bdf8',
    description: 'Round cast-iron European street manhole cover ringed with cobblestone curb and glowing rim.',
    gameplayRole: 'Street Food DLC: dive underground and pop out from another linked manhole.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Maps',
  },
  {
    id: 'streetcar_tram',
    name: 'City Streetcar / Tram',
    category: 'hazard',
    emoji: '🚋',
    color: '#facc15',
    accent: '#dc2626',
    description: 'Charming pastel-yellow and crimson vintage European streetcar gliding along curved steel rails.',
    gameplayRole: 'Street Food DLC: moving city tram providing cover or squashing players on the tracks.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Maps',
  },
  {
    id: 'charging_bullbread',
    name: 'Charging Bullbread',
    category: 'hazard',
    emoji: '🐂',
    color: '#d97706',
    accent: '#fef3c7',
    description: 'Comical oversized golden-crusted loaf-of-bread bull with curved croissant horns.',
    gameplayRole: 'Street Food DLC: charges around City Bullring smashing crates and players.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Maps',
  },
  {
    id: 'fire_trail',
    name: 'Fire Patch',
    category: 'hazard',
    emoji: '🔥',
    color: '#f97316',
    accent: '#fde047',
    description: 'Crackling stylized low-poly orange-and-yellow flame cluster dancing above scorched embers.',
    gameplayRole: 'Temporary burning ground hazard created by Fire Boomerang or burning bushes.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Fire_Boomerang',
  },
  {
    id: 'ice_patch',
    name: 'Ice Patch',
    category: 'hazard',
    emoji: '🧊',
    color: '#7dd3fc',
    accent: '#e0f2fe',
    description: 'Translucent pale-cyan crystalline ice puddle with glossy white frost facets.',
    gameplayRole: 'Temporary slippery frost hazard from Ice Boomerang that chills and freezes players.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Ice_Boomerang',
  },
];

export const PROP_CATALOG: ReplicaAssetDef[] = [
  {
    id: 'wooden_crate',
    name: 'Wooden Crate',
    category: 'prop',
    emoji: '📦',
    color: '#c68b4b',
    accent: '#e4b87e',
    description: 'Sturdy slatted warm-oak wooden cargo box with diagonal corner cross-braces.',
    gameplayRole: 'Breakable cover (blocks boomerangs & blasts; shatters on slash/throw; Disguise target).',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'pottery_vase',
    name: 'Ceramic Pottery',
    category: 'prop',
    emoji: '🏺',
    color: '#d97757',
    accent: '#f3d5b5',
    description: 'Rounded terracotta glazed ceramic urn with narrow flared lip and painted rim stripe.',
    gameplayRole: 'Breakable prop that shatters into curved ceramic shards; Disguise target.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'onsen_bucket',
    name: 'Onsen Bucket',
    category: 'prop',
    emoji: '🪣',
    color: '#d6a46c',
    accent: '#92400e',
    description: 'Small slatted cedarwood Japanese bathhouse bucket bound with two dark brass hoops.',
    gameplayRole: 'Breakable bathhouse bucket found on Onsen and Pools; Disguise target.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'onsen_stool',
    name: 'Onsen Stool',
    category: 'prop',
    emoji: '🪑',
    color: '#deb887',
    accent: '#a67c52',
    description: 'Low four-legged slatted hinoki-wood bathhouse bench/stool.',
    gameplayRole: 'Solid cover prop on Onsen and bathhouse arenas; Disguise target.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'bamboo_stalk',
    name: 'Bamboo Stalk',
    category: 'prop',
    emoji: '🎋',
    color: '#65a30d',
    accent: '#bef264',
    description: 'Tall slender segmented lime-green bamboo culm with node rings and airy side leaf blades.',
    gameplayRole: 'Indestructible solid cover deflecting boomerangs (49 stalks on Bamboo Grove).',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'stone_lantern',
    name: 'Stone Lantern (Toro)',
    category: 'prop',
    emoji: '🏮',
    color: '#94a3b8',
    accent: '#fbbf24',
    description: 'Carved moss-dusted Japanese stone pagoda lantern with glowing amber firebox and curved roof.',
    gameplayRole: 'Solid indestructible decorative cover on Temple, Rooms, and Onsen.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'hex_plant',
    name: 'Hex-Plant Bush',
    category: 'prop',
    emoji: '🌿',
    color: '#4ade80',
    accent: '#bbf7d0',
    description: 'Clustered low-poly faceted emerald-green foliage bush that hides crouched players.',
    gameplayRole: 'Stealth terrain cover; ignites with Fire Boomerang and shatters with Ice.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'banner_flag',
    name: 'Festival Banner / Bunting',
    category: 'prop',
    emoji: '🎏',
    color: '#f43f5e',
    accent: '#facc15',
    description: 'Tall wooden pole flying colorful triangular and vertical cloth festival banners.',
    gameplayRole: 'Permeable decorative landmark and Disguise target.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'gong',
    name: 'Temple Gong',
    category: 'prop',
    emoji: '🔔',
    color: '#eab308',
    accent: '#991b1b',
    description: 'Ornate circular hammered-bronze gong suspended by crimson cords inside a lacquered frame.',
    gameplayRole: 'Rare interactable prop (Clouds, Enclosed, Bamboo Grove) that chimes when struck.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'sakura_tree',
    name: 'Sakura Cherry Blossom Tree',
    category: 'prop',
    emoji: '🌸',
    color: '#f27999',
    accent: '#fbcfe8',
    description: 'Twisted bark tree crowned with fluffy layered pastel-pink blossom puffs and fallen petals.',
    gameplayRole: 'Perimeter and island visual landmark defining Temple, Cliffs, and Meadow aesthetics.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'autumn_birch',
    name: 'Autumn Coral Birch Tree',
    category: 'prop',
    emoji: '🍁',
    color: '#de604c',
    accent: '#f59e0b',
    description: 'Slender pale-bark birch tree topped with fiery coral-red and tangerine autumn leaf clusters.',
    gameplayRole: 'Signature tree of Red Forest, Red Cliffs, Forest, and Marketplace biomes.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'golden_tree',
    name: 'Golden Island Tree',
    category: 'prop',
    emoji: '🌳',
    color: '#e5a938',
    accent: '#fde047',
    description: 'Sunny pastel-gold and warm-amber low-poly canopy tree casting soft dappled shadows.',
    gameplayRole: 'Signature foliage landmark for Island and sunny meadow maps.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'lily_pad',
    name: 'Water Lily Pad',
    category: 'prop',
    emoji: '🪷',
    color: '#4ade80',
    accent: '#f472b6',
    description: 'Circular notched bright-green floating water lily pad topped with a tiny pink lotus bloom.',
    gameplayRole: 'Decorative terrain accent floating on ponds, bridges, and canal edges.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'wooden_bridge',
    name: 'Wooden Plank Bridge',
    category: 'prop',
    emoji: '🌉',
    color: '#c69c6d',
    accent: '#8c6239',
    description: 'Warm timber deck planks lashed to side beams spanning turquoise ponds and cliff gaps.',
    gameplayRole: 'Walkable choke-point connector linking islands and rooftops.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'stone_pillar',
    name: 'Carved Temple Pillar',
    category: 'prop',
    emoji: '🏛️',
    color: '#9aa3e8',
    accent: '#656eb8',
    description: 'Square fluted periwinkle-grey stone shrine column with stepped base and beveled capital.',
    gameplayRole: 'Solid ricochet obstacle and Disguise target in Temple and Jungle Ruins.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'rock_mesa',
    name: 'Beveled Rock Mesa',
    category: 'prop',
    emoji: '🪨',
    color: '#8c96df',
    accent: '#97e676',
    description: 'Stepped periwinkle-slate rock outcrop topped with a lush rounded mint-green grass cap.',
    gameplayRole: 'Signature Boomerang Fu solid terrain wall and bumper block.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'planter_box',
    name: 'Garden Planter Bed',
    category: 'prop',
    emoji: '🪴',
    color: '#94a3b8',
    accent: '#4ade80',
    description: 'Low stone-bordered rectangular planter filled with manicured soil, shrubs, and flowers.',
    gameplayRole: 'Solid waist-high courtyard cover on Temple Garden and City Park.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Objects',
  },
  {
    id: 'tiki_torch',
    name: 'Jungle Tiki Torch',
    category: 'prop',
    emoji: '🔥',
    color: '#92400e',
    accent: '#f97316',
    description: 'Carved bamboo-and-stone jungle torch topped with a flickering warm flame basket.',
    gameplayRole: 'Just Desserts DLC atmosphere prop and Disguise target across jungle ruins.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Just_Desserts_DLC',
  },
  {
    id: 'giant_teapot_statue',
    name: 'Giant Teapot Statue',
    category: 'prop',
    emoji: '🫖',
    color: '#78716c',
    accent: '#65a30d',
    description: 'Monumental moss-covered carved stone teapot shrine towering over the center of Jungle Shrine.',
    gameplayRole: 'Just Desserts DLC iconic indestructible centerpiece obstacle in Jungle Shrine.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Just_Desserts_DLC',
  },
  {
    id: 'cafe_parasol',
    name: 'Mediterranean Café Parasol',
    category: 'prop',
    emoji: '⛱️',
    color: '#ef4444',
    accent: '#f8fafc',
    description: 'Striped red-and-white octagonal café umbrella mounted on a wrought-iron stand.',
    gameplayRole: 'Street Food DLC prop providing visual cover and Disguise option on cafes & docks.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Maps',
  },
  {
    id: 'fruit_cart',
    name: 'Street Market Fruit Cart',
    category: 'prop',
    emoji: '🛒',
    color: '#b45309',
    accent: '#ef4444',
    description: 'Two-wheeled rustic wooden street vendor cart piled high with bright apples, oranges, and melons.',
    gameplayRole: 'Street Food DLC breakable street-market cover in City Marketplace and Castle.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Maps',
  },
  {
    id: 'park_bench',
    name: 'European Park Bench',
    category: 'prop',
    emoji: '🪑',
    color: '#a16207',
    accent: '#1e293b',
    description: 'Classic wooden-slat city bench with curved dark wrought-iron armrests.',
    gameplayRole: 'Street Food DLC solid low cover and Disguise target across City Park and Chateau.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Maps',
  },
  {
    id: 'city_bicycle',
    name: 'Parked City Bicycle',
    category: 'prop',
    emoji: '🚲',
    color: '#38bdf8',
    accent: '#facc15',
    description: 'Charming pastel-blue vintage European city bike with spoked wheels and woven wire basket.',
    gameplayRole: 'Street Food DLC street clutter and Disguise prop on City Docks and Park.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Maps',
  },
  {
    id: 'rooftop_aircon',
    name: 'Rooftop Aircon & Whirlybird',
    category: 'prop',
    emoji: '🌀',
    color: '#94a3b8',
    accent: '#475569',
    description: 'Boxy sheet-metal rooftop HVAC duct box paired with a spinning metallic whirlybird turbine vent.',
    gameplayRole: 'Street Food DLC solid rooftop obstacle across City Rooftop maps.',
    wikiUrl: 'https://boomerangfu.fandom.com/wiki/Maps',
  },
];

// ============================================================================
// ID NORMALIZATION & LOOKUP HELPERS
// ============================================================================

export function normalizePowerupId(kind: string): string {
  const k = (kind || '').toLowerCase().trim().replace(/[\s-]+/g, '_');
  const aliases: Record<string, string> = {
    explosive: 'explosive_boomerang',
    explosive_disc: 'explosive_boomerang',
    move_faster: 'caffeinated',
    speed: 'caffeinated',
    coffee: 'caffeinated',
    extra_disc: 'extra_boomerang',
    fire: 'fire_boomerang',
    fire_disc: 'fire_boomerang',
    ice: 'ice_boomerang',
    slime_disc: 'ice_boomerang',
    frost: 'ice_boomerang',
    multi: 'multi_boomerang',
    multi_disc: 'multi_boomerang',
    teleport: 'teleport_boomerang',
    teleport_disc: 'teleport_boomerang',
    drill: 'drill_boomerang',
    drill_disc: 'drill_boomerang',
    telekinesis_boomerang: 'telekinesis',
    controlled_disc: 'telekinesis',
    reverse_inputs: 'bamboozled',
    shrinking_bounds: 'battle_royale',
    dash_walls: 'dash_through_walls',
  };
  return aliases[k] ?? k;
}

export function normalizeHazardId(kind: string): string {
  const k = (kind || '').toLowerCase().trim().replace(/[\s-]+/g, '_');
  const aliases: Record<string, string> = {
    water: 'water_pond',
    pond: 'water_pond',
    cliff: 'cliff_chasm',
    pit: 'cliff_chasm',
    chasm: 'cliff_chasm',
    switch: 'floor_switch',
    button: 'floor_switch',
    sliding_wall: 'moving_wall',
    crusher: 'moving_wall',
    portal: 'teleportal',
    crumbling_tile: 'falling_floor',
    falling: 'falling_floor',
    raft: 'moving_raft',
    turnstile: 'rotating_sweeper',
    whisk: 'rotating_sweeper',
    cog: 'rotating_sweeper',
    bumper: 'pinball_bumper',
    trap: 'floor_trap',
    spikes: 'floor_trap',
    roller: 'roller_crusher',
    stone_roller: 'roller_crusher',
    tunnel: 'manhole',
    streetcar: 'streetcar_tram',
    tram: 'streetcar_tram',
    bullbread: 'charging_bullbread',
    bull: 'charging_bullbread',
    fire: 'fire_trail',
    fire_patch: 'fire_trail',
    ice: 'ice_patch',
    frost: 'ice_patch',
  };
  return aliases[k] ?? k;
}

export function normalizePropId(kind: string): string {
  const k = (kind || '').toLowerCase().trim().replace(/[\s-]+/g, '_');
  const aliases: Record<string, string> = {
    crate: 'wooden_crate',
    box: 'wooden_crate',
    pot: 'pottery_vase',
    vase: 'pottery_vase',
    urn: 'pottery_vase',
    pottery: 'pottery_vase',
    bucket: 'onsen_bucket',
    stool: 'onsen_stool',
    bamboo: 'bamboo_stalk',
    lantern: 'stone_lantern',
    toro: 'stone_lantern',
    bush: 'hex_plant',
    shrub: 'hex_plant',
    hedge: 'hex_plant',
    flag_pole: 'banner_flag',
    banner: 'banner_flag',
    bunting: 'banner_flag',
    pole: 'banner_flag',
    temple_gong: 'gong',
    tree_sakura: 'sakura_tree',
    cherry_blossom: 'sakura_tree',
    tree_autumn: 'autumn_birch',
    tree_birch: 'autumn_birch',
    birch: 'autumn_birch',
    tree_yellow: 'golden_tree',
    tree_gold: 'golden_tree',
    lotus: 'lily_pad',
    bridge: 'wooden_bridge',
    pillar: 'stone_pillar',
    column: 'stone_pillar',
    mesa: 'rock_mesa',
    rock: 'rock_mesa',
    garden_bed: 'planter_box',
    planter: 'planter_box',
    torch: 'tiki_torch',
    teapot_statue: 'giant_teapot_statue',
    statue: 'giant_teapot_statue',
    teapot: 'giant_teapot_statue',
    parasol: 'cafe_parasol',
    umbrella: 'cafe_parasol',
    cart: 'fruit_cart',
    market_cart: 'fruit_cart',
    bench: 'park_bench',
    bicycle: 'city_bicycle',
    bike: 'city_bicycle',
    aircon: 'rooftop_aircon',
    hvac: 'rooftop_aircon',
    whirlybird: 'rooftop_aircon',
  };
  return aliases[k] ?? k;
}

export function getPowerupAssetDef(kind: string): ReplicaAssetDef | undefined {
  const norm = normalizePowerupId(kind);
  return POWERUP_CATALOG.find((p) => p.id === norm);
}

export function getHazardAssetDef(kind: string): ReplicaAssetDef | undefined {
  const norm = normalizeHazardId(kind);
  return HAZARD_CATALOG.find((h) => h.id === norm);
}

export function getPropAssetDef(kind: string): ReplicaAssetDef | undefined {
  const norm = normalizePropId(kind);
  return PROP_CATALOG.find((p) => p.id === norm);
}

// ============================================================================
// SHARED PROCEDURAL GEOMETRY HELPERS
// ============================================================================

function hash1d(n: number): number {
  const s = Math.sin(n * 127.1 + 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function makeMat(
  color: number | string,
  opts?: {
    roughness?: number;
    metalness?: number;
    emissive?: number | string;
    emissiveIntensity?: number;
    flatShading?: boolean;
    transparent?: boolean;
    opacity?: number;
    side?: THREE.Side;
  },
): THREE.MeshStandardMaterial {
  const params: THREE.MeshStandardMaterialParameters = {
    color: new THREE.Color(color),
    roughness: opts?.roughness ?? 0.52,
    metalness: opts?.metalness ?? 0.05,
    flatShading: opts?.flatShading ?? false,
    transparent: opts?.transparent ?? false,
    opacity: opts?.opacity ?? 1,
    side: opts?.side ?? THREE.FrontSide,
  };
  if (opts?.emissive !== undefined) {
    params.emissive = new THREE.Color(opts.emissive);
    params.emissiveIntensity = opts?.emissiveIntensity ?? 0.25;
  }
  return new THREE.MeshStandardMaterial(params);
}

function createMiniBoomerang(color: number | string, scale = 0.32): THREE.Mesh {
  const shape = new THREE.Shape();
  shape.moveTo(-0.44, -0.15);
  shape.quadraticCurveTo(0.14, -0.4, 0.46, 0.22);
  shape.quadraticCurveTo(0.08, -0.02, -0.44, -0.15);
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 0.08,
    bevelEnabled: true,
    bevelThickness: 0.02,
    bevelSize: 0.02,
    bevelSegments: 2,
  });
  geo.center();
  const mesh = new THREE.Mesh(
    geo,
    makeMat(color, { roughness: 0.25, metalness: 0.18, emissive: color, emissiveIntensity: 0.22 }),
  );
  mesh.scale.setScalar(scale);
  mesh.castShadow = true;
  return mesh;
}

function addCuteBookEyes(parent: THREE.Object3D, x: number, y: number, spreadZ: number, scale = 0.55): void {
  const eyeMat = makeMat(0x111827, { roughness: 0.12 });
  const glintMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const eyeGeo = new THREE.SphereGeometry(0.1 * scale, 10, 8);
  const glintGeo = new THREE.SphereGeometry(0.034 * scale, 6, 6);
  for (const side of [-1, 1]) {
    const eye = new THREE.Mesh(eyeGeo, eyeMat);
    eye.position.set(x, y, side * spreadZ);
    parent.add(eye);
    const glint = new THREE.Mesh(glintGeo, glintMat);
    glint.position.set(x + 0.075 * scale, y + 0.04 * scale, side * (spreadZ - 0.02 * scale));
    parent.add(glint);
  }
  const smile = new THREE.Mesh(new THREE.CapsuleGeometry(0.03 * scale, 0.07 * scale, 4, 8), eyeMat);
  smile.rotation.x = Math.PI / 2;
  smile.position.set(x + 0.02 * scale, y - 0.1 * scale, 0);
  parent.add(smile);
}

// ============================================================================
// 1. POWER-UP 3D REPLICAS (ALL 15 WIKI POWER-UPS)
// ============================================================================

function buildPowerupEmblem(id: string, primaryHex: string, accentHex: string): THREE.Group {
  const em = new THREE.Group();
  const primaryMat = makeMat(primaryHex, { roughness: 0.3, emissive: primaryHex, emissiveIntensity: 0.28 });
  const accentMat = makeMat(accentHex, { roughness: 0.26, emissive: accentHex, emissiveIntensity: 0.35 });
  const whiteMat = makeMat(0xffffff, { roughness: 0.28 });
  const darkMat = makeMat(0x1e293b, { roughness: 0.35 });

  switch (id) {
    case 'caffeinated': {
      // Steaming ceramic coffee mug + golden lightning bolts
      const cup = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.11, 0.22, 14), whiteMat);
      cup.position.y = 0.02;
      em.add(cup);
      const handle = new THREE.Mesh(new THREE.TorusGeometry(0.075, 0.022, 8, 12, Math.PI * 1.2), whiteMat);
      handle.position.set(0, 0.02, 0.12);
      handle.rotation.y = Math.PI / 2;
      em.add(handle);
      const brew = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.12, 0.03, 14), makeMat(0x5c3a21, { roughness: 0.2 }));
      brew.position.y = 0.12;
      em.add(brew);
      for (const s of [-1, 1]) {
        const spark = new THREE.Mesh(new THREE.OctahedronGeometry(0.055, 0), accentMat);
        spark.scale.set(0.5, 1.5, 0.5);
        spark.position.set(0, 0.23, s * 0.065);
        spark.rotation.x = s * 0.35;
        em.add(spark);
      }
      break;
    }

    case 'dash_through_walls': {
      // Mini brick wall slab + glowing phasing ghost arrow piercing through it
      const brickMat = makeMat(0xb45309, { roughness: 0.65 });
      const mortarMat = makeMat(0xfde68a, { roughness: 0.7 });
      const wallSlab = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.24, 0.26), mortarMat);
      em.add(wallSlab);
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 2; c++) {
          const brick = new THREE.Mesh(new THREE.BoxGeometry(0.095, 0.06, 0.105), brickMat);
          brick.position.set(0, -0.075 + r * 0.075, -0.06 + c * 0.12 + (r % 2 === 0 ? -0.01 : 0.01));
          em.add(brick);
        }
      }
      const phaseArrow = new THREE.Mesh(
        new THREE.ConeGeometry(0.075, 0.22, 8),
        makeMat(0xfef08a, { transparent: true, opacity: 0.85, emissive: 0xf59e0b, emissiveIntensity: 0.45 }),
      );
      phaseArrow.rotation.z = -Math.PI / 2;
      phaseArrow.position.set(0.08, 0.02, 0);
      em.add(phaseArrow);
      break;
    }

    case 'teleport_boomerang': {
      // Swirling violet-magenta portal torus + boomerang emerging from center
      const portal = new THREE.Mesh(new THREE.TorusGeometry(0.15, 0.038, 10, 20), accentMat);
      portal.rotation.y = Math.PI / 2;
      em.add(portal);
      const inner = new THREE.Mesh(
        new THREE.CircleGeometry(0.12, 16),
        makeMat(0xd8b4fe, { transparent: true, opacity: 0.75, emissive: 0x9333ea, emissiveIntensity: 0.6, side: THREE.DoubleSide }),
      );
      inner.rotation.y = Math.PI / 2;
      em.add(inner);
      const rang = createMiniBoomerang(0xfef08a, 0.26);
      rang.position.set(0.06, 0.04, 0);
      rang.rotation.set(0.2, 0.5, 0.4);
      em.add(rang);
      break;
    }

    case 'explosive_boomerang': {
      // Classic cartoon round bomb with brass fuse collar & glowing yellow spark star
      const bomb = new THREE.Mesh(new THREE.SphereGeometry(0.145, 16, 12), darkMat);
      bomb.position.y = -0.02;
      em.add(bomb);
      const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.065, 0.06, 10), makeMat(0x94a3b8, { metalness: 0.5 }));
      collar.position.y = 0.13;
      em.add(collar);
      const fuse = new THREE.Mesh(new THREE.TorusGeometry(0.06, 0.016, 6, 10, Math.PI * 0.75), makeMat(0xfef3c7));
      fuse.position.set(0, 0.16, 0.04);
      em.add(fuse);
      const spark = new THREE.Mesh(new THREE.OctahedronGeometry(0.075, 0), accentMat);
      spark.position.set(0, 0.21, 0.09);
      em.add(spark);
      break;
    }

    case 'multi_boomerang': {
      // Radial fan of 5 miniature golden boomerangs!
      for (let i = 0; i < 5; i++) {
        const a = -0.8 + (i / 4) * 1.6;
        const rang = createMiniBoomerang(i % 2 === 0 ? 0xfef08a : 0xfacc15, 0.2);
        rang.position.set(0.02, Math.cos(a) * 0.11, Math.sin(a) * 0.15);
        rang.rotation.set(a, Math.PI / 2, 0);
        em.add(rang);
      }
      break;
    }

    case 'fire_boomerang': {
      // Layered stylized flickering flame tongues
      const outer = new THREE.Mesh(new THREE.ConeGeometry(0.14, 0.32, 7), primaryMat);
      outer.position.y = 0.05;
      em.add(outer);
      const mid = new THREE.Mesh(new THREE.ConeGeometry(0.095, 0.24, 6), makeMat(0xef4444, { emissive: 0xef4444, emissiveIntensity: 0.4 }));
      mid.position.set(0.03, 0.03, 0.04);
      mid.rotation.x = 0.2;
      em.add(mid);
      const core = new THREE.Mesh(new THREE.ConeGeometry(0.065, 0.18, 6), accentMat);
      core.position.set(0.04, 0.01, -0.02);
      em.add(core);
      break;
    }

    case 'ice_boomerang': {
      // 6-pointed crystalline snowflake prism!
      const crystalMat = makeMat(0xe0f2fe, { roughness: 0.12, metalness: 0.2, emissive: 0x38bdf8, emissiveIntensity: 0.45 });
      for (let i = 0; i < 3; i++) {
        const bar = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.32, 0.04), crystalMat);
        bar.rotation.x = (i * Math.PI) / 3;
        em.add(bar);
      }
      const gem = new THREE.Mesh(new THREE.OctahedronGeometry(0.085, 0), crystalMat);
      em.add(gem);
      break;
    }

    case 'disguise': {
      // Groucho-style disguise eyeglasses + cute leafy camo crest!
      const rimMat = darkMat;
      for (const side of [-1, 1]) {
        const lens = new THREE.Mesh(new THREE.TorusGeometry(0.065, 0.018, 8, 14), rimMat);
        lens.rotation.y = Math.PI / 2;
        lens.position.set(0.03, 0.04, side * 0.085);
        em.add(lens);
      }
      const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.022, 0.06), rimMat);
      bridge.position.set(0.03, 0.05, 0);
      em.add(bridge);
      const stache = new THREE.Mesh(new THREE.CapsuleGeometry(0.028, 0.12, 4, 8), makeMat(0x365314));
      stache.rotation.x = Math.PI / 2;
      stache.position.set(0.04, -0.055, 0);
      em.add(stache);
      const leaf = new THREE.Mesh(new THREE.ConeGeometry(0.07, 0.14, 5), accentMat);
      leaf.position.set(0.02, 0.16, 0);
      em.add(leaf);
      break;
    }

    case 'shield': {
      // Sculpted heraldic shield + glossy translucent mini bubble halo
      const shieldShape = new THREE.Shape();
      shieldShape.moveTo(0, 0.18);
      shieldShape.lineTo(0.14, 0.12);
      shieldShape.lineTo(0.12, -0.04);
      shieldShape.quadraticCurveTo(0.07, -0.15, 0, -0.19);
      shieldShape.quadraticCurveTo(-0.07, -0.15, -0.12, -0.04);
      shieldShape.lineTo(-0.14, 0.12);
      shieldShape.closePath();
      const sGeo = new THREE.ExtrudeGeometry(shieldShape, { depth: 0.05, bevelEnabled: true, bevelThickness: 0.015, bevelSize: 0.015, bevelSegments: 2 });
      sGeo.center();
      sGeo.rotateY(Math.PI / 2);
      const crest = new THREE.Mesh(sGeo, accentMat);
      em.add(crest);
      const bubble = new THREE.Mesh(
        new THREE.SphereGeometry(0.19, 14, 12),
        makeMat(0x7dd3fc, { transparent: true, opacity: 0.28, roughness: 0.08, emissive: 0x38bdf8, emissiveIntensity: 0.35 }),
      );
      em.add(bubble);
      break;
    }

    case 'battle_royale': {
      // Shrinking crimson arena ring + 4 inward-pointing arrows
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.14, 0.026, 8, 20), accentMat);
      ring.rotation.y = Math.PI / 2;
      em.add(ring);
      for (let i = 0; i < 4; i++) {
        const a = (i * Math.PI) / 2;
        const arrow = new THREE.Mesh(new THREE.ConeGeometry(0.045, 0.1, 6), whiteMat);
        arrow.position.set(0.02, Math.sin(a) * 0.13, Math.cos(a) * 0.13);
        arrow.rotation.x = -a + Math.PI / 2;
        em.add(arrow);
      }
      break;
    }

    case 'telekinesis': {
      // Concentric floating psychic wave rings + levitating boomerang
      for (let i = 0; i < 2; i++) {
        const r = new THREE.Mesh(new THREE.TorusGeometry(0.1 + i * 0.065, 0.018, 8, 18), accentMat);
        r.rotation.y = Math.PI / 2;
        r.rotation.x = i * 0.4;
        em.add(r);
      }
      const rang = createMiniBoomerang(0xffffff, 0.24);
      rang.rotation.set(0.3, Math.PI / 2, 0.2);
      em.add(rang);
      break;
    }

    case 'bamboozled': {
      // Hypnotic lime-and-purple spiral vortex rings + dizzy cross arrows
      const spiral1 = new THREE.Mesh(new THREE.TorusGeometry(0.14, 0.025, 8, 18), accentMat);
      spiral1.rotation.y = Math.PI / 2;
      em.add(spiral1);
      const spiral2 = new THREE.Mesh(new THREE.TorusGeometry(0.075, 0.024, 8, 14), primaryMat);
      spiral2.rotation.y = Math.PI / 2;
      spiral2.position.x = 0.025;
      em.add(spiral2);
      const dot = new THREE.Mesh(new THREE.SphereGeometry(0.035, 8, 8), whiteMat);
      dot.position.x = 0.04;
      em.add(dot);
      break;
    }

    case 'extra_boomerang': {
      // Twin crossed golden-lime boomerangs!
      for (const side of [-1, 1]) {
        const rang = createMiniBoomerang(side > 0 ? 0xfef08a : 0xa3e635, 0.27);
        rang.position.set(0.02 + side * 0.015, 0, side * 0.04);
        rang.rotation.set(side * 0.55, Math.PI / 2, side * 0.35);
        em.add(rang);
      }
      break;
    }

    case 'decoy': {
      // Twin mini silhouette figurines stepping apart
      for (const side of [-1, 1]) {
        const clone = new THREE.Group();
        clone.position.set(side > 0 ? 0.03 : -0.01, -0.02, side * 0.085);
        const body = new THREE.Mesh(
          new THREE.CapsuleGeometry(0.055, 0.09, 6, 8),
          side > 0 ? whiteMat : makeMat(0x5eead4, { transparent: true, opacity: 0.72, emissive: 0x14b8a6, emissiveIntensity: 0.4 }),
        );
        clone.add(body);
        em.add(clone);
      }
      break;
    }

    case 'drill_boomerang': {
      // Spiraling metallic steel drill-bit cone with helix rings!
      const steelMat = makeMat(0xcbd5e1, { roughness: 0.22, metalness: 0.65 });
      const cone = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.32, 12), steelMat);
      cone.rotation.z = -Math.PI / 2;
      cone.position.x = 0.04;
      em.add(cone);
      for (let i = 0; i < 3; i++) {
        const thread = new THREE.Mesh(new THREE.TorusGeometry(0.09 - i * 0.022, 0.016, 6, 12), accentMat);
        thread.rotation.y = Math.PI / 2;
        thread.rotation.x = 0.28;
        thread.position.x = -0.04 + i * 0.075;
        em.add(thread);
      }
      break;
    }

    default: {
      const star = new THREE.Mesh(new THREE.OctahedronGeometry(0.14, 0), accentMat);
      em.add(star);
      break;
    }
  }

  return em;
}

export function createReplicaPowerupMesh(kind: string): THREE.Group {
  const norm = normalizePowerupId(kind);
  const def = getPowerupAssetDef(norm) ?? {
    id: norm,
    name: kind,
    category: 'powerup' as const,
    emoji: '★',
    color: '#38bdf8',
    accent: '#e0f2fe',
    description: kind,
  };

  const primaryCol = new THREE.Color(def.color);
  const accentCol = new THREE.Color(def.accent ?? '#fef08a');
  const g = new THREE.Group();

  // Soft glowing aura halo
  const glowSphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.72, 18, 14),
    new THREE.MeshBasicMaterial({
      color: accentCol,
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
    }),
  );
  glowSphere.scale.set(0.92, 1.24, 0.92);
  glowSphere.position.y = 0.86;
  g.add(glowSphere);

  // Crisp glowing floor ring sitting right on y=0
  const floorRing = new THREE.Mesh(
    new THREE.RingGeometry(0.36, 0.62, 28),
    new THREE.MeshBasicMaterial({
      color: primaryCol,
      transparent: true,
      opacity: 0.68,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  floorRing.rotation.x = -Math.PI / 2;
  floorRing.position.y = 0.03;
  g.add(floorRing);

  // Upright floating spellbook!
  const book = new THREE.Group();
  book.position.y = 0.86;

  // Hardcover casing in power-up's signature palette
  const coverMat = makeMat(def.color, {
    roughness: 0.26,
    metalness: 0.1,
    emissive: def.color,
    emissiveIntensity: 0.24,
  });
  const spineMat = makeMat(primaryCol.clone().multiplyScalar(0.72).getHex(), { roughness: 0.34 });
  const pagesMat = makeMat(0xfffbeb, { roughness: 0.45, emissive: 0xffffff, emissiveIntensity: 0.14 });
  const goldMat = makeMat(0xfacc15, { roughness: 0.25, metalness: 0.45 });

  // Front & back covers
  const frontCover = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.88, 0.66), coverMat);
  frontCover.position.x = 0.11;
  frontCover.castShadow = true;
  book.add(frontCover);

  const backCover = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.88, 0.66), coverMat);
  backCover.position.x = -0.11;
  backCover.castShadow = true;
  book.add(backCover);

  // Rounded spine along -Z edge
  const spine = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.88, 12), spineMat);
  spine.position.set(0, 0, -0.31);
  spine.castShadow = true;
  book.add(spine);

  // Thick crisp cream pages block
  const pages = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.8, 0.6), pagesMat);
  pages.position.set(0, 0, 0.02);
  book.add(pages);

  // Golden corner trim accents on front cover
  for (const sy of [-0.39, 0.39]) {
    const corner = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.1, 0.1), goldMat);
    corner.position.set(0.115, sy, 0.28);
    book.add(corner);
  }

  // Colored bookmark ribbon sticking out the top
  const bookmark = new THREE.Mesh(
    new THREE.BoxGeometry(0.07, 0.22, 0.12),
    makeMat(def.accent ?? '#fef08a', { emissive: def.accent ?? '#fef08a', emissiveIntensity: 0.42 }),
  );
  bookmark.position.set(0.02, 0.5, 0.06);
  book.add(bookmark);

  // Cute tiny Boomerang Fu eyes on the back/side cover!
  addCuteBookEyes(book, -0.145, -0.02, 0.14, 0.55);

  // Bespoke 3D power-up emblem mounted on the front cover (+X)
  const emblemFront = buildPowerupEmblem(norm, def.color, def.accent ?? '#fef08a');
  emblemFront.position.set(0.22, 0.02, 0.02);
  book.add(emblemFront);

  // Matching miniature hovering crest topper above the book so it's readable from top-down camera too!
  const emblemTop = buildPowerupEmblem(norm, def.color, def.accent ?? '#fef08a');
  emblemTop.scale.setScalar(0.85);
  emblemTop.position.set(0, 0.72, 0);
  book.add(emblemTop);

  g.add(book);
  g.userData.book = book;
  g.userData.glow = glowSphere;
  g.userData.emblem = emblemTop;
  return g;
}

// ============================================================================
// 2. HAZARD & INTERACTIVE OBSTACLE 3D REPLICAS (ALL 16 WIKI HAZARDS)
// ============================================================================

export function createReplicaHazardMesh(kind: string, options?: HazardMeshOptions): THREE.Group {
  const norm = normalizeHazardId(kind);
  const scale = options?.scale ?? 1.0;
  const w = options?.width ?? 2.0;
  const d = options?.depth ?? 2.0;
  const r = options?.radius ?? Math.min(w, d) * 0.5;
  const g = new THREE.Group();

  switch (norm) {
    case 'water_pond': {
      // Crystal turquoise pond basin + recessed sandy floor + foam shoreline + ripples
      const basin = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 1.08, r * 1.12, 0.14, 24),
        makeMat(0x8c96df, { roughness: 0.7 }),
      );
      basin.position.y = 0.07;
      basin.receiveShadow = true;
      g.add(basin);

      const water = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.98, r * 0.98, 0.16, 24),
        makeMat(0x5bc6d8, { roughness: 0.14, metalness: 0.14, emissive: 0x45acc2, emissiveIntensity: 0.25 }),
      );
      water.position.y = 0.085;
      g.add(water);
      g.userData.waterMesh = water;

      const foam = new THREE.Mesh(
        new THREE.TorusGeometry(r * 0.96, 0.045, 8, 28),
        new THREE.MeshBasicMaterial({ color: 0xf0fdfa }),
      );
      foam.rotation.x = Math.PI / 2;
      foam.position.y = 0.17;
      g.add(foam);

      const ripple = new THREE.Mesh(
        new THREE.RingGeometry(r * 0.32, r * 0.4, 20),
        new THREE.MeshBasicMaterial({ color: 0xe0f7fa, transparent: true, opacity: 0.7, side: THREE.DoubleSide }),
      );
      ripple.rotation.x = -Math.PI / 2;
      ripple.position.set(r * 0.15, 0.175, -r * 0.1);
      g.add(ripple);
      break;
    }

    case 'cliff_chasm': {
      // Stepped lavender-periwinkle cliff overhang plunging into fluffy sky clouds
      const cliffTop = new THREE.Mesh(
        new THREE.BoxGeometry(w * 0.9, 0.22, d * 0.52),
        makeMat(0x97e676, { roughness: 0.72 }),
      );
      cliffTop.position.set(0, 0.76, -d * 0.24);
      cliffTop.castShadow = true;
      g.add(cliffTop);

      const cliffRock = new THREE.Mesh(
        new THREE.BoxGeometry(w * 0.96, 0.68, d * 0.56),
        makeMat(0x6b72b4, { roughness: 0.75 }),
      );
      cliffRock.position.set(0, 0.34, -d * 0.24);
      cliffRock.castShadow = true;
      g.add(cliffRock);

      const abyss = new THREE.Mesh(
        new THREE.BoxGeometry(w * 0.96, 0.12, d * 0.44),
        makeMat(0x3b486b, { roughness: 0.9 }),
      );
      abyss.position.set(0, 0.06, d * 0.28);
      g.add(abyss);

      // Soft rising clouds inside the drop
      const cloudMat = makeMat(0xe0f2fe, { roughness: 0.9, flatShading: true });
      for (let i = 0; i < 4; i++) {
        const puff = new THREE.Mesh(new THREE.IcosahedronGeometry(0.24 + (i % 2) * 0.08, 1), cloudMat);
        puff.position.set(-w * 0.28 + i * (w * 0.19), 0.2 + (i % 2) * 0.08, d * 0.24);
        g.add(puff);
      }
      break;
    }

    case 'floor_switch': {
      // Recessed octagonal stone socket + glowing coral-gold pressure button + directional arrows
      const socket = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.88, r * 0.96, 0.16, 8),
        makeMat(0x94a3b8, { roughness: 0.58 }),
      );
      socket.position.y = 0.08;
      socket.receiveShadow = true;
      g.add(socket);

      const collar = new THREE.Mesh(
        new THREE.TorusGeometry(r * 0.64, 0.07, 8, 16),
        makeMat(0x475569, { roughness: 0.4, metalness: 0.3 }),
      );
      collar.rotation.x = Math.PI / 2;
      collar.position.y = 0.17;
      g.add(collar);

      const button = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.54, r * 0.58, 0.22, 16),
        makeMat(0xf59e0b, { roughness: 0.28, emissive: 0xf59e0b, emissiveIntensity: 0.35 }),
      );
      button.position.y = 0.24;
      button.castShadow = true;
      g.add(button);

      const glowCap = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.34, r * 0.34, 0.04, 14),
        makeMat(0xfef08a, { emissive: 0xfef08a, emissiveIntensity: 0.5 }),
      );
      glowCap.position.y = 0.36;
      g.add(glowCap);

      // 4 directional indicator chevrons around the rim
      const arrowMat = makeMat(0xfef08a, { emissive: 0xf59e0b, emissiveIntensity: 0.2 });
      for (let i = 0; i < 4; i++) {
        const a = (i * Math.PI) / 2;
        const chev = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.18, 4), arrowMat);
        chev.position.set(Math.cos(a) * r * 0.78, 0.19, Math.sin(a) * r * 0.78);
        chev.rotation.z = -Math.PI / 2;
        chev.rotation.y = -a;
        g.add(chev);
      }
      break;
    }

    case 'moving_wall': {
      // Sunken metallic rail track + beveled stone-and-brass crusher block + chevron stripes
      const railMat = makeMat(0x475569, { roughness: 0.35, metalness: 0.6 });
      for (const zOff of [-d * 0.32, d * 0.32]) {
        const rail = new THREE.Mesh(new THREE.BoxGeometry(w * 1.35, 0.08, 0.14), railMat);
        rail.position.set(0, 0.04, zOff);
        g.add(rail);
      }
      for (const xEnd of [-w * 0.66, w * 0.66]) {
        const stop = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.22, d * 0.8), railMat);
        stop.position.set(xEnd, 0.11, 0);
        g.add(stop);
      }

      const blockH = 1.28;
      const body = new THREE.Mesh(
        new THREE.BoxGeometry(w * 0.78, blockH, d * 0.84),
        makeMat(0x8c96df, { roughness: 0.55 }),
      );
      body.position.y = blockH * 0.5 + 0.08;
      body.castShadow = true;
      body.receiveShadow = true;
      g.add(body);

      const cap = new THREE.Mesh(
        new THREE.BoxGeometry(w * 0.82, 0.16, d * 0.88),
        makeMat(0x5f68b2, { roughness: 0.5 }),
      );
      cap.position.y = blockH + 0.08;
      cap.castShadow = true;
      g.add(cap);

      // Amber brass chevron caution stripes along base
      const stripeMat = makeMat(0xf59e0b, { roughness: 0.35, metalness: 0.3 });
      for (let i = -1; i <= 1; i++) {
        const bar = new THREE.Mesh(new THREE.BoxGeometry(w * 0.14, 0.18, d * 0.88), stripeMat);
        bar.position.set(i * w * 0.24, 0.26, 0);
        g.add(bar);
      }
      break;
    }

    case 'teleportal': {
      // Ornate carved stone portal pedestal + luminous swirling violet-cyan vortex!
      const pedestal = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.96, r * 1.06, 0.18, 24),
        makeMat(0x8c96df, { roughness: 0.62 }),
      );
      pedestal.position.y = 0.09;
      pedestal.receiveShadow = true;
      g.add(pedestal);

      // Carved rune stones around the outer ring
      const stoneMat = makeMat(0x656eb8, { roughness: 0.55 });
      for (let i = 0; i < 8; i++) {
        const a = (i / 8) * Math.PI * 2;
        const rune = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.16, 0.2), stoneMat);
        rune.position.set(Math.cos(a) * r * 0.86, 0.22, Math.sin(a) * r * 0.86);
        rune.rotation.y = -a;
        rune.castShadow = true;
        g.add(rune);
      }

      const outerVortex = new THREE.Mesh(
        new THREE.TorusGeometry(r * 0.68, 0.085, 10, 28),
        makeMat(0x8b5cf6, { emissive: 0x8b5cf6, emissiveIntensity: 0.55, roughness: 0.2 }),
      );
      outerVortex.rotation.x = Math.PI / 2;
      outerVortex.position.y = 0.24;
      g.add(outerVortex);

      const innerVortex = new THREE.Mesh(
        new THREE.TorusGeometry(r * 0.4, 0.06, 8, 24),
        makeMat(0x38bdf8, { emissive: 0x38bdf8, emissiveIntensity: 0.65, roughness: 0.15 }),
      );
      innerVortex.rotation.x = Math.PI / 2;
      innerVortex.position.y = 0.27;
      g.add(innerVortex);

      const core = new THREE.Mesh(
        new THREE.CircleGeometry(r * 0.64, 24),
        makeMat(0xf5d0fe, {
          emissive: 0xa855f7,
          emissiveIntensity: 0.65,
          transparent: true,
          opacity: 0.82,
          side: THREE.DoubleSide,
        }),
      );
      core.rotation.x = -Math.PI / 2;
      core.position.y = 0.22;
      g.add(core);

      // Floating warp energy motes
      const moteMat = makeMat(0xe0f2fe, { emissive: 0x38bdf8, emissiveIntensity: 0.8 });
      for (let i = 0; i < 5; i++) {
        const a = (i / 5) * Math.PI * 2;
        const mote = new THREE.Mesh(new THREE.OctahedronGeometry(0.08, 0), moteMat);
        mote.position.set(Math.cos(a) * r * 0.45, 0.46 + (i % 2) * 0.22, Math.sin(a) * r * 0.45);
        g.add(mote);
      }
      break;
    }

    case 'falling_floor': {
      // Cracked hexagonal stone slab split into tilting fragments with amber warning fissures!
      const glowBase = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.88, r * 0.88, 0.08, 6),
        makeMat(0xf97316, { emissive: 0xf97316, emissiveIntensity: 0.55 }),
      );
      glowBase.position.y = 0.1;
      g.add(glowBase);

      const slabMat = makeMat(0xcbd5e1, { roughness: 0.68, flatShading: true });
      const slabAlt = makeMat(0x94a3b8, { roughness: 0.72, flatShading: true });
      const pieces = [
        { x: -0.34, z: -0.28, rx: 0.08, rz: -0.06, sx: 0.86, sz: 0.82 },
        { x: 0.36, z: -0.26, rx: -0.06, rz: 0.09, sx: 0.82, sz: 0.85 },
        { x: -0.3, z: 0.34, rx: -0.09, rz: -0.05, sx: 0.84, sz: 0.78 },
        { x: 0.34, z: 0.32, rx: 0.07, rz: 0.08, sx: 0.8, sz: 0.82 },
      ];
      pieces.forEach((p, idx) => {
        const shard = new THREE.Mesh(
          new THREE.BoxGeometry(p.sx * r * 0.9, 0.24, p.sz * r * 0.9),
          idx % 2 === 0 ? slabMat : slabAlt,
        );
        shard.position.set(p.x * r, 0.2, p.z * r);
        shard.rotation.set(p.rx, idx * 0.08, p.rz);
        shard.castShadow = true;
        shard.receiveShadow = true;
        g.add(shard);
      });
      break;
    }

    case 'moving_raft': {
      // Bound bamboo-and-timber floating raft lashed with twin hemp ropes over a turquoise ripple
      const ripple = new THREE.Mesh(
        new THREE.RingGeometry(r * 0.92, r * 1.12, 24),
        new THREE.MeshBasicMaterial({ color: 0x5bc6d8, transparent: true, opacity: 0.6, side: THREE.DoubleSide }),
      );
      ripple.rotation.x = -Math.PI / 2;
      ripple.position.y = 0.03;
      g.add(ripple);

      const logCount = 5;
      const logR = (d * 0.92) / (logCount * 2);
      const woodLight = makeMat(0xc69c6d, { roughness: 0.7 });
      const woodDark = makeMat(0xa67c52, { roughness: 0.72 });
      for (let i = 0; i < logCount; i++) {
        const log = new THREE.Mesh(
          new THREE.CylinderGeometry(logR, logR, w * 0.96, 10),
          i % 2 === 0 ? woodLight : woodDark,
        );
        log.rotation.z = Math.PI / 2;
        log.position.set(0, logR + 0.04, -d * 0.46 + logR + i * logR * 2);
        log.castShadow = true;
        log.receiveShadow = true;
        g.add(log);
      }

      // Crossbeam cleats & hemp rope bindings
      const ropeMat = makeMat(0xfef3c7, { roughness: 0.85 });
      for (const xOff of [-w * 0.32, w * 0.32]) {
        const cleat = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.1, d * 0.94), makeMat(0x8c6239, { roughness: 0.72 }));
        cleat.position.set(xOff, logR * 2 + 0.04, 0);
        cleat.castShadow = true;
        g.add(cleat);

        const lash = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.06, d * 0.98), ropeMat);
        lash.position.set(xOff, logR * 2 + 0.09, 0);
        g.add(lash);
      }
      break;
    }

    case 'rotating_sweeper': {
      // Central stone-and-iron axle hub + 4 long timber-and-brass sweeping arms + gear teeth
      const hub = new THREE.Mesh(
        new THREE.CylinderGeometry(0.42, 0.48, 0.9, 14),
        makeMat(0x78716c, { roughness: 0.58 }),
      );
      hub.position.y = 0.45;
      hub.castShadow = true;
      g.add(hub);

      const brassCap = new THREE.Mesh(
        new THREE.CylinderGeometry(0.32, 0.36, 0.18, 12),
        makeMat(0xd97706, { roughness: 0.32, metalness: 0.45 }),
      );
      brassCap.position.y = 0.96;
      brassCap.castShadow = true;
      g.add(brassCap);

      const gearBase = new THREE.Mesh(
        new THREE.CylinderGeometry(0.68, 0.68, 0.14, 16),
        makeMat(0x57534e, { roughness: 0.5, metalness: 0.4 }),
      );
      gearBase.position.y = 0.07;
      g.add(gearBase);

      const armMat = makeMat(0xa67c52, { roughness: 0.62 });
      const tipMat = makeMat(0xd97706, { roughness: 0.35, metalness: 0.35 });
      const armLen = Math.max(w, d) * 0.55;
      for (let i = 0; i < 4; i++) {
        const a = (i * Math.PI) / 2;
        const arm = new THREE.Mesh(new THREE.BoxGeometry(armLen, 0.44, 0.24), armMat);
        arm.position.set(Math.cos(a) * (armLen * 0.5 + 0.22), 0.52, Math.sin(a) * (armLen * 0.5 + 0.22));
        arm.rotation.y = -a;
        arm.castShadow = true;
        g.add(arm);

        const tip = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.48, 0.28), tipMat);
        tip.position.set(Math.cos(a) * (armLen + 0.22), 0.52, Math.sin(a) * (armLen + 0.22));
        tip.rotation.y = -a;
        g.add(tip);
      }
      break;
    }

    case 'pinball_bumper': {
      // Rounded beveled periwinkle rebound pillar + coral/gold bumper rings + mint grass crown
      const base = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.86, r * 0.96, 1.18, 20),
        makeMat(0x8c96df, { roughness: 0.56 }),
      );
      base.position.y = 0.59;
      base.castShadow = true;
      base.receiveShadow = true;
      g.add(base);

      const coralBand = new THREE.Mesh(
        new THREE.TorusGeometry(r * 0.9, 0.12, 10, 24),
        makeMat(0xf43f5e, { roughness: 0.28, emissive: 0xf43f5e, emissiveIntensity: 0.22 }),
      );
      coralBand.rotation.x = Math.PI / 2;
      coralBand.position.y = 0.56;
      coralBand.castShadow = true;
      g.add(coralBand);

      const goldRing = new THREE.Mesh(
        new THREE.TorusGeometry(r * 0.87, 0.06, 8, 24),
        makeMat(0xfde047, { roughness: 0.26, emissive: 0xfde047, emissiveIntensity: 0.2 }),
      );
      goldRing.rotation.x = Math.PI / 2;
      goldRing.position.y = 0.88;
      g.add(goldRing);

      const grassCrown = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.72, r * 0.78, 0.16, 18),
        makeMat(0x97e676, { roughness: 0.72 }),
      );
      grassCrown.position.y = 1.24;
      grassCrown.receiveShadow = true;
      g.add(grassCrown);
      break;
    }

    case 'floor_trap': {
      // Mossy carved stone grate frame + dark pit recess + crimson-tipped metallic spikes!
      const frame = new THREE.Mesh(
        new THREE.BoxGeometry(w * 0.92, 0.16, d * 0.92),
        makeMat(0x64748b, { roughness: 0.68 }),
      );
      frame.position.y = 0.08;
      frame.receiveShadow = true;
      g.add(frame);

      const pit = new THREE.Mesh(
        new THREE.BoxGeometry(w * 0.72, 0.17, d * 0.72),
        makeMat(0x1e293b, { roughness: 0.9 }),
      );
      pit.position.y = 0.085;
      g.add(pit);

      // Moss tufts along edges
      const mossMat = makeMat(0x65a30d, { roughness: 0.75, flatShading: true });
      for (const sx of [-1, 1]) {
        const moss = new THREE.Mesh(new THREE.IcosahedronGeometry(0.14, 0), mossMat);
        moss.position.set(sx * w * 0.4, 0.18, -d * 0.36);
        g.add(moss);
      }

      // 3x3 array of gleaming metallic spikes with crimson tips
      const steelMat = makeMat(0xcbd5e1, { roughness: 0.25, metalness: 0.65 });
      const tipMat = makeMat(0xef4444, { roughness: 0.3, emissive: 0xef4444, emissiveIntensity: 0.25 });
      for (let ix = -1; ix <= 1; ix++) {
        for (let iz = -1; iz <= 1; iz++) {
          const sx = ix * w * 0.22;
          const sz = iz * d * 0.22;
          const spike = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.52, 6), steelMat);
          spike.position.set(sx, 0.36, sz);
          spike.castShadow = true;
          g.add(spike);

          const tip = new THREE.Mesh(new THREE.ConeGeometry(0.055, 0.18, 6), tipMat);
          tip.position.set(sx, 0.56, sz);
          g.add(tip);
        }
      }
      break;
    }

    case 'roller_crusher': {
      // Massive horizontal carved mossy temple stone roller in recessed channel grooves
      const trackMat = makeMat(0x57534e, { roughness: 0.8 });
      const channel = new THREE.Mesh(new THREE.BoxGeometry(w * 1.12, 0.08, d * 1.18), trackMat);
      channel.position.y = 0.04;
      g.add(channel);

      const rollerR = 0.54;
      const roller = new THREE.Mesh(
        new THREE.CylinderGeometry(rollerR, rollerR, w * 0.96, 16),
        makeMat(0x78716c, { roughness: 0.75, flatShading: true }),
      );
      roller.rotation.z = Math.PI / 2;
      roller.position.y = rollerR + 0.08;
      roller.castShadow = true;
      roller.receiveShadow = true;
      g.add(roller);

      // Carved stone band grooves + mossy accents
      const bandMat = makeMat(0xa8a29e, { roughness: 0.68 });
      for (const xOff of [-w * 0.3, 0, w * 0.3]) {
        const ring = new THREE.Mesh(new THREE.TorusGeometry(rollerR + 0.02, 0.05, 6, 16), bandMat);
        ring.rotation.y = Math.PI / 2;
        ring.position.set(xOff, rollerR + 0.08, 0);
        g.add(ring);
      }
      const mossMat = makeMat(0x65a30d, { roughness: 0.75, flatShading: true });
      for (let i = 0; i < 4; i++) {
        const patch = new THREE.Mesh(new THREE.IcosahedronGeometry(0.14, 0), mossMat);
        patch.position.set(-w * 0.32 + i * w * 0.21, rollerR * 2.02, (i % 2 === 0 ? 1 : -1) * 0.14);
        g.add(patch);
      }
      break;
    }

    case 'manhole': {
      // Cobblestone curb ring + cast-iron European manhole cover + glowing cyan tunnel rim
      const curb = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.98, r * 1.04, 0.12, 20),
        makeMat(0xd6c0a3, { roughness: 0.78 }),
      );
      curb.position.y = 0.06;
      curb.receiveShadow = true;
      g.add(curb);

      const glowRing = new THREE.Mesh(
        new THREE.TorusGeometry(r * 0.78, 0.045, 8, 24),
        makeMat(0x38bdf8, { emissive: 0x38bdf8, emissiveIntensity: 0.65 }),
      );
      glowRing.rotation.x = Math.PI / 2;
      glowRing.position.y = 0.14;
      g.add(glowRing);

      const lid = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.72, r * 0.74, 0.1, 20),
        makeMat(0x475569, { roughness: 0.42, metalness: 0.55 }),
      );
      lid.position.y = 0.14;
      lid.castShadow = true;
      g.add(lid);

      // Cast-iron crosshatch ribs on top of the lid
      const ribMat = makeMat(0x94a3b8, { roughness: 0.38, metalness: 0.6 });
      for (let i = -2; i <= 2; i++) {
        const rib = new THREE.Mesh(new THREE.BoxGeometry(r * 1.2, 0.03, 0.055), ribMat);
        rib.position.set(0, 0.2, i * r * 0.22);
        g.add(rib);
      }
      const centerRing = new THREE.Mesh(new THREE.TorusGeometry(r * 0.26, 0.03, 6, 16), ribMat);
      centerRing.rotation.x = Math.PI / 2;
      centerRing.position.y = 0.2;
      g.add(centerRing);
      break;
    }

    case 'streetcar_tram': {
      // Vintage pastel-yellow & crimson European streetcar on steel tram tracks!
      const railMat = makeMat(0x475569, { roughness: 0.35, metalness: 0.65 });
      for (const zOff of [-0.42, 0.42]) {
        const rail = new THREE.Mesh(new THREE.BoxGeometry(2.5, 0.05, 0.07), railMat);
        rail.position.set(0, 0.025, zOff);
        g.add(rail);
      }

      // Lower crimson chassis skirt
      const skirt = new THREE.Mesh(
        new THREE.BoxGeometry(1.96, 0.46, 1.02),
        makeMat(0xdc2626, { roughness: 0.38 }),
      );
      skirt.position.y = 0.42;
      skirt.castShadow = true;
      g.add(skirt);

      // Upper pastel-yellow cabin
      const cabin = new THREE.Mesh(
        new THREE.BoxGeometry(1.9, 0.58, 0.98),
        makeMat(0xfacc15, { roughness: 0.35 }),
      );
      cabin.position.y = 0.94;
      cabin.castShadow = true;
      g.add(cabin);

      // Panoramic sky-blue glass windows
      const glassMat = makeMat(0xbae6fd, { roughness: 0.12, metalness: 0.25, emissive: 0x38bdf8, emissiveIntensity: 0.12 });
      const sideGlass = new THREE.Mesh(new THREE.BoxGeometry(1.56, 0.34, 1.02), glassMat);
      sideGlass.position.y = 0.98;
      g.add(sideGlass);
      const frontGlass = new THREE.Mesh(new THREE.BoxGeometry(1.94, 0.34, 0.72), glassMat);
      frontGlass.position.y = 0.98;
      g.add(frontGlass);

      // Rounded cream roof + wire pantograph collector
      const roof = new THREE.Mesh(
        new THREE.BoxGeometry(2.04, 0.14, 1.08),
        makeMat(0xf8fafc, { roughness: 0.42 }),
      );
      roof.position.y = 1.29;
      roof.castShadow = true;
      g.add(roof);

      const wireMat = makeMat(0x334155, { metalness: 0.6 });
      const pantoBase = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.08, 0.45), wireMat);
      pantoBase.position.y = 1.4;
      g.add(pantoBase);
      for (const s of [-1, 1]) {
        const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.42, 6), wireMat);
        strut.position.set(s * 0.1, 1.56, 0);
        strut.rotation.z = s * 0.5;
        g.add(strut);
      }
      const collectorBar = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.04, 0.68), wireMat);
      collectorBar.position.y = 1.74;
      g.add(collectorBar);

      // Warm brass front headlight
      const lamp = new THREE.Mesh(
        new THREE.CylinderGeometry(0.11, 0.11, 0.08, 12),
        makeMat(0xfef08a, { emissive: 0xfef08a, emissiveIntensity: 0.7 }),
      );
      lamp.rotation.z = Math.PI / 2;
      lamp.position.set(0.99, 0.48, 0);
      g.add(lamp);

      // 4 iron bogie wheels
      const wheelGeo = new THREE.CylinderGeometry(0.16, 0.16, 0.12, 12);
      wheelGeo.rotateX(Math.PI / 2);
      for (const wx of [-0.58, 0.58]) {
        for (const wz of [-0.42, 0.42]) {
          const wheel = new THREE.Mesh(wheelGeo, wireMat);
          wheel.position.set(wx, 0.18, wz);
          g.add(wheel);
        }
      }
      break;
    }

    case 'charging_bullbread': {
      // Hilarious golden-crusted loaf-of-bread bull with curved croissant horns & snout ring!
      const crustMat = makeMat(0xd97706, { roughness: 0.52 });
      const scoreMat = makeMat(0xfef3c7, { roughness: 0.58 });
      const hoofMat = makeMat(0x78350f, { roughness: 0.6 });

      // Plump scored sourdough-loaf torso
      const loafGeo = new THREE.SphereGeometry(0.62, 16, 12);
      loafGeo.scale(1.38, 0.96, 0.92);
      const loaf = new THREE.Mesh(loafGeo, crustMat);
      loaf.position.y = 0.72;
      loaf.castShadow = true;
      g.add(loaf);

      // Diagonal artisan bread score slashes across the back
      for (let i = -1; i <= 1; i++) {
        const slash = new THREE.Mesh(new THREE.CapsuleGeometry(0.045, 0.48, 4, 8), scoreMat);
        slash.rotation.x = Math.PI / 2;
        slash.rotation.z = 0.35;
        slash.position.set(i * 0.28, 1.24, 0);
        g.add(slash);
      }

      // Snout + gleaming golden nose ring
      const snout = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.34, 0.52), scoreMat);
      snout.position.set(0.76, 0.64, 0);
      snout.castShadow = true;
      g.add(snout);

      const noseRing = new THREE.Mesh(
        new THREE.TorusGeometry(0.1, 0.028, 8, 14),
        makeMat(0xfacc15, { roughness: 0.2, metalness: 0.6 }),
      );
      noseRing.position.set(0.94, 0.54, 0);
      noseRing.rotation.y = Math.PI / 2;
      g.add(noseRing);

      // Fierce red angry eyes
      const eyeMat = makeMat(0x991b1b, { emissive: 0xef4444, emissiveIntensity: 0.45 });
      for (const s of [-1, 1]) {
        const eye = new THREE.Mesh(new THREE.SphereGeometry(0.08, 10, 8), eyeMat);
        eye.position.set(0.76, 0.88, s * 0.22);
        g.add(eye);
      }

      // Twin flaky curved croissant horns!
      const hornMat = makeMat(0xf59e0b, { roughness: 0.42 });
      for (const s of [-1, 1]) {
        const horn = new THREE.Mesh(new THREE.TorusGeometry(0.28, 0.085, 8, 14, Math.PI * 0.85), hornMat);
        horn.position.set(0.68, 1.08, s * 0.36);
        horn.rotation.set(s * 0.5, s * 0.3, -0.4);
        horn.castShadow = true;
        g.add(horn);
      }

      // 4 stubby charging legs
      for (const lx of [-0.45, 0.45]) {
        for (const lz of [-0.3, 0.3]) {
          const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.09, 0.42, 8), hoofMat);
          leg.position.set(lx, 0.21, lz);
          leg.castShadow = true;
          g.add(leg);
        }
      }
      break;
    }

    case 'fire_trail': {
      // Scorched ember bed + clustered stylized low-poly flame tongues + floating sparks
      const scorch = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.9, r * 0.95, 0.06, 16),
        makeMat(0x451a03, { roughness: 0.95, emissive: 0x9a3412, emissiveIntensity: 0.3 }),
      );
      scorch.position.y = 0.03;
      g.add(scorch);

      const flames = [
        { x: 0, z: 0, rad: 0.38, h: 1.15, col: 0xf97316 },
        { x: 0.28, z: 0.16, rad: 0.28, h: 0.84, col: 0xef4444 },
        { x: -0.26, z: 0.18, rad: 0.26, h: 0.78, col: 0xf97316 },
        { x: 0.05, z: -0.26, rad: 0.3, h: 0.92, col: 0xfde047 },
        { x: -0.1, z: 0.04, rad: 0.22, h: 0.72, col: 0xfef08a },
      ];
      flames.forEach((f, idx) => {
        const cone = new THREE.Mesh(
          new THREE.ConeGeometry(f.rad, f.h, 6),
          makeMat(f.col, { emissive: f.col, emissiveIntensity: 0.55, flatShading: true }),
        );
        cone.position.set(f.x, f.h * 0.5 + 0.04, f.z);
        cone.rotation.set((idx % 2 === 0 ? 1 : -1) * 0.08, idx * 0.9, (idx % 3 - 1) * 0.08);
        g.add(cone);
      });
      break;
    }

    case 'ice_patch': {
      // Glossy translucent pale-cyan hexagonal ice puddle + raised crystalline frost shards
      const puddle = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.98, r * 1.02, 0.1, 6),
        makeMat(0x7dd3fc, {
          roughness: 0.1,
          metalness: 0.15,
          transparent: true,
          opacity: 0.84,
          emissive: 0x38bdf8,
          emissiveIntensity: 0.24,
        }),
      );
      puddle.position.y = 0.05;
      puddle.receiveShadow = true;
      g.add(puddle);

      const frostRim = new THREE.Mesh(
        new THREE.TorusGeometry(r * 0.92, 0.04, 6, 6),
        makeMat(0xe0f2fe, { roughness: 0.2, emissive: 0xbae6fd, emissiveIntensity: 0.3 }),
      );
      frostRim.rotation.x = Math.PI / 2;
      frostRim.position.y = 0.11;
      g.add(frostRim);

      const crystalMat = makeMat(0xe0f2fe, {
        roughness: 0.12,
        metalness: 0.18,
        transparent: true,
        opacity: 0.88,
        emissive: 0x7dd3fc,
        emissiveIntensity: 0.32,
        flatShading: true,
      });
      const shards = [
        { x: -0.25, z: -0.15, h: 0.58, rad: 0.16, tilt: 0.22 },
        { x: 0.22, z: 0.2, h: 0.46, rad: 0.14, tilt: -0.26 },
        { x: 0.04, z: -0.22, h: 0.68, rad: 0.18, tilt: 0.12 },
      ];
      for (const s of shards) {
        const cr = new THREE.Mesh(new THREE.ConeGeometry(s.rad, s.h, 5), crystalMat);
        cr.position.set(s.x * r, s.h * 0.5 + 0.08, s.z * r);
        cr.rotation.z = s.tilt;
        cr.castShadow = true;
        g.add(cr);
      }
      break;
    }

    default: {
      const marker = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.75, r * 0.85, 0.35, 12),
        makeMat(0xf59e0b, { roughness: 0.45 }),
      );
      marker.position.y = 0.175;
      marker.castShadow = true;
      g.add(marker);
      break;
    }
  }

  if (scale !== 1.0) {
    g.scale.setScalar(scale);
  }
  return g;
}

// ============================================================================
// 3. ENVIRONMENTAL PROP 3D REPLICAS (ALL 24 WIKI PROPS)
// ============================================================================

function buildTreeCluster(
  trunkColor: number,
  canopyHex: string,
  secondaryHex: string,
  scale: number,
  isBirch = false,
): THREE.Group {
  const tree = new THREE.Group();
  const trunkMat = makeMat(trunkColor, { roughness: 0.72 });
  const canopyCol = new THREE.Color(canopyHex);
  const canopyMat = makeMat(canopyHex, { roughness: 0.6, flatShading: true });
  const canopyHiMat = makeMat(secondaryHex, { roughness: 0.56, flatShading: true });

  const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.24 * scale, 0.38 * scale, 1.48 * scale, 8), trunkMat);
  trunk.position.y = 0.74 * scale;
  trunk.castShadow = true;
  tree.add(trunk);

  if (isBirch) {
    // Signature dark horizontal birch bark dashes
    const dashMat = makeMat(0x44403c, { roughness: 0.8 });
    for (let i = 0; i < 4; i++) {
      const dash = new THREE.Mesh(new THREE.BoxGeometry(0.18 * scale, 0.045 * scale, 0.58 * scale), dashMat);
      dash.position.set(0, (0.35 + i * 0.28) * scale, 0);
      dash.rotation.y = i * 1.1;
      tree.add(dash);
    }
  }

  const puffs = [
    { x: 0, y: 2.05, z: 0, r: 0.98, hi: true },
    { x: 0.6, y: 1.78, z: 0.32, r: 0.68, hi: false },
    { x: -0.58, y: 1.82, z: 0.25, r: 0.72, hi: false },
    { x: 0.08, y: 1.78, z: -0.62, r: 0.74, hi: false },
    { x: 0.18, y: 2.52, z: -0.14, r: 0.64, hi: true },
  ];
  for (const pf of puffs) {
    const m = new THREE.Mesh(new THREE.IcosahedronGeometry(pf.r * scale, 1), pf.hi ? canopyHiMat : canopyMat);
    m.position.set(pf.x * scale, pf.y * scale, pf.z * scale);
    m.castShadow = true;
    m.receiveShadow = true;
    tree.add(m);
  }

  // Scattered fallen petals / leaves around base
  const petalMat = new THREE.MeshBasicMaterial({ color: canopyCol, side: THREE.DoubleSide });
  const petalGeo = new THREE.CircleGeometry(0.11 * scale, 6);
  for (let p = 0; p < 10; p++) {
    const a = (p / 10) * Math.PI * 2 + 0.25;
    const dist = (0.68 + hash1d(p * 3.7 + scale) * 0.75) * scale;
    const petal = new THREE.Mesh(petalGeo, petalMat);
    petal.rotation.x = -Math.PI / 2;
    petal.position.set(Math.cos(a) * dist, 0.025, Math.sin(a) * dist);
    tree.add(petal);
  }

  return tree;
}

export function createReplicaPropMesh(kind: string, options?: PropMeshOptions): THREE.Group {
  const raw = (kind || '').toLowerCase().trim();
  const norm = normalizePropId(kind);
  const scale = options?.scale ?? 1.0;
  const w = options?.width ?? 1.15;
  const d = options?.depth ?? 1.15;
  const r = options?.radius ?? 0.62;
  const h = options?.height ?? 1.0;
  const g = new THREE.Group();

  // Direct lush emerald green tree support (e.g. Temple / Jungle green trees)
  if (raw === 'tree_green' || raw.includes('green_tree')) {
    const tree = buildTreeCluster(0x7c5c4b, '#59ab4d', '#86dc6c', Math.max(0.75, r));
    if (scale !== 1.0) tree.scale.setScalar(scale);
    return tree;
  }

  switch (norm) {
    case 'wooden_crate': {
      // Slatted warm-oak / plum-wood cargo box with outer frame beams + diagonal cross-brace
      const crateH = Math.min(1.25, Math.max(0.84, (w + d) * 0.44));
      const frameMat = makeMat(0x8c5c34, { roughness: 0.68 });
      const panelMat = makeMat(0xc68b4b, { roughness: 0.72 });

      const core = new THREE.Mesh(new THREE.BoxGeometry(w * 0.92, crateH * 0.94, d * 0.92), panelMat);
      core.position.y = crateH * 0.5;
      core.castShadow = true;
      core.receiveShadow = true;
      g.add(core);

      const topFrame = new THREE.Mesh(new THREE.BoxGeometry(w, 0.14, d), frameMat);
      topFrame.position.y = crateH - 0.06;
      topFrame.castShadow = true;
      g.add(topFrame);

      const botFrame = new THREE.Mesh(new THREE.BoxGeometry(w, 0.12, d), frameMat);
      botFrame.position.y = 0.06;
      g.add(botFrame);

      const topInset = new THREE.Mesh(new THREE.BoxGeometry(w * 0.76, 0.06, d * 0.76), panelMat);
      topInset.position.y = crateH + 0.01;
      g.add(topInset);

      const diag = Math.hypot(w, d) * 0.68;
      const brace = new THREE.Mesh(new THREE.BoxGeometry(diag, 0.06, 0.14), frameMat);
      brace.position.y = crateH + 0.03;
      brace.rotation.y = Math.atan2(d, w);
      g.add(brace);

      // Corner vertical frame posts
      for (const sx of [-1, 1]) {
        for (const sz of [-1, 1]) {
          const post = new THREE.Mesh(new THREE.BoxGeometry(0.14, crateH, 0.14), frameMat);
          post.position.set(sx * (w * 0.5 - 0.06), crateH * 0.5, sz * (d * 0.5 - 0.06));
          g.add(post);
        }
      }
      break;
    }

    case 'pottery_vase': {
      // Lathe-sculpted terracotta ceramic urn with flared lip & painted equatorial band
      const pr = Math.max(0.38, r);
      const pts = [
        new THREE.Vector2(0.01, 0),
        new THREE.Vector2(pr * 0.64, 0.05),
        new THREE.Vector2(pr * 1.04, 0.48),
        new THREE.Vector2(pr * 0.62, 0.88),
        new THREE.Vector2(pr * 0.78, 1.08),
        new THREE.Vector2(pr * 0.54, 1.08),
      ];
      const pot = new THREE.Mesh(new THREE.LatheGeometry(pts, 18), makeMat(0xd97757, { roughness: 0.44 }));
      pot.castShadow = true;
      pot.receiveShadow = true;
      g.add(pot);

      const stripe = new THREE.Mesh(
        new THREE.TorusGeometry(pr * 0.98, 0.045, 8, 18),
        makeMat(0xf3d5b5, { roughness: 0.35 }),
      );
      stripe.rotation.x = Math.PI / 2;
      stripe.position.y = 0.52;
      g.add(stripe);

      const rim = new THREE.Mesh(
        new THREE.TorusGeometry(pr * 0.66, 0.055, 8, 16),
        makeMat(0x8c3b24, { roughness: 0.42 }),
      );
      rim.rotation.x = Math.PI / 2;
      rim.position.y = 1.06;
      g.add(rim);

      const inner = new THREE.Mesh(new THREE.CircleGeometry(pr * 0.52, 14), makeMat(0x3b1e16, { roughness: 0.9 }));
      inner.rotation.x = -Math.PI / 2;
      inner.position.y = 0.98;
      g.add(inner);
      break;
    }

    case 'onsen_bucket': {
      // Slatted cedarwood Japanese bathhouse bucket bound with twin brass hoops
      const br = Math.max(0.36, r * 0.75);
      const body = new THREE.Mesh(
        new THREE.CylinderGeometry(br * 1.06, br * 0.88, 0.62, 14),
        makeMat(0xd6a46c, { roughness: 0.62 }),
      );
      body.position.y = 0.31;
      body.castShadow = true;
      body.receiveShadow = true;
      g.add(body);

      const hoopMat = makeMat(0x78350f, { roughness: 0.35, metalness: 0.45 });
      for (const yOff of [0.18, 0.46]) {
        const hoop = new THREE.Mesh(new THREE.TorusGeometry(br * (0.93 + yOff * 0.24), 0.032, 8, 16), hoopMat);
        hoop.rotation.x = Math.PI / 2;
        hoop.position.y = yOff;
        g.add(hoop);
      }

      const waterTop = new THREE.Mesh(
        new THREE.CircleGeometry(br * 0.92, 14),
        makeMat(0x7dd3fc, { roughness: 0.14, emissive: 0x38bdf8, emissiveIntensity: 0.15 }),
      );
      waterTop.rotation.x = -Math.PI / 2;
      waterTop.position.y = 0.56;
      g.add(waterTop);

      // Arched cedar handle
      const handle = new THREE.Mesh(
        new THREE.TorusGeometry(br * 0.95, 0.035, 8, 16, Math.PI),
        makeMat(0xa67c52, { roughness: 0.6 }),
      );
      handle.position.y = 0.58;
      g.add(handle);
      break;
    }

    case 'onsen_stool': {
      // Low four-legged slatted hinoki-wood bathhouse bench/stool
      const woodMat = makeMat(0xdeb887, { roughness: 0.6 });
      const legMat = makeMat(0xa67c52, { roughness: 0.66 });
      const seat = new THREE.Mesh(new THREE.BoxGeometry(0.95, 0.12, 0.62), woodMat);
      seat.position.y = 0.48;
      seat.castShadow = true;
      seat.receiveShadow = true;
      g.add(seat);

      const hole = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.13, 0.1), makeMat(0x78350f, { roughness: 0.8 }));
      hole.position.y = 0.48;
      g.add(hole);

      for (const sx of [-0.36, 0.36]) {
        const sideLeg = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.46, 0.54), legMat);
        sideLeg.position.set(sx, 0.23, 0);
        sideLeg.rotation.z = sx > 0 ? 0.08 : -0.08;
        sideLeg.castShadow = true;
        g.add(sideLeg);
      }
      const stretcher = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.08, 0.12), legMat);
      stretcher.position.y = 0.22;
      g.add(stretcher);
      break;
    }

    case 'bamboo_stalk': {
      // Cluster of slender segmented lime-green bamboo culms with node rings & leaf blades
      const stalkMat = makeMat(0x59ab4d, { roughness: 0.48 });
      const nodeMat = makeMat(0x86dc6c, { roughness: 0.45 });
      const leafMat = makeMat(0x4b9442, { roughness: 0.55, side: THREE.DoubleSide });
      const count = r >= 0.55 ? 3 : 2;

      for (let i = 0; i < count; i++) {
        const ang = (i / count) * Math.PI * 2 + 0.5;
        const offR = count > 1 ? Math.min(0.28, r * 0.42) : 0;
        const bh = 2.0 + (i % 2) * 0.52;
        const stalk = new THREE.Group();
        stalk.position.set(Math.cos(ang) * offR, 0, Math.sin(ang) * offR);
        stalk.rotation.z = (i - 0.5) * 0.07;

        const cyl = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.13, bh, 8), stalkMat);
        cyl.position.y = bh * 0.5;
        cyl.castShadow = true;
        stalk.add(cyl);

        for (let seg = 1; seg <= 3; seg++) {
          const ny = (seg / 4) * bh;
          const ring = new THREE.Mesh(new THREE.TorusGeometry(0.125, 0.025, 6, 10), nodeMat);
          ring.rotation.x = Math.PI / 2;
          ring.position.y = ny;
          stalk.add(ring);

          if (seg >= 2) {
            for (const side of [-1, 1]) {
              const leaf = new THREE.Mesh(new THREE.ConeGeometry(0.08, 0.46, 4), leafMat);
              leaf.position.set(side * 0.22, ny + 0.08, (seg % 2 === 0 ? 1 : -1) * 0.09);
              leaf.rotation.z = -side * 1.15;
              leaf.rotation.y = seg * 1.2;
              stalk.add(leaf);
            }
          }
        }
        g.add(stalk);
      }
      break;
    }

    case 'stone_lantern': {
      // Carved Japanese Toro stone pagoda lantern with warm glowing amber firebox & curved roof!
      const stoneMat = makeMat(0x94a3b8, { roughness: 0.72, flatShading: true });
      const stoneDark = makeMat(0x64748b, { roughness: 0.76, flatShading: true });
      const glowMat = makeMat(0xfbbf24, { emissive: 0xf59e0b, emissiveIntensity: 0.75, roughness: 0.2 });

      const base = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.52, 0.24, 6), stoneDark);
      base.position.y = 0.12;
      base.castShadow = true;
      g.add(base);

      const post = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.24, 0.72, 6), stoneMat);
      post.position.y = 0.58;
      post.castShadow = true;
      g.add(post);

      const midPlatform = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.32, 0.16, 6), stoneDark);
      midPlatform.position.y = 1.0;
      g.add(midPlatform);

      // Glowing amber firebox core + 4 stone window mullions
      const firebox = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.24, 0.38, 6), glowMat);
      firebox.position.y = 1.26;
      g.add(firebox);
      for (let i = 0; i < 4; i++) {
        const a = (i * Math.PI) / 2 + Math.PI / 4;
        const mullion = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.4, 0.08), stoneMat);
        mullion.position.set(Math.cos(a) * 0.25, 1.26, Math.sin(a) * 0.25);
        g.add(mullion);
      }

      // Wide pagoda roof + lotus finial
      const roof = new THREE.Mesh(new THREE.ConeGeometry(0.64, 0.34, 6), stoneDark);
      roof.position.y = 1.62;
      roof.castShadow = true;
      g.add(roof);

      const finial = new THREE.Mesh(new THREE.SphereGeometry(0.12, 8, 8), stoneMat);
      finial.position.y = 1.84;
      g.add(finial);
      break;
    }

    case 'hex_plant': {
      // Faceted low-poly emerald foliage bush with lighter highlight puffs & tiny blossoms
      const bushMat = makeMat(0x4ade80, { roughness: 0.62, flatShading: true });
      const bushDark = makeMat(0x22a854, { roughness: 0.66, flatShading: true });
      const b1 = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 0.88, 1), bushDark);
      b1.position.y = r * 0.58;
      b1.castShadow = true;
      b1.receiveShadow = true;
      g.add(b1);

      const b2 = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 0.62, 1), bushMat);
      b2.position.set(r * 0.34, r * 0.72, -r * 0.2);
      b2.castShadow = true;
      g.add(b2);

      const b3 = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 0.56, 1), bushMat);
      b3.position.set(-r * 0.32, r * 0.56, r * 0.26);
      g.add(b3);

      // Tiny pastel flowers peeking out
      const flowerMat = makeMat(0xfef08a, { emissive: 0xfef08a, emissiveIntensity: 0.2 });
      for (const [fx, fy, fz] of [
        [0.25, 0.92, 0.12],
        [-0.28, 0.78, -0.18],
        [0.05, 0.88, -0.32],
      ]) {
        const fl = new THREE.Mesh(new THREE.SphereGeometry(0.075, 6, 6), flowerMat);
        fl.position.set(fx * r, fy * r, fz * r);
        g.add(fl);
      }
      break;
    }

    case 'banner_flag': {
      // Tall festival pole with crossbar flying vibrant coral, gold, and teal pennants!
      const woodMat = makeMat(0x8b6f5c, { roughness: 0.65 });
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.12, 2.25, 8), woodMat);
      pole.position.y = 1.125;
      pole.castShadow = true;
      g.add(pole);

      const knob = new THREE.Mesh(new THREE.SphereGeometry(0.14, 10, 8), makeMat(0xfacc15, { roughness: 0.3, metalness: 0.3 }));
      knob.position.y = 2.28;
      g.add(knob);

      const crossBar = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.95, 8), woodMat);
      crossBar.rotation.z = Math.PI / 2;
      crossBar.position.set(0.38, 2.04, 0);
      g.add(crossBar);

      // Vertical hanging festival banner
      const cloth = new THREE.Mesh(
        new THREE.BoxGeometry(0.62, 1.05, 0.04),
        makeMat(0xf43f5e, { roughness: 0.55 }),
      );
      cloth.position.set(0.45, 1.48, 0);
      cloth.castShadow = true;
      g.add(cloth);

      const stripe = new THREE.Mesh(new THREE.BoxGeometry(0.64, 0.18, 0.05), makeMat(0xfacc15, { roughness: 0.45 }));
      stripe.position.set(0.45, 1.56, 0);
      g.add(stripe);

      const emblem = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.06, 12), makeMat(0xfef08a));
      emblem.rotation.x = Math.PI / 2;
      emblem.position.set(0.45, 1.24, 0);
      g.add(emblem);
      break;
    }

    case 'gong': {
      // Ornate lacquered crimson torii-style frame suspending a hammered-bronze gong!
      const frameMat = makeMat(0x991b1b, { roughness: 0.42 });
      const baseMat = makeMat(0x5c3d1e, { roughness: 0.65 });

      for (const sx of [-0.72, 0.72]) {
        const foot = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.14, 0.72), baseMat);
        foot.position.set(sx, 0.07, 0);
        foot.castShadow = true;
        g.add(foot);

        const post = new THREE.Mesh(new THREE.CylinderGeometry(0.085, 0.1, 1.82, 8), frameMat);
        post.position.set(sx, 0.95, 0);
        post.castShadow = true;
        g.add(post);
      }

      // Upturned torii top crossbeam
      const topBeam = new THREE.Mesh(new THREE.BoxGeometry(1.96, 0.16, 0.2), frameMat);
      topBeam.position.y = 1.88;
      topBeam.castShadow = true;
      g.add(topBeam);

      const subBeam = new THREE.Mesh(new THREE.BoxGeometry(1.56, 0.1, 0.14), baseMat);
      subBeam.position.y = 1.66;
      g.add(subBeam);

      // Crimson hanging cords
      const cordMat = makeMat(0xef4444, { roughness: 0.5 });
      for (const sx of [-0.26, 0.26]) {
        const cord = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.36, 6), cordMat);
        cord.position.set(sx, 1.5, 0);
        g.add(cord);
      }

      // Gleaming hammered-bronze circular gong + center boss
      const bronzeMat = makeMat(0xeab308, { roughness: 0.24, metalness: 0.62, emissive: 0xca8a04, emissiveIntensity: 0.12 });
      const disc = new THREE.Mesh(new THREE.CylinderGeometry(0.56, 0.56, 0.12, 24), bronzeMat);
      disc.rotation.x = Math.PI / 2;
      disc.position.y = 0.94;
      disc.castShadow = true;
      g.add(disc);

      const boss = new THREE.Mesh(new THREE.SphereGeometry(0.18, 14, 10), makeMat(0xfacc15, { roughness: 0.18, metalness: 0.7 }));
      boss.scale.set(1, 1, 0.55);
      boss.position.set(0, 0.94, 0.05);
      g.add(boss);
      break;
    }

    case 'sakura_tree': {
      const t = buildTreeCluster(0x8b81a6, '#f27999', '#fbcfe8', Math.max(0.8, r));
      if (scale !== 1.0) t.scale.setScalar(scale);
      return t;
    }

    case 'autumn_birch': {
      const t = buildTreeCluster(0xe7e5e4, '#de604c', '#f59e0b', Math.max(0.8, r), true);
      if (scale !== 1.0) t.scale.setScalar(scale);
      return t;
    }

    case 'golden_tree': {
      const t = buildTreeCluster(0x7c502b, '#e5a938', '#fde047', Math.max(0.8, r));
      if (scale !== 1.0) t.scale.setScalar(scale);
      return t;
    }

    case 'lily_pad': {
      // Notched floating green water lily pad + layered pink lotus flower
      const lr = Math.max(0.55, r);
      const pad = new THREE.Mesh(
        new THREE.CylinderGeometry(lr, lr * 0.96, 0.08, 20, 1, false, 0.25, Math.PI * 1.84),
        makeMat(0x4ade80, { roughness: 0.55 }),
      );
      pad.position.y = 0.04;
      pad.receiveShadow = true;
      g.add(pad);

      // Cute layered pink lotus bloom
      const petalMat = makeMat(0xf472b6, { roughness: 0.38 });
      for (let i = 0; i < 6; i++) {
        const a = (i / 6) * Math.PI * 2;
        const petal = new THREE.Mesh(new THREE.ConeGeometry(0.1, 0.26, 5), petalMat);
        petal.position.set(Math.cos(a) * 0.16, 0.16, Math.sin(a) * 0.16);
        petal.rotation.set(Math.sin(a) * 0.7, 0, -Math.cos(a) * 0.7);
        g.add(petal);
      }
      const center = new THREE.Mesh(new THREE.SphereGeometry(0.09, 8, 8), makeMat(0xfacc15, { emissive: 0xfacc15, emissiveIntensity: 0.2 }));
      center.position.y = 0.18;
      g.add(center);
      break;
    }

    case 'wooden_bridge': {
      // Warm timber deck planks lashed to side beams + 4 corner mooring posts
      const bw = Math.max(1.8, w);
      const bd = Math.max(1.2, d);
      const beamMat = makeMat(0x8c6239, { roughness: 0.7 });
      const plankLight = makeMat(0xc69c6d, { roughness: 0.68 });
      const plankDark = makeMat(0xb68a5c, { roughness: 0.72 });

      for (const sz of [-bd * 0.42, bd * 0.42]) {
        const beam = new THREE.Mesh(new THREE.BoxGeometry(bw, 0.16, 0.16), beamMat);
        beam.position.set(0, 0.1, sz);
        beam.castShadow = true;
        g.add(beam);
      }

      const plankCount = 7;
      const pw = (bw * 0.94) / plankCount;
      for (let i = 0; i < plankCount; i++) {
        const archY = Math.sin(((i + 0.5) / plankCount) * Math.PI) * 0.12;
        const plank = new THREE.Mesh(
          new THREE.BoxGeometry(pw * 0.86, 0.1, bd * 0.98),
          i % 2 === 0 ? plankLight : plankDark,
        );
        plank.position.set(-bw * 0.47 + (i + 0.5) * pw, 0.18 + archY, 0);
        plank.castShadow = true;
        plank.receiveShadow = true;
        g.add(plank);
      }

      for (const sx of [-bw * 0.46, bw * 0.46]) {
        for (const sz of [-bd * 0.46, bd * 0.46]) {
          const post = new THREE.Mesh(new THREE.CylinderGeometry(0.085, 0.1, 0.64, 8), beamMat);
          post.position.set(sx, 0.32, sz);
          post.castShadow = true;
          g.add(post);
        }
      }
      break;
    }

    case 'stone_pillar': {
      // Carved fluted periwinkle-lavender temple shrine column with stepped base & beveled capital
      const ph = Math.max(1.85, h * 1.85);
      const topMat = makeMat(0x9aa3e8, { roughness: 0.54 });
      const sideMat = makeMat(0x656eb8, { roughness: 0.64 });

      const plinth = new THREE.Mesh(new THREE.BoxGeometry(1.02, 0.24, 1.02), sideMat);
      plinth.position.y = 0.12;
      plinth.castShadow = true;
      g.add(plinth);

      const shaft = new THREE.Mesh(new THREE.BoxGeometry(0.76, ph - 0.52, 0.76), topMat);
      shaft.position.y = 0.24 + (ph - 0.52) * 0.5;
      shaft.castShadow = true;
      shaft.receiveShadow = true;
      g.add(shaft);

      const trim = new THREE.Mesh(new THREE.BoxGeometry(0.86, 0.12, 0.86), sideMat);
      trim.position.y = ph - 0.3;
      g.add(trim);

      const capital = new THREE.Mesh(new THREE.BoxGeometry(1.06, 0.24, 1.06), topMat);
      capital.position.y = ph - 0.12;
      capital.castShadow = true;
      g.add(capital);
      break;
    }

    case 'rock_mesa': {
      // Iconic Boomerang Fu beveled periwinkle-slate rock block topped with raised mint grass cap!
      const mh = 1.18;
      const rock = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 1.12, r * 1.28, mh, 7),
        makeMat(0x8c96df, { roughness: 0.64, flatShading: true }),
      );
      rock.position.y = mh * 0.5;
      rock.castShadow = true;
      rock.receiveShadow = true;
      g.add(rock);

      const cap = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.96, r * 1.04, 0.18, 7),
        makeMat(0x97e676, { roughness: 0.7, flatShading: true }),
      );
      cap.position.y = mh + 0.08;
      cap.receiveShadow = true;
      g.add(cap);

      const tuft = new THREE.Mesh(new THREE.ConeGeometry(0.16, 0.26, 5), makeMat(0x5b9156, { roughness: 0.72 }));
      tuft.position.set(r * 0.35, mh + 0.26, -r * 0.2);
      g.add(tuft);
      break;
    }

    case 'planter_box': {
      // Waist-high stone-bordered courtyard garden bed filled with hedges & blooming flowers
      const pw = Math.max(1.5, w);
      const pd = Math.max(0.95, d);
      const border = new THREE.Mesh(
        new THREE.BoxGeometry(pw, 0.56, pd),
        makeMat(0x94a3b8, { roughness: 0.65 }),
      );
      border.position.y = 0.28;
      border.castShadow = true;
      border.receiveShadow = true;
      g.add(border);

      const soil = new THREE.Mesh(new THREE.BoxGeometry(pw - 0.22, 0.1, pd - 0.22), makeMat(0x5c4033, { roughness: 0.92 }));
      soil.position.y = 0.54;
      g.add(soil);

      const shrubMat = makeMat(0x4ade80, { roughness: 0.6, flatShading: true });
      const flowerCols = [0xf472b6, 0xfacc15, 0xfb7185];
      for (let i = -1; i <= 1; i++) {
        const bush = new THREE.Mesh(new THREE.IcosahedronGeometry(0.32, 1), shrubMat);
        bush.position.set(i * (pw * 0.28), 0.74, 0);
        bush.castShadow = true;
        g.add(bush);

        const fl = new THREE.Mesh(new THREE.SphereGeometry(0.08, 6, 6), makeMat(flowerCols[i + 1]));
        fl.position.set(i * (pw * 0.28) + 0.08, 0.98, 0.08);
        g.add(fl);
      }
      break;
    }

    case 'tiki_torch': {
      // Carved bamboo-and-stone jungle torch topped with woven basket & flickering flame
      const base = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.32, 0.24, 8), makeMat(0x78716c, { roughness: 0.78 }));
      base.position.y = 0.12;
      g.add(base);

      const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.13, 1.38, 8), makeMat(0x92400e, { roughness: 0.68 }));
      shaft.position.y = 0.84;
      shaft.castShadow = true;
      g.add(shaft);

      const basket = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.14, 0.34, 8), makeMat(0x573215, { roughness: 0.72 }));
      basket.position.y = 1.56;
      basket.castShadow = true;
      g.add(basket);

      const flameOuter = new THREE.Mesh(
        new THREE.ConeGeometry(0.2, 0.54, 6),
        makeMat(0xf97316, { emissive: 0xf97316, emissiveIntensity: 0.65, flatShading: true }),
      );
      flameOuter.position.y = 1.92;
      g.add(flameOuter);

      const flameCore = new THREE.Mesh(
        new THREE.ConeGeometry(0.11, 0.34, 6),
        makeMat(0xfde047, { emissive: 0xfde047, emissiveIntensity: 0.75, flatShading: true }),
      );
      flameCore.position.y = 1.88;
      g.add(flameCore);
      break;
    }

    case 'giant_teapot_statue': {
      // Monumental moss-covered carved stone teapot shrine (Jungle Shrine centerpiece!)
      const stoneMat = makeMat(0x78716c, { roughness: 0.76, flatShading: true });
      const stoneHi = makeMat(0xa8a29e, { roughness: 0.72, flatShading: true });
      const mossMat = makeMat(0x65a30d, { roughness: 0.74, flatShading: true });

      const plinth = new THREE.Mesh(new THREE.CylinderGeometry(0.86, 0.98, 0.28, 10), stoneMat);
      plinth.position.y = 0.14;
      plinth.castShadow = true;
      g.add(plinth);

      // Plump carved stone teapot belly
      const bellyGeo = new THREE.SphereGeometry(0.76, 14, 12);
      bellyGeo.scale(1.06, 0.88, 1.06);
      const belly = new THREE.Mesh(bellyGeo, stoneHi);
      belly.position.y = 0.88;
      belly.castShadow = true;
      belly.receiveShadow = true;
      g.add(belly);

      // Curved stone spout
      const spout = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.22, 0.78, 8), stoneMat);
      spout.position.set(0.82, 1.02, 0);
      spout.rotation.z = -0.78;
      spout.castShadow = true;
      g.add(spout);

      // Arched stone handle
      const handle = new THREE.Mesh(new THREE.TorusGeometry(0.42, 0.11, 8, 14, Math.PI * 1.15), stoneMat);
      handle.position.set(-0.68, 0.94, 0);
      handle.rotation.z = Math.PI * 0.45;
      handle.castShadow = true;
      g.add(handle);

      // Domed lid + knob finial
      const lid = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.5, 0.22, 12), stoneMat);
      lid.position.y = 1.56;
      g.add(lid);
      const knob = new THREE.Mesh(new THREE.SphereGeometry(0.16, 10, 8), stoneHi);
      knob.position.y = 1.76;
      g.add(knob);

      // Lush jungle moss clumps draping across the stone teapot
      for (const [mx, my, mz, mr] of [
        [0.32, 1.44, 0.36, 0.22],
        [-0.36, 1.38, -0.32, 0.24],
        [0.45, 0.48, -0.52, 0.2],
      ]) {
        const moss = new THREE.Mesh(new THREE.IcosahedronGeometry(mr, 0), mossMat);
        moss.position.set(mx, my, mz);
        g.add(moss);
      }
      break;
    }

    case 'cafe_parasol': {
      // Mediterranean striped red-and-white octagonal café umbrella on wrought-iron stand!
      const ironMat = makeMat(0x334155, { roughness: 0.42, metalness: 0.5 });
      const stand = new THREE.Mesh(new THREE.CylinderGeometry(0.38, 0.44, 0.12, 14), ironMat);
      stand.position.y = 0.06;
      stand.castShadow = true;
      g.add(stand);

      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.065, 1.85, 8), ironMat);
      pole.position.y = 0.96;
      pole.castShadow = true;
      g.add(pole);

      // 8 alternating red & white canopy wedges!
      const redMat = makeMat(0xef4444, { roughness: 0.48, side: THREE.DoubleSide });
      const whiteMat = makeMat(0xf8fafc, { roughness: 0.5, side: THREE.DoubleSide });
      const segs = 8;
      const segArc = (Math.PI * 2) / segs;
      for (let i = 0; i < segs; i++) {
        const wedge = new THREE.Mesh(
          new THREE.ConeGeometry(1.18, 0.46, 1, 1, true, i * segArc, segArc),
          i % 2 === 0 ? redMat : whiteMat,
        );
        wedge.position.y = 1.88;
        wedge.castShadow = true;
        g.add(wedge);

        // Scalloped hanging valance fringe
        const midA = (i + 0.5) * segArc;
        const skirt = new THREE.Mesh(
          new THREE.BoxGeometry(0.84, 0.14, 0.04),
          i % 2 === 0 ? redMat : whiteMat,
        );
        skirt.position.set(Math.sin(midA) * 1.08, 1.59, Math.cos(midA) * 1.08);
        skirt.rotation.y = midA;
        g.add(skirt);
      }

      const finial = new THREE.Mesh(new THREE.SphereGeometry(0.09, 8, 8), makeMat(0xfacc15, { metalness: 0.4 }));
      finial.position.y = 2.14;
      g.add(finial);
      break;
    }

    case 'fruit_cart': {
      // Rustic wooden 2-wheeled street vendor cart piled high with apples, oranges, and watermelons!
      const woodMat = makeMat(0xb45309, { roughness: 0.7 });
      const woodDark = makeMat(0x78350f, { roughness: 0.72 });

      // Cart bed + angled side boards
      const bed = new THREE.Mesh(new THREE.BoxGeometry(1.36, 0.36, 0.92), woodMat);
      bed.position.y = 0.56;
      bed.castShadow = true;
      g.add(bed);

      // Push handles extending out -X
      for (const sz of [-0.34, 0.34]) {
        const handle = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.65, 8), woodDark);
        handle.rotation.z = Math.PI / 2;
        handle.position.set(-0.92, 0.58, sz);
        g.add(handle);

        // Front resting leg
        const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.44, 6), woodDark);
        leg.position.set(-0.48, 0.22, sz);
        g.add(leg);

        // Spoked wooden wagon wheel
        const wheel = new THREE.Mesh(new THREE.TorusGeometry(0.32, 0.055, 8, 16), woodDark);
        wheel.position.set(0.28, 0.36, sz * 1.48);
        wheel.castShadow = true;
        g.add(wheel);

        const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, 0.1, 10), makeMat(0x475569, { metalness: 0.5 }));
        hub.rotation.x = Math.PI / 2;
        hub.position.set(0.28, 0.36, sz * 1.48);
        g.add(hub);
      }

      // Vibrant fruit mound: red apples, bright oranges, & striped green watermelons!
      const fruitSpecs = [
        { x: -0.32, y: 0.86, z: -0.18, rad: 0.18, col: 0xef4444 },
        { x: -0.28, y: 0.86, z: 0.18, rad: 0.17, col: 0xdc2626 },
        { x: -0.02, y: 0.94, z: 0.0, rad: 0.19, col: 0xf97316 },
        { x: 0.04, y: 0.84, z: -0.24, rad: 0.16, col: 0xfb923c },
        { x: 0.08, y: 0.84, z: 0.24, rad: 0.16, col: 0xfacc15 },
        { x: 0.36, y: 0.88, z: 0.02, rad: 0.24, col: 0x4ade80 },
      ];
      for (const f of fruitSpecs) {
        const fruit = new THREE.Mesh(new THREE.SphereGeometry(f.rad, 12, 10), makeMat(f.col, { roughness: 0.32 }));
        fruit.position.set(f.x, f.y, f.z);
        fruit.castShadow = true;
        g.add(fruit);
      }
      break;
    }

    case 'park_bench': {
      // Classic European slatted wooden city bench with curved dark wrought-iron legs & armrests
      const woodMat = makeMat(0xb47329, { roughness: 0.62 });
      const ironMat = makeMat(0x1e293b, { roughness: 0.4, metalness: 0.55 });

      // Seat slats
      for (const sz of [-0.16, 0.02, 0.2]) {
        const slat = new THREE.Mesh(new THREE.BoxGeometry(1.76, 0.07, 0.13), woodMat);
        slat.position.set(0, 0.44, sz);
        slat.castShadow = true;
        g.add(slat);
      }
      // Backrest slats
      for (const sy of [0.68, 0.86]) {
        const back = new THREE.Mesh(new THREE.BoxGeometry(1.76, 0.13, 0.06), woodMat);
        back.position.set(0, sy, -0.28);
        back.rotation.x = -0.18;
        back.castShadow = true;
        g.add(back);
      }

      // Wrought-iron end frames + armrests
      for (const sx of [-0.74, 0.74]) {
        for (const sz of [-0.22, 0.22]) {
          const leg = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.46, 0.08), ironMat);
          leg.position.set(sx, 0.23, sz);
          leg.castShadow = true;
          g.add(leg);
        }
        const backPost = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.58, 0.08), ironMat);
        backPost.position.set(sx, 0.72, -0.28);
        backPost.rotation.x = -0.18;
        g.add(backPost);

        const arm = new THREE.Mesh(new THREE.BoxGeometry(0.09, 0.07, 0.54), ironMat);
        arm.position.set(sx, 0.64, 0.0);
        g.add(arm);
      }
      break;
    }

    case 'city_bicycle': {
      // Charming pastel-blue vintage European city bike with spoked wheels & front wire basket!
      const frameMat = makeMat(0x38bdf8, { roughness: 0.28, metalness: 0.35 });
      const tireMat = makeMat(0x1e293b, { roughness: 0.8 });
      const chromeMat = makeMat(0xe2e8f0, { roughness: 0.2, metalness: 0.7 });
      const basketMat = makeMat(0xd6a46c, { roughness: 0.72 });

      // Two spoked wheels
      for (const wx of [-0.52, 0.52]) {
        const tire = new THREE.Mesh(new THREE.TorusGeometry(0.32, 0.05, 8, 20), tireMat);
        tire.position.set(wx, 0.36, 0);
        tire.castShadow = true;
        g.add(tire);

        const rim = new THREE.Mesh(new THREE.TorusGeometry(0.26, 0.02, 6, 18), chromeMat);
        rim.position.set(wx, 0.36, 0);
        g.add(rim);

        const hub = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 0.14, 8), chromeMat);
        hub.rotation.x = Math.PI / 2;
        hub.position.set(wx, 0.36, 0);
        g.add(hub);
      }

      // Step-through diamond frame tubes
      const downTube = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.78, 8), frameMat);
      downTube.position.set(0.14, 0.56, 0);
      downTube.rotation.z = 0.78;
      g.add(downTube);

      const seatTube = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.68, 8), frameMat);
      seatTube.position.set(-0.22, 0.66, 0);
      seatTube.rotation.z = 0.22;
      g.add(seatTube);

      const rearStay = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.026, 0.58, 8), frameMat);
      rearStay.position.set(-0.36, 0.54, 0);
      rearStay.rotation.z = -0.65;
      g.add(rearStay);

      const fork = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.78, 8), frameMat);
      fork.position.set(0.46, 0.68, 0);
      fork.rotation.z = 0.2;
      g.add(fork);

      // Brown leather saddle + curved chrome handlebars
      const saddle = new THREE.Mesh(new THREE.BoxGeometry(0.26, 0.08, 0.16), makeMat(0x78350f, { roughness: 0.65 }));
      saddle.position.set(-0.28, 1.0, 0);
      g.add(saddle);

      const bars = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.54, 8), chromeMat);
      bars.rotation.x = Math.PI / 2;
      bars.position.set(0.38, 1.04, 0);
      g.add(bars);

      // Front woven wire basket
      const basket = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.24, 0.34), basketMat);
      basket.position.set(0.58, 0.88, 0);
      basket.castShadow = true;
      g.add(basket);
      break;
    }

    case 'rooftop_aircon': {
      // Sheet-metal rooftop HVAC duct box + fan grille + spinning dome whirlybird turbine vent!
      const metalMat = makeMat(0x94a3b8, { roughness: 0.4, metalness: 0.45 });
      const metalLight = makeMat(0xcbd5e1, { roughness: 0.32, metalness: 0.55 });
      const darkVent = makeMat(0x334155, { roughness: 0.6 });

      const unit = new THREE.Mesh(new THREE.BoxGeometry(1.18, 0.86, 0.92), metalMat);
      unit.position.set(-0.24, 0.43, 0);
      unit.castShadow = true;
      unit.receiveShadow = true;
      g.add(unit);

      // Top recessed circular fan grille
      const fanHole = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.32, 0.06, 16), darkVent);
      fanHole.position.set(-0.24, 0.87, 0);
      g.add(fanHole);

      const fanRing = new THREE.Mesh(new THREE.TorusGeometry(0.32, 0.04, 8, 16), metalLight);
      fanRing.rotation.x = Math.PI / 2;
      fanRing.position.set(-0.24, 0.9, 0);
      g.add(fanRing);

      // Side louver slats
      for (let i = 0; i < 4; i++) {
        const louver = new THREE.Mesh(new THREE.BoxGeometry(0.84, 0.06, 0.96), darkVent);
        louver.position.set(-0.24, 0.22 + i * 0.16, 0);
        g.add(louver);
      }

      // Adjacent metallic whirlybird turbine dome vent!
      const pipe = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.26, 0.56, 12), metalLight);
      pipe.position.set(0.68, 0.28, 0.12);
      pipe.castShadow = true;
      g.add(pipe);

      const dome = new THREE.Mesh(new THREE.SphereGeometry(0.34, 14, 10), metalLight);
      dome.scale.set(1, 0.82, 1);
      dome.position.set(0.68, 0.72, 0.12);
      dome.castShadow = true;
      g.add(dome);

      // Ribbed turbine fins around the whirlybird dome
      for (let i = 0; i < 8; i++) {
        const a = (i / 8) * Math.PI * 2;
        const fin = new THREE.Mesh(new THREE.BoxGeometry(0.04, 0.42, 0.1), darkVent);
        fin.position.set(0.68 + Math.cos(a) * 0.31, 0.72, 0.12 + Math.sin(a) * 0.31);
        fin.rotation.y = -a + 0.3;
        g.add(fin);
      }
      break;
    }

    default: {
      // Fallback sculpted crate so unknown props still look authentic
      return createReplicaPropMesh('wooden_crate', options);
    }
  }

  if (scale !== 1.0) {
    g.scale.setScalar(scale);
  }
  return g;
}

// ============================================================================
// 4. 2D CANVAS ICON HELPER (FOR 2D VIEWER MODE & GALLERY BADGES)
// ============================================================================

export function drawReplicaAsset2D(
  ctx: CanvasRenderingContext2D,
  category: 'powerup' | 'prop' | 'hazard',
  kind: string,
  size: number,
): void {
  const def =
    category === 'powerup'
      ? getPowerupAssetDef(kind)
      : category === 'hazard'
        ? getHazardAssetDef(kind)
        : getPropAssetDef(kind);
  const primary = def?.color ?? '#38bdf8';
  const accent = def?.accent ?? '#fef08a';
  const emoji = def?.emoji ?? '★';
  const r = size * 0.46;

  ctx.save();
  if (category === 'powerup') {
    // Glowing aura + floating rounded spellbook card
    ctx.fillStyle = `${primary}33`;
    ctx.beginPath();
    ctx.arc(0, 0, r * 1.25, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = primary;
    ctx.strokeStyle = accent;
    ctx.lineWidth = Math.max(1.5, size * 0.06);
    ctx.beginPath();
    ctx.roundRect(-r * 0.8, -r * 0.92, r * 1.6, r * 1.84, Math.max(3, size * 0.12));
    ctx.fill();
    ctx.stroke();
  } else if (category === 'hazard') {
    // Diamond/octagonal warning tile badge
    ctx.fillStyle = primary;
    ctx.strokeStyle = accent;
    ctx.lineWidth = Math.max(1.5, size * 0.06);
    ctx.beginPath();
    ctx.arc(0, 0, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  } else {
    // Rounded pastel prop swatch
    ctx.fillStyle = primary;
    ctx.strokeStyle = accent;
    ctx.lineWidth = Math.max(1.5, size * 0.05);
    ctx.beginPath();
    ctx.roundRect(-r * 0.9, -r * 0.9, r * 1.8, r * 1.8, Math.max(4, size * 0.18));
    ctx.fill();
    ctx.stroke();
  }

  ctx.font = `${Math.round(size * 0.5)}px sans-serif`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(emoji, 0, 1);
  ctx.restore();
}
