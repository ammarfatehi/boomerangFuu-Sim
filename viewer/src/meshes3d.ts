import * as THREE from 'three';
import { classifyWallShape, getArenaBiome, type BiomePalette } from './biomes';
import {
  getCharacter,
  POWERUP_META,
  type ArenaData,
  type ArenaShape,
  type BreakableProp,
  type LethalHazard,
} from './types';

function hash2d(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

function addCuteFace(
  parent: THREE.Object3D,
  x: number,
  y: number,
  spreadZ: number,
  style: 'smile' | 'wide_coffee' | 'grin' | 'squiggle' | 'frown',
  scale = 1,
): void {
  const eyeMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.12, metalness: 0.08 });
  const glintMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const whiteRingMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.25 });

  if (style === 'wide_coffee') {
    // Goofy wide-eyed white sclera rings + crisp dark pupils + clenched grin (Image 3 Coffee!)
    const ringGeo = new THREE.SphereGeometry(0.145 * scale, 12, 10);
    ringGeo.scale(0.55, 1, 1);
    const pupilGeo = new THREE.SphereGeometry(0.068 * scale, 10, 8);
    for (const side of [-1, 1]) {
      const ring = new THREE.Mesh(ringGeo, whiteRingMat);
      ring.position.set(x, y, side * spreadZ);
      parent.add(ring);

      const pupil = new THREE.Mesh(pupilGeo, eyeMat);
      pupil.position.set(x + 0.065 * scale, y + (side > 0 ? 0.01 : -0.01) * scale, side * spreadZ);
      parent.add(pupil);
    }
    const mouth = new THREE.Mesh(
      new THREE.BoxGeometry(0.06 * scale, 0.09 * scale, 0.26 * scale),
      whiteRingMat,
    );
    mouth.position.set(x + 0.02 * scale, y - 0.16 * scale, 0);
    parent.add(mouth);
    const mouthLine = new THREE.Mesh(
      new THREE.BoxGeometry(0.07 * scale, 0.022 * scale, 0.24 * scale),
      eyeMat,
    );
    mouthLine.position.set(x + 0.03 * scale, y - 0.16 * scale, 0);
    parent.add(mouthLine);
    return;
  }

  // Big glossy black eyes with crisp white sparkle dots (Boomerang Fu Crew signature!)
  const eyeGeo = new THREE.SphereGeometry(0.115 * scale, 12, 10);
  const glintGeo = new THREE.SphereGeometry(0.038 * scale, 8, 8);
  for (const side of [-1, 1]) {
    const eye = new THREE.Mesh(eyeGeo, eyeMat);
    eye.position.set(x, y, side * spreadZ);
    parent.add(eye);

    const g1 = new THREE.Mesh(glintGeo, glintMat);
    g1.position.set(x + 0.088 * scale, y + 0.048 * scale, side * (spreadZ - 0.025 * scale));
    parent.add(g1);
  }

  if (style === 'smile') {
    const mouth = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.038 * scale, 0.08 * scale, 4, 8),
      eyeMat,
    );
    mouth.rotation.x = Math.PI / 2;
    mouth.position.set(x + 0.03 * scale, y - 0.11 * scale, 0);
    parent.add(mouth);
    const tongue = new THREE.Mesh(
      new THREE.SphereGeometry(0.032 * scale, 6, 6),
      new THREE.MeshBasicMaterial({ color: 0xfb7185 }),
    );
    tongue.position.set(x + 0.06 * scale, y - 0.125 * scale, 0);
    parent.add(tongue);
  } else if (style === 'grin') {
    const mouth = new THREE.Mesh(
      new THREE.BoxGeometry(0.05 * scale, 0.08 * scale, 0.22 * scale),
      whiteRingMat,
    );
    mouth.position.set(x + 0.035 * scale, y - 0.12 * scale, 0);
    parent.add(mouth);
  } else if (style === 'squiggle') {
    const mouth = new THREE.Mesh(
      new THREE.BoxGeometry(0.05 * scale, 0.045 * scale, 0.22 * scale),
      eyeMat,
    );
    mouth.position.set(x + 0.035 * scale, y - 0.09 * scale, 0);
    parent.add(mouth);
  } else if (style === 'frown') {
    const mouth = new THREE.Mesh(
      new THREE.TorusGeometry(0.065 * scale, 0.022 * scale, 6, 10, Math.PI),
      eyeMat,
    );
    mouth.rotation.y = Math.PI / 2;
    mouth.position.set(x + 0.045 * scale, y - 0.14 * scale, 0);
    parent.add(mouth);
  }
}

function addStubbyLimbs(parent: THREE.Object3D, color: number, armY = 0.5, armZ = 0.48): void {
  const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.55 });
  const footGeo = new THREE.CapsuleGeometry(0.085, 0.08, 6, 8);
  const armGeo = new THREE.CapsuleGeometry(0.068, 0.1, 6, 8);
  for (const side of [-1, 1]) {
    const foot = new THREE.Mesh(footGeo, mat);
    foot.rotation.z = Math.PI / 2;
    foot.position.set(0.04, 0.09, side * 0.21);
    foot.castShadow = true;
    parent.add(foot);

    const arm = new THREE.Mesh(armGeo, mat);
    arm.rotation.x = side * 0.65;
    arm.position.set(0.06, armY, side * armZ);
    arm.castShadow = true;
    parent.add(arm);
  }
}

export function createCurvedBoomerangMesh(bladeHex: string, scale = 1.0): THREE.Group {
  const group = new THREE.Group();
  const shape = new THREE.Shape();
  shape.moveTo(-0.44, -0.15);
  shape.quadraticCurveTo(0.14, -0.4, 0.46, 0.22);
  shape.quadraticCurveTo(0.08, -0.02, -0.44, -0.15);

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 0.08,
    bevelEnabled: true,
    bevelThickness: 0.022,
    bevelSize: 0.022,
    bevelSegments: 2,
  });
  geo.rotateX(-Math.PI / 2);
  geo.translate(0, -0.04, 0);

  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(bladeHex),
    roughness: 0.28,
    metalness: 0.15,
    emissive: new THREE.Color(bladeHex),
    emissiveIntensity: 0.2,
  });
  const blade = new THREE.Mesh(geo, mat);
  blade.castShadow = true;
  blade.scale.setScalar(scale);
  group.add(blade);

  return group;
}

export interface FighterRig {
  root: THREE.Group;
  bodyGroup: THREE.Group;
  contactShadow: THREE.Mesh;
  heldRangs: THREE.Group[];
  slashMesh: THREE.Group;
  shieldMesh: THREE.Mesh;
  chargeGroup: THREE.Group;
  chargeFill: THREE.Mesh;
  chargeCone: THREE.Mesh;
  powerupGroup: THREE.Group;
  powerupRings: Map<string, THREE.Mesh>;
}

export function createFighterRig(playerId: number): FighterRig {
  const theme = getCharacter(playerId);
  const root = new THREE.Group();
  const bodyGroup = new THREE.Group();
  root.add(bodyGroup);

  // Soft pastel oval contact shadow directly on the grass
  const contactShadow = new THREE.Mesh(
    new THREE.CircleGeometry(0.56, 20),
    new THREE.MeshBasicMaterial({
      color: 0x3b6340,
      transparent: true,
      opacity: 0.3,
      depthWrite: false,
    }),
  );
  contactShadow.rotation.x = -Math.PI / 2;
  contactShadow.position.y = 0.02;
  root.add(contactShadow);

  const idx = ((playerId % 6) + 6) % 6;

  if (idx === 0) {
    // 0: Avocado (Image 3) — pear-shaped lush green shell, lime flesh, brown pit, happy smile
    addStubbyLimbs(bodyGroup, 0x365314, 0.56, 0.45);
    const shellGeo = new THREE.SphereGeometry(0.5, 18, 14);
    shellGeo.scale(0.84, 1.24, 0.96);
    const shell = new THREE.Mesh(
      shellGeo,
      new THREE.MeshStandardMaterial({ color: 0x58a832, roughness: 0.5 }),
    );
    shell.position.y = 0.62;
    shell.castShadow = true;
    bodyGroup.add(shell);

    const fleshGeo = new THREE.SphereGeometry(0.43, 14, 12);
    fleshGeo.scale(0.38, 1.08, 0.84);
    const flesh = new THREE.Mesh(
      fleshGeo,
      new THREE.MeshStandardMaterial({ color: 0xc2ec66, roughness: 0.45 }),
    );
    flesh.position.set(0.28, 0.6, 0);
    bodyGroup.add(flesh);

    const pitGeo = new THREE.SphereGeometry(0.22, 12, 10);
    pitGeo.scale(0.65, 1.0, 0.96);
    const pit = new THREE.Mesh(
      pitGeo,
      new THREE.MeshStandardMaterial({ color: 0x8b5a2b, roughness: 0.25 }),
    );
    pit.position.set(0.38, 0.44, 0);
    bodyGroup.add(pit);

    addCuteFace(bodyGroup, 0.36, 0.78, 0.17, 'smile', 1.05);
  } else if (idx === 1) {
    // 1: Coffee (Image 3) — cream-white ceramic mug, espresso drip rim, mug handle, goofy wide eyes!
    addStubbyLimbs(bodyGroup, 0x7c6f64, 0.46, 0.46);
    const cup = new THREE.Mesh(
      new THREE.CylinderGeometry(0.46, 0.42, 0.88, 18),
      new THREE.MeshStandardMaterial({ color: 0xf4eee1, roughness: 0.32 }),
    );
    cup.position.y = 0.54;
    cup.castShadow = true;
    bodyGroup.add(cup);

    const handle = new THREE.Mesh(
      new THREE.TorusGeometry(0.24, 0.075, 10, 16, Math.PI * 1.15),
      new THREE.MeshStandardMaterial({ color: 0xe7dfd0, roughness: 0.35 }),
    );
    handle.position.set(-0.42, 0.56, 0);
    handle.rotation.z = Math.PI * 0.45;
    handle.castShadow = true;
    bodyGroup.add(handle);

    const coffeeTop = new THREE.Mesh(
      new THREE.CylinderGeometry(0.41, 0.41, 0.08, 18),
      new THREE.MeshStandardMaterial({ color: 0x5c3a21, roughness: 0.2 }),
    );
    coffeeTop.position.y = 0.96;
    bodyGroup.add(coffeeTop);

    // Cute tiny coffee drip on front lip
    const drip = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.04, 0.14, 4, 6),
      new THREE.MeshStandardMaterial({ color: 0x5c3a21, roughness: 0.22 }),
    );
    drip.position.set(0.45, 0.88, 0.04);
    bodyGroup.add(drip);

    addCuteFace(bodyGroup, 0.43, 0.62, 0.18, 'wide_coffee', 1.05);
  } else if (idx === 2) {
    // 2: Bacon (Image 3) — chunky wavy brick-red & peach-cream striped slab + big toothy grin!
    addStubbyLimbs(bodyGroup, 0x6b2c23, 0.46, 0.44);
    const meatMat = new THREE.MeshStandardMaterial({ color: 0xb84a39, roughness: 0.38 });
    const fatMat = new THREE.MeshStandardMaterial({ color: 0xf2c6a0, roughness: 0.42 });
    const segs = [
      { y: 0.28, x: 0.04 },
      { y: 0.48, x: -0.04 },
      { y: 0.68, x: 0.04 },
      { y: 0.88, x: -0.03 },
    ];
    segs.forEach((seg, sIdx) => {
      const strip = new THREE.Mesh(
        new THREE.BoxGeometry(0.38, 0.22, 0.84),
        sIdx % 2 === 0 ? meatMat : fatMat,
      );
      strip.position.set(seg.x, seg.y, 0);
      strip.rotation.z = (sIdx % 2 === 0 ? 1 : -1) * 0.14;
      strip.castShadow = true;
      bodyGroup.add(strip);
    });
    for (const zSide of [-0.34, 0.34]) {
      const edge = new THREE.Mesh(new THREE.BoxGeometry(0.4, 0.86, 0.18), meatMat);
      edge.position.set(0, 0.58, zSide);
      edge.castShadow = true;
      bodyGroup.add(edge);
    }
    addCuteFace(bodyGroup, 0.22, 0.56, 0.18, 'grin', 1.05);
  } else if (idx === 3) {
    // 3: Donut (Image 3) — plush golden dough torus, glossy hot-pink icing, sprinkles, squiggly mouth!
    addStubbyLimbs(bodyGroup, 0x9c6e3b, 0.46, 0.52);
    const dough = new THREE.Mesh(
      new THREE.TorusGeometry(0.36, 0.2, 14, 22),
      new THREE.MeshStandardMaterial({ color: 0xe6b86a, roughness: 0.55 }),
    );
    dough.position.y = 0.6;
    dough.rotation.y = Math.PI / 2;
    dough.castShadow = true;
    bodyGroup.add(dough);

    const icing = new THREE.Mesh(
      new THREE.TorusGeometry(0.365, 0.175, 12, 22, Math.PI * 1.15),
      new THREE.MeshStandardMaterial({ color: 0xf05ca8, roughness: 0.2 }),
    );
    icing.position.set(0.05, 0.64, 0);
    icing.rotation.y = Math.PI / 2;
    icing.rotation.z = -0.15;
    icing.castShadow = true;
    bodyGroup.add(icing);

    const spCols = [0xfef08a, 0x38bdf8, 0x4ade80, 0xffffff, 0xfb923c];
    const spGeo = new THREE.CapsuleGeometry(0.028, 0.085, 4, 6);
    for (let s = 0; s < 10; s++) {
      const a = 0.2 + (s / 10) * Math.PI * 0.9;
      const sp = new THREE.Mesh(
        spGeo,
        new THREE.MeshStandardMaterial({ color: spCols[s % spCols.length], roughness: 0.3 }),
      );
      sp.position.set(0.2, 0.64 + Math.sin(a) * 0.36, Math.cos(a) * 0.36);
      sp.rotation.set(a, 0.4, 0.8);
      bodyGroup.add(sp);
    }
    addCuteFace(bodyGroup, 0.22, 0.5, 0.22, 'squiggle', 0.95);
  } else if (idx === 4) {
    // 4: Sushi (Image 3) — dark charcoal nori roll, white rice top, salmon + green veggie crown, happy face!
    addStubbyLimbs(bodyGroup, 0x1e242b, 0.46, 0.48);
    const nori = new THREE.Mesh(
      new THREE.CylinderGeometry(0.47, 0.47, 0.76, 18),
      new THREE.MeshStandardMaterial({ color: 0x2b333a, roughness: 0.65 }),
    );
    nori.position.y = 0.52;
    nori.castShadow = true;
    bodyGroup.add(nori);

    const riceTop = new THREE.Mesh(
      new THREE.CylinderGeometry(0.43, 0.44, 0.14, 18),
      new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.6 }),
    );
    riceTop.position.y = 0.9;
    bodyGroup.add(riceTop);

    const salmon = new THREE.Mesh(
      new THREE.BoxGeometry(0.24, 0.2, 0.24),
      new THREE.MeshStandardMaterial({ color: 0xf05246, roughness: 0.3 }),
    );
    salmon.position.set(0.04, 1.0, -0.06);
    salmon.rotation.y = 0.4;
    bodyGroup.add(salmon);

    const leaf = new THREE.Mesh(
      new THREE.BoxGeometry(0.14, 0.28, 0.12),
      new THREE.MeshStandardMaterial({ color: 0x62cf55, roughness: 0.4 }),
    );
    leaf.position.set(-0.08, 1.06, 0.1);
    leaf.rotation.z = 0.25;
    bodyGroup.add(leaf);

    addCuteFace(bodyGroup, 0.45, 0.58, 0.18, 'smile', 1.05);
  } else {
    // 5: Eggplant (Image 3) — chubby glossy purple teardrop, bright lime calyx cap & stem, cute determined frown!
    addStubbyLimbs(bodyGroup, 0x3f2373, 0.46, 0.45);
    const bulbGeo = new THREE.SphereGeometry(0.47, 18, 14);
    bulbGeo.scale(0.95, 1.24, 0.95);
    const bulb = new THREE.Mesh(
      bulbGeo,
      new THREE.MeshStandardMaterial({ color: 0x6b45a8, roughness: 0.22, metalness: 0.05 }),
    );
    bulb.position.y = 0.58;
    bulb.castShadow = true;
    bodyGroup.add(bulb);

    const capMat = new THREE.MeshStandardMaterial({ color: 0x7bd44c, roughness: 0.45 });
    const cap = new THREE.Mesh(new THREE.ConeGeometry(0.4, 0.28, 6), capMat);
    cap.position.y = 1.1;
    cap.castShadow = true;
    bodyGroup.add(cap);

    const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.085, 0.26, 8), capMat);
    stem.position.set(-0.04, 1.28, 0);
    stem.rotation.z = 0.3;
    bodyGroup.add(stem);

    addCuteFace(bodyGroup, 0.42, 0.62, 0.17, 'frown', 1.05);
  }

  // Held boomerangs tucked at sides (up to 2)
  const heldRangs: THREE.Group[] = [];
  for (let h = 0; h < 2; h++) {
    const side = h === 0 ? 1 : -1;
    const rang = createCurvedBoomerangMesh(theme.blade, 0.82);
    rang.position.set(0.22, 0.54, side * 0.58);
    rang.rotation.set(0.3 * side, 0.35 * side, 0);
    bodyGroup.add(rang);
    heldRangs.push(rang);
  }

  // Sweeping 3D crescent melee slash mesh
  const slashMesh = new THREE.Group();
  const slashArc = Math.PI * 0.96;
  const bladeSector = new THREE.Mesh(
    new THREE.RingGeometry(0.55, 1.9, 24, 1, -slashArc * 0.5, slashArc),
    new THREE.MeshBasicMaterial({
      color: new THREE.Color(theme.blade),
      transparent: true,
      opacity: 0.55,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  bladeSector.rotation.x = -Math.PI / 2;
  bladeSector.position.y = 0.52;
  slashMesh.add(bladeSector);

  const bladeRim = new THREE.Mesh(
    new THREE.RingGeometry(1.74, 1.94, 24, 1, -slashArc * 0.5, slashArc),
    new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.95,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  bladeRim.rotation.x = -Math.PI / 2;
  bladeRim.position.y = 0.55;
  slashMesh.add(bladeRim);
  slashMesh.visible = false;
  root.add(slashMesh);

  // Glossy translucent 3D Shield bubble
  const shieldMesh = new THREE.Mesh(
    new THREE.SphereGeometry(0.84, 22, 16),
    new THREE.MeshPhysicalMaterial({
      color: 0x5eead4,
      emissive: 0x38bdf8,
      emissiveIntensity: 0.3,
      transparent: true,
      opacity: 0.34,
      roughness: 0.06,
      metalness: 0.08,
      depthWrite: false,
    }),
  );
  shieldMesh.position.y = 0.6;
  shieldMesh.visible = false;
  root.add(shieldMesh);

  // Charge stance ring + crisp floor aim guide cone
  const chargeGroup = new THREE.Group();
  const chargeBg = new THREE.Mesh(
    new THREE.RingGeometry(0.68, 0.84, 28),
    new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.4,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  chargeBg.rotation.x = -Math.PI / 2;
  chargeBg.position.y = 0.05;
  chargeGroup.add(chargeBg);

  const chargeFill = new THREE.Mesh(
    new THREE.RingGeometry(0.68, 0.86, 28),
    new THREE.MeshBasicMaterial({
      color: 0xfef08a,
      transparent: true,
      opacity: 0.92,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  chargeFill.rotation.x = -Math.PI / 2;
  chargeFill.position.y = 0.06;
  chargeGroup.add(chargeFill);

  const coneShape = new THREE.Shape();
  coneShape.moveTo(0.68, -0.18);
  coneShape.lineTo(3.4, -0.5);
  coneShape.lineTo(3.4, 0.5);
  coneShape.lineTo(0.68, 0.18);
  coneShape.closePath();
  const chargeCone = new THREE.Mesh(
    new THREE.ShapeGeometry(coneShape),
    new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.36,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  chargeCone.rotation.x = -Math.PI / 2;
  chargeCone.position.y = 0.05;
  chargeGroup.add(chargeCone);
  chargeGroup.visible = false;
  root.add(chargeGroup);

  // Floating overhead power-up gems
  const powerupGroup = new THREE.Group();
  powerupGroup.position.y = 1.56;
  root.add(powerupGroup);

  const powerupRings = new Map<string, THREE.Mesh>();
  Object.entries(POWERUP_META).forEach(([kind, meta]) => {
    const gem = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.15, 0),
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(meta.color),
        emissive: new THREE.Color(meta.color),
        emissiveIntensity: 0.5,
        roughness: 0.2,
      }),
    );
    gem.visible = false;
    powerupGroup.add(gem);
    powerupRings.set(kind, gem);
  });

  return {
    root,
    bodyGroup,
    contactShadow,
    heldRangs,
    slashMesh,
    shieldMesh,
    chargeGroup,
    chargeFill,
    chargeCone,
    powerupGroup,
    powerupRings,
  };
}

export function createSlicedHalfMesh(playerId: number, side: -1 | 1): THREE.Group {
  const theme = getCharacter(playerId);
  const g = new THREE.Group();
  const hemi = new THREE.Mesh(
    new THREE.SphereGeometry(0.43, 12, 10, 0, Math.PI * 2, side > 0 ? 0 : Math.PI * 0.5, Math.PI * 0.5),
    new THREE.MeshStandardMaterial({ color: new THREE.Color(theme.body), roughness: 0.38 }),
  );
  hemi.castShadow = true;
  g.add(hemi);

  const cap = new THREE.Mesh(
    new THREE.CircleGeometry(0.43, 14),
    new THREE.MeshStandardMaterial({
      color: new THREE.Color(theme.accent),
      roughness: 0.28,
      side: THREE.DoubleSide,
    }),
  );
  cap.rotation.x = side > 0 ? Math.PI / 2 : -Math.PI / 2;
  g.add(cap);
  return g;
}

export function createPowerupBookMesh(kind: string): THREE.Group {
  // Radiant upright floating power-up book with bright cyan-white aura (Image 1!)
  const meta = POWERUP_META[kind] ?? { label: kind, emoji: '★', color: '#38bdf8', short: '?' };
  const accentCol = new THREE.Color(meta.color);
  const g = new THREE.Group();

  // Soft glowing cyan-white vertical aura halo
  const glowSphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.72, 16, 12),
    new THREE.MeshBasicMaterial({
      color: 0x67e8f9,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
    }),
  );
  glowSphere.scale.set(0.9, 1.25, 0.9);
  glowSphere.position.y = 0.82;
  g.add(glowSphere);

  const floorRing = new THREE.Mesh(
    new THREE.RingGeometry(0.38, 0.62, 24),
    new THREE.MeshBasicMaterial({
      color: 0xe0f2fe,
      transparent: true,
      opacity: 0.72,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  floorRing.rotation.x = -Math.PI / 2;
  floorRing.position.y = 0.04;
  g.add(floorRing);

  // Upright cute floating book!
  const book = new THREE.Group();
  book.position.y = 0.82;

  const cover = new THREE.Mesh(
    new THREE.BoxGeometry(0.24, 0.86, 0.64),
    new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      emissive: 0x22d3ee,
      emissiveIntensity: 0.35,
      roughness: 0.25,
    }),
  );
  cover.castShadow = true;
  book.add(cover);

  const pages = new THREE.Mesh(
    new THREE.BoxGeometry(0.16, 0.78, 0.58),
    new THREE.MeshStandardMaterial({
      color: 0xffffff,
      emissive: 0xffffff,
      emissiveIntensity: 0.3,
      roughness: 0.4,
    }),
  );
  pages.position.x = 0.06;
  book.add(pages);

  // Colored bookmark ribbon + floating top gem matching the specific power-up
  const bookmark = new THREE.Mesh(
    new THREE.BoxGeometry(0.08, 0.22, 0.12),
    new THREE.MeshStandardMaterial({
      color: accentCol,
      emissive: accentCol,
      emissiveIntensity: 0.45,
    }),
  );
  bookmark.position.set(0.04, 0.46, 0);
  book.add(bookmark);

  // Cute tiny eyes on book spine (just like Image 1!)
  addCuteFace(book, 0.14, -0.04, 0.14, 'smile', 0.58);

  g.add(book);
  g.userData.book = book;
  g.userData.glow = glowSphere;
  return g;
}

function createFloorTexture(arena: ArenaData, biome: BiomePalette): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 1024;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const w = arena.bounds.max_x - arena.bounds.min_x;
    const h = arena.bounds.max_y - arena.bounds.min_y;

    if (biome.isStoneTiled) {
      // Temple: lavender-periwinkle beveled stone courtyard tiles (Image 5 row 3 left!)
      ctx.fillStyle = biome.floorHex;
      ctx.fillRect(0, 0, 1024, 1024);
      const cols = Math.max(8, Math.round(w / 2.2));
      const rows = Math.max(8, Math.round(h / 2.2));
      const cw = 1024 / cols;
      const ch = 1024 / rows;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const n = hash2d(c * 1.7, r * 2.3);
          ctx.fillStyle = n > 0.65 ? biome.floorPatchHex : n < 0.35 ? biome.floorAltHex : biome.floorHex;
          ctx.fillRect(c * cw + 3, r * ch + 3, cw - 6, ch - 6);
          ctx.strokeStyle = 'rgba(255,255,255,0.16)';
          ctx.lineWidth = 2;
          ctx.strokeRect(c * cw + 4, r * ch + 4, cw - 8, ch - 8);
        }
      }
      ctx.strokeStyle = biome.gridLineRgba;
      ctx.lineWidth = 3;
      for (let c = 1; c < cols; c++) {
        ctx.beginPath();
        ctx.moveTo(c * cw, 0);
        ctx.lineTo(c * cw, 1024);
        ctx.stroke();
      }
      for (let r = 1; r < rows; r++) {
        ctx.beginPath();
        ctx.moveTo(0, r * ch);
        ctx.lineTo(1024, r * ch);
        ctx.stroke();
      }
    } else {
      // Sunny pastel lime-green meadow (Images 1, 2, 4!)
      const radGrad = ctx.createRadialGradient(512, 512, 60, 512, 512, 680);
      radGrad.addColorStop(0, biome.floorAltHex);
      radGrad.addColorStop(0.75, biome.floorHex);
      radGrad.addColorStop(1, '#b1e173');
      ctx.fillStyle = radGrad;
      ctx.fillRect(0, 0, 1024, 1024);

      // Soft warm-yellow sunlit meadow patches (#e0ee9c) like Image 2 & Image 4
      ctx.fillStyle = biome.floorPatchHex;
      for (let i = 0; i < 18; i++) {
        const px = 90 + hash2d(i, 1.3) * 844;
        const py = 90 + hash2d(i, 7.9) * 844;
        const rx = 26 + hash2d(i, 3.1) * 58;
        const ry = 18 + hash2d(i, 5.7) * 42;
        const rot = hash2d(i, 9.2) * Math.PI;
        ctx.save();
        ctx.globalAlpha = 0.45;
        ctx.beginPath();
        ctx.ellipse(px, py, rx, ry, rot, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      // Subtle flat dark-sage grass tufts (#5b9156) scattered organically across the meadow
      ctx.fillStyle = biome.tuftHex;
      for (let i = 0; i < 36; i++) {
        const tx = 60 + hash2d(i * 2.1, 4.4) * 904;
        const ty = 60 + hash2d(i * 3.3, 8.1) * 904;
        ctx.save();
        ctx.globalAlpha = 0.55;
        ctx.translate(tx, ty);
        ctx.beginPath();
        ctx.moveTo(-10, 4);
        ctx.lineTo(-14, -6);
        ctx.lineTo(-4, 0);
        ctx.lineTo(0, -10);
        ctx.lineTo(4, 0);
        ctx.lineTo(13, -7);
        ctx.lineTo(9, 4);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }

      // Faint dashed meadow boundary on open edges (Image 4!)
      if (biome.hasOuterMeadowBorder) {
        ctx.strokeStyle = 'rgba(91, 145, 86, 0.34)';
        ctx.lineWidth = 4;
        ctx.setLineDash([16, 14]);
        ctx.strokeRect(10, 10, 1004, 1004);
        ctx.setLineDash([]);
      }
    }
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

function buildExtrudedShapeGeometry(shape: ArenaShape, height: number, bevel = 0.1): THREE.BufferGeometry {
  if (shape.type === 'obb') {
    const s = new THREE.Shape();
    const hw = Math.max(0.05, shape.half_w - bevel * 0.5);
    const hh = Math.max(0.05, shape.half_h - bevel * 0.5);
    s.moveTo(-hw, -hh);
    s.lineTo(hw, -hh);
    s.lineTo(hw, hh);
    s.lineTo(-hw, hh);
    s.closePath();
    const geo = new THREE.ExtrudeGeometry(s, {
      depth: Math.max(0.05, height - bevel),
      bevelEnabled: bevel > 0,
      bevelThickness: bevel,
      bevelSize: bevel * 0.6,
      bevelSegments: 2,
    });
    geo.rotateX(-Math.PI / 2);
    return geo;
  }
  if (shape.type === 'circle') {
    const geo = new THREE.CylinderGeometry(shape.radius * 0.94, shape.radius * 1.02, height, 18);
    geo.translate(0, height * 0.5, 0);
    return geo;
  }
  const s = new THREE.Shape();
  shape.vertices.forEach((v, idx) => {
    if (idx === 0) s.moveTo(v.x, v.y);
    else s.lineTo(v.x, v.y);
  });
  s.closePath();
  const geo = new THREE.ExtrudeGeometry(s, {
    depth: Math.max(0.05, height - bevel),
    bevelEnabled: bevel > 0,
    bevelThickness: bevel,
    bevelSize: bevel * 0.65,
    bevelSegments: 2,
  });
  geo.rotateX(-Math.PI / 2);
  return geo;
}

function createInsetGrassCap(shape: ArenaShape, height: number, grassMat: THREE.Material): THREE.Mesh | null {
  const capH = 0.14;
  if (shape.type === 'obb') {
    const w = Math.max(0.25, shape.half_w * 2 - 0.55);
    const d = Math.max(0.25, shape.half_h * 2 - 0.55);
    const m = new THREE.Mesh(new THREE.BoxGeometry(w, capH, d), grassMat);
    m.position.y = height + capH * 0.45;
    m.receiveShadow = true;
    return m;
  }
  if (shape.type === 'circle') {
    const r = Math.max(0.22, shape.radius - 0.28);
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r * 0.96, r, capH, 16), grassMat);
    m.position.y = height + capH * 0.45;
    m.receiveShadow = true;
    return m;
  }
  if (shape.vertices.length >= 3) {
    let cx = 0;
    let cy = 0;
    for (const v of shape.vertices) {
      cx += v.x;
      cy += v.y;
    }
    cx /= shape.vertices.length;
    cy /= shape.vertices.length;
    const s = new THREE.Shape();
    shape.vertices.forEach((v, idx) => {
      const dx = v.x - cx;
      const dy = v.y - cy;
      const len = Math.hypot(dx, dy) || 1;
      const inset = Math.min(0.34, len * 0.25);
      const nx = cx + dx * ((len - inset) / len);
      const ny = cy + dy * ((len - inset) / len);
      if (idx === 0) s.moveTo(nx, ny);
      else s.lineTo(nx, ny);
    });
    s.closePath();
    const geo = new THREE.ExtrudeGeometry(s, {
      depth: capH,
      bevelEnabled: true,
      bevelThickness: 0.04,
      bevelSize: 0.04,
      bevelSegments: 1,
    });
    geo.rotateX(-Math.PI / 2);
    const m = new THREE.Mesh(geo, grassMat);
    m.position.y = height + 0.02;
    m.receiveShadow = true;
    return m;
  }
  return null;
}

function createBambooCluster3D(radius: number): THREE.Group {
  const g = new THREE.Group();
  const stalkMat = new THREE.MeshStandardMaterial({ color: 0x59ab4d, roughness: 0.48 });
  const nodeMat = new THREE.MeshStandardMaterial({ color: 0x86dc6c, roughness: 0.45 });
  const leafMat = new THREE.MeshStandardMaterial({ color: 0x4b9442, roughness: 0.55, side: THREE.DoubleSide });

  const count = radius >= 0.65 ? 3 : 2;
  for (let i = 0; i < count; i++) {
    const ang = (i / count) * Math.PI * 2 + 0.5;
    const offR = count > 1 ? Math.min(0.32, radius * 0.45) : 0;
    const h = 2.0 + (i % 2) * 0.55;
    const stalk = new THREE.Group();
    stalk.position.set(Math.cos(ang) * offR, 0, Math.sin(ang) * offR);
    stalk.rotation.z = (i - 0.5) * 0.08;

    const cyl = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.13, h, 8), stalkMat);
    cyl.position.y = h * 0.5;
    cyl.castShadow = true;
    stalk.add(cyl);

    // Bamboo node rings + sharp jutting leaf blades (Image 1 & Image 2!)
    for (let seg = 1; seg <= 3; seg++) {
      const ny = (seg / 4) * h;
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.125, 0.026, 6, 10), nodeMat);
      ring.rotation.x = Math.PI / 2;
      ring.position.y = ny;
      stalk.add(ring);

      if (seg >= 2) {
        for (const side of [-1, 1]) {
          const leaf = new THREE.Mesh(new THREE.ConeGeometry(0.08, 0.48, 4), leafMat);
          leaf.position.set(side * 0.22, ny + 0.08, (seg % 2 === 0 ? 1 : -1) * 0.1);
          leaf.rotation.z = -side * 1.15;
          leaf.rotation.y = seg * 1.2;
          stalk.add(leaf);
        }
      }
    }
    g.add(stalk);
  }
  return g;
}

function createBlossomTree3D(canopyHex: string, scale = 1.0): THREE.Group {
  const tree = new THREE.Group();
  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x8b81a6, roughness: 0.72 });
  const canopyColor = new THREE.Color(canopyHex);
  const canopyMat = new THREE.MeshStandardMaterial({
    color: canopyColor,
    roughness: 0.62,
    flatShading: true,
  });
  const canopyHiMat = new THREE.MeshStandardMaterial({
    color: canopyColor.clone().offsetHSL(0.01, 0.04, 0.07),
    roughness: 0.58,
    flatShading: true,
  });

  // Lavender-grey tapered trunk (Image 1 & Image 4!)
  const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.28 * scale, 0.42 * scale, 1.55 * scale, 8), trunkMat);
  trunk.position.y = 0.75 * scale;
  trunk.castShadow = true;
  tree.add(trunk);

  // Clustered lush coral-red / sakura-pink / golden-ochre puffs
  const puffs = [
    { x: 0, y: 2.15, z: 0, r: 1.05, hi: true },
    { x: 0.65, y: 1.85, z: 0.35, r: 0.72, hi: false },
    { x: -0.62, y: 1.9, z: 0.28, r: 0.75, hi: false },
    { x: 0.1, y: 1.85, z: -0.66, r: 0.78, hi: false },
    { x: 0.2, y: 2.65, z: -0.15, r: 0.68, hi: true },
  ];
  for (const pf of puffs) {
    const m = new THREE.Mesh(new THREE.IcosahedronGeometry(pf.r * scale, 1), pf.hi ? canopyHiMat : canopyMat);
    m.position.set(pf.x * scale, pf.y * scale, pf.z * scale);
    m.castShadow = true;
    m.receiveShadow = true;
    tree.add(m);
  }

  // Scattered fallen petals on the grass around the trunk!
  const petalMat = new THREE.MeshBasicMaterial({ color: canopyColor, side: THREE.DoubleSide });
  const petalGeo = new THREE.CircleGeometry(0.12 * scale, 6);
  for (let p = 0; p < 12; p++) {
    const a = (p / 12) * Math.PI * 2 + 0.3;
    const dist = (0.75 + hash2d(p, scale * 3.1) * 0.95) * scale;
    const petal = new THREE.Mesh(petalGeo, petalMat);
    petal.rotation.x = -Math.PI / 2;
    petal.position.set(Math.cos(a) * dist, 0.03, Math.sin(a) * dist);
    tree.add(petal);
  }

  return tree;
}

export function buildArena3D(arena: ArenaData): {
  group: THREE.Group;
  biome: BiomePalette;
  propMeshes: Map<string, THREE.Object3D>;
  waterMeshes: THREE.Mesh[];
  dispose: () => void;
} {
  const biome = getArenaBiome(arena);
  const group = new THREE.Group();
  const propMeshes = new Map<string, THREE.Object3D>();
  const waterMeshes: THREE.Mesh[] = [];
  const disposableTex: THREE.Texture[] = [];

  const w = arena.bounds.max_x - arena.bounds.min_x;
  const h = arena.bounds.max_y - arena.bounds.min_y;
  const midX = (arena.bounds.min_x + arena.bounds.max_x) * 0.5;
  const midY = (arena.bounds.min_y + arena.bounds.max_y) * 0.5;

  // 1. Arena floor deck
  const floorTex = createFloorTexture(arena, biome);
  disposableTex.push(floorTex);

  if (biome.kind === 'meadow') {
    // Seamless sunlit meadow flush with the outer meadow (Images 1, 2, 4!)
    const deck = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.92 }),
    );
    deck.rotation.x = -Math.PI / 2;
    deck.position.set(midX, 0.0, -midY);
    deck.receiveShadow = true;
    group.add(deck);

    // Decorative autumn coral / sakura pink trees & bamboo framing the outer meadow!
    const decoSpots: Array<{ x: number; y: number; kind: 'tree1' | 'tree2' | 'bamboo' }> = [
      { x: arena.bounds.min_x - 3.6, y: arena.bounds.max_y + 1.8, kind: 'tree1' },
      { x: arena.bounds.max_x + 3.6, y: arena.bounds.max_y + 2.0, kind: 'tree2' },
      { x: arena.bounds.min_x - 4.0, y: 0.5, kind: 'tree2' },
      { x: arena.bounds.max_x + 4.2, y: -1.5, kind: 'tree1' },
      { x: arena.bounds.min_x - 3.2, y: arena.bounds.min_y - 2.6, kind: 'bamboo' },
      { x: arena.bounds.max_x + 3.2, y: arena.bounds.min_y - 2.4, kind: 'tree2' },
      { x: midX - 5.5, y: arena.bounds.max_y + 2.8, kind: 'bamboo' },
      { x: midX + 5.0, y: arena.bounds.max_y + 3.0, kind: 'bamboo' },
    ];
    for (const sp of decoSpots) {
      const obj =
        sp.kind === 'bamboo'
          ? createBambooCluster3D(0.75)
          : createBlossomTree3D(
              sp.kind === 'tree1' ? biome.treePrimaryHex : biome.treeSecondaryHex,
              1.15,
            );
      obj.position.set(sp.x, 0, -sp.y);
      group.add(obj);
    }
  } else {
    // Raised island / stone temple platform over misty pastel teal water (Image 5!)
    const deck = new THREE.Mesh(
      new THREE.BoxGeometry(w, 0.4, h),
      new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.85 }),
    );
    deck.position.set(midX, -0.2, -midY);
    deck.receiveShadow = true;
    group.add(deck);

    const rim = new THREE.Mesh(
      new THREE.BoxGeometry(w + 0.85, 1.35, h + 0.85),
      new THREE.MeshStandardMaterial({ color: new THREE.Color(biome.rimHex), roughness: 0.72 }),
    );
    rim.position.set(midX, -0.78, -midY);
    rim.receiveShadow = true;
    group.add(rim);

    const cliffUnder = new THREE.Mesh(
      new THREE.BoxGeometry(w + 1.5, 2.8, h + 1.5),
      new THREE.MeshStandardMaterial({ color: new THREE.Color(biome.cliffUnderHex), roughness: 0.82 }),
    );
    cliffUnder.position.set(midX, -2.55, -midY);
    group.add(cliffUnder);

    // Crisp white shoreline foam outline around island cliff!
    const foam = new THREE.Mesh(
      new THREE.RingGeometry(0.5, 0.52, 4),
      new THREE.MeshBasicMaterial({ color: 0xe0f2fe, transparent: true, opacity: 0.7, side: THREE.DoubleSide }),
    );
    foam.visible = false;
    const foamBorder = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(w + 1.9, 0.04, h + 1.9)),
      new THREE.LineBasicMaterial({ color: 0xe0f2fe, transparent: true, opacity: 0.78 }),
    );
    foamBorder.position.set(midX, -1.55, -midY);
    group.add(foamBorder);
  }

  // 2. Solid walls (iconic periwinkle stone walls, grass-capped rock mesas, bamboo, trees, bushes)
  const wallSideMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(biome.wallSideHex),
    roughness: 0.65,
  });
  const wallTopMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(biome.wallTopHex),
    roughness: 0.55,
  });
  const grassCapMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(biome.grassCapHex),
    roughness: 0.72,
  });
  const bushMat = new THREE.MeshStandardMaterial({
    color: 0x5da84e,
    roughness: 0.62,
    flatShading: true,
  });
  const tuftMat = new THREE.MeshStandardMaterial({ color: new THREE.Color(biome.tuftHex), roughness: 0.7 });
  const poleMat = new THREE.MeshStandardMaterial({ color: 0x8b6f5c, roughness: 0.65 });

  for (const wall of arena.solid_walls) {
    const kind = classifyWallShape(wall, biome.kind);

    if (kind === 'bamboo') {
      const cx = wall.type === 'polygon' ? wall.vertices[0].x : wall.cx;
      const cy = wall.type === 'polygon' ? wall.vertices[0].y : wall.cy;
      const r = wall.type === 'circle' ? wall.radius : 0.6;
      const b = createBambooCluster3D(r);
      b.position.set(cx, 0, -cy);
      group.add(b);
      continue;
    }

    if (kind === 'tree_autumn' || kind === 'tree_sakura' || kind === 'tree_yellow' || kind === 'tree_green') {
      const cx = wall.type === 'polygon' ? wall.vertices[0].x : wall.cx;
      const cy = wall.type === 'polygon' ? wall.vertices[0].y : wall.cy;
      const r = wall.type === 'circle' ? Math.max(0.75, Math.min(1.4, wall.radius)) : 0.95;
      const col =
        kind === 'tree_yellow'
          ? '#e5a938'
          : kind === 'tree_sakura'
            ? '#f27999'
            : kind === 'tree_green'
              ? '#64b84e'
              : '#de604c';
      const t = createBlossomTree3D(col, r);
      t.position.set(cx, 0, -cy);
      group.add(t);
      continue;
    }

    if (kind === 'bush') {
      const cx = wall.type === 'polygon' ? wall.vertices[0].x : wall.cx;
      const cy = wall.type === 'polygon' ? wall.vertices[0].y : wall.cy;
      const r = wall.type === 'circle' ? Math.max(0.45, wall.radius) : wall.type === 'obb' ? Math.min(wall.half_w, wall.half_h) : 0.65;
      const bg = new THREE.Group();
      bg.position.set(cx, 0, -cy);
      const b1 = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 0.92, 1), bushMat);
      b1.position.y = r * 0.6;
      b1.castShadow = true;
      bg.add(b1);
      const b2 = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 0.62, 0), bushMat);
      b2.position.set(r * 0.35, r * 0.78, -r * 0.25);
      bg.add(b2);
      group.add(bg);
      continue;
    }

    if (kind === 'pole') {
      const cx = wall.type === 'polygon' ? wall.vertices[0].x : wall.cx;
      const cy = wall.type === 'polygon' ? wall.vertices[0].y : wall.cy;
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.18, 2.2, 8), poleMat);
      pole.position.set(cx, 1.1, -cy);
      pole.castShadow = true;
      group.add(pole);
      continue;
    }

    // Periwinkle stone wall, tall pillar/statue, raised garden bed, OR grass-capped rock mesa!
    const isMesa = kind === 'rock_mesa' || kind === 'garden_bed';
    const wallHeight =
      kind === 'stone_pillar'
        ? 2.2
        : kind === 'garden_bed'
          ? 0.65
          : kind === 'rock_mesa'
            ? 1.52
            : 1.32;
    const geo = buildExtrudedShapeGeometry(wall, wallHeight, 0.1);
    const mesh = new THREE.Mesh(geo, [wallTopMat, wallSideMat]);
    mesh.castShadow = true;
    mesh.receiveShadow = true;

    if (wall.type === 'obb') {
      mesh.position.set(wall.cx, 0, -wall.cy);
      mesh.rotation.y = wall.angle_rad;
      if (isMesa) {
        const cap = createInsetGrassCap(wall, wallHeight, grassCapMat);
        if (cap) mesh.add(cap);
      } else {
        // Tiny sage grass tuft tucked along base of meadow walls (Image 4!)
        if (biome.kind !== 'temple' && wall.half_w > 1.2) {
          const tuft = new THREE.Mesh(new THREE.ConeGeometry(0.22, 0.34, 5), tuftMat);
          tuft.position.set(wall.half_w * 0.45, 0.16, wall.half_h + 0.1);
          mesh.add(tuft);
        }
      }
    } else if (wall.type === 'circle') {
      mesh.position.set(wall.cx, 0, -wall.cy);
      if (isMesa) {
        const cap = createInsetGrassCap(wall, wallHeight, grassCapMat);
        if (cap) mesh.add(cap);
      }
    } else if (isMesa) {
      const cap = createInsetGrassCap(wall, wallHeight, grassCapMat);
      if (cap) group.add(cap);
    }

    group.add(mesh);
  }

  // 3. Breakable props (muted plum-brown wooden crates & warm terracotta pots matching Image 2!)
  const crateFrameMat = new THREE.MeshStandardMaterial({ color: 0x7a546d, roughness: 0.68 });
  const cratePanelMat = new THREE.MeshStandardMaterial({ color: 0x9c7182, roughness: 0.72 });
  const potMat = new THREE.MeshStandardMaterial({ color: 0x8c584c, roughness: 0.5 });
  const potRimMat = new THREE.MeshStandardMaterial({ color: 0xa66d5e, roughness: 0.45 });

  for (const prop of arena.breakable_props) {
    const obj = buildProp3D(prop, crateFrameMat, cratePanelMat, potMat, potRimMat, bushMat);
    group.add(obj);
    propMeshes.set(prop.id, obj);
  }

  // 4. Lethal hazards (recessed bright turquoise water ponds/trenches with crisp white foam edges)
  for (const haz of arena.lethal_hazards) {
    const obj = buildHazard3D(haz, biome);
    group.add(obj.root);
    if (obj.waterMesh) waterMeshes.push(obj.waterMesh);
  }

  return {
    group,
    biome,
    propMeshes,
    waterMeshes,
    dispose: () => {
      disposableTex.forEach((t) => t.dispose());
    },
  };
}

function buildProp3D(
  prop: BreakableProp,
  frameMat: THREE.Material,
  panelMat: THREE.Material,
  potMat: THREE.Material,
  potRimMat: THREE.Material,
  bushMat: THREE.Material,
): THREE.Object3D {
  const k = prop.kind.toLowerCase();
  const isPot = k.includes('pot') || k.includes('vase') || k.includes('urn');
  const isBush = k.includes('bush') || k.includes('bamboo') || k.includes('hedge');
  const g = new THREE.Group();

  const shape = prop.shape;
  const cx = shape.type === 'polygon' ? 0 : shape.cx;
  const cy = shape.type === 'polygon' ? 0 : shape.cy;
  g.position.set(cx, 0, -cy);

  if (isPot) {
    const r = shape.type === 'circle' ? shape.radius : shape.type === 'obb' ? Math.min(shape.half_w, shape.half_h) : 0.46;
    const pts = [
      new THREE.Vector2(0.01, 0),
      new THREE.Vector2(r * 0.68, 0.05),
      new THREE.Vector2(r * 1.02, 0.46),
      new THREE.Vector2(r * 0.62, 0.86),
      new THREE.Vector2(r * 0.78, 1.04),
      new THREE.Vector2(r * 0.54, 1.04),
    ];
    const pot = new THREE.Mesh(new THREE.LatheGeometry(pts, 14), potMat);
    pot.castShadow = true;
    pot.receiveShadow = true;
    g.add(pot);

    const rim = new THREE.Mesh(new THREE.TorusGeometry(r * 0.66, 0.06, 8, 14), potRimMat);
    rim.rotation.x = Math.PI / 2;
    rim.position.y = 1.02;
    g.add(rim);
  } else if (isBush) {
    const r = shape.type === 'circle' ? shape.radius : 0.65;
    const b1 = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 0.9, 1), bushMat);
    b1.position.y = r * 0.62;
    b1.castShadow = true;
    g.add(b1);
  } else if (shape.type === 'obb') {
    // Muted plum-brown wooden crate (Image 2!)
    g.rotation.y = shape.angle_rad;
    const w = shape.half_w * 2;
    const d = shape.half_h * 2;
    const h = Math.min(1.18, Math.max(0.88, (w + d) * 0.44));
    const core = new THREE.Mesh(new THREE.BoxGeometry(w * 0.92, h * 0.94, d * 0.92), panelMat);
    core.position.y = h * 0.5;
    core.castShadow = true;
    core.receiveShadow = true;
    g.add(core);

    // Outer plum-brown wooden border beams + diagonal brace on top
    const topFrame = new THREE.Mesh(new THREE.BoxGeometry(w, 0.14, d), frameMat);
    topFrame.position.y = h - 0.06;
    topFrame.castShadow = true;
    g.add(topFrame);

    const topInset = new THREE.Mesh(new THREE.BoxGeometry(w * 0.76, 0.06, d * 0.76), panelMat);
    topInset.position.y = h + 0.01;
    g.add(topInset);

    const diag = Math.hypot(w, d) * 0.68;
    const brace = new THREE.Mesh(new THREE.BoxGeometry(diag, 0.06, 0.14), frameMat);
    brace.position.y = h + 0.03;
    brace.rotation.y = Math.atan2(d, w);
    g.add(brace);
  } else {
    const geo = buildExtrudedShapeGeometry(shape, 0.95, 0.04);
    const mesh = new THREE.Mesh(geo, frameMat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    g.add(mesh);
  }

  return g;
}

function buildHazard3D(haz: LethalHazard, biome: BiomePalette): { root: THREE.Group; waterMesh: THREE.Mesh | null } {
  const root = new THREE.Group();
  const isWater = haz.kind === 'water';

  const geo = buildExtrudedShapeGeometry(haz.shape, 0.12, 0);
  const mat = isWater
    ? new THREE.MeshStandardMaterial({
        color: new THREE.Color(biome.waterHex),
        emissive: new THREE.Color(biome.waterDeepHex),
        emissiveIntensity: 0.25,
        roughness: 0.16,
        metalness: 0.12,
      })
    : new THREE.MeshStandardMaterial({ color: 0x3b486b, roughness: 0.85 });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.y = -0.04;
  if (haz.shape.type === 'obb') {
    mesh.position.set(haz.shape.cx, -0.04, -haz.shape.cy);
    mesh.rotation.y = haz.shape.angle_rad;
  } else if (haz.shape.type === 'circle') {
    mesh.position.set(haz.shape.cx, -0.04, -haz.shape.cy);
  }
  root.add(mesh);

  // Crisp bright white shoreline foam outline
  const edgeLine = new THREE.LineSegments(
    new THREE.EdgesGeometry(geo),
    new THREE.LineBasicMaterial({ color: isWater ? 0xf0fdfa : 0x7c85c4 }),
  );
  edgeLine.position.copy(mesh.position);
  edgeLine.rotation.copy(mesh.rotation);
  edgeLine.position.y = 0.07;
  root.add(edgeLine);

  return { root, waterMesh: isWater ? mesh : null };
}
