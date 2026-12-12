import * as THREE from 'three';
import {
  getCharacter,
  POWERUP_META,
  type ArenaData,
  type ArenaShape,
  type BreakableProp,
  type LethalHazard,
} from './types';

function addCuteEyes(parent: THREE.Object3D, x: number, y: number, spreadZ: number, scale = 1): void {
  const whiteGeo = new THREE.SphereGeometry(0.11 * scale, 10, 10);
  const pupilGeo = new THREE.SphereGeometry(0.062 * scale, 8, 8);
  const glintGeo = new THREE.SphereGeometry(0.025 * scale, 6, 6);
  const whiteMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.25 });
  const pupilMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.15 });
  const glintMat = new THREE.MeshBasicMaterial({ color: 0xffffff });

  for (const side of [-1, 1]) {
    const eye = new THREE.Group();
    eye.position.set(x, y, side * spreadZ);

    const w = new THREE.Mesh(whiteGeo, whiteMat);
    eye.add(w);

    const p = new THREE.Mesh(pupilGeo, pupilMat);
    p.position.set(0.068 * scale, 0.01 * scale, 0);
    eye.add(p);

    const g = new THREE.Mesh(glintGeo, glintMat);
    g.position.set(0.115 * scale, 0.045 * scale, side * 0.02 * scale);
    eye.add(g);

    parent.add(eye);
  }
}

function addStubbyFeet(parent: THREE.Object3D, color: number): void {
  const footGeo = new THREE.SphereGeometry(0.12, 8, 8);
  footGeo.scale(1.25, 0.7, 0.9);
  const footMat = new THREE.MeshStandardMaterial({ color, roughness: 0.6 });
  for (const side of [-1, 1]) {
    const f = new THREE.Mesh(footGeo, footMat);
    f.position.set(0.04, 0.08, side * 0.2);
    f.castShadow = true;
    parent.add(f);
  }
}

export function createCurvedBoomerangMesh(bladeHex: string, scale = 1.0): THREE.Group {
  const group = new THREE.Group();
  const shape = new THREE.Shape();
  shape.moveTo(-0.42, -0.14);
  shape.quadraticCurveTo(0.12, -0.38, 0.44, 0.2);
  shape.quadraticCurveTo(0.08, -0.02, -0.42, -0.14);

  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 0.07,
    bevelEnabled: true,
    bevelThickness: 0.02,
    bevelSize: 0.02,
    bevelSegments: 2,
  });
  geo.rotateX(-Math.PI / 2);
  geo.translate(0, -0.035, 0);

  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(bladeHex),
    roughness: 0.3,
    metalness: 0.25,
    emissive: new THREE.Color(bladeHex),
    emissiveIntensity: 0.12,
  });
  const blade = new THREE.Mesh(geo, mat);
  blade.castShadow = true;
  blade.scale.setScalar(scale);
  group.add(blade);

  // Dark edge highlight strip
  const edgeMat = new THREE.MeshBasicMaterial({ color: 0x0f172a, wireframe: false });
  const core = new THREE.Mesh(new THREE.CylinderGeometry(0.06 * scale, 0.06 * scale, 0.1 * scale, 8), edgeMat);
  core.position.set(0.08 * scale, 0, 0.04 * scale);
  group.add(core);

  return group;
}

export interface FighterRig {
  root: THREE.Group;
  bodyGroup: THREE.Group;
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

  const idx = ((playerId % 6) + 6) % 6;

  if (idx === 0) {
    // 0: Avocado — sculpted pear-oval body, pale flesh, glossy brown pit, eyes
    addStubbyFeet(bodyGroup, 0x365314);
    const shellGeo = new THREE.SphereGeometry(0.48, 16, 14);
    shellGeo.scale(0.88, 1.18, 0.96);
    const shellMat = new THREE.MeshStandardMaterial({ color: 0x4d7c0f, roughness: 0.55 });
    const shell = new THREE.Mesh(shellGeo, shellMat);
    shell.position.y = 0.58;
    shell.castShadow = true;
    shell.receiveShadow = true;
    bodyGroup.add(shell);

    const fleshGeo = new THREE.SphereGeometry(0.41, 14, 12);
    fleshGeo.scale(0.35, 1.02, 0.84);
    const fleshMat = new THREE.MeshStandardMaterial({ color: 0xd9f99d, roughness: 0.45 });
    const flesh = new THREE.Mesh(fleshGeo, fleshMat);
    flesh.position.set(0.3, 0.56, 0);
    bodyGroup.add(flesh);

    const pitGeo = new THREE.SphereGeometry(0.21, 12, 10);
    pitGeo.scale(0.65, 1.0, 0.95);
    const pitMat = new THREE.MeshStandardMaterial({ color: 0x713f12, roughness: 0.22, metalness: 0.08 });
    const pit = new THREE.Mesh(pitGeo, pitMat);
    pit.position.set(0.39, 0.44, 0);
    pit.castShadow = true;
    bodyGroup.add(pit);

    addCuteEyes(bodyGroup, 0.36, 0.78, 0.17);
  } else if (idx === 1) {
    // 1: Coffee — ceramic mug with handle, frothy crema top & espresso swirl
    addStubbyFeet(bodyGroup, 0x451a03);
    const cupGeo = new THREE.CylinderGeometry(0.44, 0.37, 0.86, 16);
    const cupMat = new THREE.MeshStandardMaterial({ color: 0xb45309, roughness: 0.32 });
    const cup = new THREE.Mesh(cupGeo, cupMat);
    cup.position.y = 0.52;
    cup.castShadow = true;
    cup.receiveShadow = true;
    bodyGroup.add(cup);

    // Cream ceramic sleeve band
    const band = new THREE.Mesh(
      new THREE.CylinderGeometry(0.43, 0.4, 0.32, 16),
      new THREE.MeshStandardMaterial({ color: 0xfef3c7, roughness: 0.5 }),
    );
    band.position.y = 0.52;
    bodyGroup.add(band);

    // Mug handle on back (-X)
    const handle = new THREE.Mesh(
      new THREE.TorusGeometry(0.22, 0.065, 8, 16, Math.PI * 1.15),
      new THREE.MeshStandardMaterial({ color: 0x92400e, roughness: 0.3 }),
    );
    handle.position.set(-0.4, 0.54, 0);
    handle.rotation.z = Math.PI * 0.45;
    handle.castShadow = true;
    bodyGroup.add(handle);

    // Espresso + latte foam top
    const coffeeTop = new THREE.Mesh(
      new THREE.CylinderGeometry(0.39, 0.39, 0.06, 16),
      new THREE.MeshStandardMaterial({ color: 0x451a03, roughness: 0.2 }),
    );
    coffeeTop.position.y = 0.94;
    bodyGroup.add(coffeeTop);

    const foam = new THREE.Mesh(
      new THREE.SphereGeometry(0.22, 10, 8),
      new THREE.MeshStandardMaterial({ color: 0xfef3c7, roughness: 0.6 }),
    );
    foam.scale.set(1.1, 0.32, 1.1);
    foam.position.set(0.04, 0.97, 0);
    bodyGroup.add(foam);

    addCuteEyes(bodyGroup, 0.39, 0.64, 0.16);
  } else if (idx === 2) {
    // 2: Bacon — wavy upright red meat & creamy fat ribbons
    addStubbyFeet(bodyGroup, 0x7f1d1d);
    const meatMat = new THREE.MeshStandardMaterial({ color: 0xdc2626, roughness: 0.35 });
    const fatMat = new THREE.MeshStandardMaterial({ color: 0xfecaca, roughness: 0.4 });
    const waveOffsets = [
      { y: 0.28, x: 0.04 },
      { y: 0.48, x: -0.05 },
      { y: 0.68, x: 0.05 },
      { y: 0.88, x: -0.04 },
    ];
    waveOffsets.forEach((seg, sIdx) => {
      const strip = new THREE.Mesh(
        new THREE.BoxGeometry(0.38, 0.22, 0.82),
        sIdx % 2 === 0 ? meatMat : fatMat,
      );
      strip.position.set(seg.x, seg.y, 0);
      strip.rotation.z = (sIdx % 2 === 0 ? 1 : -1) * 0.16;
      strip.castShadow = true;
      strip.receiveShadow = true;
      bodyGroup.add(strip);
    });
    // Outer crispy meat edge ribbons
    for (const zSide of [-0.34, 0.34]) {
      const edge = new THREE.Mesh(new THREE.BoxGeometry(0.4, 0.84, 0.16), meatMat);
      edge.position.set(0, 0.58, zSide);
      edge.castShadow = true;
      bodyGroup.add(edge);
    }
    addCuteEyes(bodyGroup, 0.21, 0.68, 0.18);
  } else if (idx === 3) {
    // 3: Donut — chunky dough torus, glossy pink icing, colorful 3D sprinkles
    addStubbyFeet(bodyGroup, 0x831843);
    const dough = new THREE.Mesh(
      new THREE.TorusGeometry(0.34, 0.19, 12, 20),
      new THREE.MeshStandardMaterial({ color: 0xd99b43, roughness: 0.65 }),
    );
    dough.position.y = 0.58;
    dough.rotation.y = Math.PI / 2;
    dough.castShadow = true;
    dough.receiveShadow = true;
    bodyGroup.add(dough);

    const icing = new THREE.Mesh(
      new THREE.TorusGeometry(0.345, 0.165, 10, 20),
      new THREE.MeshStandardMaterial({ color: 0xec4899, roughness: 0.22, metalness: 0.05 }),
    );
    icing.position.set(0.06, 0.6, 0);
    icing.rotation.y = Math.PI / 2;
    icing.castShadow = true;
    bodyGroup.add(icing);

    const sprinkleColors = [0xfef08a, 0x38bdf8, 0x4ade80, 0xfb923c, 0xffffff];
    const spGeo = new THREE.CapsuleGeometry(0.028, 0.09, 4, 6);
    for (let s = 0; s < 10; s++) {
      const a = (s / 10) * Math.PI * 2;
      const sp = new THREE.Mesh(
        spGeo,
        new THREE.MeshStandardMaterial({ color: sprinkleColors[s % sprinkleColors.length], roughness: 0.3 }),
      );
      sp.position.set(0.2, 0.6 + Math.sin(a) * 0.34, Math.cos(a) * 0.34);
      sp.rotation.set(a, 0.4, 0.8);
      bodyGroup.add(sp);
    }
    addCuteEyes(bodyGroup, 0.21, 0.72, 0.22, 0.92);
  } else if (idx === 4) {
    // 4: Sushi — maki roll with nori wrap, plump white rice, bright salmon core
    addStubbyFeet(bodyGroup, 0x7c2d12);
    const nori = new THREE.Mesh(
      new THREE.CylinderGeometry(0.45, 0.45, 0.76, 18),
      new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.75 }),
    );
    nori.position.y = 0.52;
    nori.castShadow = true;
    nori.receiveShadow = true;
    bodyGroup.add(nori);

    const riceTop = new THREE.Mesh(
      new THREE.CylinderGeometry(0.41, 0.42, 0.12, 18),
      new THREE.MeshStandardMaterial({ color: 0xfff7ed, roughness: 0.7 }),
    );
    riceTop.position.y = 0.9;
    riceTop.castShadow = true;
    bodyGroup.add(riceTop);

    const salmon = new THREE.Mesh(
      new THREE.CylinderGeometry(0.22, 0.22, 0.14, 14),
      new THREE.MeshStandardMaterial({ color: 0xf97316, roughness: 0.3 }),
    );
    salmon.position.set(0.03, 0.92, -0.03);
    bodyGroup.add(salmon);

    const cucumber = new THREE.Mesh(
      new THREE.BoxGeometry(0.14, 0.15, 0.14),
      new THREE.MeshStandardMaterial({ color: 0x4ade80, roughness: 0.4 }),
    );
    cucumber.position.set(-0.1, 0.92, 0.12);
    bodyGroup.add(cucumber);

    // Cute orange headband/ribbon across nori
    const band = new THREE.Mesh(
      new THREE.CylinderGeometry(0.465, 0.465, 0.14, 18),
      new THREE.MeshStandardMaterial({ color: 0xf97316, roughness: 0.4 }),
    );
    band.position.y = 0.36;
    bodyGroup.add(band);

    addCuteEyes(bodyGroup, 0.42, 0.65, 0.17);
  } else {
    // 5: Eggplant — glossy purple pear bulb + sculpted leafy green calyx cap & stem
    addStubbyFeet(bodyGroup, 0x3b0764);
    const bulbGeo = new THREE.SphereGeometry(0.45, 16, 14);
    bulbGeo.scale(0.95, 1.24, 0.95);
    const bulb = new THREE.Mesh(
      bulbGeo,
      new THREE.MeshStandardMaterial({ color: 0x7c3aed, roughness: 0.18, metalness: 0.08 }),
    );
    bulb.position.y = 0.56;
    bulb.castShadow = true;
    bulb.receiveShadow = true;
    bodyGroup.add(bulb);

    const capMat = new THREE.MeshStandardMaterial({ color: 0x22c55e, roughness: 0.5 });
    const cap = new THREE.Mesh(new THREE.ConeGeometry(0.36, 0.24, 6), capMat);
    cap.position.y = 1.08;
    cap.castShadow = true;
    bodyGroup.add(cap);

    const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.08, 0.25, 8), capMat);
    stem.position.set(-0.04, 1.25, 0);
    stem.rotation.z = 0.35;
    bodyGroup.add(stem);

    addCuteEyes(bodyGroup, 0.4, 0.66, 0.16);
  }

  // Held boomerangs tucked at sides (up to 2 for Extra Boomerang)
  const heldRangs: THREE.Group[] = [];
  for (let h = 0; h < 2; h++) {
    const side = h === 0 ? 1 : -1;
    const rang = createCurvedBoomerangMesh(theme.blade, 0.78);
    rang.position.set(0.18, 0.52, side * 0.56);
    rang.rotation.set(0.35 * side, 0.3 * side, 0);
    bodyGroup.add(rang);
    heldRangs.push(rang);
  }

  // Sweeping 3D crescent melee slash mesh (attached to root so facing aligns)
  const slashMesh = new THREE.Group();
  const slashArc = Math.PI * 0.95; // ~171 deg matching real game slash!
  const bladeSector = new THREE.Mesh(
    new THREE.RingGeometry(0.55, 1.88, 22, 1, -slashArc * 0.5, slashArc),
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
    new THREE.RingGeometry(1.74, 1.92, 22, 1, -slashArc * 0.5, slashArc),
    new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.92,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  bladeRim.rotation.x = -Math.PI / 2;
  bladeRim.position.y = 0.54;
  slashMesh.add(bladeRim);
  slashMesh.visible = false;
  root.add(slashMesh);

  // Glossy translucent 3D Shield bubble
  const shieldMesh = new THREE.Mesh(
    new THREE.SphereGeometry(0.8, 20, 16),
    new THREE.MeshPhysicalMaterial({
      color: 0x38bdf8,
      emissive: 0x0284c7,
      emissiveIntensity: 0.25,
      transparent: true,
      opacity: 0.34,
      roughness: 0.08,
      metalness: 0.1,
      transmission: 0.2,
      depthWrite: false,
    }),
  );
  shieldMesh.position.y = 0.58;
  shieldMesh.visible = false;
  root.add(shieldMesh);

  // Charge stance ring + floor aim guide cone
  const chargeGroup = new THREE.Group();
  const chargeBg = new THREE.Mesh(
    new THREE.RingGeometry(0.68, 0.82, 28),
    new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.25,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  chargeBg.rotation.x = -Math.PI / 2;
  chargeBg.position.y = 0.05;
  chargeGroup.add(chargeBg);

  const chargeFill = new THREE.Mesh(
    new THREE.RingGeometry(0.68, 0.84, 28),
    new THREE.MeshBasicMaterial({
      color: 0xfde047,
      transparent: true,
      opacity: 0.88,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  chargeFill.rotation.x = -Math.PI / 2;
  chargeFill.position.y = 0.06;
  chargeGroup.add(chargeFill);

  const coneShape = new THREE.Shape();
  coneShape.moveTo(0.65, -0.18);
  coneShape.lineTo(3.2, -0.52);
  coneShape.lineTo(3.2, 0.52);
  coneShape.lineTo(0.65, 0.18);
  coneShape.closePath();
  const chargeCone = new THREE.Mesh(
    new THREE.ShapeGeometry(coneShape),
    new THREE.MeshBasicMaterial({
      color: 0xfef08a,
      transparent: true,
      opacity: 0.3,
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
  powerupGroup.position.y = 1.5;
  root.add(powerupGroup);

  const powerupRings = new Map<string, THREE.Mesh>();
  Object.entries(POWERUP_META).forEach(([kind, meta]) => {
    const gem = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.14, 0),
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(meta.color),
        emissive: new THREE.Color(meta.color),
        emissiveIntensity: 0.45,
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

  // Outer hemisphere of sliced character
  const hemi = new THREE.Mesh(
    new THREE.SphereGeometry(0.42, 12, 10, 0, Math.PI * 2, side > 0 ? 0 : Math.PI * 0.5, Math.PI * 0.5),
    new THREE.MeshStandardMaterial({ color: new THREE.Color(theme.body), roughness: 0.4 }),
  );
  hemi.castShadow = true;
  g.add(hemi);

  // Bright inner sliced cross-section disc!
  const cap = new THREE.Mesh(
    new THREE.CircleGeometry(0.42, 14),
    new THREE.MeshStandardMaterial({
      color: new THREE.Color(theme.accent),
      roughness: 0.3,
      side: THREE.DoubleSide,
    }),
  );
  cap.rotation.x = side > 0 ? Math.PI / 2 : -Math.PI / 2;
  g.add(cap);

  return g;
}

export function createPowerupBookMesh(kind: string): THREE.Group {
  const meta = POWERUP_META[kind] ?? { label: kind, emoji: '★', color: '#fbbf24', short: '?' };
  const col = new THREE.Color(meta.color);
  const g = new THREE.Group();

  // Floor aura ring
  const aura = new THREE.Mesh(
    new THREE.RingGeometry(0.4, 0.62, 24),
    new THREE.MeshBasicMaterial({
      color: col,
      transparent: true,
      opacity: 0.5,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  aura.rotation.x = -Math.PI / 2;
  aura.position.y = 0.04;
  g.add(aura);

  // Floating angled spellbook
  const book = new THREE.Group();
  book.position.y = 0.65;
  book.rotation.z = 0.22;

  const cover = new THREE.Mesh(
    new THREE.BoxGeometry(0.56, 0.14, 0.72),
    new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.45 }),
  );
  cover.castShadow = true;
  book.add(cover);

  const pages = new THREE.Mesh(
    new THREE.BoxGeometry(0.48, 0.1, 0.64),
    new THREE.MeshStandardMaterial({ color: 0xfef9c3, roughness: 0.7 }),
  );
  pages.position.x = 0.03;
  book.add(pages);

  const emblem = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.18, 0),
    new THREE.MeshStandardMaterial({
      color: col,
      emissive: col,
      emissiveIntensity: 0.6,
      roughness: 0.2,
    }),
  );
  emblem.position.y = 0.15;
  book.add(emblem);

  g.add(book);
  g.userData.book = book;
  return g;
}

function createFloorTexture(arena: ArenaData): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    // Warm sunlit bamboo/sandstone courtyard tiles
    const grad = ctx.createLinearGradient(0, 0, 512, 512);
    grad.addColorStop(0, '#ebd8aa');
    grad.addColorStop(0.5, '#e2ca91');
    grad.addColorStop(1, '#d7bc7e');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 512, 512);

    const w = arena.bounds.max_x - arena.bounds.min_x;
    const h = arena.bounds.max_y - arena.bounds.min_y;
    const span = Math.max(w, h);
    const step = span >= 34 ? 4 : 2;
    const cols = Math.max(4, Math.round(w / step));
    const rows = Math.max(4, Math.round(h / step));

    // Subtle alternating plank warmth
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if ((r + c) % 2 === 0) {
          ctx.fillStyle = 'rgba(255, 255, 255, 0.05)';
          ctx.fillRect((c * 512) / cols, (r * 512) / rows, 512 / cols, 512 / rows);
        }
      }
    }

    ctx.strokeStyle = 'rgba(120, 86, 40, 0.18)';
    ctx.lineWidth = 2;
    for (let c = 1; c < cols; c++) {
      const x = (c * 512) / cols;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, 512);
      ctx.stroke();
    }
    for (let r = 1; r < rows; r++) {
      const y = (r * 512) / rows;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(512, y);
      ctx.stroke();
    }

    // Center dojo emblem
    ctx.strokeStyle = 'rgba(133, 92, 42, 0.22)';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(256, 256, 44, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(256, 256, 10, 0, Math.PI * 2);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

function buildExtrudedShapeGeometry(shape: ArenaShape, height: number, bevel = 0.08): THREE.BufferGeometry {
  if (shape.type === 'obb') {
    const geo = new THREE.BoxGeometry(shape.half_w * 2, height, shape.half_h * 2);
    geo.translate(0, height * 0.5, 0);
    return geo;
  }
  if (shape.type === 'circle') {
    const geo = new THREE.CylinderGeometry(shape.radius, shape.radius * 1.03, height, 18);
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
    bevelSize: bevel * 0.7,
    bevelSegments: 2,
  });
  geo.rotateX(-Math.PI / 2);
  return geo;
}

export function buildArena3D(arena: ArenaData): {
  group: THREE.Group;
  propMeshes: Map<string, THREE.Object3D>;
  waterMeshes: THREE.Mesh[];
  dispose: () => void;
} {
  const group = new THREE.Group();
  const propMeshes = new Map<string, THREE.Object3D>();
  const waterMeshes: THREE.Mesh[] = [];
  const disposableTex: THREE.Texture[] = [];

  const w = arena.bounds.max_x - arena.bounds.min_x;
  const h = arena.bounds.max_y - arena.bounds.min_y;
  const midX = (arena.bounds.min_x + arena.bounds.max_x) * 0.5;
  const midY = (arena.bounds.min_y + arena.bounds.max_y) * 0.5;

  // 1. Arena courtyard platform + beveled stone/wood cliff base
  const floorTex = createFloorTexture(arena);
  disposableTex.push(floorTex);

  const deck = new THREE.Mesh(
    new THREE.BoxGeometry(w, 0.4, h),
    new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.82 }),
  );
  deck.position.set(midX, -0.2, -midY);
  deck.receiveShadow = true;
  group.add(deck);

  const rim = new THREE.Mesh(
    new THREE.BoxGeometry(w + 0.9, 1.35, h + 0.9),
    new THREE.MeshStandardMaterial({ color: 0x5c4033, roughness: 0.88 }),
  );
  rim.position.set(midX, -0.78, -midY);
  rim.receiveShadow = true;
  group.add(rim);

  const cliffUnder = new THREE.Mesh(
    new THREE.BoxGeometry(w + 1.8, 3.2, h + 1.8),
    new THREE.MeshStandardMaterial({ color: 0x3f2e24, roughness: 0.95 }),
  );
  cliffUnder.position.set(midX, -2.95, -midY);
  group.add(cliffUnder);

  // 2. Solid walls (stone/rock blocks, low-poly stylized trees, wood walls)
  const stoneMat = new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.72 });
  const stoneCapMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.65 });
  const woodMat = new THREE.MeshStandardMaterial({ color: 0x854d27, roughness: 0.72 });
  const woodCapMat = new THREE.MeshStandardMaterial({ color: 0xb46934, roughness: 0.62 });
  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x78350f, roughness: 0.85 });
  const birchTrunkMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.75 });
  const leafGreenMat = new THREE.MeshStandardMaterial({ color: 0x4d7c0f, roughness: 0.68, flatShading: true });
  const leafBrightMat = new THREE.MeshStandardMaterial({ color: 0x65a30d, roughness: 0.65, flatShading: true });
  const leafYellowMat = new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.6, flatShading: true });

  for (const wall of arena.solid_walls) {
    const tag = (wall.tag ?? '').toLowerCase();
    const isYellowTree = tag.includes('yellow') || tag.includes('orange');
    const isFoliage =
      tag.includes('tree') ||
      tag.includes('bamboo') ||
      tag.includes('shrub') ||
      tag.includes('grass') ||
      tag.includes('bush');
    const isStone =
      tag.includes('stone') ||
      tag.includes('rock') ||
      tag.includes('pillar') ||
      tag.includes('cliff') ||
      tag.includes('collider') ||
      tag.includes('bumper');

    if (isFoliage && wall.type === 'circle') {
      // Stylized low-poly tree or bamboo cluster!
      const tree = new THREE.Group();
      tree.position.set(wall.cx, 0, -wall.cy);
      const r = Math.max(0.35, wall.radius);

      const trunk = new THREE.Mesh(
        new THREE.CylinderGeometry(r * 0.28, r * 0.38, 1.35, 7),
        tag.includes('birch') ? birchTrunkMat : trunkMat,
      );
      trunk.position.y = 0.65;
      trunk.castShadow = true;
      tree.add(trunk);

      const canopyMat = isYellowTree ? leafYellowMat : tag.includes('birch') ? leafBrightMat : leafGreenMat;
      const crown1 = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 1.15, 0), canopyMat);
      crown1.position.y = 1.65;
      crown1.castShadow = true;
      crown1.receiveShadow = true;
      tree.add(crown1);

      const crown2 = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 0.82, 0), canopyMat);
      crown2.position.set(r * 0.2, 2.35, -r * 0.15);
      crown2.castShadow = true;
      tree.add(crown2);

      group.add(tree);
      continue;
    }

    const wallHeight = tag.includes('pole') ? 1.9 : isFoliage ? 1.1 : 1.45;
    const baseMat = isYellowTree
      ? leafYellowMat
      : isFoliage
        ? leafGreenMat
        : isStone
          ? stoneMat
          : woodMat;

    const geo = buildExtrudedShapeGeometry(wall, wallHeight, wall.type === 'polygon' ? 0.08 : 0);
    const mesh = new THREE.Mesh(geo, baseMat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;

    if (wall.type === 'obb') {
      mesh.position.set(wall.cx, 0, -wall.cy);
      mesh.rotation.y = wall.angle_rad;

      // Lighter beveled cap top on OBB walls
      const cap = new THREE.Mesh(
        new THREE.BoxGeometry(Math.max(0.1, wall.half_w * 2 - 0.14), 0.1, Math.max(0.1, wall.half_h * 2 - 0.14)),
        isStone ? stoneCapMat : isFoliage ? leafBrightMat : woodCapMat,
      );
      cap.position.y = wallHeight + 0.03;
      cap.receiveShadow = true;
      mesh.add(cap);
    } else if (wall.type === 'circle') {
      mesh.position.set(wall.cx, 0, -wall.cy);
      const cap = new THREE.Mesh(
        new THREE.CylinderGeometry(wall.radius * 0.88, wall.radius * 0.94, 0.12, 18),
        isStone ? stoneCapMat : woodCapMat,
      );
      cap.position.y = wallHeight + 0.04;
      mesh.add(cap);
    }
    group.add(mesh);
  }

  // 3. Breakable props (3D slatted crates, lathe terracotta pots, leafy bushes)
  const crateMat = new THREE.MeshStandardMaterial({ color: 0xc2813b, roughness: 0.72 });
  const crateTrimMat = new THREE.MeshStandardMaterial({ color: 0x78350f, roughness: 0.8 });
  const potMat = new THREE.MeshStandardMaterial({ color: 0xc2410c, roughness: 0.45 });
  const potRimMat = new THREE.MeshStandardMaterial({ color: 0xfed7aa, roughness: 0.4 });

  for (const prop of arena.breakable_props) {
    const obj = buildProp3D(prop, crateMat, crateTrimMat, potMat, potRimMat, leafBrightMat);
    group.add(obj);
    propMeshes.set(prop.id, obj);
  }

  // 4. Lethal hazards (recessed shimmering water ponds/trenches & cliff pits)
  for (const haz of arena.lethal_hazards) {
    const obj = buildHazard3D(haz);
    group.add(obj.root);
    if (obj.waterMesh) waterMeshes.push(obj.waterMesh);
  }

  return {
    group,
    propMeshes,
    waterMeshes,
    dispose: () => {
      disposableTex.forEach((t) => t.dispose());
    },
  };
}

function buildProp3D(
  prop: BreakableProp,
  crateMat: THREE.Material,
  trimMat: THREE.Material,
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
    const r = shape.type === 'circle' ? shape.radius : shape.type === 'obb' ? Math.min(shape.half_w, shape.half_h) : 0.45;
    const pts = [
      new THREE.Vector2(0.01, 0),
      new THREE.Vector2(r * 0.65, 0.05),
      new THREE.Vector2(r * 1.0, 0.48),
      new THREE.Vector2(r * 0.56, 0.86),
      new THREE.Vector2(r * 0.72, 1.02),
      new THREE.Vector2(r * 0.52, 1.02),
    ];
    const pot = new THREE.Mesh(new THREE.LatheGeometry(pts, 14), potMat);
    pot.castShadow = true;
    pot.receiveShadow = true;
    g.add(pot);

    const rim = new THREE.Mesh(new THREE.TorusGeometry(r * 0.62, 0.05, 8, 14), potRimMat);
    rim.rotation.x = Math.PI / 2;
    rim.position.y = 1.0;
    g.add(rim);
  } else if (isBush) {
    const r = shape.type === 'circle' ? shape.radius : 0.65;
    const b1 = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 0.9, 1), bushMat);
    b1.position.y = r * 0.65;
    b1.castShadow = true;
    g.add(b1);
    const b2 = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 0.55, 0), bushMat);
    b2.position.set(r * 0.35, r * 0.9, r * 0.2);
    g.add(b2);
  } else if (shape.type === 'obb') {
    g.rotation.y = shape.angle_rad;
    const w = shape.half_w * 2;
    const d = shape.half_h * 2;
    const h = Math.min(1.15, Math.max(0.85, (w + d) * 0.42));
    const box = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), crateMat);
    box.position.y = h * 0.5;
    box.castShadow = true;
    box.receiveShadow = true;
    g.add(box);

    // Top X-brace & trim frame
    const diag = Math.hypot(w, d) * 0.76;
    for (const ang of [Math.atan2(d, w), -Math.atan2(d, w)]) {
      const slat = new THREE.Mesh(new THREE.BoxGeometry(diag, 0.06, 0.12), trimMat);
      slat.position.y = h + 0.02;
      slat.rotation.y = ang;
      g.add(slat);
    }
  } else {
    const geo = buildExtrudedShapeGeometry(shape, 0.95, 0.04);
    const mesh = new THREE.Mesh(geo, crateMat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    g.add(mesh);
  }

  return g;
}

function buildHazard3D(haz: LethalHazard): { root: THREE.Group; waterMesh: THREE.Mesh | null } {
  const root = new THREE.Group();
  const isWater = haz.kind === 'water';

  const geo = buildExtrudedShapeGeometry(haz.shape, 0.12, 0);
  const mat = isWater
    ? new THREE.MeshStandardMaterial({
        color: 0x0ea5e9,
        emissive: 0x0369a1,
        emissiveIntensity: 0.35,
        roughness: 0.15,
        metalness: 0.18,
      })
    : new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.95 });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.y = -0.05;
  if (haz.shape.type === 'obb') {
    mesh.position.set(haz.shape.cx, -0.05, -haz.shape.cy);
    mesh.rotation.y = haz.shape.angle_rad;
  } else if (haz.shape.type === 'circle') {
    mesh.position.set(haz.shape.cx, -0.05, -haz.shape.cy);
  }
  root.add(mesh);

  // Crisp shoreline foam / cliff rim outline
  const edgeGeo = new THREE.EdgesGeometry(geo);
  const edgeLine = new THREE.LineSegments(
    edgeGeo,
    new THREE.LineBasicMaterial({ color: isWater ? 0xe0f2fe : 0x475569 }),
  );
  edgeLine.position.copy(mesh.position);
  edgeLine.rotation.copy(mesh.rotation);
  edgeLine.position.y = 0.06;
  root.add(edgeLine);

  return { root, waterMesh: isWater ? mesh : null };
}
