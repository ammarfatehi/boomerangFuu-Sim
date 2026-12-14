import * as THREE from 'three';
import { classifyWallShape, getArenaBiome, type BiomePalette } from './biomes';
import { getCharacterDef } from './characterCatalog';
import { createReplicaCharacterMesh, createReplicaSlicedHalfMesh } from './characters3d';
import {
  createReplicaHazardMesh,
  createReplicaPowerupMesh,
  createReplicaPropMesh,
  POWERUP_CATALOG,
} from './props3d';
import {
  POWERUP_META,
  type ArenaData,
  type ArenaShape,
  type BreakableProp,
  type CharacterMeshOptions,
  type LethalHazard,
} from './types';

function hash2d(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

/**
 * The real game's boomerang (claude_real2 close-ups, 52 deg camera): a fat, matte C in the owner's
 * colour with round ends, ~0.75 body widths across at DISC_SCALE, the band about a third of that.
 */
export function createCurvedBoomerangMesh(bladeHex: string, scale = 1.0): THREE.Group {
  const group = new THREE.Group();
  const R = 0.24; // arc centre-line radius
  const W = 0.095; // half band width (= end-cap radius)
  const A0 = -0.42 * Math.PI, A1 = 0.42 * Math.PI; // ~150 deg arc, opening toward -x
  const pt = (r: number, a: number) => new THREE.Vector2(r * Math.cos(a), r * Math.sin(a));
  const shape = new THREE.Shape();
  const o0 = pt(R + W, A0);
  shape.moveTo(o0.x, o0.y);
  shape.absarc(0, 0, R + W, A0, A1, false);
  const c1 = pt(R, A1);
  shape.absarc(c1.x, c1.y, W, A1, A1 + Math.PI, false); // round tip
  shape.absarc(0, 0, R - W, A1, A0, true);
  const c0 = pt(R, A0);
  shape.absarc(c0.x, c0.y, W, A0 + Math.PI, A0 + 2 * Math.PI, false); // round tip
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 0.06,
    bevelEnabled: true,
    bevelThickness: 0.04,
    bevelSize: 0.035,
    bevelSegments: 4,
    curveSegments: 24,
  });
  geo.center();
  geo.rotateX(-Math.PI / 2);
  // Matte and bright like the game's flat-lit props (measured lit colour ~ (251,169,97) for the carrot).
  const base = new THREE.Color(bladeHex);
  const mat = new THREE.MeshLambertMaterial({ color: base, emissive: base.clone().multiplyScalar(0.28) });
  const blade = new THREE.Mesh(geo, mat);
  blade.castShadow = true;
  blade.scale.setScalar(scale);
  group.add(blade);
  return group;
}

/** Soft pale-yellow glow the real game draws around a live boomerang (~1.35x its span). */
let discGlowTex: THREE.Texture | null = null;
export function createDiscGlow(radius = 0.52): THREE.Mesh {
  if (!discGlowTex) {
    const c = document.createElement('canvas');
    c.width = c.height = 128;
    const g = c.getContext('2d')!;
    const grd = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    grd.addColorStop(0, 'rgba(248,252,165,1)');
    grd.addColorStop(0.7, 'rgba(242,250,152,0.92)');
    grd.addColorStop(0.88, 'rgba(242,250,152,0.45)');
    grd.addColorStop(1, 'rgba(240,248,150,0)');
    g.fillStyle = grd;
    g.fillRect(0, 0, 128, 128);
    discGlowTex = new THREE.CanvasTexture(c);
    discGlowTex.colorSpace = THREE.SRGBColorSpace;
  }
  const m = new THREE.Mesh(
    new THREE.CircleGeometry(radius, 32),
    new THREE.MeshBasicMaterial({ map: discGlowTex, transparent: true, depthWrite: false, toneMapped: false }),
  );
  m.rotation.x = -Math.PI / 2;
  m.position.y = -0.03;
  m.renderOrder = -1;
  return m;
}

export interface FighterRig {
  root: THREE.Group;
  bodyGroup: THREE.Group;
  contactShadow: THREE.Mesh;
  heldRangs: THREE.Group[];
  slashMesh: THREE.Group;
  slashSegments: THREE.Mesh[];
  slashBlade: THREE.Group;
  slashArc: number;
  shieldMesh: THREE.Mesh;
  chargeGroup: THREE.Group;
  chargeFill: THREE.Mesh;
  chargeCone: THREE.Mesh;
  powerupGroup: THREE.Group;
  powerupRings: Map<string, THREE.Mesh>;
}

export function createFighterRig(
  playerIdOrCharId: number | string,
  options?: CharacterMeshOptions,
): FighterRig {
  const theme = getCharacterDef(playerIdOrCharId);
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

  const replicaMesh = createReplicaCharacterMesh(theme.id, options);
  bodyGroup.add(replicaMesh);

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

  // Melee slash, matching the game's MeleeRightPFX (sharedassets1, material PFXSlashArcRight,
  // Legacy Particles/Additive): a flat quad 5.5 * 0.861 = 4.74 wu wide, centred 0.8 wu in
  // front of the player, playing a 7-frame crescent flipbook (texture top = forward). The
  // frames are redrawn here (getSlashFlipbook) rather than shipping the game's texture.
  const slashMesh = new THREE.Group();
  const SLASH_QUAD_PD = (5.5 * 0.861) / 1.7556;
  const slashGeom = new THREE.PlaneGeometry(SLASH_QUAD_PD, SLASH_QUAD_PD);
  slashGeom.rotateX(-Math.PI / 2); // texture up -> -z
  slashGeom.rotateY(-Math.PI / 2); // texture up -> +x (rig forward), texture right -> +z (player's right)
  slashGeom.translate(0.8 / 1.7556, 0.55, 0);
  const slashTex = getSlashFlipbook().clone();
  slashTex.needsUpdate = true;
  const slashQuad = new THREE.Mesh(
    slashGeom,
    new THREE.MeshBasicMaterial({
      map: slashTex,
      // startColor is (1, 0.391, 1), but 4 stacked additive particles saturate to near-white with
      // a faint lavender edge (checked against a 60 fps capture of the real game)
      color: new THREE.Color(1.0, 0.86, 1.0),
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  slashMesh.add(slashQuad);
  slashMesh.visible = false;
  root.add(slashMesh);
  const slashSegments: THREE.Mesh[] = [slashQuad];
  const slashBlade = new THREE.Group();
  const slashArc = 0;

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
  const puColors = new Map<string, string>();
  Object.entries(POWERUP_META).forEach(([kind, meta]) => puColors.set(kind, meta.color));
  for (const pu of POWERUP_CATALOG) {
    if (!puColors.has(pu.id)) puColors.set(pu.id, pu.color);
  }
  puColors.forEach((hex, kind) => {
    const gem = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.15, 0),
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(hex),
        emissive: new THREE.Color(hex),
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
    slashSegments,
    slashBlade,
    slashArc,
    shieldMesh,
    chargeGroup,
    chargeFill,
    chargeCone,
    powerupGroup,
    powerupRings,
  };
}

export function createSlicedHalfMesh(playerId: number | string, side: -1 | 1): THREE.Group {
  return createReplicaSlicedHalfMesh(playerId, side);
}

export function createPowerupBookMesh(kind: string): THREE.Group {
  return createReplicaPowerupMesh(kind);
}

function createFloorTexture(arena: ArenaData, biome: BiomePalette): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 1024;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const w = arena.bounds.max_x - arena.bounds.min_x;
    const h = arena.bounds.max_y - arena.bounds.min_y;
    const style = biome.floorStyle ?? (biome.isStoneTiled ? 'stone' : 'meadow');

    if (style === 'wood') {
      ctx.fillStyle = biome.floorHex;
      ctx.fillRect(0, 0, 1024, 1024);
      const planks = 18;
      const ph = 1024 / planks;
      for (let r = 0; r < planks; r++) {
        const n = hash2d(r * 1.9, 3.1);
        ctx.fillStyle = n > 0.65 ? biome.floorAltHex : n < 0.35 ? biome.floorPatchHex : biome.floorHex;
        ctx.fillRect(0, r * ph + 2, 1024, ph - 4);
        ctx.strokeStyle = biome.gridLineRgba;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(0, r * ph);
        ctx.lineTo(1024, r * ph);
        ctx.stroke();
        const jointX = ((r * 277 + 140) % 860) + 80;
        ctx.beginPath();
        ctx.moveTo(jointX, r * ph);
        ctx.lineTo(jointX, (r + 1) * ph);
        ctx.stroke();
      }
    } else if (style === 'cobble') {
      ctx.fillStyle = biome.floorHex;
      ctx.fillRect(0, 0, 1024, 1024);
      const rows = Math.max(12, Math.round(h / 1.4));
      const cols = Math.max(10, Math.round(w / 1.8));
      const cw = 1024 / cols;
      const ch = 1024 / rows;
      for (let r = 0; r < rows; r++) {
        const offset = (r % 2) * (cw * 0.5);
        for (let c = -1; c <= cols; c++) {
          const n = hash2d(c * 2.1, r * 3.7);
          ctx.fillStyle = n > 0.68 ? biome.floorAltHex : n < 0.32 ? biome.floorPatchHex : biome.floorHex;
          ctx.fillRect(c * cw + offset + 3, r * ch + 3, cw - 6, ch - 6);
          ctx.strokeStyle = biome.gridLineRgba;
          ctx.lineWidth = 2;
          ctx.strokeRect(c * cw + offset + 3, r * ch + 3, cw - 6, ch - 6);
        }
      }
    } else if (style === 'stone' || style === 'jungle' || style === 'cloud' || biome.isStoneTiled) {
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
      if (style === 'jungle') {
        // Subtle moss flecks in ancient stone crevices
        ctx.fillStyle = biome.tuftHex;
        for (let i = 0; i < 24; i++) {
          const mx = 60 + hash2d(i * 4.1, 2.7) * 904;
          const my = 60 + hash2d(i * 2.9, 6.3) * 904;
          ctx.save();
          ctx.globalAlpha = 0.32;
          ctx.beginPath();
          ctx.ellipse(mx, my, 18, 9, hash2d(i, 1.1) * Math.PI, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }
    } else {
      // Sunny pastel lime-green / autumn / snow / sand meadow
      const radGrad = ctx.createRadialGradient(512, 512, 60, 512, 512, 680);
      radGrad.addColorStop(0, biome.floorAltHex);
      radGrad.addColorStop(0.75, biome.floorHex);
      radGrad.addColorStop(1, biome.bgHex);
      ctx.fillStyle = radGrad;
      ctx.fillRect(0, 0, 1024, 1024);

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

      if (style === 'meadow') {
        ctx.fillStyle = biome.tuftHex;
        for (let i = 0; i < 36; i++) {
          const tx = 60 + hash2d(i * 2.1, 4.4) * 904;
          const ty = 60 + hash2d(i * 3.3, 8.1) * 904;
          ctx.save();
          ctx.globalAlpha = 0.52;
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
      }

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

function getShapeCenterAndSize(shape: ArenaShape): { cx: number; cy: number; w: number; d: number; r: number; angle: number } {
  if (shape.type === 'obb') {
    const w = shape.half_w * 2;
    const d = shape.half_h * 2;
    return { cx: shape.cx, cy: shape.cy, w, d, r: Math.min(shape.half_w, shape.half_h), angle: shape.angle_rad };
  }
  if (shape.type === 'circle') {
    return { cx: shape.cx, cy: shape.cy, w: shape.radius * 2, d: shape.radius * 2, r: shape.radius, angle: 0 };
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
  const w = Math.max(0.4, maxX - minX);
  const d = Math.max(0.4, maxY - minY);
  return {
    cx: (minX + maxX) * 0.5,
    cy: (minY + maxY) * 0.5,
    w,
    d,
    r: Math.min(w, d) * 0.5,
    angle: 0,
  };
}

export function buildArena3D(arena: ArenaData): {
  group: THREE.Group;
  biome: BiomePalette;
  propMeshes: Map<string, THREE.Object3D>;
  waterMeshes: THREE.Mesh[];
  dispose: () => void;
} {
  const biome = getArenaBiome(arena, arena.biome);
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

  const isElevated = biome.isElevatedPlatform ?? (biome.kind !== 'meadow' && biome.kind !== 'red_forest');
  if (!isElevated) {
    // Seamless sunlit meadow / autumn forest flush with outer ground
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
    // Raised island / temple / jungle / mountain / city platform over water or clouds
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

    const foamColor = biome.hazardStyle === 'lava' ? 0xfbbf24 : biome.hazardStyle === 'cloud' ? 0xffffff : 0xe0f2fe;
    const foamBorder = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(w + 1.9, 0.04, h + 1.9)),
      new THREE.LineBasicMaterial({ color: foamColor, transparent: true, opacity: 0.78 }),
    );
    foamBorder.position.set(midX, -1.55, -midY);
    group.add(foamBorder);
  }

  // 2. Solid walls (periwinkle/biome stone walls, grass-capped rock mesas, bamboo, trees, bushes, themed props/hazards)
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
    color: new THREE.Color(biome.bushHex ?? '#5da84e'),
    roughness: 0.62,
    flatShading: true,
  });
  const tuftMat = new THREE.MeshStandardMaterial({ color: new THREE.Color(biome.tuftHex), roughness: 0.7 });
  const poleMat = new THREE.MeshStandardMaterial({ color: 0x8b6f5c, roughness: 0.65 });

  for (const wall of arena.solid_walls) {
    const kind = classifyWallShape(wall, biome.kind);
    const cs = getShapeCenterAndSize(wall);

    // Rich themed replica prop/hazard walls from props3d.ts
    if (
      kind === 'stone_lantern' ||
      kind === 'gong' ||
      kind === 'tiki_torch' ||
      kind === 'teapot_statue' ||
      kind === 'cafe_parasol' ||
      kind === 'park_bench' ||
      kind === 'rooftop_aircon' ||
      kind === 'onsen_stool'
    ) {
      const propId = kind === 'teapot_statue' ? 'giant_teapot_statue' : kind;
      const obj = createReplicaPropMesh(propId, {
        width: cs.w,
        depth: cs.d,
        radius: cs.r,
      });
      obj.position.set(cs.cx, 0, -cs.cy);
      obj.rotation.y = cs.angle;
      group.add(obj);
      continue;
    }

    if (
      kind === 'bumper' ||
      kind === 'moving_wall' ||
      kind === 'rotating_sweeper' ||
      kind === 'roller_crusher' ||
      kind === 'streetcar'
    ) {
      const hazId = kind === 'bumper' ? 'pinball_bumper' : kind === 'streetcar' ? 'streetcar_tram' : kind;
      const obj = createReplicaHazardMesh(hazId, {
        width: cs.w,
        depth: cs.d,
        radius: cs.r,
      });
      obj.position.set(cs.cx, 0, -cs.cy);
      obj.rotation.y = cs.angle;
      group.add(obj);
      continue;
    }

    if (kind === 'bamboo') {
      const b = createBambooCluster3D(Math.max(0.5, cs.r));
      b.position.set(cs.cx, 0, -cs.cy);
      group.add(b);
      continue;
    }

    if (kind === 'tree_autumn' || kind === 'tree_sakura' || kind === 'tree_yellow' || kind === 'tree_green') {
      const r = Math.max(0.75, Math.min(1.4, cs.r));
      const col =
        kind === 'tree_yellow'
          ? '#e5a938'
          : kind === 'tree_sakura'
            ? '#f27999'
            : kind === 'tree_green'
              ? '#64b84e'
              : '#de604c';
      const t = createBlossomTree3D(col, r);
      t.position.set(cs.cx, 0, -cs.cy);
      group.add(t);
      continue;
    }

    if (kind === 'bush') {
      const r = Math.max(0.45, Math.min(1.3, cs.r));
      const bg = new THREE.Group();
      bg.position.set(cs.cx, 0, -cs.cy);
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
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.18, 2.2, 8), poleMat);
      pole.position.set(cs.cx, 1.1, -cs.cy);
      pole.castShadow = true;
      group.add(pole);
      continue;
    }

    // Periwinkle/biome stone wall, tall pillar/statue, raised garden bed, OR grass-capped rock mesa!
    const isMesa = kind === 'rock_mesa' || kind === 'garden_bed';
    const wallHeight =
      kind === 'stone_pillar' || kind === 'statue'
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
        if (!biome.isStoneTiled && wall.half_w > 1.2) {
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

  // 3. Breakable props (biome-tinted crates, terracotta pots, bushes, carts, buckets, planters)
  const crateFrameMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(biome.crateFrameHex ?? '#7a546d'),
    roughness: 0.68,
  });
  const cratePanelMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(biome.cratePanelHex ?? '#9c7182'),
    roughness: 0.72,
  });
  const potMat = new THREE.MeshStandardMaterial({ color: 0x8c584c, roughness: 0.5 });
  const potRimMat = new THREE.MeshStandardMaterial({ color: 0xa66d5e, roughness: 0.45 });

  for (const prop of arena.breakable_props) {
    const obj = buildProp3D(prop, crateFrameMat, cratePanelMat, potMat, potRimMat, bushMat);
    group.add(obj);
    propMeshes.set(prop.id, obj);
  }

  // 4. Lethal hazards (turquoise water, mountain clouds, canals, lava, ice, or chasm)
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
  const isBush = k.includes('bush') || k.includes('bamboo') || k.includes('hedge') || k.includes('plant');
  const isSpecialProp =
    k.includes('bucket') ||
    k.includes('stool') ||
    k.includes('cart') ||
    k.includes('bicycle') ||
    k.includes('bike') ||
    k.includes('lantern') ||
    k.includes('banner') ||
    k.includes('flag') ||
    k.includes('planter') ||
    k.includes('parasol');

  const cs = getShapeCenterAndSize(prop.shape);
  if (isSpecialProp) {
    const obj = createReplicaPropMesh(prop.kind, { width: cs.w, depth: cs.d, radius: cs.r });
    obj.position.set(cs.cx, 0, -cs.cy);
    obj.rotation.y = cs.angle;
    return obj;
  }

  const g = new THREE.Group();
  const shape = prop.shape;
  const cx = shape.type === 'polygon' ? cs.cx : shape.cx;
  const cy = shape.type === 'polygon' ? cs.cy : shape.cy;
  g.position.set(cx, 0, -cy);

  if (isPot) {
    const r = Math.max(0.32, Math.min(0.75, cs.r));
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
    const r = Math.max(0.4, Math.min(1.1, cs.r));
    const b1 = new THREE.Mesh(new THREE.IcosahedronGeometry(r * 0.9, 1), bushMat);
    b1.position.y = r * 0.62;
    b1.castShadow = true;
    g.add(b1);
  } else if (shape.type === 'obb') {
    g.rotation.y = shape.angle_rad;
    const w = shape.half_w * 2;
    const d = shape.half_h * 2;
    const h = Math.min(1.18, Math.max(0.88, (w + d) * 0.44));
    const core = new THREE.Mesh(new THREE.BoxGeometry(w * 0.92, h * 0.94, d * 0.92), panelMat);
    core.position.y = h * 0.5;
    core.castShadow = true;
    core.receiveShadow = true;
    g.add(core);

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
  const isWater = haz.kind === 'water' || biome.hazardStyle === 'water' || biome.hazardStyle === 'canal';
  const isCloud = biome.hazardStyle === 'cloud' && haz.kind !== 'water';
  const isLava = biome.hazardStyle === 'lava';

  const geo = buildExtrudedShapeGeometry(haz.shape, 0.12, 0);
  const mat = isLava
    ? new THREE.MeshStandardMaterial({
        color: 0xf97316,
        emissive: 0xdc2626,
        emissiveIntensity: 0.65,
        roughness: 0.25,
      })
    : isCloud
      ? new THREE.MeshStandardMaterial({
          color: 0xdcf2e4,
          emissive: 0x99d6e8,
          emissiveIntensity: 0.2,
          roughness: 0.8,
        })
      : isWater
        ? new THREE.MeshStandardMaterial({
            color: new THREE.Color(biome.waterHex),
            emissive: new THREE.Color(biome.waterDeepHex),
            emissiveIntensity: 0.25,
            roughness: 0.16,
            metalness: 0.12,
          })
        : new THREE.MeshStandardMaterial({ color: new THREE.Color(biome.cliffUnderHex), roughness: 0.85 });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.y = -0.04;
  if (haz.shape.type === 'obb') {
    mesh.position.set(haz.shape.cx, -0.04, -haz.shape.cy);
    mesh.rotation.y = haz.shape.angle_rad;
  } else if (haz.shape.type === 'circle') {
    mesh.position.set(haz.shape.cx, -0.04, -haz.shape.cy);
  }
  root.add(mesh);

  const edgeColor = isLava ? 0xfef08a : isCloud ? 0xffffff : isWater ? 0xf0fdfa : 0x7c85c4;
  const edgeLine = new THREE.LineSegments(
    new THREE.EdgesGeometry(geo),
    new THREE.LineBasicMaterial({ color: edgeColor }),
  );
  edgeLine.position.copy(mesh.position);
  edgeLine.rotation.copy(mesh.rotation);
  edgeLine.position.y = 0.07;
  root.add(edgeLine);

  return { root, waterMesh: isWater || isLava ? mesh : null };
}

export function createShowcaseBiomeDiorama(biome: BiomePalette): THREE.Group {
  const g = new THREE.Group();

  // Mini island slab showing biome rim, cliff, and top surface
  const slab = new THREE.Mesh(
    new THREE.CylinderGeometry(1.75, 1.92, 0.38, 28),
    new THREE.MeshStandardMaterial({ color: new THREE.Color(biome.rimHex), roughness: 0.65 }),
  );
  slab.position.y = 0.19;
  slab.receiveShadow = true;
  slab.castShadow = true;
  g.add(slab);

  const floorTop = new THREE.Mesh(
    new THREE.CylinderGeometry(1.62, 1.66, 0.08, 28),
    new THREE.MeshStandardMaterial({ color: new THREE.Color(biome.floorHex), roughness: 0.78 }),
  );
  floorTop.position.y = 0.4;
  floorTop.receiveShadow = true;
  g.add(floorTop);

  // Mini water pond arc
  const pond = new THREE.Mesh(
    new THREE.CylinderGeometry(0.55, 0.55, 0.06, 18),
    new THREE.MeshStandardMaterial({
      color: new THREE.Color(biome.waterHex),
      emissive: new THREE.Color(biome.waterDeepHex),
      emissiveIntensity: 0.25,
      roughness: 0.18,
    }),
  );
  pond.position.set(0.68, 0.43, 0.56);
  g.add(pond);

  // Mini beveled stone wall + grass cap
  const wall = new THREE.Mesh(
    new THREE.BoxGeometry(0.95, 0.72, 0.45),
    new THREE.MeshStandardMaterial({ color: new THREE.Color(biome.wallSideHex), roughness: 0.6 }),
  );
  wall.position.set(-0.55, 0.78, -0.52);
  wall.rotation.y = 0.28;
  wall.castShadow = true;
  wall.receiveShadow = true;
  g.add(wall);

  const wallCap = new THREE.Mesh(
    new THREE.BoxGeometry(0.84, 0.1, 0.36),
    new THREE.MeshStandardMaterial({ color: new THREE.Color(biome.grassCapHex), roughness: 0.72 }),
  );
  wallCap.position.set(0, 0.39, 0);
  wall.add(wallCap);

  // Mini trees in the biome's primary and secondary colors
  const t1 = createBlossomTree3D(biome.treePrimaryHex, 0.44);
  t1.position.set(0.72, 0.44, -0.58);
  g.add(t1);

  const t2 = createBlossomTree3D(biome.treeSecondaryHex, 0.34);
  t2.position.set(-0.85, 0.44, 0.42);
  g.add(t2);

  const bamboo = createBambooCluster3D(0.5);
  bamboo.scale.setScalar(0.5);
  bamboo.position.set(-0.15, 0.44, 0.78);
  g.add(bamboo);

  return g;
}


// --- Slash flipbook -------------------------------------------------------------------------
// 4x2 grid of 7 frames (8th blank) redrawn from the game's SlashArc texture: a crescent
// (outer circle c=(0.5,0.53) r=0.45, minus inner circle c=(0.5,0.71) r=0.38, in cell units,
// y down, top = forward) revealed from the player's right to left, then erased right to left
// trailing three speed lines. phi = angle from forward, + = toward the right.
const SLASH_FRAMES: Array<[number, number, boolean]> = [
  // [head (leftmost visible), tail (rightmost visible), speed lines]
  [25, 127, false],
  [-85, 127, false],
  [-127, 127, false],
  [-127, 70, true],
  [-127, 5, true],
  [-127, -60, true],
  [-127, -95, true],
];
let slashFlipbook: THREE.CanvasTexture | null = null;
export function getSlashFlipbook(): THREE.CanvasTexture {
  if (slashFlipbook) return slashFlipbook;
  const CELL = 256;
  const canvas = document.createElement('canvas');
  canvas.width = CELL * 4;
  canvas.height = CELL * 2;
  const ctx = canvas.getContext('2d')!;
  const rad = (deg: number) => ((deg - 90) * Math.PI) / 180; // phi -> canvas angle
  SLASH_FRAMES.forEach(([head, tail, lines], i) => {
    const ox = (i % 4) * CELL;
    const oy = Math.floor(i / 4) * CELL;
    const cx = ox + 0.5 * CELL;
    const cy = oy + 0.53 * CELL;
    const R = 0.45 * CELL;
    // the crescent, clipped to the visible angular range
    const band = document.createElement('canvas');
    band.width = band.height = CELL;
    const b = band.getContext('2d')!;
    b.fillStyle = '#fff';
    b.beginPath();
    b.moveTo(0.5 * CELL, 0.53 * CELL);
    b.arc(0.5 * CELL, 0.53 * CELL, CELL, rad(head), rad(tail));
    b.closePath();
    b.fill();
    b.globalCompositeOperation = 'destination-in';
    b.beginPath();
    b.arc(0.5 * CELL, 0.53 * CELL, R, 0, Math.PI * 2);
    b.fill();
    b.globalCompositeOperation = 'destination-out';
    b.beginPath();
    b.arc(0.5 * CELL, 0.71 * CELL, 0.38 * CELL, 0, Math.PI * 2);
    b.fill();
    ctx.drawImage(band, ox, oy);
    if (lines) {
      // three thin streaks just past the erased end
      ctx.strokeStyle = '#fff';
      ctx.lineCap = 'butt';
      [6, 12, 18].forEach((d, k) => {
        const a = rad(tail + d);
        ctx.lineWidth = CELL * (0.03 - k * 0.005);
        ctx.beginPath();
        ctx.moveTo(cx + Math.cos(a) * R * 0.68, cy + Math.sin(a) * R * 0.68);
        ctx.lineTo(cx + Math.cos(a) * R * 1.02, cy + Math.sin(a) * R * 1.02);
        ctx.stroke();
      });
    }
  });
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.repeat.set(0.25, 0.5);
  slashFlipbook = tex;
  return tex;
}
