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
import { createDiscMesh, DISC_COLOR, HELD_SCALE } from './discLook';
import {
  POWERUP_META,
  type ArenaBounds,
  type ArenaData,
  type ArenaShape,
  type BreakableProp,
  type CharacterMeshOptions,
  type FloorParts,
  type LethalHazard,
} from './types';

function hash2d(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return s - Math.floor(s);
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

  // Held boomerangs (CharacterPlayer BoomerangL/R): one in each hand, flat, the arch pointing out
  // from the hand, at 2.86/4 of the thrown size, in the character's disc colour.
  const heldRangs: THREE.Group[] = [];
  const discHex = DISC_COLOR[theme.id] ?? theme.blade;
  const pivots: THREE.Object3D[] = [];
  replicaMesh.traverse((o) => {
    if (o.userData.armPivot !== undefined) pivots.push(o);
  });
  // (pivot.position is in the replica's own space; replicaMesh.scale maps it to bodyGroup space)
  for (let h = 0; h < 2; h++) {
    const side = h === 0 ? 1 : -1;
    const holder = new THREE.Group();
    const disc = createDiscMesh(discHex, true);
    disc.scale.setScalar(HELD_SCALE);
    holder.add(disc);
    // Rest pose from the Carrot prefab: the disc lies flat beside the hand, a little ahead of the
    // body, its arch running outward (yaw 145 deg). Scaled to this rig by its shoulder spacing
    // (the game's shoulders sit 0.447 model units out).
    const pivot = pivots.find((o) => o.userData.armPivot === side);
    const shoulderZ = pivot ? Math.abs(pivot.position.z) * (replicaMesh.scale.x || 1) : 0.48;
    const k = shoulderZ / 0.447;
    holder.position.set(0.3 * k, 0.3, side * (shoulderZ + 0.38 * k));
    holder.rotation.y = side * (Math.PI - 0.6);
    holder.scale.setScalar(k * 0.85);
    bodyGroup.add(holder);
    heldRangs.push(holder);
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

/** One floor piece for maps whose floors move: a slab with its top at y = 0, textured like the deck. */
function buildFloorSlab(shape: ArenaShape, b: ArenaBounds, top: THREE.Material, side: THREE.Material): THREE.Mesh {
  const depth = 0.9;
  const geo = buildExtrudedShapeGeometry(shape, depth, 0);
  const isObb = shape.type === 'obb';
  const ang = isObb ? shape.angle_rad : 0;
  const [ox, oy] = shape.type === 'polygon' ? [0, 0] : [shape.cx, shape.cy];
  const pos = geo.attributes.position;
  const uv = geo.attributes.uv;
  for (let i = 0; i < pos.count; i++) {
    const [lx, ly] = [pos.getX(i), -pos.getZ(i)];
    const x = ox + lx * Math.cos(ang) - ly * Math.sin(ang);
    const y = oy + lx * Math.sin(ang) + ly * Math.cos(ang);
    uv.setXY(i, (x - b.min_x) / (b.max_x - b.min_x), (y - b.min_y) / (b.max_y - b.min_y));
  }
  const mesh = new THREE.Mesh(geo, shape.type === 'circle' ? top : [top, side]);
  mesh.position.set(ox, -depth, -oy);
  mesh.rotation.y = ang;
  mesh.receiveShadow = true;
  return mesh;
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

export function createBambooCluster3D(radius: number): THREE.Group {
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

export function getShapeCenterAndSize(shape: ArenaShape): { cx: number; cy: number; w: number; d: number; r: number; angle: number } {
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
  /** Sliding-wall meshes keyed by solid_walls index; the renderer moves them to each frame's positions. */
  movingWallMeshes: Map<number, THREE.Object3D>;
  /** One per arena.switches entry (same order); the renderer presses it while its cooldown runs. */
  switchMeshes: THREE.Object3D[];
  /** Glowing teleportal gate materials, pulsed by the renderer. */
  teleportalMats: THREE.MeshStandardMaterial[];
  /** Pivots holding everything that turns or moves together, in arena.rotators / moving_floors / falling.tiles order. */
  rotatorPivots: THREE.Object3D[];
  turnPivots: THREE.Object3D[];
  floorPivots: THREE.Object3D[];
  tilePivots: THREE.Object3D[];
  trapPivots: THREE.Object3D[];
  pathPivots: THREE.Object3D[];
  dispose: () => void;
} {
  const biome = getArenaBiome(arena, arena.biome);
  const group = new THREE.Group();
  const propMeshes = new Map<string, THREE.Object3D>();
  const waterMeshes: THREE.Mesh[] = [];
  const movingWallMeshes = new Map<number, THREE.Object3D>();
  const switchMeshes: THREE.Object3D[] = [];
  const teleportalMats: THREE.MeshStandardMaterial[] = [];
  const movingIdx = new Set([...(arena.moving_walls ?? []), ...(arena.rotators ?? []), ...(arena.path_movers ?? [])].map((mw) => mw.wall_index));
  const slidingIdx = new Set((arena.moving_walls ?? []).map((mw) => mw.wall_index));
  const tiles = arena.falling?.tiles ?? [];
  // Floors that move or drop need real slabs over open water; other maps keep the painted deck.
  const traps = arena.trap_floors ?? [];
  const looseFloors = (arena.moving_floors ?? []).length > 0 || tiles.length > 0 || traps.length > 0;
  const floorObjs: THREE.Object3D[] = [];
  const wallObjs: THREE.Object3D[][] = arena.solid_walls.map(() => []);
  const gateObjs: THREE.Object3D[] = [];
  const disposableTex: THREE.Texture[] = [];

  const w = arena.bounds.max_x - arena.bounds.min_x;
  const h = arena.bounds.max_y - arena.bounds.min_y;
  const midX = (arena.bounds.min_x + arena.bounds.max_x) * 0.5;
  const midY = (arena.bounds.min_y + arena.bounds.max_y) * 0.5;

  // 1. Arena floor deck
  const floorTex = createFloorTexture(arena, biome);
  disposableTex.push(floorTex);

  const isElevated = biome.isElevatedPlatform ?? (biome.kind !== 'meadow' && biome.kind !== 'red_forest');
  if (looseFloors) {
    const topMat = new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.88 });
    const sideMat = new THREE.MeshStandardMaterial({ color: new THREE.Color(biome.rimHex), roughness: 0.75 });
    for (const f of arena.floor_shapes ?? []) {
      const slab = buildFloorSlab(f, arena.bounds, topMat, sideMat);
      floorObjs.push(slab);
      group.add(slab);
    }
    const water = new THREE.Mesh(
      new THREE.PlaneGeometry(w + 60, h + 60),
      new THREE.MeshStandardMaterial({ color: new THREE.Color(biome.waterHex), roughness: 0.2, metalness: 0.1 }),
    );
    water.rotation.x = -Math.PI / 2;
    water.position.set(midX, -0.7, -midY);
    water.receiveShadow = true;
    group.add(water);
  } else if (!isElevated) {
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
  const movingTopMat = new THREE.MeshStandardMaterial({ color: 0x4b56a0, roughness: 0.55 });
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

  const addWall = (i: number, obj: THREE.Object3D) => {
    group.add(obj);
    wallObjs[i].push(obj);
  };
  for (const [wallIdx, wall] of arena.solid_walls.entries()) {
    // Sliding walls look like the arena's other walls (the sim moves them; see renderer3d).
    const isMoving = movingIdx.has(wallIdx);
    const kind = isMoving ? 'wall' : classifyWallShape(wall, biome.kind);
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
      addWall(wallIdx, obj);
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
      addWall(wallIdx, obj);
      continue;
    }

    if (kind === 'bamboo') {
      const b = createBambooCluster3D(Math.max(0.5, cs.r));
      b.position.set(cs.cx, 0, -cs.cy);
      addWall(wallIdx, b);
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
      addWall(wallIdx, t);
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
      addWall(wallIdx, bg);
      continue;
    }

    if (kind === 'pole') {
      const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.18, 2.2, 8), poleMat);
      pole.position.set(cs.cx, 1.1, -cs.cy);
      pole.castShadow = true;
      addWall(wallIdx, pole);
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
    // sliding walls have a darker indigo top in the real game (sampled #46529b vs #777cb6)
    const mesh = new THREE.Mesh(geo, [isMoving ? movingTopMat : wallTopMat, wallSideMat]);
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
      if (cap) addWall(wallIdx, cap);
    }

    addWall(wallIdx, mesh);
    if (slidingIdx.has(wallIdx) && wall.type === 'obb') movingWallMeshes.set(wallIdx, mesh);
  }

  // 2b. Switches: the game's wall lever (Switch.cs: "LeverSwitch/Lever"). A tan block on the wall face,
  // a pink stick angled out along the switch's `up` and a cyan knob (colours sampled from the real game).
  // The renderer swings the stick while the switch's cooldown runs (Animator bool "Activated").
  const leverBoxMat = new THREE.MeshStandardMaterial({ color: 0xd7b4a1, roughness: 0.7 });
  const leverStickMat = new THREE.MeshStandardMaterial({ color: 0xdbb0c2, roughness: 0.6 });
  for (const sw of arena.switches ?? []) {
    const lever = new THREE.Group();
    lever.position.set(sw.x, 0, -sw.y);
    lever.rotation.y = Math.atan2(sw.up_y ?? 0, sw.up_x ?? 1); // local +X = up
    const box = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.75, 1.03), leverBoxMat);
    box.position.set(0.12, 0.62, 0);
    box.castShadow = true;
    lever.add(box);
    const plinth = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.3, 0.5), leverBoxMat);
    plinth.position.set(0.12, 0.15, 0);
    lever.add(plinth);
    const pivot = new THREE.Group();
    pivot.position.set(0.3, 0.62, 0);
    const stick = new THREE.Mesh(new THREE.CylinderGeometry(0.075, 0.09, 0.62, 10), leverStickMat);
    stick.rotation.z = -Math.PI / 2 + 0.12; // lies along +X, tipped up a little
    stick.position.set(0.31, 0.04, 0);
    pivot.add(stick);
    const knobMat = new THREE.MeshStandardMaterial({ color: 0x75e7f8, emissive: 0x75e7f8, emissiveIntensity: 0.15, roughness: 0.4 });
    const knob = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.2, 0.2, 18), knobMat);
    knob.rotation.z = -Math.PI / 2;
    knob.position.set(0.66, 0.08, 0);
    knob.castShadow = true;
    pivot.add(knob);
    pivot.rotation.y = 0.32; // rest pose: angled to one side; flips while activated
    lever.add(pivot);
    lever.scale.setScalar(1.05); // the game's: block 0.58 x 1.08, 1.1 high, stick reaching 1.2 out
    lever.userData.pivot = pivot;
    lever.userData.knobMat = knobMat;
    group.add(lever);
    switchMeshes.push(lever);
  }

  // 2c. Teleportals: a translucent cyan zigzag "lightning" curtain across each portal gap, with a soft glow.
  for (const tp of arena.teleportals ?? []) {
    const cs = getShapeCenterAndSize(tp.shape);
    const len = Math.max(cs.w, cs.d);
    const along = cs.w >= cs.d ? cs.angle : cs.angle + Math.PI / 2;
    const gate = new THREE.Group();
    gate.position.set(cs.cx, 0, -cs.cy);
    gate.rotation.y = along;
    const boltMat = new THREE.MeshStandardMaterial({
      color: 0x2fe6ff, emissive: 0x2fe6ff, emissiveIntensity: 0.9, transparent: true, opacity: 0.85,
      depthWrite: false, side: THREE.DoubleSide,
    });
    const pts: [number, number][] = [];
    const n = 5;
    for (let i = 0; i <= n; i++) pts.push([-len / 2 + (len * i) / n, i % 2 === 0 ? 0.2 : 1.45]);
    for (let i = 0; i < n; i++) {
      const [x0, y0] = pts[i];
      const [x1, y1] = pts[i + 1];
      const segLen = Math.hypot(x1 - x0, y1 - y0);
      const seg = new THREE.Mesh(new THREE.BoxGeometry(segLen, 0.13, 0.05), boltMat);
      seg.position.set((x0 + x1) / 2, (y0 + y1) / 2, 0);
      seg.rotation.z = Math.atan2(y1 - y0, x1 - x0);
      gate.add(seg);
    }
    const glowMat = new THREE.MeshBasicMaterial({
      color: 0x8ff7ff, transparent: true, opacity: 0.28, depthWrite: false, side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
    });
    const glow = new THREE.Mesh(new THREE.PlaneGeometry(len, 1.6), glowMat);
    glow.position.y = 0.8;
    gate.add(glow);
    group.add(gate);
    gateObjs.push(gate);
    teleportalMats.push(boltMat);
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
  for (const haz of looseFloors ? [] : arena.lethal_hazards) {
    const obj = buildHazard3D(haz, biome);
    group.add(obj.root);
    if (obj.waterMesh) waterMeshes.push(obj.waterMesh);
  }

  // 5. Pivots: `attach` keeps each piece where the arena stores it, then it follows its pivot.
  const pivotAt = (x: number, y: number, parts: (THREE.Object3D | undefined)[]) => {
    const pivot = new THREE.Group();
    pivot.position.set(x, 0, -y);
    group.add(pivot);
    for (const o of parts) if (o) pivot.attach(o);
    return pivot;
  };
  const propObjs = arena.breakable_props.map((p) => propMeshes.get(p.id));
  const rotatorPivots = (arena.rotators ?? []).map((r) => pivotAt(r.cx, r.cy, wallObjs[r.wall_index] ?? []));
  const turnPivots = (arena.turntables ?? []).map((t) => pivotAt(t.x, t.y, [...t.walls.flatMap((i) => wallObjs[i] ?? []), ...t.portals.map((i) => gateObjs[i])]));
  const carried = (f: FloorParts) =>
    pivotAt(f.x, f.y, [
      ...f.floors.map((i) => floorObjs[i]),
      ...f.walls.flatMap((i) => wallObjs[i] ?? []),
      ...f.props.map((i) => propObjs[i]),
      ...(f.portals ?? []).map((i) => gateObjs[i]),
      ...(f.switches ?? []).map((i) => switchMeshes[i]),
    ]);
  const floorPivots = (arena.moving_floors ?? []).map(carried);
  const tilePivots = tiles.map(carried);
  const trapPivots = traps.map((t) => {
    const { cx, cy } = getShapeCenterAndSize(arena.floor_shapes![t.floor]);
    return pivotAt(cx, cy, [floorObjs[t.floor]]);
  });
  const pathPivots = (arena.path_movers ?? []).map((p) => pivotAt(p.x, p.y, wallObjs[p.wall_index] ?? []));

  return {
    group,
    biome,
    rotatorPivots,
    turnPivots,
    floorPivots,
    tilePivots,
    trapPivots,
    pathPivots,
    propMeshes,
    waterMeshes,
    movingWallMeshes,
    switchMeshes,
    teleportalMats,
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
