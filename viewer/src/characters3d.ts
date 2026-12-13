import * as THREE from 'three';
import {
  getCharacterDef,
  getCharacterVisualMeta,
  getHatDef,
} from './characterCatalog';
import type { CharacterMeshOptions } from './types';

type FaceStyle =
  | 'smile'
  | 'wide_coffee'
  | 'grin'
  | 'squiggle'
  | 'frown'
  | 'chill'
  | 'cranky'
  | 'ecstatic'
  | 'eager'
  | 'deadpan'
  | 'vamp'
  | 'bleh'
  | 'slurp'
  | 'sour'
  | 'fish'
  | 'tough';

function mat(
  color: number | string,
  roughness = 0.45,
  metalness = 0.04,
): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({ color, roughness, metalness });
}

function addShadowed(parent: THREE.Object3D, mesh: THREE.Object3D): void {
  mesh.traverse((child) => {
    if ((child as THREE.Mesh).isMesh) {
      child.castShadow = true;
      child.receiveShadow = true;
    }
  });
  parent.add(mesh);
}

/**
 * Extrude a 2D shape (u = horizontal width, v = vertical height) into a character slab facing +X.
 * Front face lies at +depth/2 + bevelSize along +X, width along Z, height along Y.
 */
function extrudeFrontSlab(
  shape: THREE.Shape,
  depth: number,
  bevel = 0.05,
  bevelSegments = 3,
): THREE.ExtrudeGeometry {
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: bevel > 0,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments,
    curveSegments: 16,
  });
  geo.translate(0, 0, -depth * 0.5);
  geo.rotateY(Math.PI / 2);
  return geo;
}

function addStubbyLimbs(
  parent: THREE.Object3D,
  color: number | string,
  armY = 0.48,
  armZ = 0.48,
  footZ = 0.21,
  armX = 0.05,
): void {
  const limbMat = mat(color, 0.52, 0.02);
  const footGeo = new THREE.CapsuleGeometry(0.082, 0.085, 6, 10);
  const armGeo = new THREE.CapsuleGeometry(0.064, 0.1, 6, 10);

  for (const side of [-1, 1]) {
    const foot = new THREE.Mesh(footGeo, limbMat);
    foot.rotation.z = Math.PI / 2;
    foot.position.set(0.04, 0.085, side * footZ);
    foot.userData.walkFoot = side; // animated by renderer3d (game Walk clip)
    foot.userData.baseX = 0.04;
    foot.castShadow = true;
    foot.receiveShadow = true;
    parent.add(foot);

    // Arms hang from a shoulder pivot so renderer3d can swing them (anim/rigPose.ts).
    // Pivot rotations: x = raise sideways (+ = up/out), z = swing forward/back.
    const shoulder = new THREE.Group();
    shoulder.position.set(armX, armY + 0.07, side * armZ);
    shoulder.userData.armPivot = side;
    const arm = new THREE.Mesh(armGeo, limbMat);
    arm.rotation.x = side * 0.65;
    arm.rotation.z = -0.15;
    arm.position.set(0, -0.07, 0);
    arm.castShadow = true;
    arm.receiveShadow = true;
    shoulder.add(arm);
    parent.add(shoulder);
  }
}

function addCuteFace(
  parent: THREE.Object3D,
  x: number,
  y: number,
  spreadZ: number,
  style: FaceStyle,
  scale = 1,
  zCenter = 0,
): void {
  const eyeMat = new THREE.MeshStandardMaterial({
    color: 0x111827,
    roughness: 0.1,
    metalness: 0.08,
  });
  const glintMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const whiteMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.22 });
  const pinkMat = new THREE.MeshBasicMaterial({ color: 0xfb7185 });

  if (style === 'wide_coffee') {
    const ringGeo = new THREE.SphereGeometry(0.145 * scale, 14, 12);
    ringGeo.scale(0.55, 1, 1);
    const pupilGeo = new THREE.SphereGeometry(0.068 * scale, 10, 8);
    const glintGeo = new THREE.SphereGeometry(0.028 * scale, 8, 8);

    for (const side of [-1, 1]) {
      const z = zCenter + side * spreadZ;
      const ring = new THREE.Mesh(ringGeo, whiteMat);
      ring.position.set(x, y, z);
      parent.add(ring);

      const pupil = new THREE.Mesh(pupilGeo, eyeMat);
      pupil.position.set(x + 0.064 * scale, y + (side > 0 ? 0.012 : -0.012) * scale, z);
      parent.add(pupil);

      const glint = new THREE.Mesh(glintGeo, glintMat);
      glint.position.set(x + 0.11 * scale, y + 0.045 * scale, z - side * 0.02 * scale);
      parent.add(glint);
    }

    const mouth = new THREE.Mesh(
      new THREE.BoxGeometry(0.06 * scale, 0.092 * scale, 0.27 * scale),
      whiteMat,
    );
    mouth.position.set(x + 0.02 * scale, y - 0.165 * scale, zCenter);
    parent.add(mouth);

    const teethLine = new THREE.Mesh(
      new THREE.BoxGeometry(0.072 * scale, 0.022 * scale, 0.25 * scale),
      eyeMat,
    );
    teethLine.position.set(x + 0.03 * scale, y - 0.165 * scale, zCenter);
    parent.add(teethLine);
    return;
  }

  if (style === 'slurp') {
    // Happy curved squinting ^ ^ eyes + cute slurping o mouth!
    const arcGeo = new THREE.TorusGeometry(0.08 * scale, 0.024 * scale, 6, 12, Math.PI);
    for (const side of [-1, 1]) {
      const arc = new THREE.Mesh(arcGeo, eyeMat);
      arc.rotation.y = Math.PI / 2;
      arc.position.set(x + 0.02 * scale, y - 0.01 * scale, zCenter + side * spreadZ);
      parent.add(arc);
    }
    const oMouth = new THREE.Mesh(
      new THREE.TorusGeometry(0.048 * scale, 0.02 * scale, 8, 14),
      eyeMat,
    );
    oMouth.rotation.y = Math.PI / 2;
    oMouth.position.set(x + 0.03 * scale, y - 0.115 * scale, zCenter);
    parent.add(oMouth);
    const oFill = new THREE.Mesh(new THREE.SphereGeometry(0.04 * scale, 8, 8), pinkMat);
    oFill.scale.set(0.4, 1, 1);
    oFill.position.set(x + 0.022 * scale, y - 0.115 * scale, zCenter);
    parent.add(oFill);
    return;
  }

  // Standard glossy Boomerang Fu eyes with crisp white sparkle glints
  const eyeRadius =
    style === 'ecstatic' || style === 'eager' || style === 'fish' ? 0.125 * scale : 0.108 * scale;
  const eyeGeo = new THREE.SphereGeometry(eyeRadius, 12, 10);
  const glintGeo = new THREE.SphereGeometry(0.036 * scale, 8, 8);
  const tinyGlintGeo = new THREE.SphereGeometry(0.018 * scale, 6, 6);

  for (const side of [-1, 1]) {
    const z = zCenter + side * spreadZ;
    const eye = new THREE.Mesh(eyeGeo, eyeMat);
    eye.position.set(x, y, z);
    if (style === 'deadpan') {
      eye.scale.set(0.8, 0.62, 1);
    }
    parent.add(eye);

    const g1 = new THREE.Mesh(glintGeo, glintMat);
    g1.position.set(x + eyeRadius * 0.78, y + 0.045 * scale, z - side * 0.022 * scale);
    parent.add(g1);

    if (style === 'ecstatic' || style === 'eager') {
      const g2 = new THREE.Mesh(tinyGlintGeo, glintMat);
      g2.position.set(x + eyeRadius * 0.78, y - 0.032 * scale, z + side * 0.03 * scale);
      parent.add(g2);
    }

    // Eyebrows / eyelids for specific expressive fighters
    if (style === 'cranky' || style === 'sour' || style === 'tough') {
      const brow = new THREE.Mesh(
        new THREE.BoxGeometry(0.055 * scale, 0.036 * scale, 0.18 * scale),
        eyeMat,
      );
      brow.position.set(x + 0.05 * scale, y + 0.125 * scale, z);
      const tilt = style === 'tough' ? 0.22 : 0.36;
      brow.rotation.x = side * tilt;
      parent.add(brow);
    } else if (style === 'deadpan') {
      const lid = new THREE.Mesh(
        new THREE.BoxGeometry(0.06 * scale, 0.032 * scale, 0.18 * scale),
        eyeMat,
      );
      lid.position.set(x + 0.055 * scale, y + 0.075 * scale, z);
      parent.add(lid);
    } else if (style === 'frown') {
      const droopy = new THREE.Mesh(
        new THREE.BoxGeometry(0.045 * scale, 0.025 * scale, 0.14 * scale),
        eyeMat,
      );
      droopy.position.set(x + 0.055 * scale, y + 0.115 * scale, z);
      droopy.rotation.x = -side * 0.24;
      parent.add(droopy);
    }
  }

  // Mouth per expression
  if (style === 'smile' || style === 'chill') {
    const mouth = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.034 * scale, style === 'chill' ? 0.06 * scale : 0.085 * scale, 4, 8),
      eyeMat,
    );
    mouth.rotation.x = Math.PI / 2;
    mouth.position.set(x + 0.03 * scale, y - 0.11 * scale, zCenter);
    parent.add(mouth);
    if (style === 'smile') {
      const tongue = new THREE.Mesh(new THREE.SphereGeometry(0.03 * scale, 6, 6), pinkMat);
      tongue.position.set(x + 0.056 * scale, y - 0.125 * scale, zCenter);
      parent.add(tongue);
    }
  } else if (style === 'ecstatic') {
    const open = new THREE.Mesh(new THREE.SphereGeometry(0.095 * scale, 12, 10), eyeMat);
    open.scale.set(0.45, 1.0, 1.25);
    open.position.set(x + 0.035 * scale, y - 0.135 * scale, zCenter);
    parent.add(open);
    const tongue = new THREE.Mesh(new THREE.SphereGeometry(0.055 * scale, 8, 8), pinkMat);
    tongue.scale.set(0.5, 0.7, 1.0);
    tongue.position.set(x + 0.062 * scale, y - 0.165 * scale, zCenter);
    parent.add(tongue);
  } else if (style === 'grin' || style === 'eager') {
    const mouth = new THREE.Mesh(
      new THREE.BoxGeometry(0.052 * scale, 0.078 * scale, 0.22 * scale),
      whiteMat,
    );
    mouth.position.set(x + 0.035 * scale, y - 0.12 * scale, zCenter);
    parent.add(mouth);
    const rim = new THREE.Mesh(
      new THREE.BoxGeometry(0.042 * scale, 0.098 * scale, 0.24 * scale),
      eyeMat,
    );
    rim.position.set(x + 0.025 * scale, y - 0.12 * scale, zCenter);
    parent.add(rim);
  } else if (style === 'squiggle') {
    const seg1 = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.022 * scale, 0.09 * scale, 4, 6),
      eyeMat,
    );
    seg1.rotation.x = Math.PI / 2 + 0.22;
    seg1.position.set(x + 0.035 * scale, y - 0.095 * scale, zCenter - 0.045 * scale);
    parent.add(seg1);
    const seg2 = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.022 * scale, 0.09 * scale, 4, 6),
      eyeMat,
    );
    seg2.rotation.x = Math.PI / 2 - 0.22;
    seg2.position.set(x + 0.035 * scale, y - 0.095 * scale, zCenter + 0.045 * scale);
    parent.add(seg2);
  } else if (style === 'frown' || style === 'sour') {
    const mouth = new THREE.Mesh(
      new THREE.TorusGeometry(0.062 * scale, 0.022 * scale, 6, 12, Math.PI),
      eyeMat,
    );
    mouth.rotation.y = Math.PI / 2;
    mouth.position.set(x + 0.04 * scale, y - 0.145 * scale, zCenter);
    parent.add(mouth);
  } else if (style === 'cranky' || style === 'tough') {
    const smirk = new THREE.Mesh(
      new THREE.BoxGeometry(0.05 * scale, 0.038 * scale, 0.2 * scale),
      eyeMat,
    );
    smirk.rotation.x = 0.14;
    smirk.position.set(x + 0.035 * scale, y - 0.12 * scale, zCenter);
    parent.add(smirk);
    const tooth = new THREE.Mesh(
      new THREE.BoxGeometry(0.055 * scale, 0.03 * scale, 0.055 * scale),
      whiteMat,
    );
    tooth.position.set(x + 0.042 * scale, y - 0.12 * scale, zCenter + 0.05 * scale);
    parent.add(tooth);
  } else if (style === 'deadpan') {
    const line = new THREE.Mesh(
      new THREE.BoxGeometry(0.045 * scale, 0.028 * scale, 0.18 * scale),
      eyeMat,
    );
    line.position.set(x + 0.035 * scale, y - 0.115 * scale, zCenter);
    parent.add(line);
  } else if (style === 'vamp') {
    // Mischievous smile with TWO tiny cute vampiric buck teeth ('vamp-fry-re')!
    const line = new THREE.Mesh(
      new THREE.BoxGeometry(0.045 * scale, 0.03 * scale, 0.22 * scale),
      eyeMat,
    );
    line.position.set(x + 0.035 * scale, y - 0.105 * scale, zCenter);
    parent.add(line);
    const fangGeo = new THREE.ConeGeometry(0.024 * scale, 0.06 * scale, 4);
    for (const side of [-1, 1]) {
      const fang = new THREE.Mesh(fangGeo, whiteMat);
      fang.rotation.z = Math.PI;
      fang.position.set(x + 0.048 * scale, y - 0.135 * scale, zCenter + side * 0.055 * scale);
      parent.add(fang);
    }
  } else if (style === 'bleh') {
    // Cheeky sideways tongue-out smirk (:p)!
    const line = new THREE.Mesh(
      new THREE.BoxGeometry(0.045 * scale, 0.032 * scale, 0.2 * scale),
      eyeMat,
    );
    line.position.set(x + 0.035 * scale, y - 0.105 * scale, zCenter);
    parent.add(line);
    const tongue = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.035 * scale, 0.055 * scale, 4, 8),
      pinkMat,
    );
    tongue.rotation.z = 0.35;
    tongue.rotation.x = 0.28;
    tongue.position.set(x + 0.065 * scale, y - 0.145 * scale, zCenter + 0.055 * scale);
    parent.add(tongue);
  } else if (style === 'fish') {
    // Plump cute O-shaped fish lips
    const lips = new THREE.Mesh(
      new THREE.TorusGeometry(0.062 * scale, 0.03 * scale, 10, 16),
      mat(0x38bdf8, 0.3),
    );
    lips.rotation.y = Math.PI / 2;
    lips.position.set(x + 0.06 * scale, y - 0.125 * scale, zCenter);
    parent.add(lips);
    const hole = new THREE.Mesh(new THREE.SphereGeometry(0.046 * scale, 8, 8), eyeMat);
    hole.scale.set(0.5, 1, 1);
    hole.position.set(x + 0.045 * scale, y - 0.125 * scale, zCenter);
    parent.add(hole);
  }
}

// ============================================================================
// DEDICATED 3D BUILDERS FOR ALL 24 BOOMERANG FU CHARACTERS
// ============================================================================

function buildAvocado(g: THREE.Group): void {
  addStubbyLimbs(g, 0x365314, 0.56, 0.45);

  // Pear-shaped outer forest-green shell
  const shellLower = new THREE.Mesh(new THREE.SphereGeometry(0.49, 20, 16), mat(0x3e7028, 0.52));
  shellLower.scale.set(0.84, 1.05, 0.96);
  shellLower.position.set(-0.02, 0.52, 0);
  addShadowed(g, shellLower);

  const shellTop = new THREE.Mesh(new THREE.SphereGeometry(0.37, 18, 14), mat(0x3e7028, 0.52));
  shellTop.scale.set(0.82, 1.15, 0.92);
  shellTop.position.set(-0.02, 0.84, 0);
  addShadowed(g, shellTop);

  // Bright lime-yellow flat front flesh
  const fleshLower = new THREE.Mesh(new THREE.SphereGeometry(0.43, 16, 14), mat(0xc2ec66, 0.42));
  fleshLower.scale.set(0.36, 0.96, 0.84);
  fleshLower.position.set(0.27, 0.52, 0);
  g.add(fleshLower);

  const fleshTop = new THREE.Mesh(new THREE.SphereGeometry(0.32, 14, 12), mat(0xd9f99d, 0.42));
  fleshTop.scale.set(0.36, 1.02, 0.8);
  fleshTop.position.set(0.24, 0.82, 0);
  g.add(fleshTop);

  // Glossy brown protruding avocado pit in lower belly
  const pit = new THREE.Mesh(new THREE.SphereGeometry(0.225, 16, 12), mat(0x7c4a21, 0.22, 0.06));
  pit.scale.set(0.68, 1.0, 0.96);
  pit.position.set(0.37, 0.44, 0);
  addShadowed(g, pit);

  addCuteFace(g, 0.36, 0.78, 0.16, 'smile', 1.0);
}

function buildCoffee(g: THREE.Group): void {
  addStubbyLimbs(g, 0x5c3a21, 0.46, 0.47);

  const cupMat = mat(0xf4eee1, 0.28, 0.04);
  const cup = new THREE.Mesh(new THREE.CylinderGeometry(0.46, 0.41, 0.88, 22), cupMat);
  cup.position.y = 0.54;
  addShadowed(g, cup);

  // Ceramic rim lip ring
  const rim = new THREE.Mesh(new THREE.TorusGeometry(0.44, 0.036, 10, 24), cupMat);
  rim.rotation.x = Math.PI / 2;
  rim.position.y = 0.97;
  addShadowed(g, rim);

  // Curved ceramic C-handle on back-side
  const handle = new THREE.Mesh(
    new THREE.TorusGeometry(0.24, 0.072, 10, 18, Math.PI * 1.15),
    mat(0xe7dfd0, 0.3),
  );
  handle.position.set(-0.42, 0.56, 0);
  handle.rotation.z = Math.PI * 0.45;
  addShadowed(g, handle);

  // Glossy dark espresso + crema ring
  const espresso = new THREE.Mesh(
    new THREE.CylinderGeometry(0.41, 0.41, 0.06, 20),
    mat(0x3b200f, 0.16, 0.1),
  );
  espresso.position.y = 0.96;
  g.add(espresso);

  const crema = new THREE.Mesh(
    new THREE.TorusGeometry(0.33, 0.03, 8, 20),
    mat(0x9a6438, 0.32),
  );
  crema.rotation.x = Math.PI / 2;
  crema.position.y = 0.99;
  g.add(crema);

  // Cute coffee drip running down front lip
  const drip = new THREE.Mesh(
    new THREE.CapsuleGeometry(0.036, 0.13, 4, 8),
    mat(0x4b2812, 0.18),
  );
  drip.position.set(0.455, 0.88, 0.05);
  g.add(drip);

  addCuteFace(g, 0.43, 0.62, 0.18, 'wide_coffee', 1.04);
}

function buildBacon(g: THREE.Group): void {
  addStubbyLimbs(g, 0x6e211b, 0.46, 0.44);

  const meatMat = mat(0xb84038, 0.36);
  const darkMeatMat = mat(0x8c2a24, 0.38);
  const fatMat = mat(0xf6c9b8, 0.4);

  // Wavy S-curved vertical ribbon of alternating lean red meat & cream fat stripes
  const slices = 7;
  const startY = 0.2;
  const totalH = 0.88;
  const segH = totalH / slices;
  for (let i = 0; i < slices; i++) {
    const t = i / (slices - 1);
    const waveX = Math.sin(t * Math.PI * 2.2) * 0.065;
    const tiltZ = Math.cos(t * Math.PI * 2.2) * 0.14;
    const y = startY + i * segH;

    // 5 vertical stripes across width (meat / fat / meat / fat / meat)
    const bands: Array<{ z: number; w: number; m: THREE.Material }> = [
      { z: -0.32, w: 0.17, m: darkMeatMat },
      { z: -0.17, w: 0.14, m: fatMat },
      { z: 0, w: 0.22, m: meatMat },
      { z: 0.17, w: 0.14, m: fatMat },
      { z: 0.32, w: 0.17, m: darkMeatMat },
    ];
    for (const b of bands) {
      const strip = new THREE.Mesh(
        new THREE.BoxGeometry(0.32, segH + 0.03, b.w),
        b.m,
      );
      strip.position.set(waveX, y, b.z);
      strip.rotation.z = tiltZ;
      addShadowed(g, strip);
    }
  }

  addCuteFace(g, 0.21, 0.6, 0.18, 'grin', 1.0);
}

function buildDonut(g: THREE.Group): void {
  addStubbyLimbs(g, 0x9c6e3b, 0.44, 0.54);

  // Golden fried dough torus with genuine center hole
  const dough = new THREE.Mesh(
    new THREE.TorusGeometry(0.36, 0.2, 16, 26),
    mat(0xe4aa60, 0.54),
  );
  dough.position.y = 0.6;
  dough.rotation.y = Math.PI / 2;
  addShadowed(g, dough);

  // Glossy hot-pink strawberry frosting cap draped across the top half
  const icingMat = mat(0xf46a9e, 0.18, 0.05);
  const icing = new THREE.Mesh(
    new THREE.TorusGeometry(0.365, 0.185, 14, 24, Math.PI * 1.18),
    icingMat,
  );
  icing.position.set(0.04, 0.63, 0);
  icing.rotation.y = Math.PI / 2;
  icing.rotation.z = -0.18;
  addShadowed(g, icing);

  // Cute wavy frosting drips around mid-donut
  const dripAngles = [0.05, 0.35, 2.75, 3.08];
  for (const a of dripAngles) {
    const drip = new THREE.Mesh(new THREE.SphereGeometry(0.085, 10, 8), icingMat);
    drip.scale.set(0.85, 1.35, 0.9);
    drip.position.set(0.14, 0.6 + Math.sin(a) * 0.36, Math.cos(a) * 0.36);
    g.add(drip);
  }

  // Colorful rainbow sprinkles on frosting
  const spCols = [0xfef08a, 0x38bdf8, 0x4ade80, 0xffffff, 0xfb923c];
  const spGeo = new THREE.CapsuleGeometry(0.025, 0.08, 4, 6);
  for (let s = 0; s < 12; s++) {
    const a = 0.22 + (s / 11) * Math.PI * 0.78;
    const sideX = s % 3 === 0 ? -0.15 : 0.21;
    const sp = new THREE.Mesh(spGeo, mat(spCols[s % spCols.length], 0.26));
    sp.position.set(sideX, 0.64 + Math.sin(a) * 0.39, Math.cos(a) * 0.39);
    sp.rotation.set(a * 1.3, 0.5, 0.75);
    g.add(sp);
  }

  // Quirky cute face perched neatly on upper frosted arch above the donut hole
  addCuteFace(g, 0.22, 0.93, 0.14, 'squiggle', 0.76);
}

function buildSushi(g: THREE.Group): void {
  addStubbyLimbs(g, 0x26332e, 0.45, 0.48);

  // Plump rounded rectangular white sushi rice cushion
  const riceShape = new THREE.Shape();
  riceShape.moveTo(-0.34, 0.14);
  riceShape.quadraticCurveTo(-0.46, 0.14, -0.46, 0.3);
  riceShape.lineTo(-0.46, 0.72);
  riceShape.quadraticCurveTo(-0.46, 0.88, -0.32, 0.88);
  riceShape.lineTo(0.32, 0.88);
  riceShape.quadraticCurveTo(0.46, 0.88, 0.46, 0.72);
  riceShape.lineTo(0.46, 0.3);
  riceShape.quadraticCurveTo(0.46, 0.14, 0.34, 0.14);
  riceShape.closePath();

  const rice = new THREE.Mesh(extrudeFrontSlab(riceShape, 0.56, 0.08, 4), mat(0xf8fafc, 0.62));
  addShadowed(g, rice);

  // Glossy coral-orange salmon nigiri topping draped over crown
  const salmonMat = mat(0xff7a45, 0.26);
  const salmon = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.2, 0.96), salmonMat);
  salmon.position.set(0, 0.94, 0);
  addShadowed(g, salmon);

  // Rounded ends of salmon fillet
  for (const side of [-1, 1]) {
    const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.1, 0.68, 12), salmonMat);
    cap.rotation.z = Math.PI / 2;
    cap.position.set(0, 0.94, side * 0.48);
    addShadowed(g, cap);
  }

  // Pale diagonal fat marbling stripes across salmon
  const marbleMat = mat(0xffd1ba, 0.34);
  for (let i = -2; i <= 2; i++) {
    const line = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.035, 0.055), marbleMat);
    line.position.set(0, 1.03, i * 0.17);
    line.rotation.y = 0.45;
    g.add(line);
  }

  // Dark seaweed nori waist/vertical belt wrapping around rice & salmon
  const noriMat = mat(0x26332e, 0.65);
  const belt = new THREE.Mesh(new THREE.BoxGeometry(0.74, 0.92, 0.24), noriMat);
  belt.position.set(0, 0.58, 0);
  addShadowed(g, belt);

  // Side nori wrap accent so face sits on crisp white rice flanks or clean nori front
  const facePad = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.48, 0.68), mat(0xf8fafc, 0.6));
  facePad.position.set(0.34, 0.54, 0);
  g.add(facePad);

  addCuteFace(g, 0.37, 0.56, 0.18, 'smile', 0.96);
}

function buildEggplant(g: THREE.Group): void {
  addStubbyLimbs(g, 0x3b0764, 0.46, 0.46);

  // Glossy bottom-heavy purple aubergine pear silhouette
  const purpleMat = mat(0x7c4dff, 0.2, 0.06);
  const bottomBulb = new THREE.Mesh(new THREE.SphereGeometry(0.48, 20, 16), purpleMat);
  bottomBulb.scale.set(0.95, 1.0, 0.96);
  bottomBulb.position.y = 0.52;
  addShadowed(g, bottomBulb);

  const upperNeck = new THREE.Mesh(new THREE.SphereGeometry(0.36, 18, 14), purpleMat);
  upperNeck.scale.set(0.9, 1.2, 0.9);
  upperNeck.position.y = 0.84;
  addShadowed(g, upperNeck);

  // Five-pointed leafy green calyx cap gripping crown
  const leafMat = mat(0x4ade80, 0.44);
  const cap = new THREE.Mesh(new THREE.ConeGeometry(0.38, 0.26, 6), leafMat);
  cap.position.y = 1.12;
  addShadowed(g, cap);

  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2;
    const sepal = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.24, 5), leafMat);
    sepal.position.set(Math.cos(a) * 0.24, 1.01, Math.sin(a) * 0.24);
    sepal.rotation.z = Math.cos(a) * -0.7;
    sepal.rotation.x = Math.sin(a) * 0.7;
    addShadowed(g, sepal);
  }

  // Curved green stem nub
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.08, 0.24, 8), mat(0x22c55e, 0.45));
  stem.position.set(-0.04, 1.29, 0);
  stem.rotation.z = 0.34;
  addShadowed(g, stem);

  addCuteFace(g, 0.42, 0.6, 0.16, 'frown', 1.0);
}

function buildBanana(g: THREE.Group): void {
  addStubbyLimbs(g, 0xb89614, 0.44, 0.4);

  // Gently curved upright creamy pale-yellow inner banana fruit shaft
  const fruitMat = mat(0xfef3b3, 0.42);
  const lowerFruit = new THREE.Mesh(new THREE.CapsuleGeometry(0.24, 0.42, 10, 16), fruitMat);
  lowerFruit.position.set(0.02, 0.48, 0);
  lowerFruit.rotation.z = 0.08;
  addShadowed(g, lowerFruit);

  const upperFruit = new THREE.Mesh(new THREE.CapsuleGeometry(0.22, 0.4, 10, 16), fruitMat);
  upperFruit.position.set(-0.02, 0.88, 0);
  upperFruit.rotation.z = 0.22;
  addShadowed(g, upperFruit);

  // Dark brown woody tip on top crown
  const tip = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.075, 0.14, 8), mat(0x5c3d1e, 0.65));
  tip.position.set(-0.09, 1.22, 0);
  tip.rotation.z = 0.32;
  addShadowed(g, tip);

  // Golden-yellow unpeeled lower wrap
  const peelMat = mat(0xe5d138, 0.36);
  const basePeel = new THREE.Mesh(new THREE.CylinderGeometry(0.285, 0.26, 0.42, 16), peelMat);
  basePeel.position.set(0.02, 0.34, 0);
  addShadowed(g, basePeel);

  // Three gracefully drooping peeled-back banana peel petals flaring around the waist!
  const petalAngles = [0.25, 2.35, -2.05];
  for (const ang of petalAngles) {
    const pivot = new THREE.Group();
    pivot.position.set(0.02, 0.56, 0);
    pivot.rotation.y = ang;

    const upperFlap = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.32, 0.24), peelMat);
    upperFlap.position.set(0.28, -0.05, 0);
    upperFlap.rotation.z = -0.78;
    addShadowed(pivot, upperFlap);

    const tipFlap = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.26, 6), peelMat);
    tipFlap.position.set(0.45, -0.22, 0);
    tipFlap.rotation.z = -2.55;
    addShadowed(pivot, tipFlap);

    g.add(pivot);
  }

  addCuteFace(g, 0.21, 0.82, 0.115, 'chill', 0.86);
}

function buildMilk(g: THREE.Group): void {
  addStubbyLimbs(g, 0x5babfa, 0.46, 0.44);

  const whiteMat = mat(0xf8fafc, 0.36);
  const blueMat = mat(0x5babfa, 0.34);
  const deepBlueMat = mat(0x2563eb, 0.38);

  // Main rectangular white paper carton body
  const box = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.74, 0.66), whiteMat);
  box.position.y = 0.51;
  addShadowed(g, box);

  // Bold sky-blue horizontal band near lower carton
  const band = new THREE.Mesh(new THREE.BoxGeometry(0.635, 0.16, 0.675), blueMat);
  band.position.y = 0.26;
  g.add(band);

  // Pitched triangular gable roof (sloping in Z so front +X face shows crisp flat white & blue slope)
  const roofGeo = new THREE.CylinderGeometry(0.01, 0.46, 0.28, 4);
  roofGeo.rotateY(Math.PI / 4);
  const roof = new THREE.Mesh(roofGeo, blueMat);
  roof.scale.set(0.95, 1, 1.02);
  roof.position.y = 1.02;
  addShadowed(g, roof);

  // Flat crimped top paper seal fin along roof ridge
  const fin = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.12, 0.64), whiteMat);
  fin.position.y = 1.16;
  addShadowed(g, fin);

  const finStripe = new THREE.Mesh(new THREE.BoxGeometry(0.088, 0.04, 0.65), deepBlueMat);
  finStripe.position.y = 1.19;
  g.add(finStripe);

  // Little blue milk-drop emblem on side
  const drop = new THREE.Mesh(new THREE.SphereGeometry(0.09, 10, 8), deepBlueMat);
  drop.scale.set(0.8, 1.25, 0.4);
  drop.position.set(0, 0.56, 0.335);
  g.add(drop);

  addCuteFace(g, 0.31, 0.58, 0.16, 'chill', 0.96);
}

function buildWatermelon(g: THREE.Group): void {
  addStubbyLimbs(g, 0x2f8f46, 0.46, 0.48);

  // Curved dark-green striped rind base + thin pale mint inner rind + juicy crimson triangular wedge!
  const fleshShape = new THREE.Shape();
  fleshShape.moveTo(0, 1.14);
  fleshShape.lineTo(0.49, 0.34);
  fleshShape.quadraticCurveTo(0, 0.18, -0.49, 0.34);
  fleshShape.closePath();

  const flesh = new THREE.Mesh(extrudeFrontSlab(fleshShape, 0.32, 0.045, 3), mat(0xe52240, 0.34));
  addShadowed(g, flesh);

  // Pale mint inner rind arc
  const innerRindShape = new THREE.Shape();
  innerRindShape.moveTo(0.51, 0.35);
  innerRindShape.quadraticCurveTo(0, 0.19, -0.51, 0.35);
  innerRindShape.lineTo(-0.54, 0.29);
  innerRindShape.quadraticCurveTo(0, 0.12, 0.54, 0.29);
  innerRindShape.closePath();
  const innerRind = new THREE.Mesh(
    extrudeFrontSlab(innerRindShape, 0.34, 0.035, 2),
    mat(0xd9f99d, 0.45),
  );
  addShadowed(g, innerRind);

  // Dark green curved outer rind bottom
  const rindShape = new THREE.Shape();
  rindShape.moveTo(0.54, 0.3);
  rindShape.quadraticCurveTo(0, 0.13, -0.54, 0.3);
  rindShape.lineTo(-0.56, 0.21);
  rindShape.quadraticCurveTo(0, 0.04, 0.56, 0.21);
  rindShape.closePath();
  const rind = new THREE.Mesh(extrudeFrontSlab(rindShape, 0.36, 0.04, 2), mat(0x2f8f46, 0.44));
  addShadowed(g, rind);

  // Glossy black teardrop watermelon seeds embedded on front and back
  const seedMat = mat(0x1e1b18, 0.18);
  const seedGeo = new THREE.SphereGeometry(0.036, 8, 8);
  seedGeo.scale(0.5, 1.35, 0.8);
  const seedCoords: Array<[number, number]> = [
    [0.44, -0.24],
    [0.42, 0.25],
    [0.86, 0.0],
    [0.37, 0.04],
    [0.74, -0.18],
    [0.74, 0.18],
  ];
  for (const [sy, sz] of seedCoords) {
    for (const sideX of [-1, 1]) {
      // Avoid seeds colliding with eyes on front face
      if (sideX > 0 && sy > 0.5 && sy < 0.78 && Math.abs(sz) < 0.22) continue;
      const seed = new THREE.Mesh(seedGeo, seedMat);
      seed.position.set(sideX * 0.195, sy, sz);
      g.add(seed);
    }
  }

  // Iconic cranky furrowed eyebrows + determined smirk!
  addCuteFace(g, 0.2, 0.62, 0.15, 'cranky', 0.92);
}

function buildIceCream(g: THREE.Group): void {
  addStubbyLimbs(g, 0x0f766e, 0.56, 0.44, 0.18);

  // Warm birch wooden popsicle stick protruding from bottom center
  const stick = new THREE.Mesh(
    new THREE.BoxGeometry(0.08, 0.38, 0.14),
    mat(0xd6a46c, 0.62),
  );
  stick.position.set(0, 0.22, 0);
  addShadowed(g, stick);

  // Rounded-top rectangular mint-teal PaddlePop popsicle bar
  const popShape = new THREE.Shape();
  popShape.moveTo(-0.34, 0.34);
  popShape.lineTo(0.34, 0.34);
  popShape.lineTo(0.34, 0.9);
  popShape.absarc(0, 0.9, 0.34, 0, Math.PI, false);
  popShape.closePath();

  const bar = new THREE.Mesh(extrudeFrontSlab(popShape, 0.28, 0.06, 4), mat(0x4fd9be, 0.34));
  addShadowed(g, bar);

  // Pastel frosty swirl stripe & twin vertical pressed flutes
  const swirlMat = mat(0xa7f3d0, 0.38);
  for (const zOff of [-0.14, 0.14]) {
    const flute = new THREE.Mesh(new THREE.CapsuleGeometry(0.038, 0.44, 6, 8), swirlMat);
    flute.position.set(0.175, 0.74, zOff);
    g.add(flute);
  }
  const pinkSwirl = new THREE.Mesh(
    new THREE.BoxGeometry(0.36, 0.1, 0.68),
    mat(0xf472b6, 0.32),
  );
  pinkSwirl.position.set(0, 0.44, 0);
  g.add(pinkSwirl);

  // Cute melting drip bead on side edge
  const drip = new THREE.Mesh(new THREE.CapsuleGeometry(0.038, 0.12, 4, 8), mat(0x4fd9be, 0.24));
  drip.position.set(0.04, 0.36, 0.35);
  g.add(drip);

  addCuteFace(g, 0.19, 0.73, 0.16, 'ecstatic', 0.96);
}

function buildBread(g: THREE.Group): void {
  addStubbyLimbs(g, 0x855e24, 0.48, 0.48);

  // Classic domed-top sandwich toast silhouette (slightly pinched waist + puffed top dome)
  const outerShape = new THREE.Shape();
  outerShape.moveTo(-0.37, 0.16);
  outerShape.lineTo(0.37, 0.16);
  outerShape.lineTo(0.38, 0.74);
  outerShape.quadraticCurveTo(0.48, 0.88, 0.4, 1.02);
  outerShape.quadraticCurveTo(0, 1.18, -0.4, 1.02);
  outerShape.quadraticCurveTo(-0.48, 0.88, -0.38, 0.74);
  outerShape.closePath();

  const crust = new THREE.Mesh(extrudeFrontSlab(outerShape, 0.28, 0.055, 3), mat(0xab8c4a, 0.58));
  addShadowed(g, crust);

  // Soft warm-cream spongy crumb face inset on front & back
  const crumbShape = new THREE.Shape();
  crumbShape.moveTo(-0.31, 0.22);
  crumbShape.lineTo(0.31, 0.22);
  crumbShape.lineTo(0.32, 0.74);
  crumbShape.quadraticCurveTo(0.4, 0.86, 0.33, 0.96);
  crumbShape.quadraticCurveTo(0, 1.09, -0.33, 0.96);
  crumbShape.quadraticCurveTo(-0.4, 0.86, -0.32, 0.74);
  crumbShape.closePath();

  const crumb = new THREE.Mesh(extrudeFrontSlab(crumbShape, 0.33, 0.03, 2), mat(0xf5e3be, 0.65));
  g.add(crumb);

  addCuteFace(g, 0.195, 0.66, 0.17, 'smile', 1.0);
}

function buildCarrot(g: THREE.Group): void {
  addStubbyLimbs(g, 0xc2571a, 0.56, 0.42, 0.18);

  // Inverted tapered bright-orange conical root widest at shoulders
  const carrotMat = mat(0xe8874d, 0.42);
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.41, 0.18, 0.92, 20), carrotMat);
  body.position.y = 0.6;
  addShadowed(g, body);

  // Rounded orange shoulder crown
  const crown = new THREE.Mesh(new THREE.SphereGeometry(0.41, 18, 12), carrotMat);
  crown.scale.set(1, 0.42, 1);
  crown.position.y = 1.04;
  addShadowed(g, crown);

  // Subtle horizontal root-ridge groove rings
  const ridgeMat = mat(0xc2571a, 0.5);
  for (const [ry, rr] of [
    [0.36, 0.24],
    [0.54, 0.3],
    [0.84, 0.37],
  ]) {
    const ridge = new THREE.Mesh(new THREE.TorusGeometry(rr, 0.016, 6, 18), ridgeMat);
    ridge.rotation.x = Math.PI / 2;
    ridge.position.y = ry;
    g.add(ridge);
  }

  // Jaunty bouquet of 4 leafy green carrot-top fronds sprouting from the crown
  const leafMat = mat(0x4ade80, 0.42);
  const frondSpecs: Array<[number, number, number]> = [
    [0, 0.15, 0.22],
    [2.1, 0.28, 0.26],
    [-2.1, 0.26, 0.24],
    [1.05, 0.2, 0.2],
  ];
  for (const [rotY, tiltZ, len] of frondSpecs) {
    const frond = new THREE.Mesh(new THREE.CapsuleGeometry(0.065, len, 6, 8), leafMat);
    frond.position.set(Math.cos(rotY) * 0.08, 1.24, Math.sin(rotY) * 0.08);
    frond.rotation.y = rotY;
    frond.rotation.z = tiltZ;
    addShadowed(g, frond);
  }

  addCuteFace(g, 0.34, 0.72, 0.155, 'eager', 0.96);
}

function buildBurger(g: THREE.Group): void {
  addStubbyLimbs(g, 0x5c2e14, 0.48, 0.5);

  const bunMat = mat(0xf0c273, 0.48);

  // Flat golden bottom bun
  const bottomBun = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.43, 0.2, 22), bunMat);
  bottomBun.position.y = 0.24;
  addShadowed(g, bottomBun);

  // Thick char-grilled brown beef patty
  const patty = new THREE.Mesh(new THREE.CylinderGeometry(0.47, 0.47, 0.2, 22), mat(0x7c3f1d, 0.62));
  patty.position.y = 0.43;
  addShadowed(g, patty);

  // Melting square yellow cheddar cheese with pointed drooping corners
  const cheese = new THREE.Mesh(new THREE.BoxGeometry(0.76, 0.075, 0.76), mat(0xfacc15, 0.28));
  cheese.position.y = 0.55;
  cheese.rotation.y = Math.PI / 4;
  addShadowed(g, cheese);

  // Crisp wavy ruffled bright-green lettuce skirt
  const lettuceMat = mat(0x4ade80, 0.42);
  for (let i = 0; i < 10; i++) {
    const a = (i / 10) * Math.PI * 2;
    const ruffle = new THREE.Mesh(new THREE.SphereGeometry(0.14, 10, 8), lettuceMat);
    ruffle.scale.set(1.1, 0.45, 1.1);
    ruffle.position.set(Math.cos(a) * 0.42, 0.62, Math.sin(a) * 0.42);
    addShadowed(g, ruffle);
  }

  // Juicy tomato peek ring
  const tomato = new THREE.Mesh(new THREE.CylinderGeometry(0.43, 0.43, 0.06, 18), mat(0xef4444, 0.3));
  tomato.position.y = 0.67;
  g.add(tomato);

  // Domed golden brioche top bun
  const topBun = new THREE.Mesh(
    new THREE.SphereGeometry(0.47, 22, 16, 0, Math.PI * 2, 0, Math.PI * 0.55),
    bunMat,
  );
  topBun.scale.set(1, 0.82, 1);
  topBun.position.y = 0.68;
  addShadowed(g, topBun);

  // Pale sesame seeds speckled across top bun crown
  const seedMat = mat(0xfef9c3, 0.4);
  const seedGeo = new THREE.SphereGeometry(0.028, 6, 6);
  seedGeo.scale(1.4, 0.55, 0.85);
  for (let i = 0; i < 9; i++) {
    const a = (i / 9) * Math.PI * 2 + 0.3;
    const r = i % 2 === 0 ? 0.24 : 0.13;
    const seed = new THREE.Mesh(seedGeo, seedMat);
    seed.position.set(Math.cos(a) * r, 0.99 + (r < 0.2 ? 0.05 : 0), Math.sin(a) * r);
    seed.rotation.y = -a;
    g.add(seed);
  }

  // Chill laid-back face perched on domed top bun
  addCuteFace(g, 0.4, 0.83, 0.155, 'chill', 0.88);
}

function buildHotSauce(g: THREE.Group): void {
  addStubbyLimbs(g, 0x991b1b, 0.46, 0.4);

  const sauceMat = mat(0xf43530, 0.18, 0.08);
  // Cylindrical glass bottle filled with fiery red sauce
  const bottle = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.36, 0.68, 20), sauceMat);
  bottle.position.y = 0.48;
  addShadowed(g, bottle);

  // Tapered bottle shoulder
  const shoulder = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.35, 0.24, 20), sauceMat);
  shoulder.position.y = 0.94;
  addShadowed(g, shoulder);

  // Narrow tall bottle neck
  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.125, 0.14, 0.22, 16), sauceMat);
  neck.position.y = 1.14;
  addShadowed(g, neck);

  // Ribbed black/crimson screw cap
  const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.145, 0.145, 0.14, 14), mat(0x1f2937, 0.34));
  cap.position.y = 1.28;
  addShadowed(g, cap);

  // Wraparound vintage cream & yellow spice label band
  const label = new THREE.Mesh(
    new THREE.CylinderGeometry(0.362, 0.366, 0.42, 20),
    mat(0xfef08a, 0.45),
  );
  label.position.y = 0.5;
  g.add(label);

  const labelTrim = new THREE.Mesh(
    new THREE.CylinderGeometry(0.366, 0.368, 0.06, 20),
    mat(0xb91c1c, 0.4),
  );
  labelTrim.position.y = 0.31;
  g.add(labelTrim);

  // Stoic deadpan half-lidded expression
  addCuteFace(g, 0.34, 0.56, 0.14, 'deadpan', 0.92);
}

function buildBobaTea(g: THREE.Group): void {
  addStubbyLimbs(g, 0x7e22ce, 0.48, 0.46);

  // Tapered pastel taro-lavender milk tea cup
  const cup = new THREE.Mesh(
    new THREE.CylinderGeometry(0.43, 0.34, 0.82, 22),
    mat(0xd399ff, 0.24, 0.04),
  );
  cup.position.y = 0.54;
  addShadowed(g, cup);

  // Glossy dark-brown tapioca boba pearls clustered along the bottom rim!
  const pearlMat = mat(0x3b1f14, 0.14, 0.08);
  const pearlGeo = new THREE.SphereGeometry(0.065, 10, 8);
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    const row = i % 2;
    const p = new THREE.Mesh(pearlGeo, pearlMat);
    p.position.set(
      Math.cos(a) * (0.31 + row * 0.02),
      0.22 + row * 0.09,
      Math.sin(a) * (0.31 + row * 0.02),
    );
    g.add(p);
  }

  // Rim collar + clear snapped dome lid
  const collar = new THREE.Mesh(
    new THREE.TorusGeometry(0.43, 0.034, 8, 24),
    mat(0xf3e8ff, 0.2),
  );
  collar.rotation.x = Math.PI / 2;
  collar.position.y = 0.95;
  addShadowed(g, collar);

  const domeLid = new THREE.Mesh(
    new THREE.SphereGeometry(0.42, 20, 14, 0, Math.PI * 2, 0, Math.PI * 0.5),
    new THREE.MeshPhysicalMaterial({
      color: 0xffffff,
      roughness: 0.08,
      metalness: 0.02,
      transparent: true,
      opacity: 0.48,
    }),
  );
  domeLid.scale.set(1, 0.52, 1);
  domeLid.position.y = 0.95;
  g.add(domeLid);

  // Wide angled pink-striped boba straw poking through top
  const straw = new THREE.Mesh(
    new THREE.CylinderGeometry(0.062, 0.062, 0.42, 14),
    mat(0xff79b0, 0.3),
  );
  straw.position.set(-0.04, 1.22, 0.1);
  straw.rotation.x = 0.24;
  straw.rotation.z = 0.12;
  addShadowed(g, straw);

  addCuteFace(g, 0.37, 0.62, 0.16, 'smile', 0.96);
}

function buildFries(g: THREE.Group): void {
  addStubbyLimbs(g, 0x991b1b, 0.44, 0.46);

  // Tapered vibrant red fast-food fry carton with curved scoop front
  const redMat = mat(0xdc2626, 0.38);
  const carton = new THREE.Mesh(new THREE.BoxGeometry(0.44, 0.66, 0.72), redMat);
  carton.position.y = 0.48;
  addShadowed(g, carton);

  // Crisp white arch trim on carton front
  const trim = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.07, 0.74), mat(0xf8fafc, 0.4));
  trim.position.y = 0.24;
  g.add(trim);

  // Back higher scoop lip
  const backScoop = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.22, 0.7), redMat);
  backScoop.position.set(-0.18, 0.88, 0);
  addShadowed(g, backScoop);

  // Jagged fan-crown of 9 crispy golden-yellow French fry sticks!
  const fryMat = mat(0xf2d131, 0.42);
  const fryLightMat = mat(0xfef08a, 0.45);
  const frySpecs: Array<[number, number, number, number, number]> = [
    [0.02, 0.98, -0.26, 0.16, 0.44],
    [-0.06, 1.04, -0.17, 0.1, 0.52],
    [0.06, 1.0, -0.09, 0.04, 0.46],
    [-0.04, 1.08, 0.0, 0.0, 0.58],
    [0.07, 1.01, 0.09, -0.06, 0.48],
    [-0.05, 1.05, 0.18, -0.12, 0.54],
    [0.03, 0.97, 0.26, -0.18, 0.42],
    [-0.1, 1.02, -0.08, 0.08, 0.48],
    [-0.1, 1.01, 0.1, -0.08, 0.46],
  ];
  frySpecs.forEach(([fx, fy, fz, rotX, h], idx) => {
    const fry = new THREE.Mesh(
      new THREE.BoxGeometry(0.1, h, 0.1),
      idx % 2 === 0 ? fryMat : fryLightMat,
    );
    fry.position.set(fx, fy, fz);
    fry.rotation.x = rotX;
    fry.rotation.z = (idx % 3 - 1) * 0.06;
    addShadowed(g, fry);
  });

  // Signature quirky smile with two tiny vampiric buck teeth ('vamp-fry-re')
  addCuteFace(g, 0.22, 0.52, 0.17, 'vamp', 0.96);
}

function buildPineapple(g: THREE.Group): void {
  addStubbyLimbs(g, 0xb45309, 0.48, 0.48);

  // Plump golden-amber barrel oval body
  const body = new THREE.Mesh(
    new THREE.SphereGeometry(0.45, 20, 16),
    mat(0xfd9511, 0.44),
  );
  body.scale.set(0.95, 1.16, 0.95);
  body.position.y = 0.6;
  addShadowed(g, body);

  // Raised diamond lattice pineapple scales around circumference
  const scaleMat = mat(0xd97706, 0.5);
  const scaleGeo = new THREE.OctahedronGeometry(0.065, 0);
  scaleGeo.scale(0.55, 1.0, 1.0);
  for (let ring = 0; ring < 3; ring++) {
    const ry = 0.36 + ring * 0.22;
    const rad = ring === 1 ? 0.43 : 0.39;
    for (let i = 0; i < 10; i++) {
      const a = (i / 10) * Math.PI * 2 + ring * 0.31;
      // Leave smooth area on front face for expression
      if (Math.cos(a) > 0.72 && ry > 0.45 && ry < 0.78) continue;
      const sc = new THREE.Mesh(scaleGeo, scaleMat);
      sc.position.set(Math.cos(a) * rad, ry, Math.sin(a) * rad);
      sc.rotation.y = -a;
      g.add(sc);
    }
  }

  // Layered spiky crown rosette of emerald-green tropical sword leaves!
  const leafMat = mat(0x22c55e, 0.4);
  const darkLeafMat = mat(0x16a34a, 0.42);
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    const leaf = new THREE.Mesh(new THREE.ConeGeometry(0.08, 0.36, 5), leafMat);
    leaf.position.set(Math.cos(a) * 0.14, 1.18, Math.sin(a) * 0.14);
    leaf.rotation.z = -Math.cos(a) * 0.55;
    leaf.rotation.x = Math.sin(a) * 0.55;
    addShadowed(g, leaf);
  }
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + 0.4;
    const innerLeaf = new THREE.Mesh(new THREE.ConeGeometry(0.07, 0.38, 5), darkLeafMat);
    innerLeaf.position.set(Math.cos(a) * 0.06, 1.26, Math.sin(a) * 0.06);
    innerLeaf.rotation.z = -Math.cos(a) * 0.22;
    innerLeaf.rotation.x = Math.sin(a) * 0.22;
    addShadowed(g, innerLeaf);
  }

  // Cheeky playful tongue-out smirk (:p)!
  addCuteFace(g, 0.41, 0.6, 0.16, 'bleh', 0.96);
}

function buildRamen(g: THREE.Group): void {
  addStubbyLimbs(g, 0x78350f, 0.44, 0.52);

  const bowlMat = mat(0xe4dac9, 0.28);
  // Bowl foot ring
  const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.3, 0.12, 20), bowlMat);
  foot.position.y = 0.18;
  addShadowed(g, foot);

  // Wide rounded ceramic ramen bowl
  const bowl = new THREE.Mesh(
    new THREE.SphereGeometry(0.5, 22, 16, 0, Math.PI * 2, Math.PI * 0.45, Math.PI * 0.55),
    bowlMat,
  );
  bowl.scale.set(1, 1.25, 1);
  bowl.position.y = 0.84;
  addShadowed(g, bowl);

  // Decorative crimson-red rim stripe
  const rimStripe = new THREE.Mesh(
    new THREE.TorusGeometry(0.495, 0.034, 8, 24),
    mat(0xdc2626, 0.3),
  );
  rimStripe.rotation.x = Math.PI / 2;
  rimStripe.position.y = 0.85;
  addShadowed(g, rimStripe);

  // Savory golden broth + mounded curly yellow ramen noodles!
  const broth = new THREE.Mesh(
    new THREE.CylinderGeometry(0.46, 0.46, 0.06, 20),
    mat(0xd97706, 0.2),
  );
  broth.position.y = 0.84;
  g.add(broth);

  const noodleMat = mat(0xfbbf24, 0.46);
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    const coil = new THREE.Mesh(new THREE.TorusGeometry(0.14, 0.045, 8, 12), noodleMat);
    coil.position.set(Math.cos(a) * 0.2, 0.9 + (i % 2) * 0.04, Math.sin(a) * 0.2);
    coil.rotation.set(0.7, a, 0.4);
    addShadowed(g, coil);
  }

  // Pink-swirl white narutomaki fishcake slice
  const naruto = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.05, 14), mat(0xf8fafc, 0.35));
  naruto.position.set(0.16, 0.99, -0.18);
  naruto.rotation.z = -0.35;
  addShadowed(g, naruto);

  const swirl = new THREE.Mesh(new THREE.TorusGeometry(0.065, 0.018, 6, 12), mat(0xf472b6, 0.3));
  swirl.rotation.x = Math.PI / 2;
  swirl.position.set(0.17, 1.02, -0.18);
  swirl.rotation.y = -0.35;
  g.add(swirl);

  // Halved soft-boiled egg with golden yolk
  const eggWhite = new THREE.Mesh(new THREE.SphereGeometry(0.12, 12, 10), mat(0xffffff, 0.3));
  eggWhite.scale.set(1.2, 0.55, 0.9);
  eggWhite.position.set(-0.08, 0.98, 0.2);
  addShadowed(g, eggWhite);
  const yolk = new THREE.Mesh(new THREE.SphereGeometry(0.065, 10, 8), mat(0xf59e0b, 0.25));
  yolk.position.set(-0.08, 1.02, 0.2);
  g.add(yolk);

  // Dark nori seaweed sheet tucked at back
  const nori = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.28, 0.24), mat(0x1f2937, 0.7));
  nori.position.set(-0.34, 1.02, -0.08);
  nori.rotation.z = 0.25;
  addShadowed(g, nori);

  // Pair of wooden chopsticks perched diagonally on top
  const stickMat = mat(0xb45309, 0.5);
  for (let s = 0; s < 2; s++) {
    const chopstick = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.024, 0.85, 8), stickMat);
    chopstick.position.set(-0.02 + s * 0.06, 1.04, 0.02);
    chopstick.rotation.x = Math.PI / 2 + (s === 0 ? 0.14 : -0.08);
    chopstick.rotation.z = 0.12;
    addShadowed(g, chopstick);
  }

  // Happy squinting slurping face on ceramic bowl front
  addCuteFace(g, 0.45, 0.56, 0.17, 'slurp', 0.98);
}

function buildChocolate(g: THREE.Group): void {
  addStubbyLimbs(g, 0x14532d, 0.48, 0.46);

  const chocoMat = mat(0x6b3a24, 0.3);
  const darkChocoMat = mat(0x4a2414, 0.34);
  const wrapperMat = mat(0x5ed7b0, 0.26, 0.12);
  const foilMat = mat(0xd1fae5, 0.2, 0.35);

  // Base milk-chocolate bar slab with corner bite cutout on upper-right (z > 0, y > 0.85)
  const barShape = new THREE.Shape();
  barShape.moveTo(-0.36, 0.18);
  barShape.lineTo(0.36, 0.18);
  barShape.lineTo(0.36, 1.12);
  barShape.lineTo(-0.14, 1.12);
  // Curved bite-mark cutout missing from upper-right corner (in screen view, u = -0.36..+0.36 -> z = +0.36..-0.36)
  barShape.quadraticCurveTo(-0.14, 0.9, -0.36, 0.88);
  barShape.closePath();

  const bar = new THREE.Mesh(extrudeFrontSlab(barShape, 0.24, 0.03, 2), chocoMat);
  addShadowed(g, bar);

  // Molded beveled rectangular chocolate pips on upper half
  const pipGeo = new THREE.BoxGeometry(0.06, 0.16, 0.18);
  for (let row = 0; row < 2; row++) {
    for (let col = -1; col <= 1; col++) {
      // Skip bitten corner pip!
      if (row === 1 && col === 1) continue;
      const pip = new THREE.Mesh(pipGeo, darkChocoMat);
      pip.position.set(0.145, 0.78 + row * 0.21, col * 0.22);
      g.add(pip);
    }
  }

  // Silver foil peek edge above wrapper
  const foilEdge = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.08, 0.78), foilMat);
  foilEdge.position.set(0, 0.62, 0);
  foilEdge.rotation.x = 0.07;
  addShadowed(g, foilEdge);

  // Glossy mint-aqua paper wrapper hugging the lower half
  const wrapper = new THREE.Mesh(new THREE.BoxGeometry(0.33, 0.44, 0.79), wrapperMat);
  wrapper.position.set(0, 0.39, 0);
  addShadowed(g, wrapper);

  // Happy upbeat face on the front wrapper/bar
  addCuteFace(g, 0.175, 0.44, 0.16, 'smile', 0.94);
}

function buildJello(g: THREE.Group): void {
  addStubbyLimbs(g, 0x9d174d, 0.44, 0.5);

  const jellyMat = new THREE.MeshPhysicalMaterial({
    color: 0xe5539a,
    emissive: 0xbe185d,
    emissiveIntensity: 0.12,
    roughness: 0.12,
    metalness: 0.02,
    transparent: true,
    opacity: 0.88,
  });

  // Tapered fluted gelatin frustum core
  const core = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.48, 0.76, 20), jellyMat);
  core.position.y = 0.52;
  addShadowed(g, core);

  // Glossy scalloped vertical flutes around skirt
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    const rib = new THREE.Mesh(new THREE.CapsuleGeometry(0.082, 0.58, 6, 10), jellyMat);
    rib.position.set(Math.cos(a) * 0.38, 0.5, Math.sin(a) * 0.38);
    rib.rotation.z = Math.cos(a) * 0.16;
    rib.rotation.x = -Math.sin(a) * 0.16;
    addShadowed(g, rib);
  }

  // Smooth rounded gelatin top cap
  const topCap = new THREE.Mesh(new THREE.SphereGeometry(0.38, 18, 12), jellyMat);
  topCap.scale.set(1, 0.32, 1);
  topCap.position.y = 0.88;
  g.add(topCap);

  // Fluffy swirled white whipped cream dollop on top
  const creamMat = mat(0xfff7ed, 0.42);
  const cream1 = new THREE.Mesh(new THREE.TorusGeometry(0.13, 0.065, 8, 14), creamMat);
  cream1.rotation.x = Math.PI / 2;
  cream1.position.y = 1.0;
  addShadowed(g, cream1);
  const creamTip = new THREE.Mesh(new THREE.ConeGeometry(0.1, 0.16, 10), creamMat);
  creamTip.position.y = 1.1;
  addShadowed(g, creamTip);

  addCuteFace(g, 0.43, 0.54, 0.17, 'ecstatic', 0.94);
}

function buildGrapes(g: THREE.Group): void {
  addStubbyLimbs(g, 0x365314, 0.52, 0.48, 0.18);

  const grapeMat = mat(0x92db5e, 0.2, 0.06);
  const grapeAltMat = mat(0x7ccf45, 0.22, 0.05);

  // V-shaped triangular cluster of glossy spherical green grapes
  const grapeCoords: Array<[number, number, number, number]> = [
    // Bottom point
    [0, 0.28, 0, 0.2],
    // Second row
    [0.08, 0.46, -0.15, 0.19],
    [0.08, 0.46, 0.15, 0.19],
    [-0.12, 0.46, 0, 0.19],
    // Third row (widest)
    [0.14, 0.68, -0.24, 0.21],
    [0.18, 0.68, 0, 0.22],
    [0.14, 0.68, 0.24, 0.21],
    [-0.12, 0.68, -0.18, 0.2],
    [-0.12, 0.68, 0.18, 0.2],
    // Top shoulder row
    [0.08, 0.9, -0.22, 0.2],
    [0.12, 0.92, 0, 0.2],
    [0.08, 0.9, 0.22, 0.2],
    [-0.14, 0.9, -0.12, 0.19],
    [-0.14, 0.9, 0.12, 0.19],
  ];

  grapeCoords.forEach(([gx, gy, gz, r], idx) => {
    const berry = new THREE.Mesh(
      new THREE.SphereGeometry(r, 14, 12),
      idx % 2 === 0 ? grapeMat : grapeAltMat,
    );
    berry.position.set(gx, gy, gz);
    addShadowed(g, berry);
  });

  // Twisted woody-brown vine stem at crown
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.06, 0.24, 8), mat(0x78350f, 0.65));
  stem.position.set(-0.02, 1.15, 0);
  stem.rotation.z = 0.25;
  addShadowed(g, stem);

  // Broad veined green grape leaf perched by the stem
  const leaf = new THREE.Mesh(new THREE.SphereGeometry(0.18, 10, 8), mat(0x4ade80, 0.42));
  leaf.scale.set(1.0, 0.22, 1.3);
  leaf.position.set(-0.14, 1.14, 0.16);
  leaf.rotation.set(0.3, 0.4, 0.35);
  addShadowed(g, leaf);

  // Feisty grumpy sour-grapes scowl!
  addCuteFace(g, 0.37, 0.69, 0.17, 'sour', 0.94);
}

function buildSaltAndPepper(g: THREE.Group): void {
  addStubbyLimbs(g, 0x475569, 0.44, 0.56, 0.24);

  const glassMat = new THREE.MeshPhysicalMaterial({
    color: 0xe2e8f0,
    roughness: 0.12,
    metalness: 0.05,
    transparent: true,
    opacity: 0.42,
  });
  const silverMat = mat(0xcbd5e1, 0.22, 0.72);
  const darkHoleMat = mat(0x1e293b, 0.4);

  // Twin side-by-side fluted octagonal spice shakers (Salt on -Z, Pepper on +Z)
  const twins: Array<{ z: number; fillHex: number; face: FaceStyle }> = [
    { z: -0.235, fillHex: 0xf8fafc, face: 'smile' }, // Salt (white, sunny smile!)
    { z: 0.235, fillHex: 0x334155, face: 'sour' }, // Pepper (charcoal, grumpy scowl!)
  ];

  for (const twin of twins) {
    const shaker = new THREE.Group();
    shaker.position.set(0, 0, twin.z);

    // Spice interior
    const spice = new THREE.Mesh(
      new THREE.CylinderGeometry(0.2, 0.22, 0.64, 8),
      mat(twin.fillHex, 0.55),
    );
    spice.position.y = 0.48;
    addShadowed(shaker, spice);

    // Fluted octagonal glass outer wall
    const glass = new THREE.Mesh(new THREE.CylinderGeometry(0.225, 0.245, 0.68, 8), glassMat);
    glass.position.y = 0.49;
    shaker.add(glass);

    // Metallic silver collar + perforated dome cap
    const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.19, 0.2, 0.09, 14), silverMat);
    collar.position.y = 0.86;
    addShadowed(shaker, collar);

    const dome = new THREE.Mesh(
      new THREE.SphereGeometry(0.185, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.55),
      silverMat,
    );
    dome.position.y = 0.9;
    addShadowed(shaker, dome);

    // Shaker top holes
    for (let h = 0; h < 5; h++) {
      const a = (h / 5) * Math.PI * 2;
      const dot = new THREE.Mesh(new THREE.SphereGeometry(0.018, 6, 6), darkHoleMat);
      dot.position.set(Math.cos(a) * 0.075, 1.07, Math.sin(a) * 0.075);
      shaker.add(dot);
    }

    // Individual dual-face expression!
    addCuteFace(shaker, 0.23, 0.54, 0.085, twin.face, 0.62, 0);

    g.add(shaker);
  }
}

function buildFish(g: THREE.Group): void {
  addStubbyLimbs(g, 0x0284c7, 0.44, 0.46, 0.19);

  const azureMat = mat(0x00aef3, 0.22, 0.08);
  const finMat = mat(0x38bdf8, 0.28);
  const bellyMat = mat(0xe0f2fe, 0.34);

  // Plump upright azure coastal fish body
  const body = new THREE.Mesh(new THREE.SphereGeometry(0.45, 22, 16), azureMat);
  body.scale.set(1.06, 1.08, 0.88);
  body.position.y = 0.6;
  addShadowed(g, body);

  // Pale silvery-cyan belly patch
  const belly = new THREE.Mesh(new THREE.SphereGeometry(0.36, 16, 12), bellyMat);
  belly.scale.set(0.85, 0.85, 0.78);
  belly.position.set(0.14, 0.48, 0);
  g.add(belly);

  // Ridged dorsal crest fin along the crown
  const dorsal = new THREE.Mesh(new THREE.ConeGeometry(0.16, 0.34, 4), finMat);
  dorsal.scale.set(1.4, 1.0, 0.35);
  dorsal.position.set(-0.08, 1.12, 0);
  dorsal.rotation.z = 0.3;
  addShadowed(g, dorsal);

  // Fanned forked caudal tailfin jutting behind (-X)
  for (const sideY of [-1, 1]) {
    const lobe = new THREE.Mesh(new THREE.ConeGeometry(0.14, 0.34, 5), finMat);
    lobe.scale.set(1.0, 1.0, 0.35);
    lobe.position.set(-0.56, 0.56 + sideY * 0.14, 0);
    lobe.rotation.z = sideY > 0 ? 1.15 : 1.98;
    addShadowed(g, lobe);
  }

  // Cute side pectoral fins
  for (const side of [-1, 1]) {
    const pFin = new THREE.Mesh(new THREE.ConeGeometry(0.12, 0.22, 5), finMat);
    pFin.scale.set(1.1, 1, 0.35);
    pFin.position.set(0.02, 0.52, side * 0.42);
    pFin.rotation.x = side * 1.1;
    addShadowed(g, pFin);
  }

  // Goofy wide fish eyes + plump O-lip mouthplate
  addCuteFace(g, 0.42, 0.66, 0.17, 'fish', 0.94);
}

function buildCoconut(g: THREE.Group): void {
  addStubbyLimbs(g, 0x4a2816, 0.46, 0.48);

  const shellMat = mat(0x945d3e, 0.72);
  const fiberMat = mat(0x6b3e26, 0.8);

  // Sturdy oval fibrous tropical brown coconut
  const nut = new THREE.Mesh(new THREE.SphereGeometry(0.47, 20, 16), shellMat);
  nut.scale.set(0.95, 1.08, 0.95);
  nut.position.y = 0.58;
  addShadowed(g, nut);

  // Subtle raised vertical fibrous ridges around shell
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    if (Math.cos(a) > 0.78) continue;
    const ridge = new THREE.Mesh(new THREE.CapsuleGeometry(0.032, 0.48, 4, 6), fiberMat);
    ridge.position.set(Math.cos(a) * 0.42, 0.58, Math.sin(a) * 0.42);
    g.add(ridge);
  }

  // Crisp snowy-white inner coconut flesh crack seam hugging the shell surface
  const crack = new THREE.Mesh(
    new THREE.TorusGeometry(0.452, 0.02, 6, 18, Math.PI * 0.55),
    mat(0xf8fafc, 0.35),
  );
  crack.position.set(0, 0.58, 0);
  crack.rotation.set(0.55, 2.35, 0.25);
  g.add(crack);

  // Trio of dark espresso bowling-ball coconut dimple pores near crown/back
  const dimpleMat = mat(0x3b1d0e, 0.6);
  const dimpleOffsets: Array<[number, number, number]> = [
    [-0.18, 0.98, -0.11],
    [-0.18, 0.98, 0.11],
    [-0.28, 0.88, 0],
  ];
  for (const [dx, dy, dz] of dimpleOffsets) {
    const dimple = new THREE.Mesh(new THREE.SphereGeometry(0.062, 10, 8), dimpleMat);
    dimple.position.set(dx, dy, dz);
    g.add(dimple);
  }

  // Confident tough-yet-chill island fighter expression
  addCuteFace(g, 0.43, 0.6, 0.17, 'tough', 0.98);
}

const CHARACTER_BUILDERS: Record<string, (g: THREE.Group) => void> = {
  avocado: buildAvocado,
  coffee: buildCoffee,
  bacon: buildBacon,
  donut: buildDonut,
  sushi: buildSushi,
  eggplant: buildEggplant,
  banana: buildBanana,
  milk: buildMilk,
  watermelon: buildWatermelon,
  ice_cream: buildIceCream,
  bread: buildBread,
  carrot: buildCarrot,
  burger: buildBurger,
  hot_sauce: buildHotSauce,
  boba_tea: buildBobaTea,
  fries: buildFries,
  pineapple: buildPineapple,
  ramen: buildRamen,
  chocolate: buildChocolate,
  jello: buildJello,
  grapes: buildGrapes,
  salt_and_pepper: buildSaltAndPepper,
  fish: buildFish,
  coconut: buildCoconut,
};

// ============================================================================
// DEDICATED 3D BUILDERS FOR ALL 37 BOOMERANG FU HATS & COSTUMES
// ============================================================================

const FACE_MOUNT_HATS = new Set(['glasses', 'aviators', 'snorkel']);

export function createReplicaHatMesh(hatId: string): THREE.Group | null {
  const def = getHatDef(hatId);
  if (!def) return null;

  const id = def.id;
  const g = new THREE.Group();
  g.userData.hatId = id;
  g.userData.mountType = FACE_MOUNT_HATS.has(id) ? 'face' : 'crown';

  switch (id) {
    case 'crown': {
      const gold = mat(0xfacc15, 0.22, 0.65);
      const band = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.25, 0.16, 16), gold);
      band.position.y = 0.08;
      addShadowed(g, band);
      const gemCols = [0xef4444, 0x38bdf8, 0x4ade80, 0xef4444, 0x38bdf8];
      for (let i = 0; i < 5; i++) {
        const a = (i / 5) * Math.PI * 2;
        const spike = new THREE.Mesh(new THREE.ConeGeometry(0.08, 0.2, 5), gold);
        spike.position.set(Math.cos(a) * 0.23, 0.22, Math.sin(a) * 0.23);
        addShadowed(g, spike);

        const gem = new THREE.Mesh(new THREE.OctahedronGeometry(0.036, 0), mat(gemCols[i], 0.15, 0.2));
        gem.position.set(Math.cos(a) * 0.27, 0.09, Math.sin(a) * 0.27);
        g.add(gem);
      }
      break;
    }

    case 'chef': {
      const white = mat(0xf8fafc, 0.55);
      const cuff = new THREE.Mesh(new THREE.CylinderGeometry(0.27, 0.26, 0.18, 18), white);
      cuff.position.y = 0.09;
      addShadowed(g, cuff);
      const centerPuff = new THREE.Mesh(new THREE.SphereGeometry(0.28, 16, 12), white);
      centerPuff.position.y = 0.34;
      addShadowed(g, centerPuff);
      for (let i = 0; i < 6; i++) {
        const a = (i / 6) * Math.PI * 2;
        const puff = new THREE.Mesh(new THREE.SphereGeometry(0.15, 12, 10), white);
        puff.position.set(Math.cos(a) * 0.2, 0.3, Math.sin(a) * 0.2);
        addShadowed(g, puff);
      }
      break;
    }

    case 'bow': {
      const red = mat(0xf43f5e, 0.28);
      const knot = new THREE.Mesh(new THREE.SphereGeometry(0.095, 12, 10), mat(0xbe123c, 0.3));
      knot.position.y = 0.1;
      addShadowed(g, knot);
      for (const side of [-1, 1]) {
        const loop = new THREE.Mesh(new THREE.SphereGeometry(0.17, 14, 10), red);
        loop.scale.set(0.65, 0.9, 1.35);
        loop.position.set(0, 0.12, side * 0.2);
        loop.rotation.x = side * 0.2;
        addShadowed(g, loop);
      }
      break;
    }

    case 'bamboo': {
      const straw = mat(0xd6a45c, 0.62);
      const cone = new THREE.Mesh(new THREE.ConeGeometry(0.62, 0.28, 22), straw);
      cone.position.y = 0.14;
      addShadowed(g, cone);
      const weaveMat = mat(0x8c6230, 0.7);
      for (const [ry, rr] of [
        [0.05, 0.52],
        [0.14, 0.32],
      ]) {
        const ring = new THREE.Mesh(new THREE.TorusGeometry(rr, 0.015, 6, 22), weaveMat);
        ring.rotation.x = Math.PI / 2;
        ring.position.y = ry;
        g.add(ring);
      }
      break;
    }

    case 'glasses': {
      const frame = mat(0x1e293b, 0.28);
      const lens = new THREE.MeshPhysicalMaterial({
        color: 0xbae6fd,
        roughness: 0.08,
        transparent: true,
        opacity: 0.45,
      });
      for (const side of [-1, 1]) {
        const rim = new THREE.Mesh(new THREE.TorusGeometry(0.125, 0.026, 8, 18), frame);
        rim.rotation.y = Math.PI / 2;
        rim.position.set(0.05, 0, side * 0.16);
        addShadowed(g, rim);

        const glass = new THREE.Mesh(new THREE.CircleGeometry(0.115, 16), lens);
        glass.rotation.y = Math.PI / 2;
        glass.position.set(0.05, 0, side * 0.16);
        g.add(glass);

        const temple = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.024, 0.024), frame);
        temple.position.set(-0.08, 0.02, side * 0.28);
        g.add(temple);
      }
      const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.03, 0.1), frame);
      bridge.position.set(0.05, 0.03, 0);
      g.add(bridge);
      break;
    }

    case 'antlers': {
      const hornMat = mat(0x92400e, 0.55);
      for (const side of [-1, 1]) {
        const main = new THREE.Mesh(new THREE.CapsuleGeometry(0.035, 0.34, 6, 8), hornMat);
        main.position.set(0, 0.2, side * 0.2);
        main.rotation.x = side * 0.42;
        addShadowed(g, main);

        const tine1 = new THREE.Mesh(new THREE.CapsuleGeometry(0.025, 0.16, 5, 6), hornMat);
        tine1.position.set(0.07, 0.24, side * 0.28);
        tine1.rotation.z = -0.5;
        tine1.rotation.x = side * 0.2;
        addShadowed(g, tine1);

        const tine2 = new THREE.Mesh(new THREE.CapsuleGeometry(0.022, 0.14, 5, 6), hornMat);
        tine2.position.set(-0.04, 0.35, side * 0.32);
        tine2.rotation.x = side * 0.75;
        addShadowed(g, tine2);
      }
      break;
    }

    case 'aviators': {
      const gold = mat(0xfacc15, 0.2, 0.72);
      const shade = mat(0x0f172a, 0.1, 0.45);
      for (const side of [-1, 1]) {
        const lens = new THREE.Mesh(new THREE.SphereGeometry(0.135, 14, 10), shade);
        lens.scale.set(0.28, 0.92, 1.05);
        lens.position.set(0.06, -0.015, side * 0.165);
        addShadowed(g, lens);

        const rim = new THREE.Mesh(new THREE.TorusGeometry(0.132, 0.016, 6, 16), gold);
        rim.rotation.y = Math.PI / 2;
        rim.position.set(0.06, -0.015, side * 0.165);
        g.add(rim);
      }
      const topBar = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.02, 0.32), gold);
      topBar.position.set(0.065, 0.08, 0);
      g.add(topBar);
      const midBar = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.02, 0.1), gold);
      midBar.position.set(0.065, 0.02, 0);
      g.add(midBar);
      break;
    }

    case 'cat_ears': {
      const dark = mat(0x1e293b, 0.45);
      const pink = mat(0xf9a8d4, 0.4);
      const band = new THREE.Mesh(new THREE.TorusGeometry(0.28, 0.028, 8, 18, Math.PI), dark);
      band.rotation.y = Math.PI / 2;
      band.position.y = -0.02;
      g.add(band);
      for (const side of [-1, 1]) {
        const ear = new THREE.Mesh(new THREE.ConeGeometry(0.12, 0.24, 4), dark);
        ear.position.set(0, 0.14, side * 0.22);
        ear.rotation.x = side * 0.28;
        ear.rotation.y = Math.PI / 4;
        addShadowed(g, ear);

        const inner = new THREE.Mesh(new THREE.ConeGeometry(0.075, 0.16, 4), pink);
        inner.position.set(0.035, 0.13, side * 0.215);
        inner.rotation.x = side * 0.28;
        inner.rotation.y = Math.PI / 4;
        g.add(inner);
      }
      break;
    }

    case 'halo': {
      const haloMat = new THREE.MeshStandardMaterial({
        color: 0xfde047,
        emissive: 0xfacc15,
        emissiveIntensity: 0.7,
        roughness: 0.18,
        metalness: 0.35,
      });
      const ring = new THREE.Mesh(new THREE.TorusGeometry(0.29, 0.042, 12, 26), haloMat);
      ring.rotation.x = Math.PI / 2;
      ring.position.y = 0.24;
      g.add(ring);
      break;
    }

    case 'hard_hat': {
      const yellow = mat(0xfacc15, 0.24, 0.08);
      const dome = new THREE.Mesh(
        new THREE.SphereGeometry(0.35, 18, 12, 0, Math.PI * 2, 0, Math.PI * 0.52),
        yellow,
      );
      dome.position.y = 0.02;
      addShadowed(g, dome);

      const ridge = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.1, 0.12), mat(0xeab308, 0.25));
      ridge.position.set(0, 0.34, 0);
      addShadowed(g, ridge);

      const visor = new THREE.Mesh(new THREE.CylinderGeometry(0.38, 0.4, 0.04, 18, 1, false, -0.9, 1.8), yellow);
      visor.rotation.y = Math.PI / 2;
      visor.position.set(0.12, 0.03, 0);
      addShadowed(g, visor);
      break;
    }

    case 'snorkel': {
      const teal = mat(0x06b6d4, 0.28);
      const yellow = mat(0xfacc15, 0.3);
      const glassMat = new THREE.MeshPhysicalMaterial({
        color: 0xe0f2fe,
        roughness: 0.08,
        transparent: true,
        opacity: 0.52,
      });
      // Diving mask frame
      const frame = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.22, 0.52), teal);
      frame.position.set(0.06, 0, 0);
      addShadowed(g, frame);

      const visor = new THREE.Mesh(new THREE.BoxGeometry(0.095, 0.15, 0.44), glassMat);
      visor.position.set(0.068, 0, 0);
      g.add(visor);

      // Curved yellow-tipped breathing snorkel tube on right side
      const tube = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.042, 0.54, 10), teal);
      tube.position.set(-0.02, 0.18, 0.34);
      addShadowed(g, tube);

      const tip = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.045, 0.12, 10), yellow);
      tip.position.set(-0.02, 0.46, 0.34);
      addShadowed(g, tip);

      const bend = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.07, 0.12), teal);
      bend.position.set(0.04, -0.09, 0.26);
      addShadowed(g, bend);
      break;
    }

    case 'straw_boater': {
      const straw = mat(0xeab364, 0.62);
      const brim = new THREE.Mesh(new THREE.CylinderGeometry(0.48, 0.48, 0.04, 22), straw);
      brim.position.y = 0.02;
      addShadowed(g, brim);
      const crown = new THREE.Mesh(new THREE.CylinderGeometry(0.3, 0.31, 0.18, 22), straw);
      crown.position.y = 0.12;
      addShadowed(g, crown);
      const ribbon = new THREE.Mesh(new THREE.CylinderGeometry(0.315, 0.318, 0.065, 22), mat(0xdc2626, 0.4));
      ribbon.position.y = 0.07;
      g.add(ribbon);
      break;
    }

    case 'top_hat': {
      const black = mat(0x1e293b, 0.34);
      const brim = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.45, 0.045, 22), black);
      brim.position.y = 0.025;
      addShadowed(g, brim);
      const pipe = new THREE.Mesh(new THREE.CylinderGeometry(0.31, 0.27, 0.46, 22), black);
      pipe.position.y = 0.26;
      addShadowed(g, pipe);
      const band = new THREE.Mesh(new THREE.CylinderGeometry(0.285, 0.28, 0.08, 22), mat(0xdc2626, 0.32));
      band.position.y = 0.09;
      g.add(band);
      break;
    }

    case 'witch': {
      const purple = mat(0x581c87, 0.48);
      const brim = new THREE.Mesh(new THREE.CylinderGeometry(0.56, 0.58, 0.04, 22), purple);
      brim.position.y = 0.02;
      addShadowed(g, brim);
      const baseCone = new THREE.Mesh(new THREE.ConeGeometry(0.32, 0.42, 18), purple);
      baseCone.position.y = 0.23;
      addShadowed(g, baseCone);
      // Crooked bent tip
      const tip = new THREE.Mesh(new THREE.ConeGeometry(0.14, 0.3, 12), purple);
      tip.position.set(-0.08, 0.46, 0);
      tip.rotation.z = 0.55;
      addShadowed(g, tip);
      const band = new THREE.Mesh(new THREE.CylinderGeometry(0.29, 0.32, 0.07, 18), mat(0xf59e0b, 0.35));
      band.position.y = 0.07;
      g.add(band);
      const buckle = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.08, 0.09), mat(0xfacc15, 0.22, 0.65));
      buckle.position.set(0.3, 0.075, 0);
      g.add(buckle);
      break;
    }

    case 'wizard': {
      const blue = mat(0x2563eb, 0.44);
      const gold = mat(0xfacc15, 0.25, 0.5);
      const brim = new THREE.Mesh(new THREE.CylinderGeometry(0.52, 0.54, 0.04, 22), blue);
      brim.position.y = 0.02;
      addShadowed(g, brim);
      const cone = new THREE.Mesh(new THREE.ConeGeometry(0.31, 0.64, 18), blue);
      cone.position.y = 0.34;
      cone.rotation.z = 0.1;
      addShadowed(g, cone);
      // Golden stars studded on wizard hat
      for (let i = 0; i < 6; i++) {
        const a = (i / 6) * Math.PI * 2;
        const h = 0.14 + (i % 3) * 0.12;
        const rad = 0.27 - (h - 0.1) * 0.42;
        const star = new THREE.Mesh(new THREE.OctahedronGeometry(0.042, 0), gold);
        star.position.set(Math.cos(a) * rad, h, Math.sin(a) * rad);
        g.add(star);
      }
      break;
    }

    case 'party': {
      const cone = new THREE.Mesh(new THREE.ConeGeometry(0.26, 0.54, 18), mat(0xec4899, 0.38));
      cone.position.y = 0.27;
      addShadowed(g, cone);
      const stripe1 = new THREE.Mesh(new THREE.TorusGeometry(0.19, 0.022, 8, 18), mat(0xfacc15, 0.35));
      stripe1.rotation.x = Math.PI / 2;
      stripe1.position.y = 0.15;
      g.add(stripe1);
      const stripe2 = new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.022, 8, 18), mat(0x38bdf8, 0.35));
      stripe2.rotation.x = Math.PI / 2;
      stripe2.position.y = 0.32;
      g.add(stripe2);
      const pom = new THREE.Mesh(new THREE.SphereGeometry(0.09, 12, 10), mat(0xfef08a, 0.6));
      pom.position.y = 0.56;
      addShadowed(g, pom);
      break;
    }

    case 'birds_nest': {
      const twigMat = mat(0x92400e, 0.78);
      const nest = new THREE.Mesh(new THREE.TorusGeometry(0.28, 0.1, 10, 18), twigMat);
      nest.rotation.x = Math.PI / 2;
      nest.position.y = 0.09;
      addShadowed(g, nest);
      const base = new THREE.Mesh(new THREE.CylinderGeometry(0.26, 0.22, 0.09, 14), mat(0x573215, 0.8));
      base.position.y = 0.05;
      g.add(base);
      // 3 robin-blue eggs nestled inside
      const eggMat = mat(0x7dd3fc, 0.24);
      const eggOffsets: Array<[number, number]> = [
        [0.09, -0.07],
        [0.08, 0.09],
        [-0.09, 0.01],
      ];
      for (const [ex, ez] of eggOffsets) {
        const egg = new THREE.Mesh(new THREE.SphereGeometry(0.08, 10, 8), eggMat);
        egg.scale.set(0.85, 1.2, 0.85);
        egg.position.set(ex, 0.14, ez);
        addShadowed(g, egg);
      }
      break;
    }

    case 'fez': {
      const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.27, 0.3, 18), mat(0xb91c1c, 0.55));
      cap.position.y = 0.15;
      addShadowed(g, cap);
      const button = new THREE.Mesh(new THREE.SphereGeometry(0.038, 8, 8), mat(0x1e293b, 0.4));
      button.position.y = 0.31;
      g.add(button);
      const cord = new THREE.Mesh(new THREE.BoxGeometry(0.025, 0.025, 0.24), mat(0xfacc15, 0.4));
      cord.position.set(0, 0.3, 0.11);
      g.add(cord);
      const tassel = new THREE.Mesh(new THREE.ConeGeometry(0.045, 0.16, 8), mat(0xfacc15, 0.45));
      tassel.position.set(0, 0.2, 0.24);
      addShadowed(g, tassel);
      break;
    }

    case 'flower': {
      const petalMat = mat(0xf472b6, 0.36);
      const center = new THREE.Mesh(new THREE.SphereGeometry(0.11, 12, 10), mat(0xfacc15, 0.4));
      center.scale.set(1, 0.65, 1);
      center.position.y = 0.11;
      addShadowed(g, center);
      for (let i = 0; i < 5; i++) {
        const a = (i / 5) * Math.PI * 2;
        const petal = new THREE.Mesh(new THREE.SphereGeometry(0.125, 12, 10), petalMat);
        petal.scale.set(1.0, 0.42, 1.0);
        petal.position.set(Math.cos(a) * 0.18, 0.1, Math.sin(a) * 0.18);
        addShadowed(g, petal);
      }
      for (const side of [-1, 1]) {
        const leaf = new THREE.Mesh(new THREE.SphereGeometry(0.1, 8, 8), mat(0x4ade80, 0.42));
        leaf.scale.set(1.2, 0.3, 0.7);
        leaf.position.set(-0.14, 0.04, side * 0.16);
        g.add(leaf);
      }
      break;
    }

    case 'fork': {
      const silver = mat(0xcbd5e1, 0.18, 0.82);
      const forkGroup = new THREE.Group();
      forkGroup.rotation.z = -0.22;
      forkGroup.rotation.x = 0.14;
      // 4 prongs jabbed downward into the crown
      for (let i = -1.5; i <= 1.5; i += 1) {
        const prong = new THREE.Mesh(new THREE.BoxGeometry(0.025, 0.16, 0.022), silver);
        prong.position.set(0, 0.06, i * 0.055);
        addShadowed(forkGroup, prong);
      }
      const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.032, 0.07, 0.21), silver);
      bridge.position.y = 0.16;
      addShadowed(forkGroup, bridge);
      const handle = new THREE.Mesh(new THREE.BoxGeometry(0.032, 0.42, 0.075), silver);
      handle.position.y = 0.39;
      addShadowed(forkGroup, handle);
      g.add(forkGroup);
      break;
    }

    case 'graduation': {
      const black = mat(0x1e293b, 0.45);
      const cap = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.3, 0.14, 18), black);
      cap.position.y = 0.07;
      addShadowed(g, cap);
      const board = new THREE.Mesh(new THREE.BoxGeometry(0.58, 0.035, 0.58), black);
      board.position.y = 0.16;
      board.rotation.y = Math.PI / 4;
      addShadowed(g, board);
      const gold = mat(0xfacc15, 0.35);
      const btn = new THREE.Mesh(new THREE.SphereGeometry(0.035, 8, 8), gold);
      btn.position.y = 0.19;
      g.add(btn);
      const cord = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.02, 0.34), gold);
      cord.position.set(0, 0.19, 0.16);
      g.add(cord);
      const tassel = new THREE.Mesh(new THREE.ConeGeometry(0.038, 0.15, 8), gold);
      tassel.position.set(0, 0.1, 0.34);
      addShadowed(g, tassel);
      break;
    }

    case 'korean_gat': {
      const horsehair = new THREE.MeshStandardMaterial({
        color: 0x1f2937,
        roughness: 0.4,
        transparent: true,
        opacity: 0.88,
      });
      const brim = new THREE.Mesh(new THREE.CylinderGeometry(0.62, 0.62, 0.028, 24), horsehair);
      brim.position.y = 0.02;
      addShadowed(g, brim);
      const crown = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.27, 0.36, 20), horsehair);
      crown.position.y = 0.2;
      addShadowed(g, crown);
      const rim = new THREE.Mesh(new THREE.TorusGeometry(0.62, 0.015, 6, 24), mat(0x111827, 0.4));
      rim.rotation.x = Math.PI / 2;
      rim.position.y = 0.02;
      g.add(rim);
      break;
    }

    case 'sombrero': {
      const straw = mat(0xeab364, 0.62);
      const brim = new THREE.Mesh(new THREE.CylinderGeometry(0.64, 0.56, 0.06, 24), straw);
      brim.position.y = 0.04;
      addShadowed(g, brim);
      const upturnedLip = new THREE.Mesh(new THREE.TorusGeometry(0.61, 0.045, 8, 24), straw);
      upturnedLip.rotation.x = Math.PI / 2;
      upturnedLip.position.y = 0.07;
      addShadowed(g, upturnedLip);
      const crown = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.3, 0.3, 20), straw);
      crown.position.y = 0.2;
      addShadowed(g, crown);
      const redTrim = new THREE.Mesh(new THREE.TorusGeometry(0.29, 0.032, 8, 20), mat(0xef4444, 0.4));
      redTrim.rotation.x = Math.PI / 2;
      redTrim.position.y = 0.1;
      g.add(redTrim);
      const greenTrim = new THREE.Mesh(new THREE.TorusGeometry(0.56, 0.025, 6, 24), mat(0x22c55e, 0.4));
      greenTrim.rotation.x = Math.PI / 2;
      greenTrim.position.y = 0.08;
      g.add(greenTrim);
      break;
    }

    case 'baseball_cap_green':
    case 'baseball_cap_blue': {
      const capHex = id === 'baseball_cap_green' ? 0x22c55e : 0x3b82f6;
      const capMat = mat(capHex, 0.42);
      const dome = new THREE.Mesh(
        new THREE.SphereGeometry(0.34, 18, 12, 0, Math.PI * 2, 0, Math.PI * 0.52),
        capMat,
      );
      addShadowed(g, dome);
      const panel = new THREE.Mesh(
        new THREE.SphereGeometry(0.345, 14, 10, -0.55, 1.1, 0.12, 1.2),
        mat(0xf8fafc, 0.45),
      );
      g.add(panel);
      const bill = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.04, 0.46), capMat);
      bill.position.set(0.28, 0.03, 0);
      bill.rotation.z = -0.1;
      addShadowed(g, bill);
      const topBtn = new THREE.Mesh(new THREE.SphereGeometry(0.04, 8, 8), mat(0xf8fafc, 0.4));
      topBtn.position.y = 0.34;
      g.add(topBtn);
      break;
    }

    case 'captain': {
      const white = mat(0xf8fafc, 0.42);
      const navy = mat(0x1e293b, 0.25);
      const gold = mat(0xfacc15, 0.22, 0.6);
      const band = new THREE.Mesh(new THREE.CylinderGeometry(0.31, 0.3, 0.12, 20), navy);
      band.position.y = 0.06;
      addShadowed(g, band);
      const crown = new THREE.Mesh(new THREE.CylinderGeometry(0.4, 0.31, 0.15, 20), white);
      crown.position.y = 0.19;
      addShadowed(g, crown);
      const visor = new THREE.Mesh(new THREE.BoxGeometry(0.26, 0.035, 0.44), navy);
      visor.position.set(0.26, 0.02, 0);
      visor.rotation.z = -0.14;
      addShadowed(g, visor);
      const badge = new THREE.Mesh(new THREE.OctahedronGeometry(0.06, 0), gold);
      badge.position.set(0.34, 0.16, 0);
      g.add(badge);
      break;
    }

    case 'bat_wings': {
      const plum = mat(0x3b0764, 0.42);
      const wingShape = new THREE.Shape();
      wingShape.moveTo(0, 0);
      wingShape.lineTo(0.28, 0.28);
      wingShape.lineTo(0.42, 0.12);
      wingShape.quadraticCurveTo(0.3, 0.02, 0.24, -0.05);
      wingShape.quadraticCurveTo(0.14, 0.02, 0.08, -0.06);
      wingShape.closePath();

      for (const side of [-1, 1]) {
        const wingGeo = new THREE.ExtrudeGeometry(wingShape, {
          depth: 0.04,
          bevelEnabled: true,
          bevelThickness: 0.01,
          bevelSize: 0.01,
          bevelSegments: 2,
        });
        const wing = new THREE.Mesh(wingGeo, plum);
        wing.rotation.y = side > 0 ? -Math.PI / 2 : Math.PI / 2;
        wing.position.set(0, 0.04, side * 0.16);
        addShadowed(g, wing);
      }
      break;
    }

    case 'viking': {
      const iron = mat(0x94a3b8, 0.34, 0.65);
      const ivory = mat(0xfef3c7, 0.35);
      const dome = new THREE.Mesh(
        new THREE.SphereGeometry(0.35, 18, 12, 0, Math.PI * 2, 0, Math.PI * 0.52),
        iron,
      );
      addShadowed(g, dome);
      const rim = new THREE.Mesh(new THREE.TorusGeometry(0.345, 0.036, 8, 22), mat(0x475569, 0.35, 0.6));
      rim.rotation.x = Math.PI / 2;
      rim.position.y = 0.02;
      addShadowed(g, rim);
      // Twin sweeping ivory horns
      for (const side of [-1, 1]) {
        const hornBase = new THREE.Mesh(new THREE.ConeGeometry(0.085, 0.24, 10), ivory);
        hornBase.position.set(0, 0.18, side * 0.38);
        hornBase.rotation.x = side * 1.15;
        addShadowed(g, hornBase);

        const hornTip = new THREE.Mesh(new THREE.ConeGeometry(0.06, 0.22, 10), ivory);
        hornTip.position.set(0.02, 0.33, side * 0.48);
        hornTip.rotation.x = side * 0.22;
        addShadowed(g, hornTip);
      }
      break;
    }

    case 'roman_helmet': {
      const bronze = mat(0xeab308, 0.25, 0.72);
      const plumeMat = mat(0xdc2626, 0.55);
      const dome = new THREE.Mesh(
        new THREE.SphereGeometry(0.34, 18, 12, 0, Math.PI * 2, 0, Math.PI * 0.55),
        bronze,
      );
      addShadowed(g, dome);
      // Dramatic crimson horsehair crest plume running front-to-back (+X to -X)
      const crest = new THREE.Mesh(
        new THREE.TorusGeometry(0.36, 0.078, 10, 20, Math.PI * 0.92),
        plumeMat,
      );
      crest.position.y = 0.14;
      crest.rotation.z = 0.12;
      addShadowed(g, crest);
      const visor = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.04, 0.42), bronze);
      visor.position.set(0.24, 0.03, 0);
      addShadowed(g, visor);
      break;
    }

    case 'saucepan': {
      const steel = mat(0x94a3b8, 0.25, 0.78);
      const pot = new THREE.Mesh(new THREE.CylinderGeometry(0.35, 0.37, 0.32, 20), steel);
      pot.position.y = 0.16;
      addShadowed(g, pot);
      const lip = new THREE.Mesh(new THREE.TorusGeometry(0.37, 0.026, 8, 22), mat(0xcbd5e1, 0.2, 0.8));
      lip.rotation.x = Math.PI / 2;
      lip.position.y = 0.01;
      addShadowed(g, lip);
      const handle = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.055, 0.08), mat(0x334155, 0.45));
      handle.position.set(-0.52, 0.12, 0);
      handle.rotation.z = -0.15;
      addShadowed(g, handle);
      break;
    }

    case 'pirate': {
      const dark = mat(0x1e293b, 0.42);
      const gold = mat(0xfacc15, 0.28, 0.5);
      // Bold upturned buccaneer bicorne hat
      const frontBrim = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.36, 0.82), dark);
      frontBrim.position.set(0.16, 0.18, 0);
      frontBrim.rotation.z = -0.14;
      addShadowed(g, frontBrim);

      const crown = new THREE.Mesh(new THREE.CylinderGeometry(0.28, 0.32, 0.26, 16), dark);
      crown.position.set(-0.02, 0.14, 0);
      addShadowed(g, crown);

      const goldEdge = new THREE.Mesh(new THREE.BoxGeometry(0.115, 0.045, 0.84), gold);
      goldEdge.position.set(0.18, 0.36, 0);
      g.add(goldEdge);

      // Cute white skull badge on front
      const skull = new THREE.Mesh(new THREE.SphereGeometry(0.085, 10, 8), mat(0xf8fafc, 0.4));
      skull.scale.set(0.5, 1, 1);
      skull.position.set(0.22, 0.19, 0);
      g.add(skull);
      break;
    }

    case 'beanie': {
      const red = mat(0xef4444, 0.68);
      const cuff = new THREE.Mesh(new THREE.TorusGeometry(0.31, 0.085, 10, 22), mat(0xdc2626, 0.72));
      cuff.rotation.x = Math.PI / 2;
      cuff.position.y = 0.07;
      addShadowed(g, cuff);
      const dome = new THREE.Mesh(
        new THREE.SphereGeometry(0.33, 18, 12, 0, Math.PI * 2, 0, Math.PI * 0.56),
        red,
      );
      dome.position.y = 0.08;
      addShadowed(g, dome);
      const pom = new THREE.Mesh(new THREE.SphereGeometry(0.11, 12, 10), mat(0xfca5a5, 0.75));
      pom.position.y = 0.44;
      addShadowed(g, pom);
      break;
    }

    case 'lemon': {
      const rind = mat(0xfde047, 0.36);
      const pith = mat(0xfef9c3, 0.45);
      const pulp = mat(0xfacc15, 0.22);
      const slice = new THREE.Group();
      slice.rotation.z = -0.3;
      slice.position.set(0.04, 0.06, 0.06);

      const outer = new THREE.Mesh(
        new THREE.CylinderGeometry(0.32, 0.32, 0.08, 18, 1, false, 0, Math.PI),
        rind,
      );
      outer.rotation.x = Math.PI / 2;
      addShadowed(slice, outer);

      const inner = new THREE.Mesh(
        new THREE.CylinderGeometry(0.28, 0.28, 0.086, 16, 1, false, 0, Math.PI),
        pith,
      );
      inner.rotation.x = Math.PI / 2;
      slice.add(inner);

      const flesh = new THREE.Mesh(
        new THREE.CylinderGeometry(0.24, 0.24, 0.092, 14, 1, false, 0, Math.PI),
        pulp,
      );
      flesh.rotation.x = Math.PI / 2;
      slice.add(flesh);
      g.add(slice);
      break;
    }

    case 'cherry': {
      const berry = new THREE.Mesh(
        new THREE.SphereGeometry(0.18, 16, 12),
        mat(0xdc2626, 0.14, 0.08),
      );
      berry.position.y = 0.16;
      addShadowed(g, berry);

      // Glossy highlight dot
      const glint = new THREE.Mesh(
        new THREE.SphereGeometry(0.04, 8, 8),
        new THREE.MeshBasicMaterial({ color: 0xffffff }),
      );
      glint.position.set(0.12, 0.24, 0.07);
      g.add(glint);

      const stem = new THREE.Mesh(
        new THREE.TorusGeometry(0.16, 0.02, 6, 14, Math.PI * 0.72),
        mat(0x4ade80, 0.4),
      );
      stem.position.set(-0.08, 0.36, 0);
      stem.rotation.z = -0.4;
      addShadowed(g, stem);
      break;
    }

    case 'horns': {
      const devilRed = mat(0xdc2626, 0.2, 0.12);
      for (const side of [-1, 1]) {
        const base = new THREE.Mesh(new THREE.ConeGeometry(0.085, 0.24, 10), devilRed);
        base.position.set(0.06, 0.13, side * 0.2);
        base.rotation.x = side * 0.55;
        base.rotation.z = -0.25;
        addShadowed(g, base);

        const tip = new THREE.Mesh(new THREE.ConeGeometry(0.048, 0.18, 8), mat(0x991b1b, 0.2));
        tip.position.set(0.12, 0.25, side * 0.25);
        tip.rotation.x = side * 0.15;
        tip.rotation.z = -0.4;
        addShadowed(g, tip);
      }
      break;
    }

    case 'bike_helmet_blue':
    case 'bike_helmet_pink': {
      const shellHex = id === 'bike_helmet_blue' ? 0x38bdf8 : 0xf472b6;
      const shellMat = mat(shellHex, 0.24, 0.08);
      const dome = new THREE.Mesh(
        new THREE.SphereGeometry(0.36, 18, 12, 0, Math.PI * 2, 0, Math.PI * 0.54),
        shellMat,
      );
      dome.scale.set(1.25, 0.92, 0.98);
      dome.position.set(-0.02, 0.02, 0);
      addShadowed(g, dome);

      // White aerodynamic speed stripe
      const stripe = new THREE.Mesh(
        new THREE.BoxGeometry(0.62, 0.06, 0.11),
        mat(0xf8fafc, 0.3),
      );
      stripe.position.set(-0.02, 0.32, 0);
      g.add(stripe);

      // Dark vent slots
      const ventMat = mat(0x1e293b, 0.5);
      for (const side of [-1, 1]) {
        const vent = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.055, 0.05), ventMat);
        vent.position.set(0.08, 0.22, side * 0.24);
        vent.rotation.y = side * 0.22;
        g.add(vent);
      }
      break;
    }

    default:
      return null;
  }

  return g;
}

// ============================================================================
// MAIN PUBLIC 3D ENTRY POINTS
// ============================================================================

export function createReplicaCharacterMesh(
  idOrIndex: string | number,
  options?: CharacterMeshOptions,
): THREE.Group {
  const def = getCharacterDef(idOrIndex);
  const meta = getCharacterVisualMeta(def.id);
  const root = new THREE.Group();
  root.userData.characterId = def.id;
  root.userData.characterIndex = def.index;

  const builder = CHARACTER_BUILDERS[def.id] ?? buildAvocado;
  builder(root);

  const hatId = options?.hatId;
  if (hatId && hatId.toLowerCase() !== 'none') {
    const hat = createReplicaHatMesh(hatId);
    if (hat) {
      if (hat.userData.mountType === 'face') {
        const eyeScale = Math.max(0.75, Math.min(1.25, meta.eyeSpreadZ / 0.16));
        hat.position.set(meta.facePos[0] + 0.04, meta.facePos[1], meta.facePos[2]);
        hat.scale.setScalar(eyeScale);
      } else {
        hat.position.set(meta.hatPos[0], meta.hatPos[1], meta.hatPos[2]);
        hat.scale.setScalar(meta.hatScale);
      }
      root.add(hat);
    }
  }

  if (options?.scale && options.scale !== 1) {
    root.scale.setScalar(options.scale);
  }

  return root;
}

export function createReplicaSlicedHalfMesh(
  idOrIndex: string | number,
  side: -1 | 1,
): THREE.Group {
  const def = getCharacterDef(idOrIndex);
  const g = new THREE.Group();

  const hemi = new THREE.Mesh(
    new THREE.SphereGeometry(
      0.43,
      14,
      10,
      0,
      Math.PI * 2,
      side > 0 ? 0 : Math.PI * 0.5,
      Math.PI * 0.5,
    ),
    mat(def.body, 0.36),
  );
  hemi.castShadow = true;
  g.add(hemi);

  const cap = new THREE.Mesh(
    new THREE.CircleGeometry(0.43, 14),
    new THREE.MeshStandardMaterial({
      color: new THREE.Color(def.accent),
      roughness: 0.28,
      side: THREE.DoubleSide,
    }),
  );
  cap.rotation.x = side > 0 ? Math.PI / 2 : -Math.PI / 2;
  g.add(cap);

  return g;
}
