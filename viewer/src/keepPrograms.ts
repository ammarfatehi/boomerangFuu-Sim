import * as THREE from 'three';

/**
 * Keeps compiled shader programs from one map to the next. three.js throws a program away with the last material that
 * uses it, so every map change compiled some 45 programs again and stopped the page for half a second. The first
 * material of each program is therefore never disposed, only emptied; there is one per program, so they do not add up.
 */
const kept = new Set<unknown>();
let owner: THREE.WebGLRenderer | null = null;

export function keepProgramsOf(renderer: THREE.WebGLRenderer): void {
  owner = renderer;
}

/** Use in place of `material.dispose()`. */
export function letGo(material: THREE.Material): void {
  const programs = (owner?.properties.get(material) as { programs?: Map<string, unknown> } | undefined)?.programs;
  const fresh = programs ? [...programs.values()].filter((p) => !kept.has(p)) : [];
  if (!fresh.length) {
    material.dispose();
    return;
  }
  for (const p of fresh) kept.add(p);
  for (const u of Object.values((material as THREE.ShaderMaterial).uniforms ?? {})) if (u.value instanceof THREE.Texture) u.value = null;
}
