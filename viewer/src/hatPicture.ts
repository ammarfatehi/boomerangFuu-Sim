/** Small pictures of the hats, for lists: drawn once from the models, as the game has none. */
import * as THREE from 'three';
import { GameCharacter, lightScreen, loadGameCharacter, loadHat } from './gameCharacter';
import { HATS, slotHat } from './types';

const done = new Map<string, string>();
let drawing: Promise<void> | null = null;

/** Draws them all, the first time somebody wears one. */
export function drawHats(): Promise<void> {
  drawing ??= (async () => {
    const pack = await loadGameCharacter('milk');
    const hats = (await Promise.all(HATS.map((h) => loadHat(h)))).flatMap((h) => h ?? []);
    if (!pack || !hats.length) return;
    const gl = new THREE.WebGLRenderer({ alpha: true, antialias: true, preserveDrawingBuffer: true, premultipliedAlpha: false });
    try {
      gl.toneMapping = THREE.NoToneMapping;
      gl.setSize(96, 96, false);
      const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 100);
      const scene = new THREE.Scene();
      for (const hat of hats) {
        const c = new GameCharacter(pack, hat);
        scene.add(c.root);
        c.onScreen();
        c.updateOnScreen(0);
        const only = c.onlyHat();
        await Promise.all(only.map((m) => gl.compileAsync(m, camera, scene)));
        for (let i = 0; i < 100 && !c.hatReady(); i++) await new Promise((r) => window.setTimeout(r, 50));
        const box = new THREE.Box3();
        for (const m of only) box.expandByObject(m, true);
        const mid = box.getCenter(new THREE.Vector3());
        const half = (Math.max(box.max.x - box.min.x, box.max.y - box.min.y) / 2) * 1.06;
        Object.assign(camera, { left: -half, right: half, top: half, bottom: -half });
        camera.position.set(mid.x, mid.y, mid.z + 50);
        camera.updateProjectionMatrix();
        lightScreen(() => gl.render(scene, camera));
        done.set(hat.hat.id, gl.domElement.toDataURL());
        c.dispose();
      }
    } catch (err) {
      console.warn('pictures of the hats:', err);
    } finally {
      gl.dispose();
      gl.forceContextLoss();
    }
  })();
  return drawing;
}

/** Of the hat that the player of this slot wears; '' for none. */
export const hatUrl = (slot: number): string => done.get(slotHat(slot) ?? '') ?? '';
export const hatImg = (slot: number): string => (hatUrl(slot) ? `<img class="hat-img" src="${hatUrl(slot)}" alt="">` : '');
