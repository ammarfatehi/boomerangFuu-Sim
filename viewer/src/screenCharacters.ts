/** The game's characters on a page without a field: its win screen, and the circles of its menu. */
import * as THREE from 'three';
import { GameCharacter, lightScreen, loadGameCharacter, loadHat } from './gameCharacter';

export interface Actor {
  char: GameCharacter;
  /** The element it moves with, how far below that one's top its feet are, and the size of its circle. */
  el: HTMLElement;
  feet: number;
  size: number;
  /** Scale, and turn in degrees about the element's middle. */
  s: number;
  r: number;
}

export class ScreenCharacters {
  private stage: { gl: THREE.WebGLRenderer; scene: THREE.Scene; camera: THREE.OrthographicCamera } | null = null;

  get canvas(): HTMLCanvasElement | undefined {
    return this.stage?.gl.domElement;
  }

  resize(w: number, h: number): void {
    this.stage?.gl.setSize(w, h, false);
  }

  /** Ready to be drawn; null for those whose model has not been exported. */
  async load(ids: string[], hats: (string | null)[] = []): Promise<(GameCharacter | null)[]> {
    const [packs, worn] = await Promise.all([Promise.all(ids.map((id) => loadGameCharacter(id))), Promise.all(ids.map((_, i) => loadHat(hats[i] ?? null)))]);
    if (!packs.some(Boolean)) return packs.map(() => null);
    const made: GameCharacter[] = [];
    try {
      if (!this.stage) {
        const gl = new THREE.WebGLRenderer({ alpha: true, antialias: true, stencil: true, premultipliedAlpha: false });
        gl.toneMapping = THREE.NoToneMapping;
        gl.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
        gl.domElement.className = 'rs-fill rs-3d';
        const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 1, 4000);
        camera.position.z = 2000;
        this.stage = { gl, camera, scene: new THREE.Scene() };
      }
      const { gl, camera, scene } = this.stage;
      const chars = packs.map((p, i) => {
        if (!p) return null;
        const c = new GameCharacter(p, worn[i]);
        made.push(c);
        c.onScreen();
        c.root.visible = false; // the others go on being drawn meanwhile: this one would stop the page until it is compiled
        scene.add(c.root);
        return c;
      });
      await gl.compileAsync(scene, camera);
      return chars;
    } catch (err) {
      console.warn('characters on the screens:', err);
      for (const c of made) c.dispose();
      return packs.map(() => null);
    }
  }

  /** `w`, `h`: the size of the page in the units of its elements. */
  draw(dt: number, w: number, h: number, actors: Actor[]): void {
    if (!this.stage || !actors.length) return;
    const { gl, scene, camera } = this.stage;
    Object.assign(camera, { left: -w / 2, right: w / 2, top: h / 2, bottom: -h / 2 });
    camera.updateProjectionMatrix();
    for (const { char, el, feet, size, s, r } of actors) {
      const a = (r * Math.PI) / 180;
      let [x, y] = [el.offsetWidth / 2, el.offsetHeight / 2];
      for (let e: HTMLElement | null = el; e && !e.classList.contains('rs-ui'); e = e.offsetParent as HTMLElement | null) [x, y] = [x + e.offsetLeft, y + e.offsetTop];
      const down = feet - el.offsetHeight / 2; // from the middle to the character's feet
      char.root.visible = true;
      char.root.position.set(x - w / 2 + Math.sin(a) * down * s, h / 2 - y - Math.cos(a) * down * s, 100);
      char.root.rotation.z = a;
      char.root.scale.setScalar(0.25 * size * s);
      char.updateOnScreen(dt);
    }
    lightScreen(() => gl.render(scene, camera));
  }

  clear(): void {
    this.stage?.gl.clear();
  }
}
