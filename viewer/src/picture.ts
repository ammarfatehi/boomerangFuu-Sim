import * as THREE from 'three';

/** A picture that is asked for again when it fails to come: without it the map would be black all match. */
export function picture(url: string): THREE.Texture {
  const loader = new THREE.TextureLoader();
  const manager = THREE.DefaultLoadingManager;
  let tries = 0;
  const again = (): void => {
    if (++tries > 5) return console.error(`No picture ${url}`);
    manager.itemStart(`${url}#${tries}`); // the map stays covered meanwhile
    const n = tries;
    setTimeout(() => {
      loader.load(url, (got) => { t.image = got.image; t.needsUpdate = true; }, undefined, again);
      manager.itemEnd(`${url}#${n}`);
    }, 200 * 2 ** n);
  };
  const t: THREE.Texture = loader.load(url, undefined, undefined, again);
  return t;
}
