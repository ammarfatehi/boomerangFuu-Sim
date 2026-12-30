/**
 * What fast forward looks like: a video tape wound on, in the game's own flat shapes. A few narrow bands run down the
 * picture; inside them it is pulled a little to the side, and round cream dashes like those around GO race through.
 * Everything else stays as it is, so that the fight can still be followed.
 */
import { make, outBack, PAPER, scaleTo } from './gameUi';

/** Arrows for the button and the corner; `bar` makes it "next track". */
export function arrows(n: number, bar = false): string {
  const w = n * 11 + (bar ? 5 : 1);
  const tri = Array.from({ length: n }, (_, i) => `<path style="--i:${i}" d="M${i * 11 + 2} 2l8 6-8 6z"/>`).join('');
  return `<svg viewBox="0 0 ${w} 16" style="aspect-ratio:${w}/16" aria-hidden="true">${tri}${bar ? `<path d="M${w - 3} 2v12"/>` : ''}</svg>`;
}

/** down the picture per second, where it starts, height (parts of the picture), pull (parts of the width) */
const BANDS = [[0.42, 0, 0.05, 0.007], [0.67, 0.45, 0.025, -0.01], [0.31, 0.7, 0.035, 0.005]];
const calm = window.matchMedia('(prefers-reduced-motion: reduce)');

export class Tape {
  private canvas = document.createElement('canvas');
  private sign: HTMLElement;
  private speed = 1;

  /** `under`: the picture's own layer goes below this one, the sign above everything in `root`. */
  constructor(root: HTMLElement, under: HTMLElement) {
    this.canvas.className = 'rs-tape';
    root.insertBefore(this.canvas, under);
    this.sign = make('rs-speed hidden', root);
  }

  /** 1: off. */
  show(speed: number): void {
    if (speed === this.speed) return;
    this.speed = speed;
    this.canvas.classList.toggle('on', speed > 1);
    this.sign.classList.toggle('hidden', speed === 1);
    if (speed === 1) return;
    this.sign.innerHTML = speed < Infinity ? `${arrows(speed === 2 ? 2 : 3)}<span>${speed}x</span>` : arrows(2, true);
    this.sign.style.setProperty('--beat', speed === 2 ? '0.9s' : '0.5s');
    scaleTo(this.sign, 0.5, 1, 0.2, outBack);
  }

  /** Right after the field was drawn into `from`. */
  draw(from: HTMLCanvasElement, ms: number): void {
    if (this.speed === 1) return;
    const { canvas: c } = this;
    const [w, h] = [from.clientWidth, from.clientHeight];
    if (c.width !== w || c.height !== h) [c.width, c.height] = [w, h];
    const g = c.getContext('2d')!;
    g.clearRect(0, 0, w, h);
    if (calm.matches) return;
    const hard = this.speed === 2 ? 1 : this.speed === 4 ? 1.6 : 2.2;
    const t = (ms / 1000) * hard;
    const k = from.height / h;
    const dash = (y: number, no: number, size: number): void => {
      const own = (no * 0.618) % 1; // each its own length, speed and place
      const len = w * (0.05 + 0.09 * own);
      const x = ((own * 7 + t * (0.9 + 0.7 * own)) % 1) * (w + len) - len;
      g.beginPath();
      g.roundRect(x, y - size / 2, len, size, size / 2);
      g.fill();
    };
    for (const [v, at, part, pull] of BANDS) {
      const bh = Math.round(h * part * (0.7 + 0.3 * hard));
      const y = Math.round((((at + v * t) % 1) * (h + bh)) - bh);
      const top = Math.max(0, y);
      const tall = Math.min(h, y + bh) - top;
      if (tall <= 0) continue;
      g.globalAlpha = 1;
      g.drawImage(from, 0, top * k, from.width, tall * k, pull * w * hard, top, w, tall);
      g.fillStyle = PAPER;
      g.globalAlpha = 0.16;
      g.fillRect(0, top, w, tall);
      g.globalAlpha = 0.8;
      const n = Math.round(3 * hard);
      for (let i = 0; i < n; i++) dash(top + tall * ((i + 0.5) / n), i + 10 * at + 1, Math.max(3, h * 0.0065));
    }
    g.fillStyle = PAPER;
    g.globalAlpha = 0.4;
    for (let i = 0; i < 3 * hard; i++) dash(h * ((0.13 + i * 0.382) % 1), i + 20, Math.max(2, h * 0.0045));
  }
}
