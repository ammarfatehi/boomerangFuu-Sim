import * as THREE from 'three';
import { GameMusic, type MusicPack } from './gameMusic';
import { SoundCues, type Cue, type Speaker } from './soundCues';

/**
 * Plays the game's own sound effects (scripts/extract/sounds.py writes them to /visuals/sounds/; they are never part of
 * this repo, and without them the viewer is silent). soundCues.ts decides what to play and when.
 *
 * The ear is where the game has it: a child of Camera3D, 50 units in front of it. Loudness and left/right follow what
 * the game's FMOD library does with these events: linear-squared rolloff from 5 to 400 units, and panning by the
 * sideways angle only.
 */
const WU = 1.7556; // world units per player diameter
const EAR_AHEAD = 50;
/** Share of the right ear, as an angle from left (0) to right (90), for a sound 0, 15 ... 90 degrees to the right. */
const PAN = [45, 55.5, 65.7, 75, 82.7, 87.8, 88.8];
const STORE = 'bfu.sound';
const MAX_VOICES = 48;

interface Clip { at: number; len: number; gain: number; params?: Record<string, number>; loop?: [number, number] }
interface EventInfo { file: string; clips: Clip[]; fade?: number; /** This many at once; the oldest gives way. */ most?: number }
interface Pack { rate: number; near: number; far: number; events: Record<string, EventInfo>; music?: MusicPack }
interface Voice { gain: GainNode; pan: StereoPannerNode | null; x: number; y: number }
interface Layer { value: number; gain: GainNode; source: AudioBufferSourceNode }
interface Loop extends Voice { layers: Layer[]; fade: number; wanted: boolean }

/** Loudness and pan (-1 left to 1 right, equal power) of a sound `ahead` / `right` / `d` units from the ear. */
export function placeSound(right: number, ahead: number, d: number, near = 5, far = 400): { gain: number; pan: number } {
  const gain = ((far - Math.min(Math.max(d, near), far)) / (far - near)) ** 2;
  const a = (Math.atan2(Math.abs(right), Math.abs(ahead)) * 180) / Math.PI / 15; // behind sounds like in front
  const i = Math.min(5, Math.floor(a));
  const angle = PAN[i] + (PAN[i + 1] - PAN[i]) * (a - i);
  return { gain, pan: (angle / 45 - 1) * (right < 0 ? -1 : 1) };
}

export class GameSound implements Speaker {
  readonly cues = new SoundCues(this);
  readonly music = new GameMusic();
  /** Nothing plays while a replay stands still or no arena is on screen. */
  paused = false;
  /** The round is over: the field is silent until the next one. */
  private over = false;
  private pack: Pack | null = null;
  private files = new Map<string, Int16Array | Promise<void>>();
  private buffers = new Map<Clip, AudioBuffer>();
  private lastClip = new Map<string, Clip>();
  private ctx: AudioContext | null = null;
  private out: GainNode | null = null;
  private voices = new Set<Voice & { source: AudioBufferSourceNode; event: string; at: number }>();
  private loops = new Map<string, Loop>();
  private ear = new THREE.Vector3();
  private right = new THREE.Vector3(1, 0, 0);
  private ahead = new THREE.Vector3(0, 0, -1);
  private tmp = new THREE.Vector3();
  private level = 0.7;
  private off = false;
  /** Called when the pack is found, or the level or mute changes. */
  onChange: () => void = () => {};

  constructor() {
    try {
      const s = JSON.parse(localStorage.getItem(STORE) ?? '{}') as { level?: number; off?: boolean };
      if (typeof s.level === 'number') this.level = Math.min(1, Math.max(0, s.level));
      this.off = !!s.off;
    } catch { /* no storage: defaults */ }
    void this.open();
  }

  private async open(): Promise<void> {
    try {
      const r = await fetch('/visuals/sounds/index.json');
      if (!r.ok || !(r.headers.get('content-type') ?? '').includes('json')) return;
      this.pack = (await r.json()) as Pack;
      if (this.pack.music) this.music.open(this.pack.music);
    } catch {
      return;
    }
    this.onChange();
    this.start(); // making it stops the page for up to half a second: better now than at the first click
    // browsers allow sound only after a click or a key
    const wake = (e: Event): void => {
      if (this.ctx?.state !== 'running') this.wokenBy = e.timeStamp;
      this.wake();
    };
    for (const e of ['pointerdown', 'keydown', 'touchend']) window.addEventListener(e, wake, { capture: true, passive: true });
    // nobody wants to hear a tab they have left
    document.addEventListener('visibilitychange', () => void (document.hidden ? this.ctx?.suspend() : this.ctx?.resume()));
  }

  /** The press that started the sound. On the speaker button it must not also mute it. */
  wokenBy = -1;

  get available(): boolean {
    return !!this.pack;
  }
  get muted(): boolean {
    return this.off;
  }
  get volume(): number {
    return this.level;
  }

  set(level: number, muted: boolean): void {
    [this.level, this.off] = [level, muted];
    try {
      localStorage.setItem(STORE, JSON.stringify({ level, off: muted }));
    } catch { /* fine */ }
    if (this.out && this.ctx) this.out.gain.setTargetAtTime(muted ? 0 : level, this.ctx.currentTime, 0.02);
    if (!muted) this.wake();
    this.onChange();
  }

  private wake(): void {
    this.start();
    if (this.ctx?.state === 'suspended' && !this.off) void this.ctx.resume();
  }

  private start(): void {
    if (!this.pack || this.off) return;
    if (!this.ctx) {
      this.ctx = new AudioContext({ sampleRate: this.pack.rate, latencyHint: 'interactive' });
      this.out = this.ctx.createGain();
      this.out.gain.value = this.level;
      this.out.connect(this.ctx.destination);
      this.music.attach(this.ctx, this.out);
      // what every round needs first, the rest after it, so that nothing is late the first time it is heard
      const names = Object.keys(this.pack.events);
      const first = (n: string): number => (/^combat|^death|^ui/.test(n) ? 0 : /^environment|^wall/.test(n) ? 1 : /^atmos|^music/.test(n) ? 3 : 2);
      const queue = names.sort((a, b) => first(a) - first(b));
      const next = async (): Promise<void> => {
        for (let n = queue.shift(); n; n = queue.shift()) if (!n.startsWith('atmos')) await this.load(this.pack!.events[n].file);
      };
      for (let i = 0; i < 4; i++) void next();
    }
  }

  /** The samples of a file once they are here. */
  private load(file: string): Promise<void> | Int16Array {
    let f = this.files.get(file);
    if (!f) {
      f = fetch(`/visuals/sounds/${file}`)
        .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(file))))
        .then((b) => void this.files.set(file, new Int16Array(b)))
        .catch(() => void this.files.set(file, new Int16Array(0)));
      this.files.set(file, f);
    }
    return f;
  }

  private buffer(info: EventInfo, clip: Clip, channels: number): AudioBuffer | null {
    const done = this.buffers.get(clip);
    if (done) return done;
    const raw = this.load(info.file);
    if (!(raw instanceof Int16Array) || raw.length < (clip.at + clip.len) * channels || !this.ctx || !this.pack) return null;
    const b = this.ctx.createBuffer(channels, clip.len, this.pack.rate);
    for (let c = 0; c < channels; c++) {
      const to = b.getChannelData(c);
      for (let i = 0, j = clip.at * channels + c; i < clip.len; i++, j += channels) to[i] = raw[j] / 32768;
    }
    this.buffers.set(clip, b);
    return b;
  }

  /** The recordings of an event nearest to what is asked for. */
  private choose(info: EventInfo, cue: Cue): Clip[] {
    let best = Infinity;
    let list: Clip[] = [];
    for (const c of info.clips) {
      let d = 0;
      const p = c.params ?? {};
      for (const [k, v] of Object.entries(p)) {
        if (cue.kind && k in cue.kind) d += Math.abs(v - cue.kind[k]) * 1000;
        else if (cue.value !== undefined) d += Math.abs(v - cue.value);
      }
      if (d < best - 1e-9) [best, list] = [d, [c]];
      else if (d < best + 1e-9) list.push(c);
    }
    return list;
  }

  private place(v: Voice): number {
    if (!v.pan) return 1;
    const r = this.tmp.set(v.x, 0, -v.y).sub(this.ear).multiplyScalar(WU);
    const at = placeSound(r.dot(this.right), r.dot(this.ahead), r.length(), this.pack!.near, this.pack!.far);
    v.pan.pan.value = at.pan;
    return at.gain;
  }

  play(event: string, cue: Cue): void {
    const info = this.pack?.events[event];
    if (!info || !this.ctx || this.off || this.paused || this.over || this.ctx.state !== 'running' || this.voices.size >= MAX_VOICES || document.hidden) return;
    const list = this.choose(info, cue);
    // not the same recording twice running
    const fresh = list.length > 1 ? list.filter((c) => c !== this.lastClip.get(event)) : list;
    const clip = fresh[Math.floor(Math.random() * fresh.length)];
    const buffer = this.buffer(info, clip, 1);
    if (!buffer) return;
    this.lastClip.set(event, clip);
    const source = this.ctx.createBufferSource();
    source.buffer = buffer;
    const v = { source, event, at: this.ctx.currentTime, gain: this.ctx.createGain(), pan: this.ctx.createStereoPanner(), x: cue.x, y: cue.y };
    v.gain.gain.value = clip.gain * this.place(v);
    source.connect(v.gain).connect(v.pan).connect(this.out!);
    source.onended = () => {
      this.voices.delete(v);
      v.pan.disconnect();
    };
    if (info.most) {
      const same = [...this.voices].filter((o) => o.event === event && v.at - o.at > 0.015); // asked for together: all are let through
      for (const o of same.slice(0, Math.max(0, same.length - info.most + 1))) {
        o.gain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.004);
        o.source.stop(this.ctx.currentTime + 0.03);
        o.event = '';
      }
    }
    this.voices.add(v);
    source.start(this.ctx.currentTime + (cue.delay ?? 0));
  }

  /** A sound of the screens between rounds: in stereo as it is, wherever the camera looks. Returns how to fade it out. */
  screen(event: string, value?: number): () => void {
    const info = this.pack?.events[event];
    if (!info || !this.ctx || this.off || this.ctx.state !== 'running' || document.hidden) return () => {};
    const list = this.choose(info, { x: 0, y: 0, value });
    const clip = list[Math.floor(Math.random() * list.length)];
    const buffer = this.buffer(info, clip, 2);
    if (!buffer) return () => {};
    if (info.most) for (const s of [...this.screenVoices].filter((o) => o.event === event).slice(0, -info.most + 1 || undefined)) s.end(0.03);
    const ctx = this.ctx;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    const gain = ctx.createGain();
    gain.gain.value = clip.gain;
    source.connect(gain).connect(this.out!);
    const voice = {
      event,
      end: (s: number): void => {
        gain.gain.setTargetAtTime(0, ctx.currentTime, s / 3);
        source.stop(ctx.currentTime + s * 2);
        this.screenVoices.delete(voice);
      },
    };
    source.onended = () => {
      this.screenVoices.delete(voice);
      gain.disconnect();
    };
    this.screenVoices.add(voice);
    source.start();
    return () => { if (this.screenVoices.has(voice)) voice.end(0.15); };
  }
  private screenVoices = new Set<{ event: string; end: (s: number) => void }>();

  /** Leaving the screens: whatever still rings fades. */
  quietScreens(): void {
    for (const v of [...this.screenVoices]) v.end(0.3);
  }

  loop(key: string, event: string, cue: Cue | null): void {
    const info = this.pack?.events[event];
    if (!info || !this.ctx || this.off || this.ctx.state !== 'running') return;
    let l = this.loops.get(key);
    if (!l) {
      // one recording, or the whole row of them from quiet to loud
      const blend = cue?.value !== undefined && ['velocity', 'intensity'].find((k) => info.clips[0].params?.[k] !== undefined);
      const rest = cue?.kind ?? {};
      const clips = blend ? info.clips.filter((c) => Object.entries(rest).every(([k, v]) => Math.abs((c.params?.[k] ?? v) - v) < 0.01)) : [this.choose(info, cue ?? { x: 0, y: 0 })[0]];
      const channels = cue ? 1 : 2;
      const buffers = clips.map((c) => this.buffer(info, c, channels));
      if (!buffers.length || buffers.some((b) => !b)) return;
      const gain = this.ctx.createGain();
      const pan = cue ? this.ctx.createStereoPanner() : null;
      (pan ? gain.connect(pan) : gain).connect(this.out!);
      const t = this.ctx.currentTime;
      const layers = clips.map((c, i) => {
        const source = this.ctx!.createBufferSource();
        source.buffer = buffers[i];
        if (c.loop) [source.loop, source.loopStart, source.loopEnd] = [true, ...c.loop];
        const g = this.ctx!.createGain();
        g.gain.value = clips.length > 1 ? 0 : c.gain;
        source.connect(g).connect(gain);
        source.start(t);
        return { value: blend ? c.params![blend] : 0, gain: g, source };
      });
      l = { gain, pan, x: cue?.x ?? 0, y: cue?.y ?? 0, layers, fade: info.fade ?? 0.1, wanted: true };
      this.loops.set(key, l);
      gain.gain.value = this.place(l);
      (l as Loop & { clips?: Clip[] }).clips = clips;
      this.mix(l, clips, cue?.value ?? 0, true);
      return;
    }
    l.wanted = true;
    if (cue) [l.x, l.y] = [cue.x, cue.y];
    if (l.layers.length > 1 && cue?.value !== undefined) this.mix(l, (l as Loop & { clips: Clip[] }).clips, cue.value, false);
  }

  /** Sets each layer's share for a value between two of them. */
  private mix(l: Loop, clips: Clip[], value: number, now: boolean): void {
    if (l.layers.length < 2) return;
    const v = l.layers.map((a) => a.value);
    l.layers.forEach((a, i) => {
      let share = 0;
      if (value <= v[0]) share = i === 0 ? 1 : 0;
      else if (value >= v[v.length - 1]) share = i === v.length - 1 ? 1 : 0;
      else if (i > 0 && value > v[i - 1] && value <= v[i]) share = (value - v[i - 1]) / (v[i] - v[i - 1]);
      else if (i < v.length - 1 && value > v[i] && value <= v[i + 1]) share = 1 - (value - v[i]) / (v[i + 1] - v[i]);
      if (now) a.gain.gain.value = share * clips[i].gain;
      else a.gain.gain.setTargetAtTime(share * clips[i].gain, this.ctx!.currentTime, 0.02);
    });
  }

  private stop(key: string, l: Loop): void {
    this.loops.delete(key);
    const t = this.ctx!.currentTime;
    l.gain.gain.cancelScheduledValues(t);
    l.gain.gain.setValueAtTime(l.gain.gain.value, t);
    l.gain.gain.linearRampToValueAtTime(0, t + l.fade);
    for (const a of l.layers) a.source.stop(t + l.fade);
    l.layers[0].source.onended = () => (l.pan ?? l.gain).disconnect();
  }

  /** Once per drawn frame, with the camera as drawn. */
  update(camera: THREE.Camera): void {
    if (!this.ctx) return;
    camera.getWorldDirection(this.ahead);
    this.right.setFromMatrixColumn(camera.matrixWorld, 0).normalize();
    this.ear.setFromMatrixPosition(camera.matrixWorld).addScaledVector(this.ahead, EAR_AHEAD / WU);
    for (const l of this.loops.values()) l.wanted = false;
    if (!this.paused && !this.over && !document.hidden) this.cues.hold();
    for (const [key, l] of this.loops) {
      if (!l.wanted) this.stop(key, l);
      else if (l.pan) l.gain.gain.setTargetAtTime(this.place(l), this.ctx.currentTime, 0.015);
    }
  }

  /** AudioManager.StopAllWorldSounds: the round is over, whatever goes on (a disc being called back, fire) fades out.
   *  `ring`: let single sounds ring out. */
  stopWorld(ring = false): void {
    this.over = true;
    if (!this.ctx) return;
    for (const [key, l] of this.loops) this.stop(key, l);
    if (ring) return;
    for (const v of this.voices) {
      v.gain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.03);
      v.source.stop(this.ctx.currentTime + 0.15);
    }
  }

  /** A new round or a jump in a replay: what is still sounding from before is cut. */
  reset(): void {
    this.over = false;
    this.cues.reset();
    for (const v of this.voices) v.source.stop();
    for (const [key, l] of this.loops) if (key !== 'ambient') this.stop(key, l);
  }
}
