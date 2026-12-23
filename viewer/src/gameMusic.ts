/**
 * The game's music (scripts/extract/sounds.py writes it next to the sounds), played the way AudioManager does: every match
 * gets the next song of a playlist that is shuffled once, it sounds muffled while the game is paused, it fades out when
 * somebody wins, and the menu's theme, from its victory opening on, accompanies the win screen.
 */
interface Song { file: string; gain: number; loop: [number, number]; fade: number }
export interface MusicPack { songs: Song[]; menu: Song }

const STORE = 'bfu.music';
// snapshot:/MusicFilter, measured: 24 dB per octave above 280 Hz, without a resonance
const MUFFLED_HZ = 280;
const BUTTERWORTH = [0.5412, 1.3066].map((q) => 20 * Math.log10(q));

export class GameMusic {
  private pack: MusicPack | null = null;
  private ctx: AudioContext | null = null;
  private bus!: GainNode;
  private clear!: GainNode;
  private dull!: GainNode;
  private order: number[] = [];
  private turn = -1;
  private wanted: Song | null = null;
  private now: { song: Song; source: AudioBufferSourceNode; gain: GainNode } | null = null;
  /** Unpacked songs take 70 MB each: only the one playing and the one to come are kept. */
  private ready = new Map<Song, Promise<AudioBuffer | null>>();
  private off = false;

  constructor() {
    try { this.off = localStorage.getItem(STORE) === 'off'; } catch { /* no storage: on */ }
  }

  get available(): boolean {
    return !!this.pack;
  }
  get muted(): boolean {
    return this.off;
  }

  mute(off: boolean): void {
    this.off = off;
    try { localStorage.setItem(STORE, off ? 'off' : 'on'); } catch { /* fine */ }
    if (this.ctx) this.bus.gain.setTargetAtTime(off ? 0 : 1, this.ctx.currentTime, 0.03);
  }

  open(pack: MusicPack): void {
    this.pack = pack;
    this.order = pack.songs.map((_, i) => i);
    for (let i = this.order.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [this.order[i], this.order[j]] = [this.order[j], this.order[i]];
    }
  }

  /** Browsers allow sound only after a click or a key; whatever should be playing by then starts now. */
  attach(ctx: AudioContext, out: AudioNode): void {
    if (!this.pack) return;
    this.ctx = ctx;
    this.bus = ctx.createGain();
    this.bus.gain.value = this.off ? 0 : 1;
    this.clear = ctx.createGain();
    this.dull = ctx.createGain();
    this.dull.gain.value = 0;
    this.bus.connect(this.clear).connect(out);
    let end: AudioNode = this.bus;
    for (const q of BUTTERWORTH) {
      const f = new BiquadFilterNode(ctx, { type: 'lowpass', frequency: MUFFLED_HZ, Q: q });
      end = end.connect(f);
    }
    end.connect(this.dull).connect(out);
    if (this.wanted) void this.play(this.wanted);
    else void this.load(this.next);
  }

  private get next(): Song {
    return this.pack!.songs[this.order[(this.turn + 1) % this.order.length]];
  }

  private load(song: Song): Promise<AudioBuffer | null> {
    let b = this.ready.get(song);
    if (!b) {
      b = fetch(`/visuals/sounds/${song.file}`)
        .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(song.file))))
        .then((data) => this.ctx!.decodeAudioData(data))
        .catch(() => null);
      this.ready.set(song, b);
    }
    return b;
  }

  private async play(song: Song): Promise<void> {
    this.wanted = song;
    if (!this.ctx) return;
    this.fade();
    for (const s of this.ready.keys()) if (s !== song) this.ready.delete(s);
    const buffer = await this.load(song);
    if (!buffer || this.wanted !== song || this.now) return;
    const source = new AudioBufferSourceNode(this.ctx, { buffer, loop: true, loopStart: song.loop[0], loopEnd: song.loop[1] });
    const gain = new GainNode(this.ctx, { gain: song.gain });
    source.connect(gain).connect(this.bus);
    source.onended = () => gain.disconnect();
    source.start();
    this.now = { song, source, gain };
  }

  private fade(): void {
    if (!this.now || !this.ctx) return;
    const { song, source, gain } = this.now;
    this.now = null;
    const t = this.ctx.currentTime;
    gain.gain.setValueAtTime(song.gain, t);
    gain.gain.linearRampToValueAtTime(0, t + song.fade);
    source.stop(t + song.fade);
  }

  /** A match begins. `keep`: go on with the song that is playing, if there is one. */
  match(keep = false): void {
    if (!this.pack || (keep && this.wanted && this.wanted !== this.pack.menu)) return;
    const song = this.next;
    this.turn++;
    void this.play(song);
  }

  /** The menu: goes on with its theme if the win screen has it playing. */
  menu(): void {
    if (this.pack && this.wanted !== this.pack.menu) void this.play(this.pack.menu);
  }

  /** The win screen. */
  victory(): void {
    if (this.pack) void this.play(this.pack.menu);
  }

  /** Somebody has won, or the match is left. */
  stop(won = false): void {
    this.wanted = null;
    this.fade();
    if (!this.pack || !this.ctx) return;
    for (const s of this.ready.keys()) if (s !== this.next) this.ready.delete(s);
    void this.load(won ? this.pack.menu : this.next);
  }

  /** While the game is paused. */
  muffle(on: boolean): void {
    if (!this.ctx) return;
    this.clear?.gain.setTargetAtTime(on ? 0 : 1, this.ctx.currentTime, 0.005);
    this.dull?.gain.setTargetAtTime(on ? 1 : 0, this.ctx.currentTime, 0.005);
  }
}
