// AudioWorklet port of firmware/duck/voice.h (keep the two in step): the LPC quack, the mouth / script quacks, the
// 4-voice keyboard and the songs. Runs at the firmware's 16 kHz, resampled linearly to the context's rate.
// main -> port: {init: {quack, songs}} once, then per 50 Hz tick {m, voice, vol, notes, say, song, mel, tr, sp, syn}
// port -> main: {song: index or -1, top: the song's top sounding note} on change
const RATE = 16000, LOOP_A = 8, LOOP_B = 16, SING_N = 4;
let QK, QG, QF0, QN, QP, SONGS = [];

const VOICES = [[1.00, 0.30, 0.8, 0.45], [0.90, 0.30, 0.8, 0.50], [1.00, 0.30, 0.8, 0.45], [1.15, 0.25, 0.7, 0.45],
  [1.30, 0.38, 1.0, 0.40], [0.80, 0.60, 0.7, 0.70], [1.20, 0.22, 0.9, 0.40], [1.10, 0.25, 0.8, 0.45], [1.00, 0.25, 1.0, 0.45],
  [0.90, 0.35, 0.8, 0.45], [1.15, 0.30, 0.9, 0.45], [1.00, 0.35, 0.8, 0.45], [1.00, 0.38, 0.9, 0.45]]
  .map(([pitch, len, amp, noise]) => ({ pitch, len, amp, noise }));
const S = (t, pitch, len, amp, noise) => ({ t, q: { pitch, len, amp, noise } });
const SCRIPTS = [
  [S(0.22, 0.90, 0.15, 0.5, 0.5), S(0.58, 0.85, 0.15, 0.5, 0.5)],
  [S(0.35, 0.75, 0.25, 0.6, 0.6), S(1.05, 0.70, 0.25, 0.6, 0.6)],
  [S(1.2, 1.10, 0.20, 0.5, 0.45), S(3.4, 1.15, 0.20, 0.5, 0.45)],
  [], [],
  [S(4.3, 0.70, 0.70, 0.4, 0.85)],
  [],
  [S(0.25, 1.25, 0.12, 0.6, 0.4), S(0.40, 1.30, 0.12, 0.6, 0.4), S(0.70, 1.25, 0.12, 0.6, 0.4), S(0.85, 1.35, 0.14, 0.6, 0.4)],
  [],
  [S(0.5, 0.85, 0.45, 0.6, 0.5)],
  [],
  [S(0.7, 0.95, 0.30, 0.45, 0.5), S(1.7, 0.90, 0.30, 0.45, 0.5), S(2.7, 0.95, 0.30, 0.45, 0.5), S(3.7, 0.85, 0.35, 0.45, 0.5)]];

class QuackGen {
  constructor(seed = 22222) {
    this.q = { pitch: 1, len: 1, amp: 0, noise: 0 }; this.fp = 1e9; this.ph = 0; this.gate = 1; this.de = 0; this.b = new Float32Array(QP + 1);
    this.rng = seed >>> 0; this.dir = 1; this.sustain = false; this.sp = null; this.relOn = false; this.vt = 0; this.lp = 0;
  }
  start(q) { this.q = q; this.fp = 0; this.dir = 1; this.relOn = false; this.vt = 0; }
  busy() { return this.fp < QN - 1; }
  sample() {
    if (!this.busy()) return 0;
    const i = this.fp | 0, u = this.fp - i, sp = this.sp, b = this.b;
    this.rng = (Math.imul(this.rng, 1664525) + 1013904223) >>> 0;
    const nz = (this.rng | 0) / 2147483648;
    let f0 = QF0[i] + (QF0[i + 1] - QF0[i]) * u, noise = this.q.noise;
    if (sp) {
      f0 = 247 + (f0 - 247) * sp.scoop;
      f0 *= 1 + sp.vib * Math.sin(2 * Math.PI * 5.5 * this.vt); this.vt += 1 / RATE;
      noise = sp.breath;
      if (this.relOn && (this.gate -= 1 / (sp.rel * RATE)) <= 0) { this.fp = 1e9; return 0; }
    }
    f0 *= this.q.pitch * (1 + 0.01 * nz);
    this.ph += f0 / RATE;
    let pulse = 0; if (this.ph >= 1) { this.ph -= 1; pulse = Math.sqrt(RATE / f0); }
    let e = (Math.sqrt(1 - noise) * pulse + Math.sqrt(noise) * 1.732 * nz) * (QG[i] + (QG[i + 1] - QG[i]) * u);
    const K0 = QK[i], K1 = QK[i + 1];
    for (let j = QP; j > 0; j--) { const k = K0[j - 1] + (K1[j - 1] - K0[j - 1]) * u; e -= k * b[j - 1]; b[j] = k * e + b[j - 1]; }
    b[0] = e;
    this.de = e + 0.9 * this.de;
    let y = this.de;
    if (sp) { this.lp += 0.325 * (this.de - this.lp); y = this.de + (sp.tone < 0.5 ? (sp.tone - 0.5) * 1.6 : (sp.tone - 0.5) * 3) * (this.de - this.lp); }
    if (this.sustain) { if (this.fp >= LOOP_B) this.dir = -1; else if (this.fp <= LOOP_A) this.dir = 1; } else this.dir = 1;
    this.fp += this.dir * (sp && this.dir > 0 && this.fp < LOOP_A ? LOOP_A / sp.att : (QN - 1) / this.q.len) / RATE;
    return y * this.gate * this.q.amp * 0.18;
  }
}

class Voice {
  constructor() {
    this.mq = new QuackGen(); this.sq = new QuackGen();
    this.sp = { att: 0.06, rel: 0.06, scoop: 1, vib: 0, breath: 0, tone: 0.5 };
    this.nv = Array.from({ length: SING_N }, (_, v) => Object.assign(new QuackGen(7919 * (v + 3)), { sp: this.sp }));
    this.nn = [0, 0, 0, 0]; this.npart = [0, 0, 0, 0]; this.nend = [0, 0, 0, 0];
    this.song = null; this.songI = -1; this.sgi = 0; this.sgms = 0; this.mel = false; this.tr = 0; this.speed = 1;
    this.lastM = 0; this.mpk = 0; this.lim = 0; this.scr = null; this.si = 0; this.st = 0;
  }
  noteOff(v) { this.nv[v].relOn = true; this.nn[v] = 0; }
  noteOn(n, end, part) {
    const { nn, nv, npart } = this;
    for (let v = 0; v < SING_N; v++) if (nn[v] === n) this.noteOff(v);
    let v = -1;
    for (let i = 0; i < SING_N; i++) if (!nn[i] && (v < 0 || (nv[v].busy() && !nv[i].busy()))) v = i;
    if (v < 0) for (let i = 0; i < SING_N; i++) if (npart[i] >= part && (v < 0 || npart[i] > npart[v])) v = i;
    if (v < 0) return;
    nn[v] = n; npart[v] = part; this.nend[v] = end;
    nv[v].start({ pitch: 440 * 2 ** ((n - 69) / 12) / 247, len: 0.38, amp: 0.55, noise: 0 }); nv[v].sustain = true; nv[v].gate = 1;
  }
  sing(held) {   // held: up to 4 MIDI notes
    for (let v = 0; v < SING_N; v++) if (this.nn[v] && this.nend[v] < 0 && !held.includes(this.nn[v])) this.noteOff(v);
    for (const n of held) if (!this.nn.some((x, v) => x === n && this.nend[v] < 0)) this.noteOn(n, -1, 0);
  }
  startNote(t, d, n, p) {
    while (n < 48) n += 12;
    n += this.tr; while (n < 24) n += 12; while (n > 108) n -= 12;
    this.noteOn(n, t + d - 15, p);
  }
  play(i) { this.stop(); this.song = SONGS[i][1]; this.songI = i; this.sgi = 0; this.sgms = 0; }
  stop() { for (let v = 0; v < SING_N; v++) if (this.nn[v] && this.nend[v] >= 0) this.noteOff(v); this.song = null; this.songI = -1; }
  songStep(ms) {
    const s = this.song; if (!s) return;
    const N = s.length / 4, T = (k) => s[4 * k], P = (k) => s[4 * k + 3], Nn = (k) => s[4 * k + 2];
    this.sgms += ms * this.speed;
    while (this.sgi < N && T(this.sgi) <= this.sgms) {
      let g = this.sgi; while (g < N && T(g) === T(this.sgi)) g++;
      if (!this.mel) for (let k = this.sgi; k < g; k++) this.startNote(s[4 * k], s[4 * k + 1], s[4 * k + 2], s[4 * k + 3]);
      else {
        let b = this.sgi;
        for (let k = this.sgi + 1; k < g; k++) if (P(k) < P(b) || (P(k) === P(b) && Nn(k) > Nn(b))) b = k;
        let cur = -1; for (let v = 0; v < SING_N; v++) if (this.nn[v] && this.nend[v] >= 0) cur = v;
        if (P(b) === 0 && (cur < 0 || Nn(b) >= this.nn[cur] || P(b) < this.npart[cur])) {
          if (cur >= 0) this.noteOff(cur);
          this.startNote(s[4 * b], s[4 * b + 1], s[4 * b + 2], s[4 * b + 3]);
        }
      }
      this.sgi = g;
    }
    let any = false;
    for (let v = 0; v < SING_N; v++) if (this.nn[v] && this.nend[v] >= 0) { if (this.sgms >= this.nend[v]) this.noteOff(v); else any = true; }
    if (this.sgi >= N && !any) { this.song = null; this.songI = -1; }
  }
  songTop() {
    let b = -1; for (let v = 0; v < SING_N; v++) if (this.nn[v] && this.nend[v] >= 0 && (b < 0 || this.npart[v] < this.npart[b])) b = v;
    return b < 0 ? 0 : this.nn[b];
  }
  say(a) { if (SCRIPTS[a]?.length) { this.scr = SCRIPTS[a]; this.si = 0; this.st = 0; } }
  // n samples into out (16 kHz); m: mouth 0..1, voice: VOICES index, vol 0..1
  render(out, n, m, voice, vol) {
    if (voice < 0 || voice >= VOICES.length) voice = VOICES.length - 1;
    this.songStep(n * 1000 / RATE);
    const mq = this.mq;
    if (m > 0.15 && this.lastM <= 0.15) { mq.start(VOICES[voice]); mq.gate = 1; this.mpk = m; }
    this.lastM = m > 0.15 ? m : m < 0.08 ? m : this.lastM;
    this.mpk = Math.max(this.mpk, m);
    const g = m > 0.08 ? Math.min(1, m / this.mpk) : 0;
    mq.sustain = m > 0.08 && m > this.mpk - 0.05;
    const LIMIT = 0.7, K = Math.exp(-1 / (0.15 * RATE));
    for (let j = 0; j < n; j++) {
      if (this.scr) {
        while (this.si < this.scr.length && this.st >= this.scr[this.si].t) this.sq.start(this.scr[this.si++].q);
        if (this.si >= this.scr.length && !this.sq.busy()) this.scr = null;
        this.st += 1 / RATE;
      }
      mq.gate += (g - mq.gate) * 0.01;
      if (m <= 0.08 && mq.gate < 0.01) mq.fp = 1e9;
      let x = mq.sample() + this.sq.sample();
      for (let v = 0; v < SING_N; v++) x += this.nv[v].sample();
      x *= vol;
      this.lim = Math.max(Math.abs(x), this.lim * K);
      if (this.lim > LIMIT) x *= LIMIT / this.lim;
      out[j] = x;
    }
  }
}

class DuckVoice extends AudioWorkletProcessor {
  constructor() {
    super();
    this.v = null; this.c = { m: 0, voice: -1, vol: 0.4, notes: [] }; this.buf = new Float32Array(128); this.bn = 0; this.bi = 0;
    this.prev = 0; this.cur = 0; this.frac = 1; this.sent = "";
    this.port.onmessage = ({ data: d }) => {
      if (d.init) {
        ({ K: QK, G: QG, F0: QF0 } = d.init.quack); QN = QG.length; QP = QK[0].length; SONGS = d.init.songs;
        this.v = new Voice(); return;
      }
      const v = this.v; if (!v) return;
      Object.assign(this.c, d);
      if (d.say != null) v.say(d.say);
      if (d.syn) Object.assign(v.sp, d.syn);
      if (d.mel != null) v.mel = d.mel; if (d.tr != null) v.tr = d.tr; if (d.sp != null) v.speed = d.sp;
      if (d.song != null) { if (d.song >= 0) v.play(d.song); else v.stop(); }
      v.sing(this.c.notes);
    };
  }
  next16k() {   // the firmware renders 128-sample blocks: the mouth / song step at that cadence (8 ms)
    if (this.bi >= this.bn) { const c = this.c; this.v.render(this.buf, 128, c.m, c.voice, c.vol); this.bn = 128; this.bi = 0; }
    return this.buf[this.bi++];
  }
  process(_, [out]) {
    const ch = out[0];
    if (!this.v) return true;
    const step = RATE / sampleRate;
    for (let i = 0; i < ch.length; i++) {
      this.frac += step;
      while (this.frac >= 1) { this.frac -= 1; this.prev = this.cur; this.cur = this.next16k(); }
      ch[i] = this.prev + (this.cur - this.prev) * this.frac;
    }
    for (let c = 1; c < out.length; c++) out[c].set(ch);
    const msg = `${this.v.songI},${this.v.songTop()}`;
    if (msg !== this.sent) { this.sent = msg; this.port.postMessage({ song: this.v.songI, top: this.v.songTop() }); }
    return true;
  }
}
registerProcessor("duck-voice", DuckVoice);
