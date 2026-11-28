// The duck's firmware, as far as the phone page sees it (firmware/duck/duck.ino: the /c, /n, /songs handlers, modes,
// head animations, singing head / beak, the voice task's inputs), driving sim.js instead of servos. app.html (the
// firmware's page.h, see make_app.py) calls fetch(); its shim lands in handle().
// Not emulated: gamepad, OTA, IMU calibration, sysid, servo health (status reports a healthy duck).
const UNIT = 0.2933 * Math.PI / 180, TICK = 0.02;
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
// head animations (duck.ino ANIMS): [t, pitch, yaw, roll, mouth, z mm, roll deg, pitch deg]
const K = (...k) => [...k, 0, 0, 0, 0, 0].slice(0, 8);
const ANIMS = [
  [K(0, 0, 0, 0), K(0.25, -0.5, 0, 0, 0, 0, 0, -2), K(0.6, 0.45, 0, 0, 0, -4, 0, 4), K(0.95, -0.45, 0, 0, 0, 0, 0, -2), K(1.3, 0, 0, 0)],
  [K(0, 0, 0, 0), K(0.4, 0, 0.7, 0), K(1.1, 0, -0.7, 0), K(1.75, 0, 0.55, 0), K(2.1, 0, 0, 0)],
  [K(0, 0, 0, 0), K(0.5, -0.1, 0.9, 0.1), K(1.6, -0.1, 0.9, 0.1), K(2.8, -0.1, -0.9, -0.1), K(3.9, -0.1, -0.9, -0.1), K(4.4, 0, 0, 0)],
  [K(0, 0, 0, 0), K(0.5, -0.15, 0.25, 0.8, 0.3, -5, -5, 5), K(2.0, -0.15, 0.25, 0.8, 0.3, -5, -5, 5), K(2.3, -0.2, -0.2, -0.6, 0, -5, 4, 5),
    K(3.3, -0.2, -0.2, -0.6, 0.25, -5, 4, 5), K(3.8, 0, 0, 0)],
  [K(0, 0, 0, 0), K(0.12, -0.7, 0, 0, 1, 6, 0, -7), K(1.2, -0.7, 0, 0, 1, 6, 0, -7), K(1.6, 0, 0, 0)],
  [K(0, 0, 0, 0), K(1.0, 0.3, 0, 0), K(1.4, -0.2, 0, 0, 0.9), K(2.0, -0.25, 0, 0, 1), K(2.8, 0.6, 0, 0.1, 0, -8, 0, 3), K(3.2, 0.45, 0, 0, 0, -6, 0, 2),
    K(4.4, 0.9, 0, 0.2, 0, -20, 3, 6), K(5.4, 0.9, 0, 0.2, 0, -20, 3, 6), K(6.2, 0, 0, 0)],
  [K(0, 0, 0, 0), K(0.2, -0.35, 0, 0, 0.7, 3), K(0.45, -0.1, 0, 0.3, 0, -10, -4), K(0.7, -0.35, 0, -0.3, 0.7, 3), K(0.95, -0.1, 0, 0.3, 0, -10, 4),
    K(1.2, -0.35, 0, -0.3, 0.7, 3), K(1.5, -0.2, 0, 0, 0, -6), K(1.9, 0, 0, 0)],
  [K(0, 0, 0, 0), K(0.3, 0, 0, 0.9, 0, 0, -7), K(0.75, 0, 0, -0.9, 0, 0, 7), K(1.2, 0, 0, 0.9, 0, 0, -7), K(1.55, 0, 0, -0.6, 0, 0, 5), K(1.8, 0, 0, 0)],
  [K(0, 0, 0, 0), K(0.12, -0.15, 0, 0, 1), K(0.26, 0, 0, 0, 0), K(0.4, -0.15, 0, 0, 1), K(0.54, 0, 0, 0, 0), K(0.68, -0.15, 0, 0, 1), K(0.85, 0, 0, 0, 0)],
  [K(0, 0, 0, 0), K(0.6, 0.6, 0, 0, 0, -10, 0, 8), K(1.6, 0.6, 0, 0, 0, -10, 0, 8), K(2.2, 0, 0, 0)],
  [K(0, 0, 0, 0), K(0.6, 0.3, 0, 0, 0, -22), K(0.9, 0.3, 0, 0, 0, -22), K(1.05, -0.4, 0, 0, 0.6, 8, 0, -4), K(1.4, -0.3, 0, 0, 0, 6), K(1.9, 0, 0, 0)],
  [K(0, 0, 0, 0), K(0.8, 0, 0.2, -0.4, 0, -4, 8), K(1.8, 0, -0.2, 0.4, 0, -4, -8), K(2.8, 0, 0.2, -0.4, 0, -4, 8), K(3.8, 0, -0.2, 0.4, 0, -4, -8),
    K(4.6, 0, 0, 0)]];
// servo IDs in IDS order (duck.ino) -> sim joint (playground.json joint_order), direction as page.h's figure; 14 = the mouth
const IDS = [43, 12, 51, 11, 33, 22, 61, 41, 52, 53, 71, 63, 62, 21, 32];
const SIMJ = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13, 5, 6, 7, 8, -1], DIR = [1, 1, -1, 1, 1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1];
const HEAD = [6, 7, 8];   // head pitch, yaw, roll in joint_order
const SYN = ["sa", "sr", "ss", "sv", "sb", "st"], SYN_LO = [10, 10, 0, 0, 0, 0], SYN_HI = [250, 250, 100, 50, 100, 100];
// Tune settings the page shows; the ones the sim uses: vm (page side), bk, tm, nt, vol. [lo, hi, default]
// Demo defaults (not the firmware's 20 / 0): Stick top speed 0.6 m/s (walk still caps at 0.4), Backward max 0.4 m/s.
// Also needed: in the sim, walk_robot settled in stance never starts stepping on a slewed 0.2 m/s. The page takes these
// from the status like any saved setting
const SET = { cm: [0, 16, 2], hs: [10, 250, 90], cs: [2, 128, 32], js: [0, 100, 0], hcs: [2, 128, 32], hcm: [0, 16, 2], hjs: [0, 100, 0],
  bk: [0, 40, 40], tm: [20, 100, 100], nt: [0, 20, 0], vm: [5, 60, 60], vol: [0, 100, 40] };

export class Duck {
  // sim: sim.js Sim; pair: [walk task, get-up task]; songs: assets/songs.json; voice: an AudioWorkletNode's port or null
  constructor(sim, pair, songs) {
    Object.assign(this, { sim, pair, songs, voice: null });
    this.now = 0; this.webMs = -1e9; this.singMs = -1e9; this.notes = [];
    this.cmd = [0, 0, 0]; this.cmdF = [0, 0, 0]; this.headIn = [0, 0]; this.headF = [0, 0, 0]; this.bodyF = [0, 0, 0];
    this.anim = -1; this.animT0 = 0; this.sh = [0, 0, 0]; this.mbump = 0; this.prevNotes = [];
    this.set = Object.fromEntries(Object.entries(SET).map(([k, [, , d]]) => [k, d]));
    this.syn = [60, 60, 100, 0, 0, 50]; this.mel = 0; this.tr = 0; this.sp = 100; this.songNow = -1; this.songTop = 0;
    this.mouthGoal = 0; this.mouthDeg = 0; this.mouthOpen = 0;
    this.out = {};   // queued for the voice: say, song, syn, ...
    this.act = null; this.glide = null; this.mode = "walk";
  }

  attachVoice(port) {
    this.voice = port;
    port.onmessage = ({ data }) => { this.songNow = data.song; this.songTop = data.top; };
    this.out.syn = this.synP(); Object.assign(this.out, { mel: !!this.mel, tr: this.tr, sp: this.sp / 100 });
  }
  synP() { const s = this.syn; return { att: s[0] / 1e3, rel: s[1] / 1e3, scoop: s[2] / 100, vib: s[3] / 1e3, breath: s[4] / 100, tone: s[5] / 100 }; }

  // ---------- the web server ----------
  handle(url) {
    const u = new URL(url, "http://duck"), a = u.searchParams, json = (o) => Promise.resolve(new Response(JSON.stringify(o),
      { headers: { "Content-Type": "application/json" } }));
    if (u.pathname === "/songs") return json(this.songs.map((s) => s[0]));
    if (u.pathname === "/n") { this.singArg(a); return Promise.resolve(new Response(null, { status: 204 })); }
    if (u.pathname !== "/c") return Promise.resolve(new Response("", { status: 404 }));
    const f = (k, lim) => clamp(+a.get(k) || 0, -lim, lim), int = (k) => parseInt(a.get(k), 10);
    this.cmd = [f("vx", 0.6), f("vy", 0.3), f("wz", 1)];
    this.headIn = [f("hp", 1), f("hy", 1)];
    if (a.has("a")) this.act = a.get("a")[0];
    for (const [k, [lo, hi]] of Object.entries(SET)) if (a.has(k)) this.set[k] = clamp(int(k), lo, hi);
    this.singArg(a);
    if (a.has("sp")) { this.sp = clamp(int("sp"), 25, 200); this.out.sp = this.sp / 100; }
    if (a.has("tr")) { this.tr = clamp(int("tr"), -24, 24); this.out.tr = this.tr; }
    if (a.has("mel")) { this.mel = int("mel") ? 1 : 0; this.out.mel = !!this.mel; }
    if (a.has("song")) this.out.song = clamp(int("song"), -1, this.songs.length - 1);
    let syn = false;
    SYN.forEach((k, i) => { if (a.has(k)) { this.syn[i] = clamp(int(k), SYN_LO[i], SYN_HI[i]); syn = true; } });
    if (syn) this.out.syn = this.synP();
    if (a.has("mo")) this.mouthGoal = clamp(+a.get("mo"), 0, 30);
    if (a.has("an")) this.animPlay(int("an"));
    this.webMs = this.now;
    return json(this.status());
  }
  singArg(a) {
    if (!a.has("h")) return;
    this.notes = a.get("h").split(",").map(Number).filter((n) => n > 0 && n < 128).slice(0, 4);
    this.singMs = this.now;
  }
  status() {
    const { sim } = this, d = sim.d, f = sim.f, R = d.xmat, s = d.sensordata, r2 = (x) => Math.round(x * 1000) / 1000;
    const p = IDS.map((_, i) => SIMJ[i] < 0 ? Math.round(512 + this.mouthDeg / 0.2933)
      : Math.round(512 + DIR[i] * sim.encQ(f, d, SIMJ[i]) / UNIT));
    const ld = IDS.map((_, i) => SIMJ[i] < 0 ? 0 : Math.round(Math.min(1023, Math.abs(d.qfrc_applied[f.dadr[SIMJ[i]]]) / sim.cfg.stall * 1023)));
    const st = {
      mode: this.modeName(), g: [r2(-R[15]), r2(-R[16]), r2(-R[17])], w: [0, 1, 2].map((i) => r2(s[f.gyro + i])),
      bus: 2400, imu_err: 0, ...this.set, mo: Math.round(this.mouthGoal), mok: 1, mcl: 0, ll: 0, nl: 1, pad: 0, padb: 0, pair: 0, warn: "",
      song: this.songNow, mel: this.mel, tr: this.tr, sp: this.sp, up: Math.floor(this.now), rr: 1, vl: 12,
      id: IDS, p, ld, on: IDS.map(() => (this.mode === "limp" ? 0 : 1)), v: IDS.map(() => 121), t: IDS.map(() => 38),
    };
    SYN.forEach((k, i) => { st[k] = this.syn[i]; });
    return st;
  }
  modeName() {
    if (this.mode === "walk") return this.sim.task === this.pair[1] ? "get-up" : "walk";
    if (this.mode === "sit") return this.sim.sitT < this.sim.cfg.sit.segs.reduce((a, b) => a + b) ? "glide" : "sit";
    if (this.mode === "hold" && this.glide) return "glide";
    return this.mode;
  }

  // ---------- modes ----------
  setMode(m) {
    const sim = this.sim, enc = () => Array.from({ length: 14 }, (_, j) => sim.encQ(sim.f, sim.d, j));
    if (m === "skate") return;   // ponytail: no skate model in the web assets
    sim.standUp();
    if (m === "walk") { sim.setTask(sim.fallen() ? this.pair[1] : this.pair[0]); sim.qprev = null; }
    else sim.setTask(this.pair[1]);   // limp / hold / sit: the get-up net's model (every contact, the sit cradle)
    if (m === "sit") sim.sit();
    this.glide = m === "hold" ? { from: enc(), t: 0 } : null;
    this.mode = m;
  }
  reset() { this.mode = "walk"; this.glide = null; this.anim = -1; }

  animPlay(i) { if (i < 0 || i >= ANIMS.length) return; this.anim = i; this.animT0 = this.now; this.out.say = i; }
  animSample() {
    if (this.anim < 0) return null;
    const a = ANIMS[this.anim], t = this.now - this.animT0;
    if (t >= a[a.length - 1][0]) { this.anim = -1; return null; }
    let i = 1; while (i < a.length - 1 && t > a[i][0]) i++;
    const p = a[i - 1], q = a[i];
    let u = clamp((t - p[0]) / (q[0] - p[0]), 0, 1); u = u * u * (3 - 2 * u);
    return p.slice(1).map((x, k) => x + (q[k + 1] - x) * u);   // pitch, yaw, roll, mouth, z, roll, pitch
  }

  // One 50 Hz tick, before sim.step: the loop's head / body / twist filters, the singing head, the beak, the voice.
  // Returns sim.step's arguments: [cmd, pose, override] (override: a target pose or "limp").
  tick() {
    const { sim } = this, cfg = sim.cfg;
    this.now += TICK;
    if (this.act) {
      const m = { o: "limp", s: "hold", k: "sit", w: "walk", K: "skate" }[this.act];
      this.act = null;
      if (m) this.setMode(m);
    }
    // ponytail: 1.5 s, not the firmware's 0.5: here the page shares the sim's thread, and a busy phone (or software WebGL)
    // stretches its 100 ms polls; letting go of the stick still sends a fresh request
    const live = this.now - this.webMs < 1.5;
    const tgt = [live ? this.headIn[0] : 0, live ? this.headIn[1] : 0, 0], btgt = [0, 0, 0];
    if (this.anim >= 0 && live && Math.abs(this.headIn[0]) + Math.abs(this.headIn[1]) > 0.1) this.anim = -1;
    this.mouthOpen = 0;
    const an = this.animSample();
    if (an) { tgt[0] = an[0]; tgt[1] = an[1]; tgt[2] = an[2]; this.mouthOpen = an[3]; }
    // singing: every new note pops the beak and nudges the head (high notes look up); eases back
    const keys = this.now - this.singMs < 0.6 ? this.notes : [], nn = keys.length ? keys : this.songTop ? [this.songTop] : [];
    for (const n of nn) {
      if (this.prevNotes.includes(n)) continue;
      const rnd = () => Math.random() * 2 - 1;
      this.mbump = 0.5;
      this.sh = [clamp(-(n - 66) / 12 * 0.12, -0.2, 0.2) + 0.03 * rnd(), 0.08 * rnd(), 0.15 * rnd()];
    }
    this.prevNotes = nn;
    if (nn.length) this.mouthOpen = Math.max(this.mouthOpen, Math.min(1, 0.35 + 0.25 * clamp((Math.max(...nn) - 60) / 24, 0, 1) + this.mbump));
    this.mbump *= 0.8;
    for (let k = 0; k < 3; k++) { tgt[k] += this.sh[k]; this.sh[k] *= 0.9; }
    const sum = (v) => Math.abs(v[0]) + Math.abs(v[1]) + Math.abs(v[2]);
    const still = sum(this.cmdF) < 0.03 && (!live || sum(this.cmd) < 0.01);
    if (still && an) {
      const G = 1.4;   // BODY_GAIN
      btgt[0] = clamp(an[4] * G * 1e-3, -0.0344, 0.0137);
      btgt[1] = clamp(an[5] * G, -12, 12) * Math.PI / 180; btgt[2] = clamp(an[6] * G, -12, 12) * Math.PI / 180;
    }
    for (let k = 0; k < 3; k++) {
      this.headF[k] += (tgt[k] - this.headF[k]) * 0.3;
      this.bodyF[k] += (btgt[k] - this.bodyF[k]) * 0.2;
      this.cmdF[k] += ((live ? this.cmd[k] : 0) - this.cmdF[k]) * 0.065;
    }
    // the beak: an animation's / singing opening above the slider's rest, ~5 rad/s servo; the voice follows it
    const goal = this.mouthOpen > 0.005 ? this.mouthGoal + this.mouthOpen * (30 - this.mouthGoal) : this.mouthGoal;
    this.mouthDeg += clamp(goal - this.mouthDeg, -5.7, 5.7);
    const singing = this.now - this.singMs < 0.3 && keys.length;
    if (this.voice) {
      this.voice.postMessage({ m: singing ? 0 : clamp(this.mouthDeg / 30, 0, 1), voice: this.anim, vol: this.set.vol / 100, notes: keys, ...this.out });
      this.out = {};
    }

    const hf = this.headF, roll = clamp(hf[1] * 0.3 + hf[2], -1, 1);
    if (this.mode === "limp") return [[0, 0, 0], [], "limp"];
    if (this.mode === "hold") {
      const home = sim.f.home, g = this.glide;
      let t = home.slice();
      if (g) { g.t++; t = g.from.map((x, j) => x + (home[j] - x) * Math.min(1, g.t / 150)); if (g.t >= 150) this.glide = null; }
      else [hf[0], hf[1], roll].forEach((x, k) => { t[HEAD[k]] += 0.6 * x; });   // the head servos straight from the stick, +-0.6 rad
      return [[0, 0, 0], [], t];
    }
    if (this.mode === "sit") return [[0, 0, 0], [], null];
    if (!sim.sitting) sim.autoSwitch(this.pair);
    const H = cfg.head_range, s = this.set;
    const cmd = [clamp(this.cmdF[0], -s.bk / 100, 0.4), this.cmdF[1], clamp(this.cmdF[2], -1, 1) * s.tm / 100];
    const body = cfg.policies[sim.task].body;
    const pose = [s.nt * Math.PI / 180, clamp(hf[0] * 1.1, ...H[1]), clamp(hf[1] * 1.4, ...H[2]), clamp(roll * 0.31, -0.31, 0.31),
      0, 0, body ? this.bodyF[0] : 0, body ? this.bodyF[1] : 0, body ? this.bodyF[2] : 0, 0];
    return [cmd, pose, null];
  }
}
