// The xl_duck_md player loop on MuJoCo WASM, as train/src/xl_duck_md/play.py Robot: 61-D obs (skate: 63, + swizzle clock), ONNX policy at 50 Hz,
// RX-28 model (PD + DC-motor torque-speed clip, goal clamped to the joint range) as qfrc_applied at 200 Hz.
// No DOM: main.js (browser) and parity.mjs (node) run the same code.
// Each task steps the model of its collision family (walk -> walk, stand -> groundcontact, ...); switching task moves
// the state over to that model. backlash: use the <family>_bl twin (gearbox play hinges, encoders read through them).
export class Sim {
  // mj: loaded MuJoCo module; cfg: assets/playground.json; mjb: {family: Uint8Array}; sessions: {task: ort session}
  constructor(mj, ort, cfg, mjb, sessions) {
    Object.assign(this, { mj, ort, cfg, sessions });
    this.fam = {};
    for (const [f, bytes] of Object.entries(mjb)) {
      mj.FS.writeFile(`/${f}.mjb`, bytes);
      const vfs = new mj.MjVFS(), model = mj.MjModel.from_binary_path(`/${f}.mjb`, vfs);
      this.fam[f] = { model, data: new mj.MjData(model), ...cfg.models[f] };
    }
    this.last = new Float32Array(14);
    this.task = Object.keys(sessions)[0];
    this.backlash = false;
    this.fit = false;
  }

  // "real fit" (train/src/xl_duck_md/replay_logs.py, real walk logs 2026-10-29): servos x0.7 stiffness, trunk COM 8 mm
  // forward, 10 ms command delay (the previous target holds for the first 2 physics steps of each tick).
  setFit(on) {
    this.fit = on;
    for (const f of Object.values(this.fam)) f.model.body_ipos[3] += on ? 0.008 : -0.008;   // body 1 = trunk, x
  }

  get famKey() {
    const fam = this.cfg.policies[this.task].family;
    return this.backlash && this.fam[`${fam}_bl`] ? `${fam}_bl` : fam;
  }
  get m() { return this.fam[this.famKey].model; }
  get d() { return this.fam[this.famKey].data; }
  get f() { return this.fam[this.famKey]; }

  // joint j as the encoder reads it: servo joint + backlash hinge (if the model has one)
  encQ(f, d, j) { return d.qpos[f.qadr[j]] + (f.blq && f.blq[j] >= 0 ? d.qpos[f.blq[j]] : 0); }
  encV(f, d, j) { return d.qvel[f.dadr[j]] + (f.bld && f.bld[j] >= 0 ? d.qvel[f.bld[j]] : 0); }

  // Move the state into the model now selected (task / backlash switch): same layout -> copy; else the free joint and
  // each joint as the encoder reads it (the backlash gap closes).
  _carry(from, to) {
    const fd = from.data, td = to.data;
    if (fd === td) return;
    if (fd.qpos.length === td.qpos.length) { td.qpos.set(fd.qpos); td.qvel.set(fd.qvel); td.qacc_warmstart.set(fd.qacc_warmstart); }
    else {
      this.mj.mj_resetData(to.model, td);
      td.qpos.set(fd.qpos.subarray(0, 7)); td.qvel.set(fd.qvel.subarray(0, 6));
      for (let j = 0; j < 14; j++) { td.qpos[to.qadr[j]] = this.encQ(from, fd, j); td.qvel[to.dadr[j]] = this.encV(from, fd, j); }
    }
    td.time = fd.time;
    this.mj.mj_forward(to.model, td);
  }

  // Switch policy; the robot keeps its state (copied into the new task's model) and the last-action input is zeroed.
  setTask(task) {
    const from = this.f;
    this.task = task;
    this._carry(from, this.f);
    this.last = new Float32Array(14);
  }

  setBacklash(on) {
    const from = this.f;
    this.backlash = on;
    this._carry(from, this.f);
  }

  // play.py Robot.reset: start state precomputed there (pose, placed 2 mm above the floor), zero velocities.
  reset(start) {
    const { mj, m, d } = this;
    mj.mj_resetData(m, d);
    d.qpos.set(this.f.starts[start]);
    mj.mj_forward(m, d);
    this.last = new Float32Array(14);
    this.prevTarget = null;
    this.sitT = null;
    this.tick = 0;   // policy steps since reset: the skate swizzle clock
    this.hbuf = null;   // estimator history: backfilled on the next step
    this.qprev = null;  // finite-difference joint speed: 0 on the first step
  }

  // [gyro 3, gravity in trunk 3, q - home 14, qd 14, last action 14, cmd 3, head pose cmd 4, body pose cmd 6]
  obs(cmd, pose = []) {
    const hz = this.cfg.policies[this.task].clock;   // skate: + [sin, cos] swizzle clock (obs 61-62)
    const { d, f } = this, o = new Float32Array(hz ? 63 : 61), s = d.sensordata, R = d.xmat, q = d.qpos, v = d.qvel;
    for (let i = 0; i < 3; i++) { o[i] = s[f.gyro + i]; o[3 + i] = -R[9 + 6 + i]; o[48 + i] = cmd[i]; }
    // joint speed as the firmware: encoder position change over the last policy step, 0 on the first step (play.py)
    const qn = Array.from({ length: 14 }, (_, j) => this.encQ(f, d, j)), dtp = this.cfg.dt * this.cfg.decimation;
    for (let j = 0; j < 14; j++) {
      o[6 + j] = qn[j] - f.home[j]; o[20 + j] = this.qprev ? (qn[j] - this.qprev[j]) / dtp : 0; o[34 + j] = this.last[j];
    }
    this.qprev = qn;
    o.set(pose, 51);
    if (hz) { const ph = 2 * Math.PI * hz * this.tick * this.cfg.dt * this.cfg.decimation; o[61] = Math.sin(ph); o[62] = Math.cos(ph); }
    this.tick++;
    return o;
  }

  async policy(obs) {
    const H = this.cfg.policies[this.task].hist;   // estimator nets (MICRODUCK_CENET): the last H obs, oldest first
    if (H) {
      if (!this.hbuf || this.hbufTask !== this.task) { this.hbuf = Array(H).fill(obs); this.hbufTask = this.task; }  // backfill, as mjlab
      else { this.hbuf.shift(); this.hbuf.push(obs); }
      const x = new Float32Array(H * obs.length);
      this.hbuf.forEach((o, i) => x.set(o, i * obs.length));
      obs = x;
    }
    const out = await this.sessions[this.task].run({ obs: new this.ort.Tensor("float32", obs, [1, obs.length]) });
    return out.action.data;
  }

  // The firmware's Sit: from the last target, glide to stance, hold, squat, then down onto the battery cradle
  // (cfg.sit.segs ticks each), then hold there, no policy, until standUp(). Run it on a stand-family model: the walk one has no
  // cradle collision.
  sit() { this.sitFrom = this.prevTarget ?? Array.from({ length: 14 }, (_, j) => this.encQ(this.f, this.d, j)); this.sitT = 0; }
  standUp() { this.sitT = null; this.last = new Float32Array(14); }
  get sitting() { return this.sitT != null; }

  // One 50 Hz tick. cmd: [vx, vy, wz] (the stand task gets zeros, as play.py); pose: head 4 + body 6 commands.
  // override (duck.js, the firmware's non-policy modes): a 14-joint target held with the servo model, or "limp" (no torque).
  async step(cmd, pose, override = null) {
    const { mj, m, d, f, cfg } = this;
    let target;
    if (override === "limp") {
      d.qfrc_applied.fill(0);
      for (let s = 0; s < cfg.decimation; s++) mj.mj_step(m, d);
      this.prevTarget = null;
      return;
    }
    if (override) target = override;
    else if (this.sitting) {
      const K = [this.sitFrom, f.home, f.home, cfg.sit.squat, cfg.sit.cradle], S = cfg.sit.segs;
      let s = 0, t = Math.min(++this.sitT, S.reduce((x, y) => x + y));
      while (s < 3 && t > S[s]) t -= S[s++];
      target = K[s].map((x, j) => x + (K[s + 1][j] - x) * t / S[s]);   // not the nets' goal clamp: the sit goes past it
    } else {
      this.last = Float32Array.from(await this.policy(this.obs(this.task.startsWith("stand") ? [0, 0, 0] : cmd, pose)));
      target = f.home.map((h, j) => Math.min(f.goal_hi[j], Math.max(f.goal_lo[j], h + this.last[j])));
    }
    // the policy's own servo model if it has one (export_web --add under MICRODUCK_SERVO_FIT: per joint kp / kd, dead band, 12 V)
    const sv = cfg.policies[this.task].servo, fx = this.fit ? 0.7 : 1, db = sv ? sv.deadband : 0;
    const { stall, v0 } = sv || cfg, prev = this.prevTarget || target;
    const KP = sv ? sv.kp.map((k) => k * fx) : Array(14).fill(cfg.kp * fx), KD = sv ? sv.kd : Array(14).fill(cfg.kd);
    this.prevTarget = target;
    for (let s = 0; s < cfg.decimation; s++) {
      const tgt = this.fit && s < 2 ? prev : target;
      const q = d.qpos, v = d.qvel, fa = d.qfrc_applied;
      fa.fill(0);
      for (let j = 0; j < 14; j++) {
        const qd = this.encV(f, d, j);
        const e = tgt[j] - this.encQ(f, d, j);
        let tau = KP[j] * (Math.abs(e) <= db ? 0 : e) - KD[j] * qd;
        tau = Math.min(stall * (1 - qd / v0), Math.max(stall * (-1 - qd / v0), tau));
        fa[f.dadr[j]] = Math.min(stall, Math.max(-stall, tau));
      }
      mj.mj_step(m, d);
    }
  }

  // Velocity kick on the trunk, robot frame (forward, left), m/s: play.py's d-pad shove.
  shove(fwd, left) {
    const R = this.d.xmat, v = this.d.qvel, x = R[9], y = R[12], n = Math.max(1e-6, Math.hypot(x, y));
    v[0] += fwd * x / n - left * y / n;
    v[1] += fwd * y / n + left * x / n;
  }

  tiltDeg() { return Math.acos(Math.max(-1, Math.min(1, this.d.xmat[9 + 8]))) * 180 / Math.PI; }
  trunkZ() { return this.d.xpos[5]; }
  standing() { return this.tiltDeg() < 20 && this.trunkZ() > 0.8 * this.cfg.stand_z; }
  fallen() { return this.tiltDeg() > 45 || this.trunkZ() < 0.6 * this.cfg.stand_z; }

  // Auto (play_mujoco.py --auto): walk while upright, stand once the trunk tilts past 45 deg, walk again within 18 deg.
  // pair: [walk task, stand task]
  autoSwitch([walk, stand] = ["walk", "stand"]) {
    const t = this.tiltDeg();
    if (this.task === walk && t > 45) this.setTask(stand);
    else if (this.task === stand && t < 18) this.setTask(walk);
  }
}
