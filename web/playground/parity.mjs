// Parity of the browser loop (sim.js on MuJoCo WASM + onnxruntime-web) with train/src/xl_duck_md/play.py.
//   cd train && .venv/bin/python -m xl_duck_md.export_web --parity     # assets + parity_ref.json (play.py run)
//   cd web/playground && node parity.mjs [secs]                        # compare; then play.py --check-style scores
// Compares per task, from play.py's start state over parity_ref's 4 s: (1) policy only: ONNX on play.py's obs vs its
// torch actions; (2) physics only: play.py's actions replayed through sim.js; (3) closed loop: sim.js on its own.
import fs from "node:fs";
import loadMujoco from "@mujoco/mujoco";
import * as ort from "onnxruntime-web";
import { Sim } from "./sim.js";

const asset = (f) => fs.readFileSync(new URL(`./assets/${f}`, import.meta.url));
const cfg = JSON.parse(asset("playground.json")), ref = JSON.parse(asset("parity_ref.json"));
ort.env.wasm.numThreads = 1;
const mj = await loadMujoco();
const sessions = {};
for (const [t, p] of Object.entries(cfg.policies)) sessions[t] = await ort.InferenceSession.create(asset(p.file));
const mjb = Object.fromEntries(Object.entries(cfg.models).map(([f, m]) => [f, new Uint8Array(asset(m.file))]));
const sim = new Sim(mj, ort, cfg, mjb, sessions);
const maxAbs = (a, b) => a.reduce((m, x, i) => Math.max(m, Math.abs(x - b[i])), 0);
const f3 = (x) => x.toExponential(1);

for (const [task, r] of Object.entries(ref)) {
  sim.setTask(task);
  let pol = 0;
  for (const s of r.steps) pol = Math.max(pol, maxAbs(await sim.policy(Float32Array.from(s.obs)), s.act));
  console.log(`${task}: policy only (ONNX vs torch on play.py's ${r.steps.length} obs): max |d action| ${f3(pol)}`);
  for (const mode of ["physics only (play.py's actions replayed)", "closed loop"]) {
    sim.reset(r.start);
    let k = 0, obs0 = 0;
    const real = sim.policy.bind(sim);
    if (mode.startsWith("physics")) sim.policy = async () => r.steps[k].act;
    const rows = [];
    for (; k < r.steps.length; k++) {
      if (k === 0) obs0 = maxAbs(sim.obs(r.cmd), r.steps[0].obs);
      await sim.step(r.cmd);
      const t = (k + 1) * cfg.dt * cfg.decimation, q = sim.d.qpos, rq = r.steps[k].qpos;
      if ([0, 24, 49, 99, 199].includes(k) || k === r.steps.length - 1) {
        const joints = Math.max(...sim.f.qadr.map((a) => Math.abs(q[a] - rq[a])));
        rows.push(`t ${t.toFixed(2)} s: trunk |dpos| ${f3(Math.hypot(q[0] - rq[0], q[1] - rq[1], q[2] - rq[2]))} m, ` +
          `max |d joint| ${f3(joints)} rad, max |d action| ${f3(maxAbs(sim.last, r.steps[k].act))}, ` +
          `trunk js (${q[0].toFixed(3)}, ${q[1].toFixed(3)}, ${q[2].toFixed(3)}) py (${rq[0].toFixed(3)}, ${rq[1].toFixed(3)}, ${rq[2].toFixed(3)})`);
      }
    }
    sim.policy = real;
    console.log(`${task}: ${mode} from ${r.start}, cmd ${r.cmd}; first obs max |d| ${f3(obs0)}\n  ${rows.join("\n  ")}`);
  }
}

// play.py check(), same scenarios and scoring
const secs = +(process.argv[2] ?? 8), n = Math.round(secs / (cfg.dt * cfg.decimation));
const deg = (x) => x * 180 / Math.PI;
for (const task of Object.keys(cfg.policies)) {
  sim.setTask(task);
  if (task === "walk" || task === "velstand") {
    for (const [name, c] of [["walk 0.2 m/s", [0.2, 0, 0]], ["turn 0.5 rad/s", [0, 0, 0.5]], ["walk+turn", [0.15, 0, 0.5]], ["stand", [0, 0, 0]]]) {
      sim.reset("stand");
      const p0 = [sim.d.xpos[3], sim.d.xpos[4]], acts = [];
      let yaw = 0, fell = false, zs = 0;
      for (let i = 0; i < n; i++) {
        await sim.step(c);
        acts.push(Array.from(sim.last));
        yaw += sim.d.sensordata[sim.f.gyro + 2] / n;
        fell ||= sim.fallen();
        zs += sim.trunkZ() / n;
      }
      const v = Math.hypot(sim.d.xpos[3] - p0[0], sim.d.xpos[4] - p0[1]) / secs;
      let jit = 0, cnt = 0;
      for (let i = Math.floor(n / 4) + 1; i < n; i++) for (let j = 0; j < 14; j++) { jit += Math.abs(acts[i][j] - acts[i - 1][j]); cnt++; }
      const sg = (x) => (x >= 0 ? "+" : "") + x.toFixed(2);
      console.log(`${task} ${name.padStart(15)}: ${sg(v)} m/s, yaw rate ${sg(yaw)} rad/s, trunk ${Math.round(100 * zs / cfg.stand_z)}% of stand height, ` +
        `jitter ${deg(jit / cnt).toFixed(1)} deg/step, ${fell ? "FELL" : "no fall"}`);
    }
  }
  if (task === "stand" || task === "velstand") {
    for (const start of ["sit", "back", "front", "side"]) {
      sim.reset(start);
      let up = null;
      for (let i = 0; i < n; i++) {
        await sim.step([0, 0, 0]);
        if (up === null && sim.standing()) up = (i + 1) * cfg.dt * cfg.decimation;
      }
      console.log(`${task} ${("from " + start).padStart(15)}: ${sim.standing() ? "standing" : "DOWN"} at ${secs} s` +
        `${up ? ` (first up at ${up.toFixed(2)} s)` : ""}, tilt ${Math.round(sim.tiltDeg())} deg`);
    }
  }
}
