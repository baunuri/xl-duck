// duck.js + sim.js without a browser: the requests the phone page would send, checked against what the duck does.
// Usage: node duck_check.mjs
import fs from "node:fs";
import assert from "node:assert";
import loadMujoco from "@mujoco/mujoco";
import * as ort from "onnxruntime-web";
import { Sim } from "./sim.js";
import { Duck } from "./duck.js";

const A = (f) => fs.readFileSync(new URL(`./assets/${f}`, import.meta.url)), cfg = JSON.parse(A("playground.json"));
const PAIR = ["walk_robot", "stand_robot"];
ort.env.wasm.numThreads = 1;
const mj = await loadMujoco(), sessions = {};
for (const t of PAIR) sessions[t] = await ort.InferenceSession.create(A(cfg.policies[t].file));
const fams = [...new Set(PAIR.map((t) => cfg.policies[t].family))];
const sim = new Sim(mj, ort, cfg, Object.fromEntries(fams.map((f) => [f, new Uint8Array(A(cfg.models[f].file))])), sessions);
const duck = new Duck(sim, PAIR, JSON.parse(A("songs.json")));
sim.setTask(PAIR[0]); sim.reset("stand");

let st = await (await duck.handle("/c")).json();
const vm = st.vm / 100;   // the page: vx = stick * Stick top speed
const run = async (secs, q = "") => {   // the page polls every 100 ms
  for (let i = 0; i < secs * 50; i++) {
    if (i % 5 === 0) st = await (await duck.handle(`/c?${q}`)).json();
    q = q.replace(/&?(a|an)=[^&]*/g, "");   // one-shot args
    await sim.step(...duck.tick());
  }
};
const xy = () => [sim.d.xpos[3], sim.d.xpos[4]];

await run(2);
let p0 = xy();
await run(5, `vx=${vm.toFixed(2)}`);
const walked = Math.hypot(xy()[0] - p0[0], xy()[1] - p0[1]);
console.log(`walk: ${walked.toFixed(2)} m in 5 s at full stick (${vm} m/s)`);
assert(walked > 0.5 && st.mode === "walk");

await run(1, "an=0");
assert(duck.anim === 0 || st.mode === "walk");
await run(2, "a=k");
await run(6);
console.log(`sit: ${st.mode}, trunk ${sim.trunkZ().toFixed(3)} m`);
assert.equal(st.mode, "sit");

await run(5, "a=w");
console.log(`walk from sit: ${st.mode}, tilt ${sim.tiltDeg().toFixed(0)}°`);
assert(st.mode === "walk" && sim.tiltDeg() < 20);

await run(4, "a=s");
await run(1, "hp=1.00");
const nod = sim.encQ(sim.f, sim.d, 6) - sim.f.home[6];
console.log(`stance: ${st.mode}, head stick down -> head pitch ${nod.toFixed(2)} rad`);
assert(st.mode === "hold" && nod > 0.4);

await run(2, "a=o");
assert.equal(st.mode, "limp");
await run(5, "a=w");
console.log(`limp -> walk: ${st.mode}, tilt ${sim.tiltDeg().toFixed(0)}°`);

st = await (await duck.handle("/c?song=22")).json();
assert.equal(duck.out.song, 22);
assert.equal((await (await duck.handle("/songs")).json()).length, 42);
console.log("ok");
