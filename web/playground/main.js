// Browser shell for sim.js: boot MuJoCo + onnxruntime, draw the robot with three.js (MuJoCo's Z-up frame used
// directly, as the A1 playground), sticks / keys / gamepad -> twist + head command, sliders -> head / body pose,
// shove pad, pace 50 Hz real time.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import loadMujoco from "./node_modules/@mujoco/mujoco/mujoco.js";
import * as ort from "./node_modules/onnxruntime-web/dist/ort.wasm.min.mjs";
import { Sim } from "./sim.js";
import { Duck } from "./duck.js";

const $ = (id) => document.getElementById(id);
const fail = (e) => { $("pol").textContent = "ERROR"; $("err").textContent = String(e?.stack || e); throw e; };
addEventListener("error", (e) => fail(e.error ?? e.message));

// ---------- boot ----------
ort.env.wasm.wasmPaths = new URL("./node_modules/onnxruntime-web/dist/", location.href).href;
ort.env.wasm.numThreads = 1;   // no COOP/COEP needed (single-threaded MuJoCo build too)
const get = (f) => fetch(`./assets/${f}`, { cache: "no-cache" });
const cfg = await get("playground.json").then((r) => r.json()).catch(fail);
const [mj, vis, visBin, mjb, sessions] = await Promise.all([
  loadMujoco(),
  get("robot_vis.json").then((r) => r.json()),
  get("robot_vis.bin").then((r) => r.arrayBuffer()),
  Promise.all(Object.entries(cfg.models).map(async ([f, m]) => [f, new Uint8Array(await (await get(m.file)).arrayBuffer())])).then(Object.fromEntries),
  Promise.all(Object.entries(cfg.policies).map(async ([t, p]) =>
    [t, await ort.InferenceSession.create(await (await get(p.file)).arrayBuffer(), { executionProviders: ["wasm"] })])).then(Object.fromEntries),
]).catch(fail);
const sim = (window.sim = new Sim(mj, ort, cfg, mjb, sessions));   // window.sim: console poking

// ---------- menus ----------
const AUTOS = Object.fromEntries([["auto", "walk", "stand"], ["auto_small", "walk_small", "stand_small"], ["auto_robot", "walk_robot", "stand_robot"],
  ["auto_bl_tw3", "walk_bl_tw3", "stand_small"], ["auto_bl_tw5", "walk_bl_tw5", "stand_small"],
  ["auto_tw5_26k", "walk_tw5_26k", "stand_small"]]
  .filter(([, w, s]) => sessions[w] && sessions[s]).map(([a, w, s]) => [a, [w, s]]));
const AUTO = "auto" in AUTOS;
for (const [a, [w, s]] of Object.entries(AUTOS)) $("policy").add(new Option(`${a.replace("_", " ")} (${w} / ${s})`, a));
for (const [t, p] of Object.entries(cfg.policies)) $("policy").add(new Option(p.iteration == null ? t : `${t} · it ${p.iteration}`, t));
for (const s of cfg.starts) $("start").add(new Option(s, s));
const Q = new URLSearchParams(location.search);
const asked = Q.get("policy");   // a stale link may name a policy no longer exported: fall back to the default
$("policy").value = asked in cfg.policies || asked in AUTOS ? asked
  : "auto_robot" in AUTOS ? "auto_robot" : AUTO ? "auto" : Object.keys(cfg.policies)[0];
$("start").value = Q.get("start") ?? "stand";
let resetReq = true, shoveReq = null, sitReq = false;
const mode = () => $("policy").value;
const sitBtn = () => { $("sitBtn").hidden = !AUTOS[mode()]; $("sitBtn").textContent = sim.sitting ? "stand up" : "sit"; };
$("sitBtn").addEventListener("click", (e) => { sitReq = true; e.target.blur(); });
$("policy").addEventListener("change", (e) => {
  e.target.blur();
  sim.standUp();
  if (!AUTOS[mode()]) sim.setTask(mode());
  history.replaceState(null, "", `?policy=${mode()}`);
});
$("start").addEventListener("change", (e) => { e.target.blur(); resetReq = true; });
$("resetBtn").addEventListener("click", () => { resetReq = true; });
$("blBtn").hidden = !Object.keys(cfg.models).some((f) => f.endsWith("_bl"));
$("blBtn").addEventListener("click", (e) => {
  sim.setBacklash(!sim.backlash);
  e.target.textContent = `backlash ${sim.backlash ? "on" : "off"}`;
  e.target.setAttribute("aria-pressed", sim.backlash);
  e.target.blur();
});
$("fitBtn").addEventListener("click", (e) => {
  sim.setFit(!sim.fit);
  e.target.textContent = `real fit ${sim.fit ? "on" : "off"}`;
  e.target.setAttribute("aria-pressed", sim.fit);
  e.target.blur();
});
const pushV = () => { $("pushV").textContent = `${(+$("push").value).toFixed(1)} m/s`; };
$("push").addEventListener("input", pushV); pushV();
for (const b of document.querySelectorAll("#shove button")) b.addEventListener("click", () => { shoveReq = b.dataset.d.split(",").map(Number); });

// ---------- head / body pose: sliders hold an offset (rad / m), the head stick adds to head pitch / yaw ----------
const HEAD = ["neck", "hpitch", "hyaw", "hroll"], BODY = ["bz", "broll", "bpitch"], DEG = 180 / Math.PI;
const slider = (id, lo, hi) => Object.assign($(id), { min: lo, max: hi, value: Math.min(hi, Math.max(lo, 0)) });
HEAD.forEach((id, i) => slider(id, ...cfg.head_range[i]));
const showPose = () => {
  for (const id of [...HEAD, "broll", "bpitch"]) $(id).nextElementSibling.textContent = `${(+$(id).value * DEG).toFixed(0)}°`;
  $("bz").nextElementSibling.textContent = `${(+$("bz").value * 100).toFixed(1)} cm`;
};
let bodyFor = null;   // the policy the body sliders are set up for: only stand-family / velstand policies learned them
function bodySliders() {
  if (bodyFor === sim.task) return;
  bodyFor = sim.task;
  const b = cfg.policies[sim.task].body;
  slider("bz", ...(b ? b.z : [0, 0]));
  for (const id of ["broll", "bpitch"]) slider(id, b ? -b.angle : 0, b ? b.angle : 0);
  for (const id of BODY) { $(id).disabled = !b; $(id).previousElementSibling.classList.toggle("off", !b); }
  $("poseNote").textContent = b ? "body: standing only" : `${sim.task}: no body control`;
  showPose();
}
for (const id of [...HEAD, ...BODY]) $(id).addEventListener("input", showPose);
$("poseZero").addEventListener("click", () => { for (const id of [...HEAD, ...BODY]) $(id).value = 0; showPose(); });
$("poseBtn").addEventListener("click", (e) => {
  const open = $("pose").classList.toggle("open");
  e.target.setAttribute("aria-expanded", open);
});

// ---------- sticks: drive = vx (up) / wz (left), head = head pitch (down) / yaw (left) ----------
const sticks = {};
for (const id of ["driveStick", "headStick"]) {
  const el = $(id), knob = el.querySelector(".knob"), s = (sticks[id] = { x: 0, y: 0 });
  const move = (e) => {
    const r = el.getBoundingClientRect(), R = r.width / 2;
    let x = (e.clientX - r.left - R) / R, y = (e.clientY - r.top - R) / R;
    const n = Math.hypot(x, y);
    if (n > 1) { x /= n; y /= n; }
    s.x = x; s.y = y;
    knob.style.transform = `translate(${x * R * 0.7}px, ${y * R * 0.7}px)`;
  };
  el.addEventListener("pointerdown", (e) => { el.setPointerCapture(e.pointerId); move(e); });
  el.addEventListener("pointermove", (e) => { if (el.hasPointerCapture(e.pointerId)) move(e); });
  const release = () => { s.x = s.y = 0; knob.style.transform = ""; };
  el.addEventListener("pointerup", release);
  el.addEventListener("pointercancel", release);
}
const keys = new Set();
addEventListener("keydown", (e) => {
  if (appFrame) return toApp(e);
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  keys.add(e.code);
  const arrows = { ArrowUp: [1, 0], ArrowDown: [-1, 0], ArrowLeft: [0, 1], ArrowRight: [0, -1] };
  if (arrows[e.code] && !e.repeat) shoveReq = arrows[e.code];
  if (e.code === "Backspace") resetReq = true;
  if (e.code.startsWith("Arrow") || e.code === "Backspace") e.preventDefault();
});
addEventListener("keyup", (e) => (appFrame ? toApp(e) : keys.delete(e.code)));
addEventListener("blur", () => keys.clear());
let padPrev = [];
function command() {
  const k = (c) => (keys.has(c) ? 1 : 0), dz = (v) => (Math.abs(v) < 0.1 ? 0 : v);
  let fwd = k("KeyW") - k("KeyS") - dz(sticks.driveStick.y), side = k("KeyA") - k("KeyD");
  let yaw = k("KeyQ") - k("KeyE") - dz(sticks.driveStick.x);
  let nod = k("KeyK") - k("KeyI") + dz(sticks.headStick.y), look = k("KeyJ") - k("KeyL") - dz(sticks.headStick.x);
  const pad = [...(navigator.getGamepads?.() ?? [])].find((p) => p && p.mapping === "standard");
  if (pad) {
    fwd ||= -dz(pad.axes[1]); yaw ||= -dz(pad.axes[0]); nod ||= dz(pad.axes[3]); look ||= -dz(pad.axes[2]);
    const b = (i) => pad.buttons[i]?.pressed, edge = (i) => b(i) && !padPrev[i];
    if (edge(1) || edge(9)) resetReq = true;
    for (const [i, d] of [[12, [1, 0]], [13, [-1, 0]], [14, [0, 1]], [15, [0, -1]]]) if (edge(i)) shoveReq = d;
    padPrev = pad.buttons.map((x) => x.pressed);
  }
  const c = (v) => Math.max(-1, Math.min(1, v)), M = cfg.cmd_max, { vx, wz = 0 } = cfg.policies[sim.task];
  if (vx) return { twist: [c(fwd) * (fwd > 0 ? vx[1] : -vx[0]), 0, c(yaw) * wz], nod: 0, look: 0 };   // skate: fwd / back / stop, turn
  return { twist: [c(fwd) * M.vx, c(side) * M.vy, c(yaw) * M.wz], nod: c(nod), look: c(look) };
}
// [neck, head pitch, head yaw, head roll, body x, y, z, roll, pitch, yaw]; the stick spans the whole trained range
function pose({ nod, look }) {
  const H = cfg.head_range, v = (id) => +$(id).value, clip = (x, [lo, hi]) => Math.min(hi, Math.max(lo, x));
  const p = [v("neck"), clip(v("hpitch") + nod * H[1][1], H[1]), clip(v("hyaw") + look * H[2][1], H[2]), v("hroll"),
             0, 0, v("bz"), v("broll"), v("bpitch"), 0];
  if (cfg.policies[sim.task].vx) return p.map(() => 0);   // skate: trained with the pose commands zeroed
  return cfg.policies[sim.task].body ? p : p.map((x, i) => (i < 4 ? x : 0));
}

// ---------- scene ----------
const renderer = new THREE.WebGLRenderer({ antialias: devicePixelRatio < 2 });
renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));   // modest resolution on phones
renderer.setSize(innerWidth, innerHeight);
renderer.shadowMap.enabled = true;
document.body.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1d2733);
scene.fog = new THREE.Fog(0x1d2733, 4, 14);
const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.01, 50);
camera.up.set(0, 0, 1);
camera.position.set(-0.55, -0.55, 0.35);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.enablePan = false;
controls.minDistance = 0.2; controls.maxDistance = 4;
controls.target.set(0, 0, 0.12);
scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x30302a, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.position.set(1, -0.7, 2);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
Object.assign(sun.shadow.camera, { left: -0.6, right: 0.6, top: 0.6, bottom: -0.6, near: 0.1, far: 5 });
scene.add(sun, sun.target);
addEventListener("resize", () => {
  if (appFrame) { layoutKey = ""; return layout(); }
  camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
const checker = new THREE.DataTexture(new Uint8Array([0x6b, 0x7c, 0x91, 255, 0x3a, 0x4a, 0x5c, 255, 0x3a, 0x4a, 0x5c, 255, 0x6b, 0x7c, 0x91, 255]), 2, 2);
checker.magFilter = THREE.NearestFilter; checker.wrapS = checker.wrapT = THREE.RepeatWrapping;
checker.repeat.set(300, 300); checker.colorSpace = THREE.SRGBColorSpace; checker.needsUpdate = true;   // 10 cm squares
const floor = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new THREE.MeshStandardMaterial({ map: checker, roughness: 0.95 }));
floor.receiveShadow = true;
scene.add(floor);

// Robot: visual meshes (robot_vis, every model) plus each model's own visible non-floor geoms (the foot soles; the
// skate's sole, hubs and tires), per body. Groups "<family>|<body>" show only on that family's models.
const bodies = new Map();   // body name or "<family>|<body>" -> Group
const group = (name) => {
  if (!bodies.has(name)) { const g = new THREE.Group(); g.matrixAutoUpdate = false; scene.add(g); bodies.set(name, g); }
  return bodies.get(name);
};
const addMesh = (body, pos, quat, rgba, verts, faces) => {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
  geo.setIndex(new THREE.BufferAttribute(faces, 1));
  geo.computeVertexNormals();
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: new THREE.Color(rgba[0], rgba[1], rgba[2]), roughness: 0.55, metalness: 0.1 }));
  mesh.position.set(...pos);
  mesh.quaternion.set(quat[1], quat[2], quat[3], quat[0]);   // MuJoCo wxyz -> three xyzw
  mesh.castShadow = mesh.receiveShadow = true;
  group(body).add(mesh);
};
for (const v of vis.geoms)
  addMesh(v.body, v.pos, v.quat, v.rgba, new Float32Array(visBin, v.vert_offset, 3 * v.nvert), new Uint32Array(visBin, v.face_offset, 3 * v.nface));
for (const fam of Object.keys(cfg.models).filter((f) => !f.endsWith("_bl"))) {
  const m = sim.fam[fam].model, BODY = mj.mjtObj.mjOBJ_BODY.value;
  for (let g = 0; g < m.ngeom; g++) {
    if (m.geom_group[g] === 3 || m.geom_bodyid[g] === 0 || m.geom_type[g] !== 7) continue;   // ponytail: meshes only (all there are)
    const i = m.geom_dataid[g], va = m.mesh_vertadr[i], fa = m.mesh_faceadr[i];
    addMesh(`${fam}|${mj.mj_id2name(m, BODY, m.geom_bodyid[g])}`, m.geom_pos.slice(3 * g, 3 * g + 3), m.geom_quat.slice(4 * g, 4 * g + 4),
      m.geom_rgba.slice(4 * g, 4 * g + 4), Float32Array.from(m.mesh_vert.slice(3 * va, 3 * (va + m.mesh_vertnum[i]))),
      Uint32Array.from(m.mesh_face.slice(3 * fa, 3 * (fa + m.mesh_facenum[i]))));
  }
}
const ids = Object.fromEntries(Object.keys(cfg.models).map((f) => {
  const m = sim.fam[f].model, BODY = mj.mjtObj.mjOBJ_BODY.value, base = f.replace(/_bl$/, "");
  return [f, [...bodies].map(([key, grp]) => {
    const [fam, name] = key.includes("|") ? key.split("|") : [base, key];
    return [fam === base ? mj.mj_name2id(m, BODY, name) : -1, grp];
  }).filter(([b]) => b >= 0)];
}));
const followPrev = new THREE.Vector3(), jawRot = new THREE.Matrix4(), BEAK_SIGN = 1;
function draw() {
  if (appFrame && !layout()) return;
  const d = sim.d, p = d.xpos, R = d.xmat;
  for (const grp of bodies.values()) grp.visible = false;
  for (const [b, grp] of ids[sim.famKey]) {
    grp.visible = true;
    const i = 3 * b, r = 9 * b;
    grp.matrix.set(R[r], R[r + 1], R[r + 2], p[i], R[r + 3], R[r + 4], R[r + 5], p[i + 1], R[r + 6], R[r + 7], R[r + 8], p[i + 2], 0, 0, 0, 1);
  }
  // ponytail: the beak is welded in the exported models ("jaw" body, frame on the hinge): open it in the drawing only
  const jaw = bodies.get("jaw");
  if (duck && jaw) jaw.matrix.multiply(jawRot.makeRotationY(BEAK_SIGN * duck.mouthDeg * Math.PI / 180));
  const trunk = new THREE.Vector3(p[3], p[4], 0.14);   // follow the trunk in the plane, keep the user's orbit
  camera.position.add(trunk.clone().sub(followPrev));
  controls.target.copy(trunk);
  followPrev.copy(trunk);
  sun.position.set(trunk.x + 1, trunk.y - 0.7, 2); sun.target.position.copy(trunk);
  controls.update();
  renderer.render(scene, camera);
}

// ---------- phone app (?app): the firmware's own page (app.html, make_app.py) drives the sim through duck.js ----------
// Desktop: the sim beside the phone. Phone: the page is the app, the 3D duck drawn over its Drive view.
let duck = null, appFrame = null, layoutKey = "";
const PHONE = matchMedia("(max-width: 760px), (pointer: coarse)");
if (Q.has("app")) {
  $("policy").value = "auto_robot" in AUTOS ? "auto_robot" : "auto";
  $("start").value = "stand";
  duck = window.duck = new Duck(sim, AUTOS[$("policy").value], await get("songs.json").then((r) => r.json()));
  window.duckFetch = (u) => duck.handle(u);
  const phone = () => { document.body.classList.toggle("phone", PHONE.matches); layoutKey = ""; };
  PHONE.addEventListener("change", phone); phone();
  document.body.classList.add("app");
  appFrame = Object.assign(document.createElement("iframe"), { id: "app", src: "./app.html", title: "XL-Duck phone app" });
  document.body.append(appFrame);
  // sound: the firmware's voice (voice.js), started by the first touch / key (browsers allow audio only then)
  let audio = null;
  const unlock = async () => {
    if (audio) return audio.resume();
    audio = new AudioContext();
    await audio.audioWorklet.addModule("./voice.js");
    const node = new AudioWorkletNode(audio, "duck-voice", { outputChannelCount: [1] });
    node.connect(audio.destination);
    node.port.postMessage({ init: { quack: await get("quack.json").then((r) => r.json()), songs: duck.songs } });
    duck.attachVoice(node.port);
  };
  for (const ev of ["pointerdown", "keydown"]) addEventListener(ev, unlock, true);
  appFrame.addEventListener("load", () => {
    for (const ev of ["pointerdown", "keydown"]) appFrame.contentWindow.addEventListener(ev, unlock, true);
  });
}
function toApp(e) {   // keys pressed over the sim go to the app (WASD / arrows drive, IJKL head, space limp)
  appFrame.contentWindow.dispatchEvent(new KeyboardEvent(e.type, { key: e.key }));
  if (e.key.startsWith("Arrow") || e.key === " ") e.preventDefault();
}
function viewRect() {   // where the sim draws: left of the phone, or over the app's Drive view (null: not on screen)
  if (!PHONE.matches) return [0, 0, Math.max(200, innerWidth - 440), innerHeight];
  const r = appFrame.contentDocument?.getElementById("view")?.getBoundingClientRect();
  return r && r.width > 0 && r.height > 0 ? [r.left, r.top, r.width, r.height] : null;
}
function layout() {
  const r = viewRect(), c = renderer.domElement;
  c.style.display = r ? "" : "none";
  if (!r || r.join() === layoutKey) return !!r;
  layoutKey = r.join();
  Object.assign(c.style, { position: "absolute", left: `${r[0]}px`, top: `${r[1]}px` });
  renderer.setSize(r[2], r[3]);
  camera.aspect = r[2] / r[3]; camera.updateProjectionMatrix();
  return true;
}

// ---------- loop: 50 Hz policy ticks paced to wall time, render every frame ----------
const TICK = cfg.dt * cfg.decimation;
let simT = 0, wall0 = performance.now(), busy = false, cmd = [0, 0, 0], pcmd = new Array(10).fill(0);
async function frame() {
  requestAnimationFrame(frame);
  if (busy) return;
  busy = true;
  try {
    if (resetReq) {
      resetReq = false;
      if (AUTOS[mode()]) sim.setTask(AUTOS[mode()][$("start").value === "stand" ? 0 : 1]);
      else sim.setTask(mode());
      sim.reset($("start").value);
      followPrev.set(sim.d.xpos[3], sim.d.xpos[4], 0.14);
      const k = appFrame && PHONE.matches ? 0.6 : 1;   // the phone's small view: closer
      camera.position.set(followPrev.x - 0.7 * k, followPrev.y - 0.9 * k, 0.5 * k);
      simT = 0; wall0 = performance.now();
    }
    const wall = (performance.now() - wall0) / 1000;
    if (wall - simT > 0.2) simT = wall - 0.2;           // fell behind (hidden tab, slow phone): don't spiral
    while (simT + TICK <= wall) {
      const c = command();
      cmd = c.twist;
      if (shoveReq) { const s = +$("push").value; sim.shove(s * shoveReq[0], s * shoveReq[1]); shoveReq = null; }
      if (duck) { const [c, p, ov] = duck.tick(); cmd = c; await sim.step(c, p, ov); simT += TICK; continue; }
      if (sitReq && AUTOS[mode()]) {   // sit: on the pair's stand model; stand up: its stand net gets up from there
        if (sim.sitting) sim.standUp();
        else { sim.setTask(AUTOS[mode()][1]); sim.sit(); }
      }
      sitReq = false;
      if (AUTOS[mode()] && !sim.sitting) sim.autoSwitch(AUTOS[mode()]);
      bodySliders();
      pcmd = pose(c);
      await sim.step(cmd, pcmd);
      simT += TICK;
    }
    draw();
    hud();
    sitBtn();
  } catch (e) { fail(e); } finally { busy = false; }
}
let hudT = 0;
function hud() {
  if (performance.now() - hudT < 150) return;
  hudT = performance.now();
  const d = sim.d, R = d.xmat, v = d.qvel, h = Math.hypot(R[9], R[12]), fx = R[9] / h, fy = R[12] / h;
  const vx = v[0] * fx + v[1] * fy, vy = -v[0] * fy + v[1] * fx, wz = d.sensordata[sim.f.gyro + 2];
  const p = cfg.policies[sim.task];
  $("pol").textContent = (AUTOS[mode()] ? `${mode()}: ` : "") + (sim.sitting ? "sit (scripted)" : sim.task);
  $("stats").innerHTML = `${p.iteration == null ? p.ckpt.split("/").pop() : `${p.run.slice(20)} it ${p.iteration}`}<br>cmd ${cmd.map((c) => c.toFixed(2)).join(" ")}` +
    `<br>head ${pcmd.slice(0, 4).map((x) => (x * DEG).toFixed(0)).join(" ")}°` +
    `<br>vx ${vx.toFixed(2)} vy ${vy.toFixed(2)} m/s<br>yaw rate ${wz.toFixed(2)} rad/s<br>trunk ${(100 * sim.trunkZ()).toFixed(1)} cm, tilt ${sim.tiltDeg().toFixed(0)}°`;
}
requestAnimationFrame(frame);
