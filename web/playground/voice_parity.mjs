// voice.js against firmware/duck/voice.h: the same scene (mouth chomps, a script, held keys with the synth knobs, a
// song) through both, int16 outputs compared. Needs g++. Usage: node voice_parity.mjs
import fs from "node:fs";
import { execFileSync } from "node:child_process";
import os from "node:os";
import path from "node:path";

const here = path.dirname(new URL(import.meta.url).pathname), tmp = fs.mkdtempSync(path.join(os.tmpdir(), "vp-"));
const SCENE = `   // 2 s in 128-sample blocks: chomps at 0.1 s (voice 8), script 0 at 0.5 s, keys 60+67 0.8-1.3 s, song 22 from 1.4 s
  for (int b = 0; b < 250; b++) { float t = b * 128.0f / 16000;
    float m = t > 0.1f && t < 0.36f ? (t < 0.22f ? (t - 0.1f) / 0.12f : 1 - (t - 0.22f) / 0.14f) : 0;
    if (b == 31) v.say(0);
    SING(t > 0.8f && t < 1.3f);
    if (b == 175) PLAY(22);
    RENDER(m, 8); }`;
fs.writeFileSync(`${tmp}/vp.cpp`, `#include "voice.h"
#include <stdio.h>
int main() { Voice v; int16_t o[128]; v.sp.att = 0.03f; v.sp.vib = 0.02f; v.sp.breath = 0.1f; v.sp.tone = 0.7f; v.tr = 2; v.mel = true;
#define SING(on) v.sing((on) ? (60u | 67u << 8) : 0)
#define PLAY(i) v.play(&SONGS[i])
#define RENDER(m, vo) v.render(o, 128, m, vo, 0.8f); fwrite(o, 2, 128, stdout)
${SCENE} }`);
execFileSync("g++", ["-O2", "-I", path.join(here, "../../firmware/duck"), `${tmp}/vp.cpp`, "-o", `${tmp}/vp`]);
const ref = new Int16Array(new Uint8Array(execFileSync(`${tmp}/vp`, { maxBuffer: 1 << 24 })).buffer);

let Proc; globalThis.AudioWorkletProcessor = class { constructor() { this.port = {}; } };
globalThis.registerProcessor = (_, c) => { Proc = c; }; globalThis.sampleRate = 16000;
await import("./voice.js");
const p = new Proc(), send = (d) => p.port.onmessage({ data: d });
send({ init: { quack: JSON.parse(fs.readFileSync(`${here}/assets/quack.json`)), songs: JSON.parse(fs.readFileSync(`${here}/assets/songs.json`)) } });
send({ syn: { att: 0.03, rel: 0.06, scoop: 1, vib: 0.02, breath: 0.1, tone: 0.7 }, tr: 2, mel: true });
const v = p.v, o = new Float32Array(128), out = [];
const SING = (on) => v.sing(on ? [60, 67] : []), PLAY = (i) => v.play(i);
const RENDER = (m, vo) => { v.render(o, 128, m, vo, 0.8); for (const x of o) out.push(Math.trunc(Math.fround(x) * 32767)); };
eval(SCENE.replace(/\b(float|int) /g, "let ").replace(/(\d\.\d+)f/g, "$1"));   // the C++ scene, as JS
// sample-exact while no sustained pitch runs (float32 vs double phase drift moves the keys' pulses by a sample later),
// then the level per 32 ms window within 15 %
const EXACT = 0.8 * 16000, W = 512, rms = (a, i) => Math.sqrt(a.slice(i, i + W).reduce((s, x) => s + x * x, 0) / W);
let worst = 0, lvl = 0, peak = 0;
for (let i = 0; i < EXACT; i++) worst = Math.max(worst, Math.abs(out[i] - ref[i]));
for (let i = 0; i + W <= ref.length; i += W) {
  const a = rms(out, i), b = rms(ref, i); peak = Math.max(peak, b);
  if (b > 300) lvl = Math.max(lvl, Math.abs(a - b) / b);
}
console.log(`samples ${ref.length} vs ${out.length}; first ${EXACT / 16000} s max diff ${worst}; level diff ${(lvl * 100).toFixed(1)} %, peak rms ${peak.toFixed(0)}`);
if (out.length !== ref.length || worst > 8 || lvl > 0.15 || peak < 2000) { console.error("FAIL"); process.exit(1); }
console.log("ok");
