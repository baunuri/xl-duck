// The duck's voice: quacks made in code. Plain C++: also builds on the PC (test/test_voice.cpp renders WAVs).
// A quack = a real mallard's vocal tract, measured (quack_lpc.h, gen_quack.py: 20 frames of a 14-pole lattice filter +
// level + pitch), driven by a pulse train + noise: only numbers ship, no audio. A voice scales its pitch, length, loudness
// and breathiness without changing the duck's timbre.
// Mouth-driven: the mouth starting to open sets off a quack (level and colour don't follow the opening); held open it
// loops the quack's middle; closing plays its end, fading with the mouth (level = opening / widest opening).
// Scripted: a few timed quacks for the animations that don't move the mouth.
#pragma once
#include <math.h>
#include <stdint.h>
#include "quack_lpc.h"
#include "songs.h"

const int VOICE_RATE = 16000;
const int LOOP_A = 8, LOOP_B = 16;   // held open: ping-pong over these frames (the steady middle, 0.16-0.32 s)

struct Quack { float pitch, len, amp, noise; };   // x the mallard's 200-250 Hz, s (the mallard's: 0.38), 0..1, noise share
struct Say { float t; Quack q; };                 // a scripted quack at t s
struct Script { int n; const Say* s; };

// per animation, in ANIMS order (duck.ino): the voice of its mouth's quacks. [N_ANIMS] = the mouth slider / none
static const Quack VOICES[] = {
  {1.00f, 0.30f, 0.8f, 0.45f},   // nod
  {0.90f, 0.30f, 0.8f, 0.50f},   // shake
  {1.00f, 0.30f, 0.8f, 0.45f},   // look around
  {1.15f, 0.25f, 0.7f, 0.45f},   // curious
  {1.30f, 0.38f, 1.0f, 0.40f},   // surprised: higher, full length
  {0.80f, 0.60f, 0.7f, 0.70f},   // sleepy: a slow breathy yawn
  {1.20f, 0.22f, 0.9f, 0.40f},   // happy: quick and bright
  {1.10f, 0.25f, 0.8f, 0.45f},   // wiggle
  {1.00f, 0.25f, 1.0f, 0.45f},   // quack
  {0.90f, 0.35f, 0.8f, 0.45f},   // bow
  {1.15f, 0.30f, 0.9f, 0.45f},   // bounce
  {1.00f, 0.35f, 0.8f, 0.45f},   // sway
  {1.00f, 0.38f, 0.9f, 0.45f},   // the slider
};
const int N_VOICES = sizeof VOICES / sizeof *VOICES;

// the animations with no mouth motion (and sleepy's sigh). Times match their keys in duck.ino
static const Say S_NOD[] = {{0.22f, {0.90f, 0.15f, 0.5f, 0.5f}}, {0.58f, {0.85f, 0.15f, 0.5f, 0.5f}}};
static const Say S_SHAKE[] = {{0.35f, {0.75f, 0.25f, 0.6f, 0.6f}}, {1.05f, {0.70f, 0.25f, 0.6f, 0.6f}}};
static const Say S_LOOK[] = {{1.2f, {1.10f, 0.20f, 0.5f, 0.45f}}, {3.4f, {1.15f, 0.20f, 0.5f, 0.45f}}};
static const Say S_SLEEPY[] = {{4.3f, {0.70f, 0.70f, 0.4f, 0.85f}}};   // the sigh as it settles
static const Say S_WIGGLE[] = {{0.25f, {1.25f, 0.12f, 0.6f, 0.4f}}, {0.40f, {1.30f, 0.12f, 0.6f, 0.4f}},
                               {0.70f, {1.25f, 0.12f, 0.6f, 0.4f}}, {0.85f, {1.35f, 0.14f, 0.6f, 0.4f}}};
static const Say S_BOW[] = {{0.5f, {0.85f, 0.45f, 0.6f, 0.5f}}};
static const Say S_SWAY[] = {{0.7f, {0.95f, 0.30f, 0.45f, 0.5f}}, {1.7f, {0.90f, 0.30f, 0.45f, 0.5f}},
                             {2.7f, {0.95f, 0.30f, 0.45f, 0.5f}}, {3.7f, {0.85f, 0.35f, 0.45f, 0.5f}}};
static const Script SCRIPTS[] = {{2, S_NOD}, {2, S_SHAKE}, {2, S_LOOK}, {0, 0}, {0, 0}, {1, S_SLEEPY}, {0, 0},
                                 {4, S_WIGGLE}, {0, 0}, {1, S_BOW}, {0, 0}, {4, S_SWAY}};
const int N_SCRIPTS = sizeof SCRIPTS / sizeof *SCRIPTS;

// the keyboard voices' knobs (page Sing tab): attack (frames 0..LOOP_A) and release (a fade) s, scoop (the mallard's
// pitch rise into the note: 1 = its 200 -> 250 Hz), vibrato depth (5.5 Hz), breath (noise share), tone 0..1 (0.5 = as fitted)
struct SynthP { float att = 0.06f, rel = 0.06f, scoop = 1, vib = 0, breath = 0, tone = 0.5f; };

struct QuackGen {
  Quack q{}; float fp = 1e9f, ph = 0, gate = 1, de = 0, b[QP + 1] = {}; uint32_t rng = 22222; int dir = 1;
  bool sustain = false;   // the mouth's, while open and not closing: loop the middle
  const SynthP* sp = nullptr; bool rel_on = false; float vt = 0, lp = 0;   // a keyboard voice: its knobs, releasing, time
  void start(const Quack& nq) { q = nq; fp = 0; dir = 1; rel_on = false; vt = 0; }
  bool busy() const { return fp < QN - 1; }
  float sample() {
    if (!busy()) return 0;
    int i = (int)fp; float u = fp - i;
    rng = rng * 1664525 + 1013904223; float nz = (int32_t)rng / 2147483648.0f;
    float f0 = QF0[i] + (QF0[i + 1] - QF0[i]) * u, noise = q.noise;
    if (sp) {
      f0 = 247 + (f0 - 247) * sp->scoop;
      f0 *= 1 + sp->vib * sinf(2 * (float)M_PI * 5.5f * vt); vt += 1.0f / VOICE_RATE;
      noise = sp->breath;
      if (rel_on && (gate -= 1 / (sp->rel * VOICE_RATE)) <= 0) { fp = 1e9f; return 0; }   // released: fade out
    }
    f0 *= q.pitch * (1 + 0.01f * nz);
    ph += f0 / VOICE_RATE;
    float pulse = 0; if (ph >= 1) { ph -= 1; pulse = sqrtf(VOICE_RATE / f0); }   // unit-power impulse train
    float e = (sqrtf(1 - noise) * pulse + sqrtf(noise) * 1.732f * nz) * (QG[i] + (QG[i + 1] - QG[i]) * u);
    for (int j = QP; j > 0; j--) {   // all-pole lattice, coefficients interpolated between frames (stays stable)
      float k = QK[i][j - 1] + (QK[i + 1][j - 1] - QK[i][j - 1]) * u;
      e -= k * b[j - 1]; b[j] = k * e + b[j - 1];
    }
    b[0] = e;
    de = e + 0.9f * de;              // undo the fit's pre-emphasis
    float y = de;
    if (sp) {   // tone: tilt around ~1 kHz (one-pole low-pass): < 0.5 darker, > 0.5 brighter
      lp += 0.325f * (de - lp);
      y = de + (sp->tone < 0.5f ? (sp->tone - 0.5f) * 1.6f : (sp->tone - 0.5f) * 3) * (de - lp);
    }
    if (sustain) { if (fp >= LOOP_B) dir = -1; else if (fp <= LOOP_A) dir = 1; } else dir = 1;
    fp += dir * (sp && dir > 0 && fp < LOOP_A ? LOOP_A / sp->att : (QN - 1) / q.len) / VOICE_RATE;
    return y * gate * q.amp * 0.18f;   // ponytail: 0.18 puts most voices' raw peaks ~0.7-1 (test_voice prints them)
  }
};

const int SING_N = 4;            // singing (the keyboard and the songs): polyphony
struct Voice {
  QuackGen mq, sq;               // the mouth's, the script's
  QuackGen nv[SING_N];           // singing voices: their MIDI note (0 = released), part (0 = the top), end ms (< 0: a held key)
  uint8_t nn[SING_N] = {}, npart[SING_N] = {}; float nend[SING_N] = {};
  SynthP sp;                     // the keyboard's knobs (songs too)
  const Song* song = 0; int sgi = 0; float sgms = 0;   // the song playing: next note, ms into it
  bool mel = false;              // melody only: the top part's highest line, one note at a time
  int tr = 0;                    // songs: transpose, semitones
  float speed = 1;               // songs: tempo (1 = as written)
  Voice() { for (int v = 0; v < SING_N; v++) { nv[v].rng = 7919u * (v + 3); nv[v].sp = &sp; } }   // each its own noise
  void note_off(int v) { nv[v].rel_on = true; nn[v] = 0; }   // fades over the release, still looping
  void note_on(uint8_t n, float end, uint8_t part) {
    for (int v = 0; v < SING_N; v++) if (nn[v] == n) note_off(v);   // the same note again: re-attack
    int v = -1;   // a free voice (a silent one first), else the lowest part's
    for (int i = 0; i < SING_N; i++) if (!nn[i] && (v < 0 || (nv[v].busy() && !nv[i].busy()))) v = i;
    if (v < 0) { for (int i = 0; i < SING_N; i++) if (npart[i] >= part && (v < 0 || npart[i] > npart[v])) v = i; }
    if (v < 0) return;   // all taken by higher parts
    nn[v] = n; npart[v] = part; nend[v] = end;
    nv[v].start({440 * powf(2, (n - 69) / 12.0f) / 247, 0.38f, 0.55f, 0}); nv[v].sustain = true; nv[v].gate = 1;
  }
  // the held keys, packed: up to 4 MIDI notes, one per byte (0 = none). New ones start a sustained quack at their
  // pitch; released ones fade
  void sing(uint32_t p) {
    for (int v = 0; v < SING_N; v++) {
      if (!nn[v] || nend[v] >= 0) continue;
      bool held = false; for (int k = 0; k < 4; k++) held |= ((p >> 8 * k) & 0xFF) == nn[v];
      if (!held) note_off(v);
    }
    for (int k = 0; k < 4; k++) {
      uint8_t n = p >> 8 * k; if (!n) continue;
      bool on = false; for (int v = 0; v < SING_N; v++) on |= nn[v] == n && nend[v] < 0;
      if (!on) note_on(n, -1, 0);
    }
  }
  void start_note(const SongNote& e) {
    int n = e.n; while (n < 48) n += 12;       // ponytail: a small speaker can't do the bass: up to C3 and above
    n += tr; while (n < 24) n += 12; while (n > 108) n -= 12;   // then the page's transpose, kept in C1..C8
    note_on(n, e.t + e.d - 15, e.p);           // ends 15 ms early: repeated notes re-attack
  }
  void play(const Song* s) { stop(); song = s; sgi = 0; sgms = 0; }
  void stop() { for (int v = 0; v < SING_N; v++) if (nn[v] && nend[v] >= 0) note_off(v); song = 0; }
  void song_step(float ms) {   // starts / ends the song's notes due by now (+ ms); the song ends with its last note
    if (!song) return;
    sgms += ms * speed;
    while (sgi < song->n && song->notes[sgi].t <= sgms) {
      int g = sgi; while (g < song->n && song->notes[g].t == song->notes[sgi].t) g++;   // the notes starting together
      if (!mel) for (int k = sgi; k < g; k++) start_note(song->notes[k]);
      else {   // skyline: the group's best (top part, then highest) starts unless a higher note of the line still sounds
        int b = sgi;
        for (int k = sgi + 1; k < g; k++) {
          const SongNote &e = song->notes[k], &f = song->notes[b];
          if (e.p < f.p || (e.p == f.p && e.n > f.n)) b = k;
        }
        const SongNote& e = song->notes[b]; int cur = -1;
        for (int v = 0; v < SING_N; v++) if (nn[v] && nend[v] >= 0) cur = v;
        if (e.p == 0 && (cur < 0 || e.n >= nn[cur] || e.p < npart[cur])) { if (cur >= 0) note_off(cur); start_note(e); }
      }
      sgi = g;
    }
    bool any = false;
    for (int v = 0; v < SING_N; v++) if (nn[v] && nend[v] >= 0) { if (sgms >= nend[v]) note_off(v); else any = true; }
    if (sgi >= song->n && !any) song = 0;
  }
  uint8_t song_top() const {   // the song's top sounding note (its melody), 0 = none
    int b = -1; for (int v = 0; v < SING_N; v++) if (nn[v] && nend[v] >= 0 && (b < 0 || npart[v] < npart[b])) b = v;
    return b < 0 ? 0 : nn[b];
  }
  float last_m = 0, mpk = 0, lim = 0;   // mpk: the widest opening since the quack began; lim: the limiter's peak
  const Script* scr = 0; int si = 0; float st = 0;
  int quiet = 0;                 // samples since the last sound
  void say(int anim) { if (anim >= 0 && anim < N_SCRIPTS && SCRIPTS[anim].n) { scr = &SCRIPTS[anim]; si = 0; st = 0; } }
  // fill n samples; m: mouth opening 0..1, voice: VOICES index, vol 0..1. Returns true while sounding
  bool render(int16_t* out, int n, float m, int voice, float vol) {
    if (voice < 0 || voice >= N_VOICES) voice = N_VOICES - 1;
    song_step(n * 1000.0f / VOICE_RATE);
    if (m > 0.15f && last_m <= 0.15f) { mq.start(VOICES[voice]); mq.gate = 1; mpk = m; }   // the mouth opens: quack
    last_m = m > 0.15f ? m : (m < 0.08f ? m : last_m);       // hysteresis: a wobbling servo doesn't re-trigger
    mpk = fmaxf(mpk, m);
    const float g = m > 0.08f ? fminf(1.0f, m / mpk) : 0;   // closing: the level follows the mouth down
    mq.sustain = m > 0.08f && m > mpk - 0.05f;               // open and not closing
    const float LIMIT = 0.7f;   // limiter ceiling, of full scale. ponytail: theobot was clean at 0.3; lower if it crackles
    const float K = expf(-1.0f / (0.15f * VOICE_RATE));     // the limiter lets go over 0.15 s
    for (int j = 0; j < n; j++) {
      if (scr) {
        while (si < scr->n && st >= scr->s[si].t) sq.start(scr->s[si++].q);
        if (si >= scr->n && !sq.busy()) scr = 0;
        st += 1.0f / VOICE_RATE;
      }
      mq.gate += (g - mq.gate) * 0.01f;                      // ~6 ms smoothing of the 50 Hz steps
      if (m <= 0.08f && mq.gate < 0.01f) mq.fp = 1e9f;       // closed and faded: over
      float x = mq.sample() + sq.sample();
      for (int v = 0; v < SING_N; v++) x += nv[v].sample();
      x *= vol;
      lim = fmaxf(fabsf(x), lim * K);                        // limiter: a chord is turned down whole, not clipped (no distortion)
      if (lim > LIMIT) x *= LIMIT / lim;
      out[j] = (int16_t)(x * 32767);
      quiet = (out[j] > 64 || out[j] < -64) ? 0 : quiet + 1;
    }
    return quiet < VOICE_RATE / 2;
  }
};
