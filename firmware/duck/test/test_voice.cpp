// Renders every voice (a mouth chomp) and script to WAVs, to listen to before flashing; asserts the limiter holds.
// g++ -O2 -I.. test_voice.cpp -o /tmp/tv && /tmp/tv OUT_DIR
#include "voice.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <vector>
#include <string>

static void wav(const char* path, const std::vector<int16_t>& s) {
  FILE* f = fopen(path, "wb"); uint32_t n = s.size() * 2, r = VOICE_RATE, br = r * 2, v;
  fwrite("RIFF", 1, 4, f); v = 36 + n; fwrite(&v, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f);
  v = 16; fwrite(&v, 4, 1, f); uint16_t h[] = {1, 1}; fwrite(h, 2, 2, f); fwrite(&r, 4, 1, f); fwrite(&br, 4, 1, f);
  uint16_t h2[] = {2, 16}; fwrite(h2, 2, 2, f); fwrite("data", 1, 4, f); fwrite(&n, 4, 1, f);
  fwrite(s.data(), 2, s.size(), f); fclose(f);
}

// mouth opening over time: chomps (open 0.12 s, close 0.14 s) at the given starts, each to `peak`
static std::vector<int16_t> run(int voice, int script, const std::vector<float>& chomps, float peak, float dur) {
  Voice v; if (script >= 0) v.say(script);
  std::vector<int16_t> out; int16_t b[256];
  for (float t = 0; t < dur; t += 256.0f / VOICE_RATE) {
    float m = 0;
    for (float c : chomps) { float u = t - c; if (u >= 0 && u < 0.26f) m = peak * (u < 0.12f ? u / 0.12f : 1 - (u - 0.12f) / 0.14f); }
    v.render(b, 256, m, voice, 1.0f);
    out.insert(out.end(), b, b + 256);
  }
  return out;
}

static int peak(const std::vector<int16_t>& s) { int p = 0; for (int16_t x : s) p = x > p ? x : (-x > p ? -x : p); return p; }

int main(int argc, char** argv) {
  const char* dir = argc > 1 ? argv[1] : ".";
  const char* NAMES[] = {"nod", "shake", "look", "curious", "surprised", "sleepy", "happy", "wiggle", "quack", "bow", "bounce", "sway", "slider"};
  char p[512]; std::vector<int16_t> all;
  for (int i = 0; i < N_VOICES; i++) {
    auto s = run(i, -1, {0.05f, 0.5f}, 1.0f, 1.3f);
    snprintf(p, sizeof p, "%s/mouth_%s.wav", dir, NAMES[i]); wav(p, s);
    printf("mouth %-10s peak %5d\n", NAMES[i], peak(s));
    assert(peak(s) <= 0.7f * 32767 + 1 && peak(s) > 2000);
    all.insert(all.end(), s.begin(), s.end());
  }
  for (int i = 0; i < N_SCRIPTS; i++) {
    if (!SCRIPTS[i].n) continue;
    auto s = run(i, i, {}, 0, SCRIPTS[i].s[SCRIPTS[i].n - 1].t + 1.0f);
    snprintf(p, sizeof p, "%s/script_%s.wav", dir, NAMES[i]); wav(p, s);
    printf("script %-9s peak %5d\n", NAMES[i], peak(s));
    assert(peak(s) <= 0.7f * 32767 + 1 && peak(s) > 1000);
    all.insert(all.end(), s.begin(), s.end());
  }
  // the quack animation: three chomps at its keys (0, 0.28, 0.56 s)
  auto q = run(8, -1, {0.0f, 0.28f, 0.56f}, 1.0f, 1.2f);
  snprintf(p, sizeof p, "%s/anim_quack.wav", dir); wav(p, q);
  all.insert(all.end(), q.begin(), q.end());
  snprintf(p, sizeof p, "%s/all.wav", dir); wav(p, all);
  // held open 1.5 s (open 0.12 s, hold, close 0.14 s): still sounding at 1.2 s, silent 0.1 s after it closed
  {
    Voice v; std::vector<int16_t> s; int16_t b[256];
    for (float t = 0; t < 2.2f; t += 256.0f / VOICE_RATE) {
      float m = t < 0.12f ? t / 0.12f : t < 1.5f ? 1 : t < 1.64f ? 1 - (t - 1.5f) / 0.14f : 0;
      v.render(b, 256, m, 8, 1.0f); s.insert(s.end(), b, b + 256);
    }
    wav((std::string(dir) + "/mouth_held.wav").c_str(), s);
    auto pk = [&](float a, float z) { return peak(std::vector<int16_t>(s.begin() + int(a * VOICE_RATE), s.begin() + int(z * VOICE_RATE))); };
    printf("held: peak at 1.1-1.3 s %d, after close %d\n", pk(1.1f, 1.3f), pk(1.8f, 2.2f));
    printf("closing: peak at 1.50-1.53 s %d, 1.59-1.62 s %d\n", pk(1.50f, 1.53f), pk(1.59f, 1.62f));
    assert(pk(1.1f, 1.3f) > 2000 && pk(1.8f, 2.2f) == 0);
    assert(pk(1.59f, 1.62f) < pk(1.50f, 1.53f) / 2);   // fades with the closing mouth
  }
  // singing: C-E-G held 1 s, then released: sounding while held, silent 0.3 s after
  {
    Voice v; std::vector<int16_t> s; int16_t b[256];
    for (float t = 0; t < 1.6f; t += 256.0f / VOICE_RATE) {
      v.sing(t < 1.0f ? (60 | 64 << 8 | 67 << 16) : 0); v.render(b, 256, 0, -1, 1.0f); s.insert(s.end(), b, b + 256);
    }
    wav((std::string(dir) + "/sing_chord.wav").c_str(), s);
    auto pk = [&](float a, float z) { return peak(std::vector<int16_t>(s.begin() + int(a * VOICE_RATE), s.begin() + int(z * VOICE_RATE))); };
    printf("sing: peak held %d, after release %d\n", pk(0.6f, 0.9f), pk(1.3f, 1.6f));
    assert(pk(0.6f, 0.9f) > 4000 && pk(1.3f, 1.6f) == 0);
  }
  // synth knobs: a 20 ms attack is near full level by 40 ms, a 200 ms one isn't; a 30 ms release is silent 60 ms after
  for (float att : {0.02f, 0.2f}) {
    Voice v; v.sp.att = att; v.sp.rel = 0.03f; std::vector<int16_t> s; int16_t b[160];
    for (float t = 0; t < 0.8f; t += 160.0f / VOICE_RATE) { v.sing(t < 0.5f ? 60 : 0); v.render(b, 160, 0, -1, 0.3f); s.insert(s.end(), b, b + 160); }
    auto pk = [&](float a, float z) { return peak(std::vector<int16_t>(s.begin() + int(a * VOICE_RATE), s.begin() + int(z * VOICE_RATE))); };
    printf("attack %.0f ms: 30-40 ms %d, held %d, 60 ms after release %d\n", att * 1000, pk(0.03f, 0.04f), pk(0.3f, 0.45f), pk(0.57f, 0.8f));
    assert(att > 0.1f ? pk(0.03f, 0.04f) < pk(0.3f, 0.45f) / 3 : pk(0.03f, 0.04f) > pk(0.3f, 0.45f) / 2);
    assert(pk(0.57f, 0.8f) == 0);
  }
  // songs: the first 20 s of each plays, never more than SING_N voices, ends silent after stop()
  for (int i = 0; i < (int)(sizeof SONGS / sizeof *SONGS); i++) {
    Voice v; v.play(&SONGS[i]); std::vector<int16_t> s; int16_t b[128];
    for (float t = 0; t < 20; t += 128.0f / VOICE_RATE) { v.render(b, 128, 0, -1, 0.6f); if (i == 0) s.insert(s.end(), b, b + 128); }
    assert(v.song || SONGS[i].notes[SONGS[i].n - 1].t < 20000);
    if (i == 0) wav((std::string(dir) + "/song_" + SONGS[i].name + ".wav").c_str(), s);
    v.stop(); int pk = 0; for (int k = 0; k < 40; k++) { v.render(b, 128, 0, -1, 0.6f); if (k > 30) for (int16_t x : b) pk = x > pk ? x : (-x > pk ? -x : pk); }
    assert(pk == 0 && !v.song);
  }
  printf("songs: %d ok\n", (int)(sizeof SONGS / sizeof *SONGS));
  // melody only: never more than one song voice sounding at once
  for (int i = 0; i < (int)(sizeof SONGS / sizeof *SONGS); i++) {
    Voice v; v.mel = true; v.play(&SONGS[i]); int16_t b[128]; int most = 0;
    for (float t = 0; t < 20 && v.song; t += 128.0f / VOICE_RATE) {
      v.render(b, 128, 0, -1, 0.6f);
      int on = 0; for (int k = 0; k < SING_N; k++) on += v.nn[k] && v.nend[k] >= 0;
      most = on > most ? on : most;
    }
    assert(most == 1);
  }
  puts("melody only: one voice in every song");
  {   // transpose: +12 plays every note an octave up (or folded into C1..C8)
    Voice a, b; b.tr = 12; a.play(&SONGS[0]); b.play(&SONGS[0]); int16_t x[128];
    for (int k = 0; k < 50; k++) { a.render(x, 128, 0, -1, 0.5f); b.render(x, 128, 0, -1, 0.5f); }
    for (int v = 0; v < SING_N; v++) if (a.nn[v]) { bool f = false; for (int w = 0; w < SING_N; w++) f |= b.nn[w] == a.nn[v] + 12 || (a.nn[v] + 12 > 108 && b.nn[w] == a.nn[v]); assert(f); }
    puts("transpose ok");
  }
  {   // speed: at 2x, a song is twice as far into its notes after the same time
    Voice a, b; b.speed = 2; a.play(&SONGS[0]); b.play(&SONGS[0]); int16_t x[128];
    for (int k = 0; k < 250; k++) { a.render(x, 128, 0, -1, 0.5f); b.render(x, 128, 0, -1, 0.5f); }
    assert(fabsf(b.sgms - 2 * a.sgms) < 1 && b.sgi > a.sgi);
    puts("speed ok");
  }
  // closed mouth, no script: silence
  assert(peak(run(0, -1, {}, 0, 0.5f)) == 0);
  puts("ok");
}
