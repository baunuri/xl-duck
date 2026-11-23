// xl-duck controller on the POPM-HAT (ESP32-S3, ../theobot-65x67/pcb). Step 1: the 50 Hz servo bus loop.
// Servos on the RS485 plug: UART TX = GPIO43, RX = GPIO44, DE = GPIO8 (driven by the UART in RS485 half-duplex mode),
// RX-28s at 1 Mbaud, Protocol 1.0, return delay 0. Console on the native USB.
// On boot: waits for all 14 servos, then glides from wherever they are to the stance (the policy's home pose) over
// 3 s and holds it. Any servo missing 10 replies in a row -> torque off on all. Serial commands (921600):
//   s  stance again (glide from current positions)
//   k  sit: stance (0.5 s + 0.5 s still), squat, then down onto the battery cradle, legs forward (1 s each); s / w from
//      there: the stand net gets up
//   h  hold: torque on, goal = the positions just read (one SYNC_WRITE per step)
//   o  torque off on all
//   p  print positions now
//   w  walk: run the policy (from holding stance); s / h / o stop it
//   K  skate (roller soles on!): the skate net from holding stance; stick vx -0.4..0.6 (centre = stop), turn +-0.8;
//      falls -> torque off at once (no get-up on wheels); s / h / o stop it
//   d  dry run: print one policy obs / action / targets, move nothing
//   v  level the IMU: in Stance on flat ground, still (stored; stance then reads as the sim's 1.5 deg nose down)
//   c  recalibrate the IMU (not while walking; keep the robot still)
//   l  toggle per-step policy log (while walking): "L ms gyro3 grav3 q-home14 qd14 act14"
//   r  print each servo's settings (not while walking)
//   P  toggle per-step positions ("P ms" + counts, IDS order): backlash checks
//   i  toggle IMU print (5 Hz): gyro (rad/s) and projected gravity, robot frame
// Phone: Wi-Fi AP "xl-duck" (password duckduck), page at http://192.168.4.1: drive stick (cmd for the policy, not
// used yet), head stick (moves head pitch / yaw now), stance / limp buttons, live status. Web server on core 0; the
// bus loop (core 1) owns the bus, the web side only sets flags. No request for 0.5 s -> sticks back to zero.
// IMU: the board's LSM6DS3TR-C on IO6 = SDA, IO7 = SCL, 0x6A. Robot frame as the sim (x forward, y left, z up).
// Build: --fqbn esp32-bluepad32:esp32:esp32s3:PartitionScheme=min_spiffs,CDCOnBoot=cdc,FlashSize=16M,PSRAM=opi
// (1.9 MB app: walk + stand + skate nets overflow the default 1.2 MB)
#include <Arduino.h>
#include <Wire.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <WebServer.h>
#include <Preferences.h>
#include <Update.h>
#include <algorithm>
#include <esp_system.h>
#include <esp_heap_caps.h>
#include <Bluepad32.h>  // board package esp32-bluepad32:esp32 4.1.0 (arduino-esp32 2.0.17 + BTstack)
#include "page.h"
struct Net;  // declared early: the Arduino-generated prototypes (infer) land above its definition
#include "icons.h"
#include "policy.h"
#include "voice.h"
#include <driver/i2s.h>

HardwareSerial& bus = Serial1;
const int IDS[] = {43, 12, 51, 11, 33, 22, 61, 41, 52, 53, 71, 63, 62, 21, 32};  // servo_map.json order; the mouth (32) last, back 2026-11-10
const int MO = 14;  // the mouth: not a policy joint; holds mouth_goal (page slider / /c?mo=deg), optional at boot
const int N = sizeof(IDS) / sizeof(IDS[0]);
const uint32_t PERIOD_US = 20000;
// stance = the policies' home pose, in counts, derived at boot from policy.h (pol_zero / pol_dir / pol_home, i.e.
// servo_map.json through gen_policy.py) so a zero calibration change reaches the stance glide too (2026-11-06: a
// hard-coded copy here silently ignored the servo-map zeros)
uint16_t STANCE[15];
const int GLIDE_STEPS = 150;  // 3 s
// sit: glide to stance, hold it, squat, then the sit on the battery cradle (policy.h sit_squat / sit_cradle), SIT_SEG steps
// each. A straight glide to the sit falls on the face; straight from mid-step it fell 1 in 3 (sim). This way, from walking
// (still, forward, turning): 17/18 nominal, 18/18 at kp 0.7 / stall 0.8 and at head x1.6
const int SIT_SEG[] = {25, 25, 50, 50};
uint16_t sit_key[2][15];   // IDS order, counts (policy_begin)

uint16_t pos[N], prev_pos[N], goal[N], from[N]; uint32_t miss[N], miss_run[N];
uint8_t err_seen[N], tq_en[N], last_err;  // status error bits seen since last report; torque enable (round-robin)
uint16_t tq_lim[N];                        // torque limit (34): the servo zeroes it on an alarm shutdown
int16_t load[N]; uint8_t volt[N], temp[N];  // present load (signed, of 1023), voltage (0.1 V), temperature (C)
static void neck_limit();
bool neck_lim_ok = false;  // the neck's EEPROM angle limits match pol_lo / pol_hi (neck_limit(), status "nl")
bool holding = false, policy = false, sitting = false; int glide = -1, net = 0;  // glide >= 0: steps into the glide to stance; net: 0 walk, 1 stand (get-up), 2 skate
uint32_t skate_tick = 0;  // skate policy steps since K: the swizzle clock

float gyro[3], grav[3] = {0, 0, -1}, gbias[3];  // robot frame; grav = unit vector of world -z (the policy obs)
uint32_t imu_err = 0, imu_ok_ms = 0; bool imu_print = false, imu_cal = false;  // imu_cal: a gyro bias was measured since boot
Preferences prefs;
// accelerometer calibration (2026-11-10): per robot axis offset (g) and gain, a = (raw - off) * gain, before leveling;
// fitted on the PC (tools/accel_cal.py: /a raw stream while the robot is turned through many orientations, ellipsoid
// fit so every still reading is 1 g), set with /acal, kept in NVS. Held level the uncalibrated IMU read 3.8 deg nose up,
// and its error changed with angle (-7.7 deg at 67 deg down, -0.3 at 29 up): accelerometer offset / gain, not mounting
float ACAL[6] = {0, 0, 0, 1, 1, 1};
volatile float araw[3] = {0, 0, -1}, wnow = 0;  // last raw accel (robot axes, before calibration / leveling), |gyro|
const float G_FLAT[3] = {0, 0, -1};  // "Level flat": robot limp, trunk resting flat on the hip yaw servos
static bool acal_ok(const float* c) {  // finite, offsets within 0.2 g, gains 0.8-1.2
  for (int j = 0; j < 3; j++) if (!isfinite(c[j] + c[3 + j]) || fabsf(c[j]) > 0.2f || c[3 + j] < 0.8f || c[3 + j] > 1.2f) return false;
  return true;
}
WebServer web(80);
volatile float body_in[3];  // the pad's body pose (RT + left stick), in animation-key units: mm, deg, deg
float body_f[3];  // the body pose command the walk net sees: z m, roll rad, pitch rad (an animation's, gain + clamp, low-passed)
#define WALK_BODY 0  // 1: the walk net takes the body pose; 0: body poses and RT ignored. User 2026-11-15: both body walks (body 36500, bodyw2 36000) walked worse than night 35250
const float BODY_GAIN = 1.4f;  // bodyf35 36500 reaches crouch ~65-80 %, roll ~60 %, pitch ~70-95 % of its command (bodychk)
volatile float cmd[3], head_in[3]; float head_f[3], cmd_f[3];  // head_f: pitch, yaw, roll (roll from the animations only)  // cmd_f: cmd slewed (tau 0.3 s), what the policy sees; vx, vy, wz (m/s, rad/s); head stick pitch (down +), yaw (left +) in -1..1
uint8_t cmargin = 2;        // compliance margin (26/27), counts (0.29 deg): no torque within it of the goal. Was 1: on a
volatile int cm_req = -1;   // full pack the servos hunted around the goal through their 1-3 deg of play (jittery). Set from
                            // the page's Setup tab (/c?cm=), kept in NVS; cm_req: a new value for the loop to write
uint8_t cslope = 32;        // compliance slope (28/29) of the 10 leg servos: 2,4,...,128; torque ramps to full over this many
volatile int cs_req = -1;   // counts of error (stiffness ~ 1/slope). 32 = what the nets' servo model was fitted at; 64 = half as
                            // stiff, quieter. Page Setup tab (/c?cs=), kept in NVS. The head keeps 32 (yaw 64)
uint8_t jspeed = 50;        // joint speed cap, 0.1 rad/s (0 = none): moving-speed register 32 of the 10 leg servos (head free),
volatile int js_req = -1;   // the servo's own governor, so it holds at any pack voltage. The nets train under the same cap
                            // (MICRODUCK_SPEED_CAP=5). Page Setup tab (/c?js=), kept in NVS
int sinetest = -1, sj = 3;  // sj: servo index (3 left knee 'S', 2 left hip pitch 'H')  // 'S' (hold only): left knee 2 Hz sine +-40 / +-80 counts at cap off / 4 rad/s, 200 steps each
                    // ("T ..." lines as the step test): streamed goals under the speed register vs single steps
int steptest = -1;  // 'T' (hold only): left knee (index 3) steps +-70 / +-140 counts from stance at speed cap off / 5 / 4
                    // rad/s, 60 steps (1.2 s) each; "T ms cap goal pos load" every step. Fits the sim's speed governor
// head pitch / yaw / roll (HP, HY, HR) settings, separate from the legs' (2026-11-08); the neck pitch stays with the body's.
// Defaults = the previous behaviour: slope 32 (yaw 2x), dead band 2, no speed cap (yaw: the stick's cap). NVS hcs/hcm/hjs
uint8_t hslope = 32, hmargin = 2, hspeed = 0;  // hspeed: 0.1 rad/s, 0 = none
volatile int hcs_req = -1, hcm_req = -1, hjs_req = -1;
// the mouth (MO): servo_map zero 512 (= closed), +deg opens; ~+32 deg is its open stop (user, 2026-11-10). Kept inside
// MOUTH_MIN..MAX_DEG so it neither clenches past closed nor forces past open, and torque-limited (MOUTH_TQ)
const int MOUTH_MAX_DEG = 30;   // the open stop is ~32
float mouth_closed = 0;   // deg where the jaws meet (NVS "mcl"; /c?mcl= sets it, tools: step /c?mor= down until the load rises)
const uint16_t MOUTH_TQ = 400;  // torque limit register (of 1023): can't clench hard or cook itself if the jaw is blocked
bool mouth_ok = false; uint16_t mouth_goal = 512; volatile float mouth_req = 999, mouth_raw = 999, mcl_req = 999;  // 999: none
const uint16_t MOUTH_SPEED = 450;  // speed register: ~5 rad/s (the animations chomp; full open in ~0.15 s)
float mouth_open = 0;  // an animation's opening 0..1: from the slider's rest to MOUTH_MAX_DEG
// ---- sysid (2026-11-10): one servo at a time, robot hanging. /sid?id=&k=c|s|w&a=deg&f=Hz&T=s&hz=&sl= starts it (holding,
// no net): a blocking fast loop writes that servo's goal and reads its position + load at hz (<= 500), the others hold.
// k: c chirp 0.5 Hz -> f (dynamics), s steps +-a every 1 s (delay, stiffness, backlash), w slow triangle +-a (gravity
// load). Samples (goal, pos, load) in RAM (SID_MAX); /sid/data serves them as CSV. tools/sysid_run.py drives it.
const int SID_MAX = 3600;   // 3 x int16 each: 21.6 KB (9 s at 400 Hz)
volatile int sid_req = -1, sid_state = 0;   // req: IDS index; state 0 idle, 1 running, 2 done, -1 refused
char sid_k = 'c'; float sid_a = 5, sid_f = 5, sid_T = 8; int sid_hz = 400, sid_sl = 32, sid_mg = 2, sid_j = -1, sid_n = 0, sid_cap = 0;
uint16_t sid_base = 0, sid_lo = 0, sid_hi = 1023; uint32_t sid_over = 0, sid_us = 0; int16_t* sid_buf = nullptr;
int sid_div = 4, sid_m = 0;   // IMU every sid_div-th sample (~100 Hz): acc mg, gyro mrad/s (robot frame, calibrated) after the servo part
bool loop_resync = false;   // the main loop's 50 Hz clock restarts after a blocking test
// legs limp, head / neck / mouth holding (/c?legs=0; legs=1, Stance or a net bring them back): a sysid of the neck and
// head with the robot held flat on the floor (2026-11-10: hanging face down overheated the neck). The legs (IDS index 0-9)
// get torque off and no goals (a goal write would turn an RX-28 back on)
bool legs_limp = false; volatile int legs_req = -1;
static uint16_t mouth_counts(float deg) { return 512 + lroundf(constrain(deg, mouth_closed, (float)MOUTH_MAX_DEG) / 0.2933f); }
static bool is_head(int i) { return i == 11 || i == 12 || i == 13; }  // HP, HY, HR (declared below)
static uint16_t jspeed_reg() { return jspeed ? min(1023, (int)lroundf(jspeed * 8.594f)) : 0; }  // 0.111 rpm per unit
volatile bool ota_busy = false;  // a firmware upload is being written (web /update): limp, phone commands ignored
volatile bool pad_live = false, pair_req = false; volatile int pad_batt = 0, pair_left = 0;  // gamepad (Bluepad32, below)
uint32_t boot_us[3]; float pol_err = 1; static int8_t* slot[4];  // nets: boot self-check step time / error, int8 RAM slot (below; /sid shows them)
volatile uint32_t web_ms = 0; volatile char web_act = 0;  // last request time; 's' / 'o' for the loop to do
const int HP = 11, HY = 12, HR = 13;  // head_pitch (ID 63), head_yaw (ID 62), head_roll (ID 21) in IDS; all direction +1
const float ROLL_MIX = 0.3f;  // head stick left/right also rolls the head this fraction of the yaw (a curious tilt); flip the sign to tilt the other way

// ---- head animations (after theobot's popm): keys [t s, pitch, yaw, roll] in head-stick units (-1..1 = +-0.6 rad in
// stance; the nets' head command in walk), smoothstep between keys. The page's buttons (/c?an=i) or serial '1'..'8'
// start one; a deflected head stick cancels it. Pitch + = down, yaw + = left, roll + = left ear down. m: mouth opening,
// 0 = the slider's rest .. 1 = MOUTH_OPEN_DEG further toward open (keys without it keep the mouth at rest).
// z, br, bp: the body pose (2026-11-13, walk net trained with MICRODUCK_BODY_CTRL): trunk height mm (- = crouch), roll deg
// (+ = left side up), pitch deg (+ = nose down), as the robot should reach them; sent x BODY_GAIN (the net reaches ~60-80 %
// of its command), clamped to the trained range. Only while standing in the walk net; walking ramps it to zero.
struct HKey { float t, p, y, r, m, z, br, bp; };
struct HAnim { const char* name; int n; const HKey* k; };
static const HKey A_nod[] = {{0, 0, 0, 0}, {0.25f, -0.5f, 0, 0, 0, 0, 0, -2}, {0.6f, 0.45f, 0, 0, 0, -4, 0, 4}, {0.95f, -0.45f, 0, 0, 0, 0, 0, -2},
                             {1.3f, 0, 0, 0}};
static const HKey A_shake[] = {{0, 0, 0, 0}, {0.4f, 0, 0.7f, 0}, {1.1f, 0, -0.7f, 0}, {1.75f, 0, 0.55f, 0}, {2.1f, 0, 0, 0}};
static const HKey A_look[] = {{0, 0, 0, 0}, {0.5f, -0.1f, 0.9f, 0.1f}, {1.6f, -0.1f, 0.9f, 0.1f}, {2.8f, -0.1f, -0.9f, -0.1f},
                              {3.9f, -0.1f, -0.9f, -0.1f}, {4.4f, 0, 0, 0}};
static const HKey A_curious[] = {{0, 0, 0, 0}, {0.5f, -0.15f, 0.25f, 0.8f, 0.3f, -5, -5, 5}, {2.0f, -0.15f, 0.25f, 0.8f, 0.3f, -5, -5, 5},
                                 {2.3f, -0.2f, -0.2f, -0.6f, 0, -5, 4, 5}, {3.3f, -0.2f, -0.2f, -0.6f, 0.25f, -5, 4, 5}, {3.8f, 0, 0, 0}};
static const HKey A_surprised[] = {{0, 0, 0, 0}, {0.12f, -0.7f, 0, 0, 1, 6, 0, -7}, {1.2f, -0.7f, 0, 0, 1, 6, 0, -7}, {1.6f, 0, 0, 0}};
static const HKey A_sleepy[] = {{0, 0, 0, 0}, {1.0f, 0.3f, 0, 0}, {1.4f, -0.2f, 0, 0, 0.9f}, {2.0f, -0.25f, 0, 0, 1},  // a yawn
                                {2.8f, 0.6f, 0, 0.1f, 0, -8, 0, 3}, {3.2f, 0.45f, 0, 0, 0, -6, 0, 2}, {4.4f, 0.9f, 0, 0.2f, 0, -20, 3, 6},
                                {5.4f, 0.9f, 0, 0.2f, 0, -20, 3, 6}, {6.2f, 0, 0, 0}};
static const HKey A_happy[] = {{0, 0, 0, 0}, {0.2f, -0.35f, 0, 0, 0.7f, 3}, {0.45f, -0.1f, 0, 0.3f, 0, -10, -4}, {0.7f, -0.35f, 0, -0.3f, 0.7f, 3},
                               {0.95f, -0.1f, 0, 0.3f, 0, -10, 4}, {1.2f, -0.35f, 0, -0.3f, 0.7f, 3}, {1.5f, -0.2f, 0, 0, 0, -6}, {1.9f, 0, 0, 0}};
static const HKey A_quack[] = {{0, 0, 0, 0}, {0.12f, -0.15f, 0, 0, 1}, {0.26f, 0, 0, 0, 0}, {0.4f, -0.15f, 0, 0, 1}, {0.54f, 0, 0, 0, 0},
                               {0.68f, -0.15f, 0, 0, 1}, {0.85f, 0, 0, 0, 0}};
static const HKey A_wiggle[] = {{0, 0, 0, 0}, {0.3f, 0, 0, 0.9f, 0, 0, -7}, {0.75f, 0, 0, -0.9f, 0, 0, 7}, {1.2f, 0, 0, 0.9f, 0, 0, -7},
                                {1.55f, 0, 0, -0.6f, 0, 0, 5}, {1.8f, 0, 0, 0}};
// body animations (mostly the trunk): a bow, a crouch then pop up, a slow side to side sway
static const HKey A_bow[] = {{0, 0, 0, 0}, {0.6f, 0.6f, 0, 0, 0, -10, 0, 8}, {1.6f, 0.6f, 0, 0, 0, -10, 0, 8}, {2.2f, 0, 0, 0}};
static const HKey A_bounce[] = {{0, 0, 0, 0}, {0.6f, 0.3f, 0, 0, 0, -22}, {0.9f, 0.3f, 0, 0, 0, -22}, {1.05f, -0.4f, 0, 0, 0.6f, 8, 0, -4},
                                {1.4f, -0.3f, 0, 0, 0, 6}, {1.9f, 0, 0, 0}};
static const HKey A_sway[] = {{0, 0, 0, 0}, {0.8f, 0, 0.2f, -0.4f, 0, -4, 8}, {1.8f, 0, -0.2f, 0.4f, 0, -4, -8}, {2.8f, 0, 0.2f, -0.4f, 0, -4, 8},
                              {3.8f, 0, -0.2f, 0.4f, 0, -4, -8}, {4.6f, 0, 0, 0}};
static const HAnim ANIMS[] = {{"nod", 5, A_nod}, {"shake", 5, A_shake}, {"look around", 6, A_look}, {"curious", 6, A_curious},
                              {"surprised", 4, A_surprised}, {"sleepy", 9, A_sleepy}, {"happy", 8, A_happy}, {"wiggle", 6, A_wiggle},
                              {"quack", 7, A_quack}, {"bow", 4, A_bow}, {"bounce", 6, A_bounce}, {"sway", 6, A_sway}};
const int N_ANIMS = sizeof ANIMS / sizeof *ANIMS;
int anim = -1; uint32_t anim_t0 = 0; volatile int an_req = -1;
volatile float v_mouth = 0; volatile int v_voice = -1, v_say = -1;  // to the voice task: mouth opening 0..1, anim (its voice), a script to start
uint8_t vol = 40; volatile int vol_req = -1;
// singing (page Sing tab): up to 4 held MIDI notes, one per byte; the page resends them every 100 ms, so a lost page
// lets go of them after 0.6 s. sing_seq: the page's timestamp, so a request overtaken by a newer one is dropped
volatile uint32_t v_notes = 0, sing_ms = 0; uint32_t sing_seq = 0, sing_last = 0;
// the keyboard voice's knobs (page Sing tab, NVS "syn"): attack ms, release ms, scoop %, vibrato 0.1 %, breath %, tone 0-100
const char* const SYN_KEY[6] = {"sa", "sr", "ss", "sv", "sb", "st"};
const uint8_t SYN_LO[6] = {10, 10, 0, 0, 0, 0}, SYN_HI[6] = {250, 250, 100, 50, 100, 100};
volatile uint8_t syn[6] = {60, 60, 100, 0, 0, 50}; volatile bool syn_dirty = false;
volatile uint8_t boot_rr = 0, voice_load = 0;   // this boot's reset reason (esp_reset_reason_t), the voice task's CPU %
volatile bool song_mel = false; volatile int8_t song_tr = 0; volatile uint8_t song_sp = 100;   // song_sp: tempo % (/c?sp=, NVS "sp")   // songs: transpose, semitones (Sing tab, /c?tr=, NVS "tr")   // melody only (Sing tab, /c?mel=, NVS "mel")
volatile int song_req = -2, song_now = -1;   // a song to start (-1 = stop, -2 = none); the one playing (SONGS index, -1)
volatile uint8_t v_song_top = 0;              // the song's top sounding note: the beak and head sing it
static uint32_t notes_now() { return millis() - sing_ms < 600 ? v_notes : 0; }  // speaker volume % (page Setup tab, /c?vol=, NVS "vol")
static void anim_play(int i) { if (i < 0 || i >= N_ANIMS) return; anim = i; anim_t0 = millis(); v_say = i; Serial.printf("play %s\n", ANIMS[i].name); }
static bool anim_sample(float out[7]) {  // the animation's head pose, mouth opening, body pose now; false (and stops it) when over
  if (anim < 0) return false;
  const HAnim& a = ANIMS[anim]; float t = (millis() - anim_t0) * 1e-3f;
  if (t >= a.k[a.n - 1].t) { anim = -1; return false; }
  int i = 1; while (i < a.n - 1 && t > a.k[i].t) i++;
  const HKey &p = a.k[i - 1], &q = a.k[i];
  float u = constrain((t - p.t) / (q.t - p.t), 0.0f, 1.0f); u = u * u * (3 - 2 * u);
  out[0] = p.p + (q.p - p.p) * u; out[1] = p.y + (q.y - p.y) * u; out[2] = p.r + (q.r - p.r) * u;
  out[3] = p.m + (q.m - p.m) * u;
  out[4] = p.z + (q.z - p.z) * u; out[5] = p.br + (q.br - p.br) * u; out[6] = p.bp + (q.bp - p.bp) * u;
  return true;
}
const float HEAD_MAX = 0.6f / (0.2933f * DEG_TO_RAD);  // +-0.6 rad from stance
uint8_t head_speed = 90;  // head stick speed, deg/s (page Setup tab, /c?hs=, NVS); goal step = head_speed / (0.2933 * 50) counts
volatile int hs_req = -1;
// backward walking cap, 0.01 m/s (page Setup tab, /c?bk=, NVS "bk"; 2026-11-11): the walk nets stumble walking backwards
// and their recovery (a head throw) is blocked by the neck's board limit, so by default the stick's back = stand
uint8_t back_max = 0; volatile int bk_req = -1;
// walk turn-rate cap, 0.01 rad/s (Setup tab, /c?tm=, NVS "tm"; 2026-11-11): the stick scales to it (full stick = turn_max); the newer nets turn 1.5-2x the command
uint8_t turn_max = 100; volatile int tm_req = -1;
// walk neck trim, deg forward (Setup tab, /c?nt=, NVS "nt"; 2026-11-11): fed as the neck pitch command (obs 51, trained
// head_pose input, firmware 0 before): the walk nets carry the head ~8 deg back walking; sim (idle 32750) +0.1 rad -> -4
uint8_t neck_trim = 0; volatile int nt_req = -1;
uint8_t stick_top = 20; volatile int vm_req = -1;  // page "Stick top speed", cm/s (NVS "vm"): the gamepad's full stick
static float head_rate() { return head_speed / (0.2933f * 50); }   // counts per 20 ms step
static uint16_t head_yaw_cap() { return constrain(head_speed * 2, 60, 1023); }  // servo speed register: 1.5x the stick's rate (0.666 deg/s per unit)
uint8_t volt_min = 255;  // lowest servo voltage (0.1 V) read since the last 5 s report; 255 = none read
uint8_t volt_max = 0;  // highest servo voltage (0.1 V) read since the last 5 s report; 0 = none read
uint32_t bus_mean = 0; uint8_t last_report[N];
uint32_t log_dropped = 0; int st_ok = 0;  // st_ok: one-per-step status reads that answered, this 5 s  // log lines dropped since the last 5 s report (TX buffer too full to take them whole)

// one line, one write, only if the TX buffer takes it whole: a print never stalls the loop. Else dropped and counted.
// +128: with the ring buffer full, availableForWrite() reports the 128-byte hardware FIFO's free space instead
// WiFi log (2026-11-11): /log?on=1 sends every log line also as one UDP packet to the asking client, port 5005
// (tools/wifi_log.py), so a walk can be logged with the cover on (no USB); /log?on=0 stops it. Off at boot.
WiFiUDP log_udp; volatile uint32_t log_ip = 0; uint32_t log_sent = 0;
static void log_line(const char* s, int n, int cap) {
  if (n >= cap) { log_dropped++; return; }
  if (log_ip) { log_udp.beginPacket(IPAddress(log_ip), 5005); log_udp.write((const uint8_t*)s, n); log_udp.endPacket(); log_sent++; }
  if (Serial.availableForWrite() < n + 128) { log_dropped++; return; }
  Serial.write((const uint8_t*)s, n);
}

static void sing_arg();
static void web_task(void*) {
  web.on("/", [] { web.send_P(200, "text/html", PAGE); });
  // home-screen web app: manifest (Android / Chrome), icons (apple-touch-icon for iOS), a pass-through service worker
  web.on("/manifest.json", [] { web.send(200, "application/manifest+json", "{\"name\":\"XL-Duck\",\"short_name\":\"XL-Duck\",\"start_url\":\"/\","
    "\"display\":\"standalone\",\"orientation\":\"portrait\",\"background_color\":\"#f39a2b\",\"theme_color\":\"#f39a2b\",\"icons\":["
    "{\"src\":\"/icon-192.png\",\"sizes\":\"192x192\",\"type\":\"image/png\"},{\"src\":\"/icon-512.png\",\"sizes\":\"512x512\",\"type\":\"image/png\",\"purpose\":\"any maskable\"}]}"); });
  web.on("/sw.js", [] { web.send(200, "application/javascript", "self.addEventListener('install',e=>self.skipWaiting());self.addEventListener('fetch',e=>{e.respondWith(fetch(e.request))});"); });
  web.on("/icon-180.png", [] { web.send_P(200, "image/png", (PGM_P)ICON_180, ICON_180_LEN); });
  web.on("/icon-192.png", [] { web.send_P(200, "image/png", (PGM_P)ICON_192, ICON_192_LEN); });
  web.on("/icon-512.png", [] { web.send_P(200, "image/png", (PGM_P)ICON_512, ICON_512_LEN); });
  // firmware update over WiFi: /update (a page with a file picker) POSTs the .bin (build/esp32.esp32.esp32/duck.ino.bin);
  // the robot goes limp first (flash writes stall both cores), the phone's commands are ignored until the reboot.
  // From a PC on the xl-duck WiFi: curl -F fw=@duck.ino.bin http://192.168.4.1/update
  web.on("/update", HTTP_GET, [] {
    web.send(200, "text/html", "<!doctype html><meta name=viewport content='width=device-width'><body style='font:16px sans-serif;"
      "background:#111;color:#eee;padding:16px'><h3>XL-Duck firmware update</h3><p>duck.ino.bin; the robot goes limp, "
      "then reboots.</p><form method=POST enctype=multipart/form-data><input type=file name=fw accept=.bin><p>"
      "<button>Upload</button></form>");
  });
  web.on("/update", HTTP_POST, [] {
    bool ok = !Update.hasError();
    web.send(200, "text/plain", ok ? "OK: rebooting" : (String("FAILED: ") + Update.errorString()).c_str());
    if (ok) { delay(500); ESP.restart(); }
    ota_busy = false;
  }, [] {
    HTTPUpload& u = web.upload();
    if (u.status == UPLOAD_FILE_START) {
      ota_busy = true; web_act = 'o'; delay(100);  // the loop goes limp before the flash is written
      Serial.printf("ota: receiving %s\n", u.filename.c_str());
      if (!Update.begin(UPDATE_SIZE_UNKNOWN)) Serial.printf("ota: begin failed: %s\n", Update.errorString());
    } else if (u.status == UPLOAD_FILE_WRITE) {
      if (Update.write(u.buf, u.currentSize) != u.currentSize) Serial.printf("ota: write failed: %s\n", Update.errorString());
    } else if (u.status == UPLOAD_FILE_END) {
      if (Update.end(true)) Serial.printf("ota: %u bytes ok, rebooting\n", u.totalSize);
      else Serial.printf("ota: end failed: %s\n", Update.errorString());
    } else if (u.status == UPLOAD_FILE_ABORTED) { Update.abort(); ota_busy = false; Serial.println("ota: aborted"); }
  });
  web.on("/sid", [] {  // start (with id=) or poll a sysid test
    if (web.hasArg("id") && sid_state != 1) {
      int id = web.arg("id").toInt(), j = -1;
      for (int i = 0; i < N; i++) if (IDS[i] == id) j = i;
      sid_k = web.hasArg("k") ? web.arg("k")[0] : 'c';
      sid_a = constrain(web.hasArg("a") ? web.arg("a").toFloat() : 5, 0.5f, 30.0f);
      sid_f = constrain(web.hasArg("f") ? web.arg("f").toFloat() : 5, 0.6f, 20.0f);
      sid_T = constrain(web.hasArg("T") ? web.arg("T").toFloat() : 8, 2.0f, 30.0f);
      sid_hz = constrain(web.hasArg("hz") ? web.arg("hz").toInt() : 400, 50, 500);
      sid_sl = constrain(web.hasArg("sl") ? web.arg("sl").toInt() : 32, 2, 128);
      sid_mg = constrain(web.hasArg("mg") ? web.arg("mg").toInt() : 2, 0, 16);
      if (j < 0 || policy || ota_busy) sid_state = -1; else { sid_state = 0; sid_req = j; }
    }
    char b[320];
    snprintf(b, sizeof b, "{\"state\":%d,\"id\":%d,\"k\":\"%c\",\"a\":%.2f,\"f\":%.2f,\"T\":%.2f,\"hz\":%d,\"sl\":%d,\"mg\":%d,\"base\":%u,"
             "\"lo\":%u,\"hi\":%u,\"n\":%d,\"cap\":%d,\"late\":%lu,\"us\":%lu,\"heap\":%u,\"block\":%u,\"imu_div\":%d,\"pol\":[%lu,%lu,%lu],\"pol_err\":%.1e,\"slot\":\"%c%c%c%c\"}", sid_state,
             sid_j >= 0 ? IDS[sid_j] : -1, sid_k, sid_a, sid_f, sid_T, sid_hz, sid_sl, sid_mg, sid_base, sid_lo, sid_hi, sid_n, sid_cap,
             sid_over, sid_us, (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT),
             (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT), sid_div, boot_us[0], boot_us[1], boot_us[2], pol_err,
             slot[0] ? '0' : '-', slot[1] ? '1' : '-', slot[2] ? '2' : '-', slot[3] ? '3' : '-');
    web.send(200, "application/json", b);
  });
  web.on("/sid/data", [] {  // the last test as CSV: goal,pos,load (counts; load of 1023, signed)
    if (sid_state != 2 || !sid_buf) { web.send(404, "text/plain", "no data\n"); return; }
    web.setContentLength(CONTENT_LENGTH_UNKNOWN); web.send(200, "text/csv", "");
    char b[1100]; int w = 0;
    for (int i = 0; i < sid_n; i++) {   // goal,pos,load[,ax,ay,az mg,gx,gy,gz mrad/s on every sid_div-th row]
      w += snprintf(b + w, sizeof b - w, "%d,%d,%d", sid_buf[3 * i], sid_buf[3 * i + 1], sid_buf[3 * i + 2]);
      if (i % sid_div == 0) { const int16_t* q = sid_buf + 3 * sid_n + 6 * (i / sid_div);
        w += snprintf(b + w, sizeof b - w, ",%d,%d,%d,%d,%d,%d", q[0], q[1], q[2], q[3], q[4], q[5]); }
      w += snprintf(b + w, sizeof b - w, "\n");
      if (w > 1000) { web.sendContent(b, w); w = 0; }
    }
    if (w) web.sendContent(b, w);
    web.sendContent("");
  });
  web.on("/a", [] {  // raw accel (robot axes, before calibration / leveling) + |gyro|, for tools/accel_cal.py
    char b[200];
    snprintf(b, sizeof b, "{\"a\":[%.4f,%.4f,%.4f],\"w\":%.3f,\"cal\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f]}", araw[0], araw[1], araw[2],
             wnow, ACAL[0], ACAL[1], ACAL[2], ACAL[3], ACAL[4], ACAL[5]);
    web.send(200, "application/json", b);
  });
  web.on("/acal", [] {  // /acal?v=ox,oy,oz,gx,gy,gz: set + save the accel calibration (not while a net runs); re-level after
    float c[6]; int n = sscanf(web.arg("v").c_str(), "%f,%f,%f,%f,%f,%f", c, c + 1, c + 2, c + 3, c + 4, c + 5);
    if (policy || n != 6 || !acal_ok(c)) { web.send(400, "text/plain", policy ? "refused: a net is running\n" : "bad v\n"); return; }
    memcpy(ACAL, c, sizeof c); prefs.putBytes("acal", ACAL, sizeof ACAL); imu_cal = false;  // gyro bias / gravity redone in the loop
    web.send(200, "text/plain", "ok: saved; level again\n");
  });
  web.on("/log", [] {  // /log?on=1: log lines to this client over UDP 5005; on=0: stop
    if (web.hasArg("on")) log_ip = web.arg("on").toInt() ? (uint32_t)web.client().remoteIP() : 0;
    web.send(200, "application/json", String("{\"on\":") + (log_ip ? 1 : 0) + ",\"sent\":" + log_sent + "}");
  });
  web.on("/songs", [] {   // the song list, SONGS order
    String j = "["; for (int i = 0; i < (int)(sizeof SONGS / sizeof *SONGS); i++) { j += i ? ",\"" : "\""; j += SONGS[i].name; j += "\""; }
    web.send(200, "application/json", j + "]");
  });
  web.on("/n", [] { sing_arg(); web.send(204); });   // /n?h=60,64,67&s=<page ms>: the held notes, at once
  web.on("/c", [] {  // /c?vx=&wz=&hp=&hy= -> status
    auto f = [](const char* k, float lim) { return constrain(web.arg(k).toFloat(), -lim, lim); };
    if (!pad_live) { cmd[0] = f("vx", 0.6f); cmd[1] = f("vy", 0.3f); cmd[2] = f("wz", 1.0f); }  // a live gamepad owns the sticks
    if (!pad_live) { head_in[0] = f("hp", 1); head_in[1] = f("hy", 1); }
    if (web.hasArg("a") && !ota_busy) web_act = web.arg("a")[0];
    if (web.hasArg("cm")) cm_req = constrain(web.arg("cm").toInt(), 0, 16);
    if (web.hasArg("hs")) hs_req = constrain(web.arg("hs").toInt(), 10, 250);
    if (web.hasArg("bk")) bk_req = constrain(web.arg("bk").toInt(), 0, 40);
    if (web.hasArg("tm")) tm_req = constrain(web.arg("tm").toInt(), 20, 100);
    if (web.hasArg("nt")) nt_req = constrain(web.arg("nt").toInt(), 0, 20);
    sing_arg();
    if (web.hasArg("sp")) { song_sp = constrain(web.arg("sp").toInt(), 25, 200); syn_dirty = true; }
    if (web.hasArg("tr")) { song_tr = constrain(web.arg("tr").toInt(), -24, 24); syn_dirty = true; }
    if (web.hasArg("mel")) { song_mel = web.arg("mel").toInt() != 0; syn_dirty = true; }
    if (web.hasArg("song")) song_req = constrain(web.arg("song").toInt(), -1, (int)(sizeof SONGS / sizeof *SONGS) - 1);
    for (int k = 0; k < 6; k++) if (web.hasArg(SYN_KEY[k])) { syn[k] = constrain(web.arg(SYN_KEY[k]).toInt(), SYN_LO[k], SYN_HI[k]); syn_dirty = true; }
    if (web.hasArg("vol")) vol_req = constrain(web.arg("vol").toInt(), 0, 100);
    if (web.hasArg("vm")) vm_req = constrain(web.arg("vm").toInt(), 5, 60);
    if (web.hasArg("cs")) cs_req = constrain(web.arg("cs").toInt(), 2, 128);
    if (web.hasArg("js")) js_req = constrain(web.arg("js").toInt(), 0, 100);
    if (web.hasArg("hcs")) hcs_req = constrain(web.arg("hcs").toInt(), 2, 128);
    if (web.hasArg("hcm")) hcm_req = constrain(web.arg("hcm").toInt(), 0, 16);
    if (web.hasArg("hjs")) hjs_req = constrain(web.arg("hjs").toInt(), 0, 100);
    if (web.hasArg("mo")) mouth_req = web.arg("mo").toFloat();                          // clamped to closed .. open
    if (web.hasArg("legs")) legs_req = web.arg("legs").toInt() ? 1 : 0;
    if (web.hasArg("mor")) mouth_raw = constrain(web.arg("mor").toFloat(), -20.0f, 30.0f);  // calibration: past closed
    if (web.hasArg("mcl")) mcl_req = constrain(web.arg("mcl").toFloat(), -20.0f, 10.0f);
    if (web.hasArg("an")) an_req = web.arg("an").toInt();
    if (web.hasArg("pair")) pair_req = true;
    web_ms = millis();
    char warn[300] = ""; int w = 0;  // servos not holding at full torque, or with error bits
    for (int i = 0; i < N && w < 260; i++)
      if (holding && (!tq_en[i] || tq_lim[i] < (i == MO ? MOUTH_TQ : 1023) || last_report[i] | err_seen[i]))
        w += snprintf(warn + w, sizeof warn - w, "%s%d:%s/%u/0x%02x", w ? " " : "", IDS[i], tq_en[i] ? "on" : "OFF", tq_lim[i],
                      last_report[i] | err_seen[i]);
    char b[1400];
    int n = snprintf(b, sizeof b, "{\"mode\":\"%s\",\"g\":[%.3f,%.3f,%.3f],\"w\":[%.2f,%.2f,%.2f],\"bus\":%lu,\"imu_err\":%lu,\"cm\":%d,\"hs\":%d,\"cs\":%d,\"js\":%d,\"hcs\":%d,\"hcm\":%d,\"hjs\":%d,\"mo\":%d,\"mok\":%d,\"mcl\":%d,\"ll\":%d,\"nl\":%d,\"bk\":%d,\"tm\":%d,\"nt\":%d,\"vm\":%d,\"vol\":%d,\"pad\":%d,\"padb\":%d,\"pair\":%d,\"warn\":\"%s\"",
             policy ? (net == 2 ? "skate" : net ? "get-up" : "walk") : glide >= 0 ? "glide" : holding ? (sitting ? "sit" : "hold") : "limp", grav[0], grav[1], grav[2], gyro[0], gyro[1], gyro[2],
             bus_mean, imu_err, cmargin, head_speed, cslope, jspeed, hslope, hmargin, hspeed,
             (int)lroundf(((int)mouth_goal - 512) * 0.2933f), (int)mouth_ok, (int)floorf(mouth_closed), (int)legs_limp, (int)neck_lim_ok, (int)back_max, (int)turn_max, (int)neck_trim, (int)stick_top, (int)vol, (int)pad_live, (int)pad_batt, (int)pair_left, warn);
    for (int k = 0; k < 6; k++) n += snprintf(b + n, sizeof b - n, ",\"%s\":%d", SYN_KEY[k], (int)syn[k]);
    n += snprintf(b + n, sizeof b - n, ",\"song\":%d,\"mel\":%d,\"tr\":%d,\"sp\":%d,\"up\":%lu,\"rr\":%d,\"vl\":%d", (int)song_now, (int)song_mel, (int)song_tr, (int)song_sp,
                  millis() / 1000, (int)boot_rr, (int)voice_load);   // rr: 1 power-on, 3 software, 4 panic, 6 task WDT, 9 brownout
    // per servo, IDS order: id, position, load, temperature, voltage x10, torque on
    const char* key[] = {"id", "p", "ld", "t", "v", "on"};
    for (int k = 0; k < 6; k++) {
      n += snprintf(b + n, sizeof b - n, ",\"%s\":[", key[k]);
      for (int i = 0; i < N; i++) {
        int x[] = {IDS[i], pos[i], load[i], temp[i], volt[i], tq_en[i]};
        n += snprintf(b + n, sizeof b - n, i ? ",%d" : "%d", x[k]);
      }
      n += snprintf(b + n, sizeof b - n, "]");
    }
    snprintf(b + n, sizeof b - n, "}");
    web.send(200, "application/json", b);
  });
  web.begin();
  for (;;) { web.handleClient(); delay(2); }
}

// ---- Bluetooth gamepad (2026-11-12; Bluepad32: classic BT + BLE pads, e.g. EasySMX X05 in Switch mode, Xbox, 8BitDo).
// Pairing: the page's "Pair controller" opens a 30 s search (/c?pair=1), the pad in its pairing mode connects and the
// bond is kept; after that, switching the pad on reconnects it with no search (the search shares the radio with the
// WiFi AP and starved it: 2026-11-12 BLE scan at full duty -> pings 500 ms, OTA dead). While a pad is live it owns drive
// and head (the page's sticks are ignored; buttons and settings still work). Map (Xbox positions):
//   left stick: forward / back, turn   right stick: head pitch / yaw   LB / RB: head roll   LT: beak (analog, or open while held)
//   full stick = the page's Stick top speed (RT unused)   B: Limp   A Walk, X Stance, Y Sit, Start Skate (from Limp: hold 0.6 s)
//   d-pad: Nod / Shake / Look around / Happy   Select: Quack   right stick click: Surprised
// Live = a report in the last 0.3 s (classic BT notices a dead link only after ~20 s); else web_ms ages and the loop
// zeroes the command after 0.5 s, as for the page.
ControllerPtr pad = nullptr;
static void plog(const char* fmt, ...) {
  char b[240]; va_list a; va_start(a, fmt); int n = vsnprintf(b, sizeof b, fmt, a); va_end(a); log_line(b, n, sizeof b);
}
static void pad_on(ControllerPtr c) {
  if (pad) { c->disconnect(); return; }  // one pad
  pad = c; const uint8_t* a = c->getProperties().btaddr;
  plog("pad: connected %s %02x:%02x:%02x:%02x:%02x:%02x\n", c->getModelName().c_str(), a[0], a[1], a[2], a[3], a[4], a[5]);
  c->playDualRumble(0, 200, 0x80, 0x40);
}
static void pad_off(ControllerPtr c) {
  if (c != pad) return;
  pad = nullptr; pad_live = false; cmd[0] = cmd[1] = cmd[2] = 0; head_in[0] = head_in[1] = head_in[2] = 0;
  plog("pad: disconnected\n");
}
static void pad_poll() {  // every loop step (50 Hz): BP32.update() copies the latest reports and runs the callbacks
  static uint32_t pair_until = 0, last_data = 0, hold_t[4] = {0}, rate_t = 0; static int reports = 0;
  static bool sent[4] = {false}, prev[6] = {false}; static float beak_last = -99;
  if (pair_req) { pair_req = false; BP32.enableNewBluetoothConnections(true); pair_until = millis() + 30000; plog("pad: pairing 30 s\n"); }
  if (pair_until && (int32_t)(millis() - pair_until) >= 0) { BP32.enableNewBluetoothConnections(false); pair_until = 0; plog("pad: pairing closed\n"); }
  pair_left = pair_until ? (pair_until - millis()) / 1000 + 1 : 0;
  BP32.update();
  if (!pad || !pad->isConnected() || !pad->isGamepad()) { pad_live = false; return; }
  if (pad->hasData()) { last_data = millis(); reports++; }
  if (millis() - rate_t >= 5000) { rate_t = millis(); plog("pad: %d reports / 5 s, battery %d | %s gamepad %d | LX %d LY %d RX %d RY %d LT %d RT %d btn 0x%04x misc 0x%02x dpad 0x%02x\n",
       reports, pad->battery(), pad->getModelName().c_str(), (int)pad->isGamepad(), pad->axisX(), pad->axisY(), pad->axisRX(),
       pad->axisRY(), pad->brake(), pad->throttle(), pad->buttons(), pad->miscButtons(), pad->dpad()); reports = 0; }
  pad_batt = pad->battery() * 100 / 255;
  bool was = pad_live; pad_live = millis() - last_data < 300;
  if (was && !pad_live) plog("pad: no report for 0.3 s\n");
  if (!pad_live) return;
  auto ax = [](int32_t v) { float x = constrain(v / 512.0f, -1.0f, 1.0f), DZ = 0.12f;
                            return fabsf(x) < DZ ? 0.0f : (x - copysignf(DZ, x)) / (1 - DZ); };
  const float spd = stick_top / 100.0f;  // full stick = the page's Stick top speed (user, 2026-11-12)
  // user 2026-11-13: left stick walks (fwd / back) and turns, right stick moves the head (as before 0699e4f);
  // RT held: the left stick poses the body instead (fwd = nose down, sideways = lean that way), RT pulled further crouches
  // (Switch-mode ZR is a button: tilt only), and the walk command is zero (body pose is a standing feature)
  float rt = pad->throttle() / 1023.0f; bool body_mod = WALK_BODY && (rt > 0.1f || pad->r2());
  if (body_mod) {
    cmd[0] = cmd[1] = cmd[2] = 0;
    body_in[0] = -22 * constrain((rt - 0.1f) / 0.9f, 0.0f, 1.0f); body_in[1] = 10 * ax(pad->axisX()); body_in[2] = -10 * ax(pad->axisY());
  } else {
    cmd[0] = -ax(pad->axisY()) * spd; cmd[1] = 0; cmd[2] = -ax(pad->axisX());
    body_in[0] = body_in[1] = body_in[2] = 0;
  }
  head_in[0] = ax(pad->axisRY()); head_in[1] = -ax(pad->axisRX()); head_in[2] = pad->l1() - pad->r1();  // full +-0.6 rad (user, 2026-11-12; was 0.6 of it)
  float beak = mouth_closed + (28 - mouth_closed) * (pad->l2() ? 1.0f : pad->brake() / 1023.0f);  // Switch-mode ZL is a button
  if (fabsf(beak - beak_last) >= 1) { mouth_req = beak; beak_last = beak; }
  web_ms = millis();
  bool limp = !policy && glide < 0 && !holding;
  if (pad->b() && !ota_busy) web_act = 'o';
  const bool mb[4] = {pad->a(), pad->x(), pad->y(), pad->miscStart()}; const char mc[4] = {'w', 's', 'k', 'K'};
  for (int i = 0; i < 4; i++) {  // modes: on press, or after a 0.6 s hold when limp
    if (!mb[i]) { hold_t[i] = 0; sent[i] = false; continue; }
    if (!hold_t[i]) hold_t[i] = millis();
    if (!sent[i] && !pad->b() && !ota_busy && (!limp || millis() - hold_t[i] >= 600)) {
      web_act = mc[i]; sent[i] = true; pad->playDualRumble(0, 120, 0x60, 0x30);
    }
  }
  uint8_t d = pad->dpad();
  const bool ab[6] = {bool(d & DPAD_UP), bool(d & DPAD_DOWN), bool(d & DPAD_LEFT), bool(d & DPAD_RIGHT), pad->miscSelect(), pad->thumbR()};
  const int ai[6] = {0, 1, 2, 6, 8, 4};
  for (int i = 0; i < 6; i++) { if (ab[i] && !prev[i]) an_req = ai[i]; prev[i] = ab[i]; }  // animations on press
}

const uint8_t MPU = 0x6A;  // LSM6DS3TR-C (the name kept from the MPU-6050 days)

// IMU leveling: rotation applied to every reading so that in stance the gravity reads as the sim's robot in stance
// (trunk 1.5 deg nose down, no roll). Corrects the board's mounting tilt and the accelerometer's offset; kept in NVS.
const float G_STANCE[3] = {0.0261f, 0.0002f, -0.9997f};  // sim: HOME held 3 s on flat ground (trunk frame)
float LVL[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

static void mpu_w(uint8_t r, uint8_t v) { Wire.beginTransmission(MPU); Wire.write(r); Wire.write(v); Wire.endTransmission(); }

// raw read -> robot frame: acc in g, gyro in rad/s (bias not removed)
static bool mpu_read(float acc[3], float gy[3], bool level = true) {
  Wire.beginTransmission(MPU); Wire.write(0x22);  // OUTX_L_G: gyro xyz, then accel xyz, little endian
  if (Wire.endTransmission(false) != 0 || Wire.requestFrom(MPU, (uint8_t)12) != 12) { imu_err++; return false; }
  int16_t v[6]; for (int i = 0; i < 6; i++) { v[i] = Wire.read(); v[i] |= Wire.read() << 8; }
  const float A = 0.122e-3f, G = 35e-3f * DEG_TO_RAD;  // +-4 g, +-1000 deg/s
  // mounted (2026-11-21, POPM-HAT): face down read up = sensor +y, upright up = sensor -z -> robot = (-y, -x, -z)
  acc[0] = -v[4] * A; acc[1] = -v[3] * A; acc[2] = -v[5] * A;
  gy[0] = -v[1] * G;  gy[1] = -v[0] * G;  gy[2] = -v[2] * G;
  // all zeros = not really reading: gravity would go NaN and the policy twitch
  if (acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2] < 0.04f) { imu_err++; return false; }
  imu_ok_ms = millis();
  for (int j = 0; j < 3; j++) { araw[j] = acc[j]; acc[j] = (acc[j] - ACAL[j]) * ACAL[3 + j]; }
  wnow = sqrtf(gy[0] * gy[0] + gy[1] * gy[1] + gy[2] * gy[2]);
  if (level) for (float* x : {acc, gy}) {
    float y[3]; for (int i = 0; i < 3; i++) y[i] = LVL[3 * i] * x[0] + LVL[3 * i + 1] * x[1] + LVL[3 * i + 2] * x[2];
    memcpy(x, y, sizeof y);
  }
  return true;
}

// WHO_AM_I, then config (power-on: both sensors off, reads all zeros). No reply -> no writes, so a
// dead IMU costs one I2C transaction (the loop re-runs this once a second while the IMU is not answering)
static bool imu_wake(bool verbose) {
  Wire.beginTransmission(MPU); Wire.write(0x0F); Wire.endTransmission(false);
  Wire.requestFrom(MPU, (uint8_t)1);
  int who = Wire.available() ? Wire.read() : -1;
  if (verbose) Serial.printf("imu: WHO_AM_I 0x%02x\n", who);
  if (who < 0) return false;
  mpu_w(0x12, 0x44);  // CTRL3_C: block data update, address auto-increment
  mpu_w(0x10, 0x68);  // CTRL1_XL: 416 Hz, +-4 g
  mpu_w(0x17, 0xC0);  // CTRL8_XL: accel LPF2 at ODR/9 ~46 Hz (the MPU's DLPF was ~44 Hz)
  mpu_w(0x11, 0x68);  // CTRL2_G: 416 Hz, +-1000 deg/s
  mpu_w(0x13, 0x02); mpu_w(0x15, 0x03);  // CTRL4_C LPF1_SEL_G + CTRL6_C FTYPE 11: gyro LPF1 (narrowest at 416 Hz)
  return true;
}

static bool imu_calibrate();
static void imu_begin() {
  Wire.begin(6, 7, 400000);
  imu_wake(true);
  prefs.begin("duck");
  cmargin = prefs.getUChar("cm", cmargin);
  head_speed = prefs.getUChar("hs", head_speed);
  back_max = min(40, (int)prefs.getUChar("bk", back_max));
  turn_max = constrain((int)prefs.getUChar("tm", turn_max), 20, 100);
  neck_trim = min(20, (int)prefs.getUChar("nt", neck_trim));
  stick_top = constrain((int)prefs.getUChar("vm", stick_top), 5, 60);
  vol = min(100, (int)prefs.getUChar("vol", vol));
  song_mel = prefs.getBool("mel", false); song_tr = constrain((int)prefs.getChar("tr", 0), -24, 24);
  song_sp = constrain((int)prefs.getUChar("sp", 100), 25, 200);
  { uint8_t sy[6]; if (prefs.getBytes("syn", sy, 6) == 6) for (int k = 0; k < 6; k++) syn[k] = constrain(sy[k], SYN_LO[k], SYN_HI[k]); }
  cslope = prefs.getUChar("cs", cslope);
  jspeed = prefs.getUChar("js", jspeed);
  hslope = prefs.getUChar("hcs", hslope); hmargin = prefs.getUChar("hcm", hmargin); hspeed = prefs.getUChar("hjs", hspeed);
  if (prefs.getBytes("lvl", LVL, sizeof LVL) == sizeof LVL) Serial.println("imu: leveling loaded");
  mouth_closed = constrain(prefs.getFloat("mcl", 0), -20.0f, 10.0f);
  float ac[6];
  if (prefs.getBytes("acal", ac, sizeof ac) == sizeof ac && acal_ok(ac)) { memcpy(ACAL, ac, sizeof ac);
    Serial.printf("imu: accel calibration loaded, offset %.3f %.3f %.3f g, gain %.3f %.3f %.3f\n", ac[0], ac[1], ac[2], ac[3], ac[4], ac[5]); }
  if (!isfinite(LVL[0] + LVL[1] + LVL[2] + LVL[3] + LVL[4] + LVL[5] + LVL[6] + LVL[7] + LVL[8])) {
    for (int i = 0; i < 9; i++) LVL[i] = i % 4 == 0;
    prefs.remove("lvl"); Serial.println("imu: stored leveling was NaN, cleared (level again)");
  }
  delay(100);
  for (int k = 0; k < 20 && !imu_calibrate(); k++) delay(250);  // wait (up to ~13 s) for the robot to be still
}

// gyro bias + gravity from 0.4 s of still readings (blocks the loop that long); kept the old ones if it moved
static bool imu_calibrate() {
  float a[3], g[3], sa[3] = {0}, sg[3] = {0}, g0[3], spread = 0; int n = 0;
  for (int k = 0; k < 200; k++, delay(2))
    if (mpu_read(a, g)) {
      if (!n) memcpy(g0, g, sizeof g0);
      for (int j = 0; j < 3; j++) { sg[j] += g[j]; sa[j] += a[j]; spread = max(spread, fabsf(g[j] - g0[j])); }
      n++;
    }
  if (!n) { Serial.println("imu: no reply"); return false; }
  if (spread > 0.15f) { Serial.printf("imu: moving (gyro spread %.2f rad/s), calibration kept\n", spread); return false; }
  float m = sqrtf(sa[0] * sa[0] + sa[1] * sa[1] + sa[2] * sa[2]);
  for (int j = 0; j < 3; j++) { gbias[j] = sg[j] / n; grav[j] = -sa[j] / m; }
  imu_cal = true;
  Serial.printf("imu: |acc| %.3f g, gravity %.2f %.2f %.2f, gyro bias %.4f %.4f %.4f rad/s, leveling %.1f deg\n", m / n,
                grav[0], grav[1], grav[2], gbias[0], gbias[1], gbias[2], acosf(constrain(LVL[8], -1.0f, 1.0f)) * RAD_TO_DEG);
  return true;
}

// level: robot in Stance on flat ground, still. LVL = rotation taking the measured gravity to G_STANCE (Rodrigues).
// imu_level(G_FLAT): robot limp, trunk resting flat on the hip yaw servos (a rigid reference: no backlash / sag).
static void imu_level(const float* tgt = G_STANCE) {
  float a[3], g[3], sa[3] = {0}, s2 = 0; int n = 0;
  for (int k = 0; k < 200; k++, delay(2))
    if (mpu_read(a, g, false)) { for (int j = 0; j < 3; j++) sa[j] += a[j]; s2 = max(s2, fabsf(g[0]) + fabsf(g[1]) + fabsf(g[2])); n++; }
  if (!n || s2 > 0.3f) { Serial.println("imu: level refused (no reply or moving)"); return; }
  float m = sqrtf(sa[0] * sa[0] + sa[1] * sa[1] + sa[2] * sa[2]), u[3], w[3] = {tgt[0], tgt[1], tgt[2]};
  for (int j = 0; j < 3; j++) u[j] = -sa[j] / m;
  float v[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
  float c = u[0] * w[0] + u[1] * w[1] + u[2] * w[2], f = 1 / (1 + c);
  float K[9] = {0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0};
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
    float kk = 0; for (int l = 0; l < 3; l++) kk += K[3 * i + l] * K[3 * l + j];
    LVL[3 * i + j] = (i == j) + K[3 * i + j] + kk * f;
  }
  prefs.putBytes("lvl", LVL, sizeof LVL);
  Serial.printf("imu: leveled, measured %.3f %.3f %.3f -> %.3f %.3f %.3f (%.1f deg)\n", u[0], u[1], u[2], w[0], w[1], w[2],
                acosf(constrain(c, -1.0f, 1.0f)) * RAD_TO_DEG);
  imu_calibrate();  // gyro bias and gravity in the leveled frame
}

// complementary filter: rotate grav by the gyro, pull it a little toward -acc (accel reads +1 g up at rest)
static void imu_step(float dt) {
  float a[3], g[3];
  if (!mpu_read(a, g)) return;
  for (int j = 0; j < 3; j++) gyro[j] = g[j] - gbias[j];
  float c[3] = {grav[1] * gyro[2] - grav[2] * gyro[1], grav[2] * gyro[0] - grav[0] * gyro[2],
                grav[0] * gyro[1] - grav[1] * gyro[0]};  // d grav / dt = grav x omega
  float m = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
  float k = (m > 0.8f && m < 1.2f) ? 0.02f : 0;  // ponytail: fixed blend, trust accel only near 1 g
  for (int j = 0; j < 3; j++) grav[j] += c[j] * dt + k * (-a[j] / (m > 0 ? m : 1) - grav[j]);
  m = sqrtf(grav[0] * grav[0] + grav[1] * grav[1] + grav[2] * grav[2]);
  for (int j = 0; j < 3; j++) grav[j] /= m;
}

// ---- policies: walk (upright) and stand (get-up), float32 from flash, as torch; tilt > 45 deg -> stand, settled upright -> walk
// (the sim playground's auto switch; last action zeroed on a switch, stand gets a zero twist command)
// obs (61) = gyro, gravity, q - home, qd, last action (policy joint order), cmd vx vy wz, head pose cmd (4), body (6)
// skate (63): the same with zero head / body commands + the swizzle clock sin / cos (SKATE_HZ, from the steps since K)
const float UNIT = 0.2933f * DEG_TO_RAD;  // rad / count
struct Net { const char* name; const int* sizes; const float *mean, *den; const int8_t* w[4]; const float *s[4], *b[4], *tobs, *tact; int ntest; };  // w: int8, row scale s
Net nets[3] = {
  {"walk", walk_sizes, walk_mean, walk_den, {walk_w0, walk_w1, walk_w2, walk_w3}, {walk_s0, walk_s1, walk_s2, walk_s3}, {walk_b0, walk_b1, walk_b2, walk_b3},
   walk_test_obs, walk_test_act, WALK_NTEST},
  {"stand", stand_sizes, stand_mean, stand_den, {stand_w0, stand_w1, stand_w2, stand_w3}, {stand_s0, stand_s1, stand_s2, stand_s3}, {stand_b0, stand_b1, stand_b2, stand_b3},
   stand_test_obs, stand_test_act, STAND_NTEST},
  {"skate", skate_sizes, skate_mean, skate_den, {skate_w0, skate_w1, skate_w2, skate_w3}, {skate_s0, skate_s1, skate_s2, skate_s3}, {skate_b0, skate_b1, skate_b2, skate_b3},
   skate_test_obs, skate_test_act, SKATE_NTEST}};
const float SKATE_HZ = 1.2f;  // robot.SKATE_SWIZZLE_HZ
int pol_idx[14];  // index into IDS per policy joint
float last_act[14], prev_act[14]; uint32_t pol_us = 0; bool pol_log = true, pos_log = false;  // L lines on by default: every walk logged (logs/robot/)
// prev_act: the action before last_act, obs 61-74 of a 75-input net (MICRODUCK_PREV_ACTION; zeroed with last_act)
int retry = 0;          // get-up retry: steps of limp left before the policy resumes (fallen block)
bool obs_dump = false;  // 'O': print the next policy step's full observation (61) and raw action (14) once ("O net ...")

// one RAM slot (per layer, sized for the largest net) holding the active net's weights; a net switch copies it in from
// flash (~133 KB, a few ms, once per switch). 2026-11-08: walk + stand at 133 KB each don't both fit next to WiFi;
// from flash a step took 7.5 ms (cache bound), from RAM 2.3 ms
static size_t slot_bytes[4]; static const Net* slot_net = nullptr; uint32_t slot_swap_us = 0;
static void infer(const Net& n, const float* obs, float* out) {
  static float A[128], B[128]; float *x = A, *y = B;
  const int8_t* W[4];
  if (slot_net != &n) {
    if (sid_state == 2) sid_state = 0;   // a sysid test's data lived in the slot: gone now
    uint32_t t0 = micros();
    for (int l = 0; l < 4; l++) if (slot[l]) memcpy(slot[l], n.w[l], (size_t)n.sizes[l] * n.sizes[l + 1]);
    slot_net = &n; slot_swap_us = micros() - t0;
  }
  for (int l = 0; l < 4; l++) W[l] = slot[l] ? slot[l] : n.w[l];
  for (int i = 0; i < n.sizes[0]; i++) x[i] = (obs[i] - n.mean[i]) / n.den[i];
  for (int l = 0; l < 4; l++) {
    int n_in = n.sizes[l], n_out = n.sizes[l + 1];
    for (int j = 0; j < n_out; j++) {
      const int8_t* w = W[l] + j * n_in; float acc = 0;
      for (int i = 0; i < n_in; i++) acc += w[i] * x[i];
      acc = acc * n.s[l][j] + n.b[l][j];
      y[j] = (l < 3 && acc <= 0) ? expm1f(acc) : acc;  // ELU between layers
    }
    float* t = x; x = y; y = t;
  }
  memcpy(out, x, 14 * sizeof(float));
}

static void policy_begin() {  // check each net against torch on its test vectors
  for (int k = 0; k < 14; k++) for (int i = 0; i < N; i++) if (IDS[i] == pol_id[k]) pol_idx[k] = i;
  Serial.print("stance counts:");
  for (int k = 0; k < 14; k++) {  // the policies' home pose in counts (IDS order), clamped like a policy goal
    STANCE[pol_idx[k]] = constrain(lroundf(pol_zero[k] + pol_dir[k] * pol_home[k] / UNIT), pol_lo[k], pol_hi[k]);
    Serial.printf(" %d:%u", IDS[pol_idx[k]], STANCE[pol_idx[k]]);
  }
  Serial.println();
  for (int k = 0; k < 14; k++) {
    // not clamped to pol_lo / pol_hi: those are the nets' range, the sit goes past it (hip pitch 140, roll 20)
    sit_key[0][pol_idx[k]] = lroundf(pol_zero[k] + pol_dir[k] * sit_squat[k] / UNIT);
    sit_key[1][pol_idx[k]] = lroundf(pol_zero[k] + pol_dir[k] * sit_cradle[k] / UNIT);
  }
  {  // the shared RAM slot, layer by layer, largest first, while RAM_RESERVE stays free; the rest is read from flash
    const size_t RAM_RESERVE = 80000;
    size_t bytes[4] = {0}, total = 0; int order[4] = {0, 1, 2, 3};
    for (int l = 0; l < 4; l++) for (auto& n : nets) bytes[l] = max(bytes[l], (size_t)n.sizes[l] * n.sizes[l + 1]);
    std::sort(order, order + 4, [&](int a, int b) { return bytes[a] > bytes[b]; });
    for (int l : order)
      if (heap_caps_get_free_size(MALLOC_CAP_INTERNAL) >= bytes[l] + RAM_RESERVE &&
          (slot[l] = (int8_t*)heap_caps_malloc(bytes[l], MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT))) { total += bytes[l]; slot_bytes[l] = bytes[l]; }
    Serial.printf("policy RAM slot: layers %c%c%c%c in RAM (%u bytes), %u bytes internal heap free\n", slot[0] ? '0' : '-',
                  slot[1] ? '1' : '-', slot[2] ? '2' : '-', slot[3] ? '3' : '-', (unsigned)total,
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
  }
  pol_err = 0;
  for (auto& n : nets) {
    float out[14], err = 0; uint32_t t0 = micros();
    for (int t = 0; t < n.ntest; t++) {
      infer(n, n.tobs + t * n.sizes[0], out);
      for (int j = 0; j < 14; j++) err = max(err, fabsf(out[j] - n.tact[t * 14 + j]));
    }
    boot_us[&n - nets] = (micros() - t0 - slot_swap_us) / n.ntest;
    Serial.printf("policy %s: %lu us / step (+ %lu us to load it into RAM once), max |action - torch| %.1e\n", n.name,
                  boot_us[&n - nets], slot_swap_us, err);
    pol_err = max(pol_err, err);
  }
  Serial.printf("policy: %s\n", pol_err < 1e-3f ? "ok" : "MISMATCH: walking disabled");
}

static void policy_step(bool live, bool dry = false) {
  float obs[75] = {0}, act[14];
  float tilt = acosf(constrain(-grav[2], -1.0f, 1.0f)) * RAD_TO_DEG;
  // stand -> walk only once settled: tilt < 12 deg and trunk rate < 1 rad/s for 0.2 s. Handing over at the first
  // tilt < 18 (2026-11-06) gave the walk net a robot still pitching forward at 1-3 rad/s, which then ran to catch itself
  static int upright = 0;
  upright = tilt < 12 && gyro[0] * gyro[0] + gyro[1] * gyro[1] + gyro[2] * gyro[2] < 1.0f ? upright + 1 : 0;
  int want = net == 2 ? 2 : net == 0 ? (tilt > 45) : !(upright >= 10);
  static float hprev[14]; static uint32_t last_ms = 0;
  bool fresh = millis() - last_ms > 40;  // first step of a walk: no previous head command
  if (!dry) last_ms = millis();
  if (!dry && want != net) {
    net = want; memset(last_act, 0, sizeof last_act); memset(prev_act, 0, sizeof prev_act); fresh = true;
    Serial.printf("policy: %s (tilt %.0f deg)\n", nets[net].name, tilt);
  }
  memcpy(obs, gyro, 12); memcpy(obs + 3, grav, 12);
  for (int k = 0; k < 14; k++) {
    int i = pol_idx[k];
    obs[6 + k] = pol_dir[k] * ((int)pos[i] - pol_zero[k]) * UNIT - pol_home[k];
    // joint speed = position change over the last step (the RX-28 speed register holds a value ~120 ms: useless)
    obs[20 + k] = pol_dir[k] * ((int)pos[i] - (int)prev_pos[i]) * UNIT / (PERIOD_US * 1e-6f);
    obs[34 + k] = last_act[k];
    // walk net trained with MICRODUCK_HEAD_CMD (gen_policy walk=<ckpt>:head_cmd): head joints read as its last command
    // and that command's change per step, not the encoder (the measured head let it ratchet the neck forward)
    if (WALK_HEAD_CMD && net == 0 && k >= 5 && k <= 8) {
      obs[6 + k] = last_act[k];
      obs[20 + k] = fresh ? 0 : (last_act[k] - hprev[k]) / (PERIOD_US * 1e-6f);
      if (!dry) hprev[k] = last_act[k];
    }
  }
  if (live) {  // twist command (walk only); head pitch / yaw command as the sim playground's head stick
    // walk vx +-0.4: the walk net (walk_slow04) trains at the full +-0.4 m/s command range
    // backward: capped at the Setup tab's back_max (default 0: stick back = stand)
    if (net == 0) { obs[48] = constrain(cmd_f[0], -back_max / 100.0f, 0.4f); obs[49] = cmd_f[1]; obs[50] = constrain(cmd_f[2], -1.0f, 1.0f) * turn_max / 100.0f; static float nt_f = 0; nt_f += constrain(neck_trim - nt_f, -0.4f, 0.4f); obs[51] = nt_f * (PI / 180); }  // trim slewed 20 deg/s: a step jolted the legs (log 2026-11-11)  // full stick = the turn cap
    if (net == 2) { obs[48] = constrain(cmd_f[0], -0.4f, 0.6f); obs[50] = constrain(cmd_f[2], -0.8f, 0.8f); }
    else { obs[52] = head_f[0] * 1.10f; obs[53] = head_f[1] * 1.40f; obs[54] = constrain((head_f[1] * ROLL_MIX + head_f[2]) * 0.31f, -0.31f, 0.31f); }  // roll cmd range +-0.31
  }
  if (WALK_BODY && net == 0) { obs[57] = body_f[0]; obs[58] = body_f[1]; obs[59] = body_f[2]; }  // body (x, y, z, roll, pitch, yaw): 0 unless an animation, standing
  if (nets[net].sizes[0] == 75) for (int k = 0; k < 14; k++) obs[61 + k] = prev_act[k];
  if (net == 2) {
    float ph = 2 * PI * SKATE_HZ * skate_tick * (PERIOD_US * 1e-6f);
    obs[61] = sinf(ph); obs[62] = cosf(ph);
    if (!dry) skate_tick++;
  }
  uint32_t t0 = micros();
  infer(nets[net], obs, act);
  pol_us = micros() - t0;
  if (dry) {  // print obs and the targets it would send; moves nothing
    Serial.print("obs"); for (int i = 0; i < nets[net].sizes[0]; i++) Serial.printf("%s%.3f", i % 14 == 6 ? "\n  " : " ", obs[i]);
    Serial.print("\nact"); for (int k = 0; k < 14; k++) Serial.printf(" %.3f", act[k]);
    Serial.print("\ntarget (id:count, now)");
    for (int k = 0; k < 14; k++) Serial.printf(" %d:%ld(%d)", pol_id[k],
      constrain(lroundf(pol_zero[k] + pol_dir[k] * (pol_home[k] + act[k]) / UNIT), pol_lo[k], pol_hi[k]), pos[pol_idx[k]]);
    Serial.println();
    return;
  }
  memcpy(prev_act, last_act, sizeof act); memcpy(last_act, act, sizeof act);
  if (obs_dump) {  // one shot, on request: the exact net input and output of this step (sim-vs-robot comparison)
    obs_dump = false;
    Serial.printf("O net %d obs", net);
    for (int j = 0; j < 61; j++) Serial.printf(" %.4f", obs[j]);
    Serial.print(" act");
    for (int j = 0; j < 14; j++) Serial.printf(" %.4f", act[j]);
    Serial.println();
  }
  if (pol_log) {  // one line per step (light: the full obs pushed the step past 20 ms): net, gyro, gravity, cmd vx wz,
    // then q - home and action for the pitch joints l hip / knee / ankle, neck, r hip / knee / ankle (policy order),
    // then (2026-11-06, appended so the first 26 fields keep their place) l hip yaw, l hip roll, r hip yaw, r hip roll,
    // then (2026-11-11) head pitch, head yaw, head roll
    static const int PJ[14] = {2, 3, 4, 5, 11, 12, 13, 0, 1, 9, 10, 6, 7, 8};
    char b[512];
    int n = snprintf(b, sizeof b, "L %lu %d %.2f %.2f %.2f %.3f %.3f %.3f %.2f %.2f", millis(), net, obs[0], obs[1], obs[2],
                     obs[3], obs[4], obs[5], obs[48], obs[50]);
    for (int j : PJ) if (n < (int)sizeof b) n += snprintf(b + n, sizeof b - n, " %.2f %.2f", obs[6 + j], act[j]);
    if (n < (int)sizeof b) n += snprintf(b + n, sizeof b - n, "\r\n");
    log_line(b, n, sizeof b);
  }
  for (int k = 0; k < 14; k++) {  // target = home + action, clipped to the joint range (the sim's goal clip)
    // the nets drive the head too: walking, the backlash walks tilt it back ~12 deg neck / ~11 deg head pitch to balance
    // (an override to home + head command, 42d4777, made the robot fall forward). The head stick is the pose command.
    float a = act[k];
    goal[pol_idx[k]] = constrain(lroundf(pol_zero[k] + pol_dir[k] * (pol_home[k] + a) / UNIT), pol_lo[k], pol_hi[k]);
  }
}

static uint8_t chk(const uint8_t* p, int n) { int s = 0; for (int i = 2; i < n; i++) s += p[i]; return ~s & 0xFF; }

static void send(const uint8_t* pkt, int n) {
  while (bus.available()) bus.read();
  bus.write(pkt, n); bus.flush();
}

// READ_DATA, returns params length or -1; skips a half-duplex echo if there is one
static int read_reg(uint8_t id, uint8_t addr, uint8_t len, uint8_t* out, uint32_t timeout_us = 800) {
  uint8_t pkt[8] = {0xFF, 0xFF, id, 4, 0x02, addr, len, 0};
  pkt[7] = chk(pkt, 7);
  send(pkt, 8);
  uint8_t buf[64]; int got = 0, want = 6 + len; uint32_t t0 = micros();
  while (micros() - t0 < timeout_us && got < (int)sizeof buf) {
    if (bus.available()) buf[got++] = bus.read();
    for (int s = 0; s + want <= got; s++)
      if (buf[s] == 0xFF && buf[s + 1] == 0xFF && buf[s + 2] == id && buf[s + 3] == len + 2 && buf[s + 4] != 0x02 &&
          chk(buf + s, want - 1) == buf[s + want - 1]) {
        last_err = buf[s + 4]; memcpy(out, buf + s + 5, len); return len;
      }
  }
  return -1;
}

static void write1(uint8_t id, uint8_t addr, uint8_t v) {  // WRITE_DATA, 1 byte, reply ignored
  uint8_t pkt[8] = {0xFF, 0xFF, id, 4, 0x03, addr, v, 0};
  pkt[7] = chk(pkt, 7); send(pkt, 8); delayMicroseconds(300);
}

static void sync_goal() {  // SYNC_WRITE goal position (30, 2 bytes) to all, no reply
  float rest = ((int)mouth_goal - 512) * 0.2933f;   // the mouth holds its own goal in every mode, + an animation's opening
  goal[MO] = mouth_open > 0.005f ? mouth_counts(rest + mouth_open * (MOUTH_MAX_DEG - rest)) : mouth_goal;
  // the voice follows the mouth as it really moves (read every step), not its goal: the sound stays with the bill
  float mdeg = ((int)(mouth_ok ? pos[MO] : goal[MO]) - 512) * 0.2933f;
  v_mouth = constrain((mdeg - mouth_closed) / (MOUTH_MAX_DEG - mouth_closed), 0.0f, 1.0f); v_voice = anim;
  if (notes_now() || v_song_top) sing_last = millis();
  if (millis() - sing_last < 300) v_mouth = 0;   // singing opens the beak: no quack of its own
  int i0 = legs_limp && !policy ? 10 : 0, cnt = N - i0;   // legs limp: no leg goals (they would re-enable torque)
  uint8_t pkt[8 + 3 * N]; int k = 0;
  pkt[k++] = 0xFF; pkt[k++] = 0xFF; pkt[k++] = 0xFE; pkt[k++] = 3 * cnt + 4; pkt[k++] = 0x83; pkt[k++] = 30; pkt[k++] = 2;
  for (int i = i0; i < N; i++) { pkt[k++] = IDS[i]; pkt[k++] = goal[i] & 0xFF; pkt[k++] = goal[i] >> 8; }
  pkt[k] = chk(pkt, k); send(pkt, k + 1);
}

static void write2(uint8_t id, uint8_t addr, uint16_t v) {
  uint8_t pkt[9] = {0xFF, 0xFF, id, 5, 0x03, addr, (uint8_t)(v & 0xFF), (uint8_t)(v >> 8), 0};
  pkt[8] = chk(pkt, 8); send(pkt, 9); delayMicroseconds(300);
}

// write torque enable to all, then read each back and rewrite the ones that didn't take (a dropped write left ID 12 on
// after 'o'), up to 3 attempts. Commands / faults only: ~0.5 ms per servo, more for one that doesn't answer
static void torque_all(uint8_t on) {
  for (int i = 0; i < N; i++) write1(IDS[i], 24, on);
  for (int i = 0; i < N; i++) {
    if (i == MO && !mouth_ok) continue;
    uint8_t p[1]; int k = 0;
    for (; k < 3; k++) {
      if (read_reg(IDS[i], 24, 1, p) == 1 && p[0] == on) { tq_en[i] = on; break; }
      write1(IDS[i], 24, on);
    }
    if (k) Serial.printf("torque: ID %d did not take, retried%s\n", IDS[i], k == 3 ? " (still not confirmed)" : "");
  }
}

static void apply_head() {  // the head settings to HP / HY / HR (RAM registers)
  uint16_t sp = hspeed ? min(1023, (int)lroundf(hspeed * 8.594f)) : 0;
  for (int i : {HP, HY, HR}) {
    uint8_t sl = i == HY ? min(128, hslope * 2) : hslope;   // yaw half as stiff: full-speed steps went "taktaktak"
    write1(IDS[i], 28, sl); write1(IDS[i], 29, sl); write1(IDS[i], 26, hmargin); write1(IDS[i], 27, hmargin);
    write2(IDS[i], 32, i == HY ? (sp ? min(sp, head_yaw_cap()) : head_yaw_cap()) : sp);
  }
  if (mouth_ok) {  // the mouth follows the head's stiffness and dead band (its own speed and torque limit)
    write1(IDS[MO], 28, hslope); write1(IDS[MO], 29, hslope); write1(IDS[MO], 26, hmargin); write1(IDS[MO], 27, hmargin);
  }
}

static void servo_settings() {  // every servo's RAM settings from the current setup (start_stance; after a sysid test)
  for (int i = 0; i < N; i++) {  // speed cap (legs), full torque, slope 32 (RAM; resets a neck play test 'n' left stiff)
    uint8_t sl = i < 10 ? cslope : 32;  // legs: the slope setting; head: 32 (yaw 64 below)
    write2(IDS[i], 32, i < 10 ? jspeed_reg() : 0); write2(IDS[i], 34, 1023); write1(IDS[i], 28, sl); write1(IDS[i], 29, sl);
    write1(IDS[i], 26, cmargin); write1(IDS[i], 27, cmargin);
  }
  apply_head();
  if (mouth_ok) { write2(IDS[MO], 32, MOUTH_SPEED); write2(IDS[MO], 34, MOUTH_TQ); }
}

static float sid_offset(float t) {  // the test profile, degrees from the base goal
  float A = sid_a, T = sid_T, ramp = constrain(min(t, T - t) / 0.5f, 0.0f, 1.0f);   // 0.5 s fade in / out
  if (sid_k == 's') return t < 0.5f || t > T - 0.5f ? 0 : (fmodf(t - 0.5f, 2.0f) < 1.0f ? A : -A);
  if (sid_k == 'w') { float u = t / T; return A * (u < 0.25f ? 4 * u : u < 0.75f ? 2 - 4 * u : 4 * u - 4); }
  const float f0 = 0.5f, k = logf(sid_f / f0) / T;   // exponential chirp f0 -> sid_f over T
  return ramp * A * sinf(2 * PI * f0 * (expf(k * t) - 1) / k);
}

static void run_sysid() {  // blocking: the 50 Hz loop pauses, every other servo holds its last goal
  int j = sid_req; sid_req = -1;
  // the buffer: the nets' RAM slot (its largest layer, 64 KB), idle while holding; the heap has no room next to WiFi
  // (38 KB free, 14 KB largest block on 2026-11-10). The next net start reloads its weights (slot_net = nullptr below).
  int big = -1; for (int l = 0; l < 4; l++) if (slot[l] && (big < 0 || slot_bytes[l] > slot_bytes[big])) big = l;
  sid_div = max(1, sid_hz / 100);
  float per_sample = 6 + 12.0f / sid_div;   // bytes: goal / pos / load + the IMU's share
  sid_cap = big < 0 ? 0 : min(SID_MAX, (int)((slot_bytes[big] - 64) / per_sample));
  int n = min(sid_cap, (int)(sid_T * sid_hz));
  sid_m = n / sid_div + 1;
  sid_buf = big >= 0 && n >= 10 ? (int16_t*)slot[big] : nullptr;
  if (sid_buf) slot_net = nullptr;
  if (!sid_buf || n < 10) { sid_state = -1; Serial.printf("sysid: no room (%d samples fit)\n", sid_cap); return; }
  sid_lo = 0; sid_hi = 1023;
  for (int k = 0; k < 14; k++) if (pol_idx[k] == j) { sid_lo = pol_lo[k]; sid_hi = pol_hi[k]; }
  if (j == MO) { sid_lo = mouth_counts(mouth_closed); sid_hi = mouth_counts(MOUTH_MAX_DEG); }
  sid_j = j; sid_base = goal[j]; sid_over = 0; sid_state = 1;
  uint8_t id = IDS[j];
  write1(id, 28, sid_sl); write1(id, 29, sid_sl); write1(id, 26, sid_mg); write1(id, 27, sid_mg); write2(id, 32, 0);  // test slope / dead band, no cap
  Wire.setClock(400000);   // the IMU read in ~0.45 ms instead of ~1.8 (MPU-6050 fast mode); back to 100 kHz after
  uint32_t per = 1000000 / sid_hz, t0 = micros(), next = t0;
  for (int i = 0; i < n; i++) {
    while ((int32_t)(micros() - next) < 0) {}
    uint16_t g = constrain((int)sid_base + (int)lroundf(sid_offset(i / (float)sid_hz) / 0.2933f), (int)sid_lo, (int)sid_hi);
    write2(id, 30, g);
    uint8_t p[6]; int16_t ps = -1, ld = 0;
    if (read_reg(id, 36, 6, p, 1500) == 6) { ps = p[0] | p[1] << 8; int l = p[4] | p[5] << 8; ld = (l & 1024) ? -(l & 1023) : l; }
    sid_buf[3 * i] = g; sid_buf[3 * i + 1] = ps; sid_buf[3 * i + 2] = ld;
    if (i % sid_div == 0) {   // the trunk's motion (the fixture / body give): calibrated, leveled, robot frame
      float a[3], w[3]; int16_t* q = sid_buf + 3 * n + 6 * (i / sid_div);
      if (mpu_read(a, w)) for (int c = 0; c < 3; c++) { q[c] = lroundf(a[c] * 1000); q[3 + c] = lroundf((w[c] - gbias[c]) * 1000); }
      else for (int c = 0; c < 6; c++) q[c] = INT16_MIN;
    }
    next += per;
    if ((int32_t)(micros() - next) > (int32_t)per) sid_over++;
  }
  sid_us = micros() - t0; Wire.setClock(100000);
  write2(id, 30, sid_base); goal[j] = sid_base; servo_settings();
  sid_n = n; sid_state = 2; loop_resync = true;
  Serial.printf("sysid: ID %d '%c' a %.1f f %.1f T %.1f at %d Hz: %d samples, %lu late, %lu us\n", id, sid_k, sid_a, sid_f, sid_T,
                sid_hz, n, sid_over, sid_us);
}

static void start_stance(bool sit = false) {  // glide to stance from the current goal if holding, else from here (no jump at torque-on)
  // (not from the measured positions while holding: they sag under load, and every restart would keep the sag)
  if (!holding || legs_limp) memcpy(goal, pos, sizeof pos);   // (limp legs: from where they lie)
  legs_limp = false;
  memcpy(from, goal, sizeof goal);
  servo_settings();
  // head yaw: full speed hit each 20 ms goal step and stopped ("taktaktak"); capped speed (1.5x the stick's, the stick
  // asks head_speed deg/s) and a softer slope glide between steps
  sync_goal(); torque_all(1); holding = true; glide = 0; sitting = sit;
  Serial.println(sit ? "sit: stance, squat, then down over 3 s" : "stance: gliding over 3 s");
}

// ---- the voice (core 0): MAX98357A on I2S, 16 kHz. voice.h makes the quacks; this task only feeds the DMA (its blocking
// write paces the loop) and keeps the amp shut down while silent (no hiss)
const int I2S_BCLK = 10, I2S_LRC = 11, I2S_DIN = 12, AMP_SD = 9;
static void sing_arg() {
  if (!web.hasArg("h")) return;
  uint32_t sq = web.arg("s").toInt();
  if (sq < sing_seq && sing_seq - sq < 60000) return;   // overtaken by a newer one (a page reload restarts it: let that through)
  sing_seq = sq;
  String h = web.arg("h"); uint32_t p = 0; int k = 0;
  for (int i = 0; i < (int)h.length() && k < 4;) {
    int j = h.indexOf(',', i); if (j < 0) j = h.length();
    int n = h.substring(i, j).toInt(); if (n > 0 && n < 128) p |= (uint32_t)n << (8 * k++);
    i = j + 1;
  }
  v_notes = p; sing_ms = millis();
}

static void voice_task(void*) {
  i2s_config_t c = {};
  c.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX); c.sample_rate = VOICE_RATE; c.bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT;
  c.channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT;   // stereo, same sample in both: the amp plays whichever slot it picks
  c.communication_format = I2S_COMM_FORMAT_STAND_I2S; c.dma_buf_count = 4; c.dma_buf_len = 256; c.tx_desc_auto_clear = true;
  i2s_pin_config_t pins = {}; pins.mck_io_num = I2S_PIN_NO_CHANGE; pins.bck_io_num = I2S_BCLK; pins.ws_io_num = I2S_LRC;
  pins.data_out_num = I2S_DIN; pins.data_in_num = I2S_PIN_NO_CHANGE;
  if (i2s_driver_install(I2S_NUM_0, &c, 0, nullptr) != ESP_OK || i2s_set_pin(I2S_NUM_0, &pins) != ESP_OK) {
    Serial.println("voice: I2S failed"); vTaskDelete(nullptr);
  }
  pinMode(AMP_SD, OUTPUT); digitalWrite(AMP_SD, LOW);
  static Voice v; int16_t m[128], st[256]; bool amp = false;
  for (;;) {
    int s = v_say; if (s >= 0) { v_say = -1; v.say(s); }
    v.sp.att = syn[0] * 1e-3f; v.sp.rel = syn[1] * 1e-3f; v.sp.scoop = syn[2] * 0.01f; v.sp.vib = syn[3] * 1e-3f;
    v.sp.breath = syn[4] * 0.01f; v.sp.tone = syn[5] * 0.01f;
    v.sing(notes_now());
    v.mel = song_mel; v.tr = song_tr; v.speed = song_sp * 0.01f;
    int sr = song_req; if (sr != -2) { song_req = -2; if (sr >= 0) v.play(&SONGS[sr]); else v.stop(); }
    song_now = v.song ? (int)(v.song - SONGS) : -1; v_song_top = v.song_top();
    uint32_t t0 = micros();
    bool on = v.render(m, 128, v_mouth, v_voice, vol / 100.0f);
    static float ld = 0; ld += ((micros() - t0) / 80.0f - ld) * 0.05f; voice_load = min(100, (int)ld);   // % of the 8 ms block
    if (on != amp) { amp = on; digitalWrite(AMP_SD, on); }
    for (int i = 0; i < 128; i++) st[2 * i] = st[2 * i + 1] = m[i];
    size_t w; i2s_write(I2S_NUM_0, st, sizeof st, &w, portMAX_DELAY);
  }
}

void setup() {
  Serial.setTxBufferSize(8192);  // the per-step log must not block the loop
  Serial.begin(921600);
  {
    esp_reset_reason_t rr = esp_reset_reason(); boot_rr = rr;
    const char* nm = rr == ESP_RST_POWERON ? "POWERON" : rr == ESP_RST_SW ? "SW" : rr == ESP_RST_PANIC ? "PANIC" :
                     rr == ESP_RST_TASK_WDT ? "TASK_WDT" : rr == ESP_RST_BROWNOUT ? "BROWNOUT" : "";
    Serial.printf("\nreset: %d %s\n", (int)rr, nm);
  }
  bus.setRxFIFOFull(1);  // hand each byte over at once (default waits for 120 or a timeout)
  bus.begin(1000000, SERIAL_8N1, 44, 43);
  bus.setPins(-1, -1, -1, 8);                 // RTS = the SP3485's DE + /RE
  bus.setMode(UART_MODE_RS485_HALF_DUPLEX);   // the UART raises DE while sending, drops it when the last bit is out
  gpio_pullup_en(GPIO_NUM_44);                // RO floats while DE is high
  bus.setRxTimeout(1);
  delay(500);
  imu_begin();
  // WiFi and the web server first, then the nets take RAM that leaves them RAM_RESERVE (2026-11-08: a slot taken before
  // WiFi left it 60 KB and the page timed out)
  WiFi.softAP("xl-duck", "duckduck");
  xTaskCreatePinnedToCore(web_task, "web", 8192, nullptr, 1, nullptr, 0);
  xTaskCreatePinnedToCore(voice_task, "voice", 4096, nullptr, 2, nullptr, 0);
  Serial.printf("wifi: AP xl-duck, http://%s (%u bytes internal heap free)\n", WiFi.softAPIP().toString().c_str(),
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
  BP32.setup(&pad_on, &pad_off);  // Bluetooth before the nets' RAM slot
  BP32.enableNewBluetoothConnections(false);  // no searching (it starves the WiFi) until the page's Pair button
  BP32.enableVirtualDevice(false);
  policy_begin();
  Serial.println("\nduck: 50 Hz bus loop (s = stance, h = hold here, o = torque off, p = print, t = time a read)");
  for (uint32_t t0 = millis();;) {  // wait for every servo; read their positions
    int ok = 0;
    for (int i = 0; i < N; i++) {
      uint8_t p[2];
      if (read_reg(IDS[i], 36, 2, p, 2000) == 2) { pos[i] = p[0] | p[1] << 8; if (i == MO) mouth_ok = true; else ok++; }
    }
    if (ok == N - 1) {  // the mouth is optional
      mouth_goal = mouth_counts(mouth_closed); if (!mouth_ok) pos[MO] = mouth_goal;   // closes at boot
      Serial.printf("mouth (ID %d): %s\n", IDS[MO], mouth_ok ? "found" : "not answering, left out");
      neck_limit(); start_stance(); break;
    }
    if (millis() - t0 > 10000) { Serial.printf("only %d of %d servos answer: staying limp\n", ok, N - 1); break; }
    delay(200);
  }
}

// The neck's angle limits in the servo's own EEPROM (6-9: CW / CCW limit) = the policy goal clamp (pol_lo / pol_hi, from
// servo_map.json), written only if they differ. 2026-11-10: tilted back past ~710 counts the neck hits the controller's
// USB / ESP32 switch and cuts the servo bus (the servos then freeze holding; limp cannot reach them), so its CCW limit is
// 693: the servo itself refuses goals past it (net, head stick, animations, sit). A push can still back-drive it there.
static void neck_limit() {
  const int k = 5, id = pol_id[k];   // neck_pitch, policy order
  uint8_t p[4];
  if (read_reg(id, 6, 4, p, 2000) != 4) { Serial.printf("neck limit: ID %d angle limits not read\n", id); return; }
  int cw = p[0] | p[1] << 8, ccw = p[2] | p[3] << 8;
  if (cw != pol_lo[k]) { write2(id, 6, pol_lo[k]); delay(20); }
  if (ccw != pol_hi[k]) { write2(id, 8, pol_hi[k]); delay(20); }
  bool ok = read_reg(id, 6, 4, p, 2000) == 4 && (p[0] | p[1] << 8) == pol_lo[k] && (p[2] | p[3] << 8) == pol_hi[k];
  neck_lim_ok = ok;
  Serial.printf("neck limit: ID %d CW %d CCW %d (was %d / %d)%s\n", id, pol_lo[k], pol_hi[k], cw, ccw, ok ? "" : " NOT CONFIRMED");
}

void loop() {
  static uint32_t next = micros(), cycles = 0, bus_sum = 0, bus_max = 0, late = 0;
  while ((int32_t)(micros() - next) < 0) {}
  pad_poll();
  if (loop_resync) { next = micros(); loop_resync = false; }
  uint32_t t0 = micros();
  next += PERIOD_US;

  memcpy(prev_pos, pos, sizeof pos);  // a missed reply keeps the old position (speed 0 for that step)
  for (int i = 0; i < N; i++) {
    uint8_t p[2];
    if (i == MO && !mouth_ok) continue;  // not plugged in: no read (each miss would cost the timeout)
    if (read_reg(IDS[i], 36, 2, p) == 2) {
      pos[i] = p[0] | p[1] << 8;
      miss_run[i] = 0; err_seen[i] |= last_err;
    } else { miss[i]++; miss_run[i]++; }
    // head roll (21) and the mouth don't count: nothing rests on them (their branch drops replies walking, 2026-10-29)
    if (holding && miss_run[i] >= 10 && IDS[i] != 21 && i != MO) {
      holding = false; glide = -1; torque_all(0);
      Serial.printf("ID %d stopped answering: torque off on all\n", IDS[i]);
    }
  }
  {  // one servo per step: torque state, load, voltage, temperature
    static int rr = 0; uint8_t p[20];  // 24 torque enable .. 34 torque limit .. 40 load, 42 voltage, 43 temperature
    // 2.5 ms: on arduino-esp32 2.0.17 (Bluepad32 core) the 26-byte reply + echo landed past the default 800 us
    if (read_reg(IDS[rr], 24, 20, p, 2500) == 20) { st_ok++;
      tq_en[rr] = p[0]; tq_lim[rr] = p[10] | p[11] << 8; err_seen[rr] |= last_err;
      int l = p[16] | p[17] << 8; load[rr] = (l & 1024) ? -(l & 1023) : l; volt[rr] = p[18]; temp[rr] = p[19];
      if (volt[rr]) { volt_min = min(volt_min, volt[rr]); volt_max = max(volt_max, volt[rr]); }  // 0 = empty / bad read, not a reading
    }
    rr = (rr + 1) % N;
  }
  imu_step(PERIOD_US * 1e-6f);
  {  // fallen (tilt > 45 deg): the policy gets up by itself (trained to); still down after 8 s -> stuck, limp
     // (sim candidates get up within 2.5 s; a limp-and-retry at 3 s breaks a parked or cycling net; 8 s bounds the stall)
    static int down = 0;
    down = policy && grav[2] > -0.707f ? down + 1 : 0;
    if (down == 1 && net == 2) { policy = holding = false; down = 0; torque_all(0); Serial.println("skate fell: torque off"); }
    if (down == 1) Serial.println("fell: policy getting up");
    if (down == 150 && !retry) { torque_all(0); retry = 20; Serial.println("down 3 s: limp 0.4 s, then retry"); }  // a deterministic
                               // net parks or cycles in a pose the sim never reaches: a new resting pose breaks it
    if (down == 390) obs_dump = true;  // stuck: dump the net's input / output of the step before the timeout ("O net ...")
    if (down >= 400) { policy = holding = false; down = 0; retry = 0; torque_all(0); Serial.println("down 8 s: torque off"); }
  }
  if (policy && millis() - imu_ok_ms > 200) { policy = false; start_stance(); Serial.println("imu lost: policy off, stance"); }
  {  // IMU silent > 1 s (e.g. servo / IMU supply switched on after the ESP32 booted): re-run the wake / config once a second.
     // The leveling (NVS) stays in RAM. No gyro bias since boot -> calibrate once it answers, when not walking or gliding
     // (blocks the loop 0.4 s, as 'c'); walking is refused until then
    static uint32_t tried_ms = 0; static bool tried = false;
    if (millis() - imu_ok_ms > 1000) {
      if (millis() - tried_ms >= 1000) { tried_ms = millis(); tried = imu_wake(false) || tried; }
    } else if (tried && millis() - imu_ok_ms < 100) { tried = false; Serial.println("imu: back after re-init"); }
    if (!imu_cal && !policy && glide < 0 && millis() - imu_ok_ms < 100 && millis() - tried_ms >= 1000) {
      tried_ms = millis(); imu_calibrate();
    }
  }
  {  // head stick low-passed (tau ~130 ms): the page sends every 100+ ms, raw it moved the head in bursts
    bool live = millis() - web_ms < 500;
    if (an_req >= 0) { anim_play(an_req); an_req = -1; }
    float tgt[3] = {live ? head_in[0] : 0, live ? head_in[1] : 0, live ? head_in[2] : 0}, an[7];  // roll: the pad's LB / RB
    float btgt[3] = {0, 0, 0};
    if (anim >= 0 && live && fabsf(head_in[0]) + fabsf(head_in[1]) > 0.1f) anim = -1;   // the stick wins
    mouth_open = 0;
    if (anim_sample(an)) { memcpy(tgt, an, sizeof tgt); mouth_open = an[3]; }
    {  // singing: beak open; each key press nudges the head (high notes look up, a random tilt / turn), and every note
       // pops the beak wide (resting wider the higher the note). Both ease back (~0.2-0.3 s)
      static uint32_t prev = 0; static float sh[3] = {0, 0, 0}, mbump = 0;
      uint32_t nn = notes_now(); if (!nn) nn = v_song_top;   // the keys, else the song's melody
      for (int k = 0; k < 4; k++) {
        uint8_t n = nn >> 8 * k; if (!n) continue;
        bool was = false; for (int j = 0; j < 4; j++) was |= ((prev >> 8 * j) & 0xFF) == n;
        if (was) continue;
        mbump = 0.5f;   // every note pops the beak (user: more mouth movement)
        auto rnd = [] { return (esp_random() % 2001) / 1000.0f - 1; };   // -1..1
        sh[0] = constrain(-(n - 66) / 12.0f * 0.12f, -0.2f, 0.2f) + 0.03f * rnd();   // pitch (+ = down): higher looks up
        sh[1] = 0.08f * rnd(); sh[2] = 0.15f * rnd();                                 // yaw, roll
      }
      prev = nn;
      if (nn) {   // rest opening by pitch (highest held): ~0.35 at C4 .. 0.6 at C6, plus the pop
        uint8_t hi = 0; for (int k = 0; k < 4; k++) hi = max(hi, (uint8_t)(nn >> 8 * k));
        mouth_open = fmaxf(mouth_open, fminf(1.0f, 0.35f + 0.25f * constrain((hi - 60) / 24.0f, 0.0f, 1.0f) + mbump));
      }
      mbump *= 0.8f;
      for (int k = 0; k < 3; k++) { tgt[k] += sh[k]; sh[k] *= 0.9f; }
    }
    // body: only standing (trained only at zero twist): a twist stick (or its slewed decay) sends it back to zero
    bool still = fabsf(cmd_f[0]) + fabsf(cmd_f[1]) + fabsf(cmd_f[2]) < 0.03f &&
                 (!live || fabsf(cmd[0]) + fabsf(cmd[1]) + fabsf(cmd[2]) < 0.01f);
    float bin[3] = {pad_live ? body_in[0] : 0, pad_live ? body_in[1] : 0, pad_live ? body_in[2] : 0};
    bool bpad = fabsf(bin[0]) + fabsf(bin[1]) + fabsf(bin[2]) > 0.5f;
    if (anim >= 0 && !bpad) memcpy(bin, an + 4, sizeof bin);  // the pad's body pose wins over an animation's
    if (still && (anim >= 0 || bpad)) {
      btgt[0] = constrain(bin[0] * BODY_GAIN * 1e-3f, -0.0344f, 0.0137f);  // trained range: z -34..+14 mm, roll / pitch +-12 deg
      btgt[1] = constrain(bin[1] * BODY_GAIN, -12.0f, 12.0f) * DEG_TO_RAD; btgt[2] = constrain(bin[2] * BODY_GAIN, -12.0f, 12.0f) * DEG_TO_RAD;
    }
    for (int k = 0; k < 3; k++) head_f[k] += (tgt[k] - head_f[k]) * 0.3f;
    for (int k = 0; k < 3; k++) body_f[k] += (btgt[k] - body_f[k]) * 0.2f;
    // twist command slewed (tau ~0.3 s): a dropped request decays it instead of stepping it to zero
    for (int k = 0; k < 3; k++) cmd_f[k] += ((live ? cmd[k] : 0) - cmd_f[k]) * 0.065f;
  }
  if (policy && retry) {  // limp between a failed get-up and its retry (positions keep being read)
    if (--retry == 0) { memcpy(goal, pos, sizeof pos); torque_all(1); Serial.println("retry: policy on"); }
  } else if (policy) policy_step(millis() - web_ms < 500);
  else if (glide >= 0) {
    glide++;
    if (sitting) {  // from -> stance -> stance -> squat -> sit
      const uint16_t* K[] = {from, STANCE, STANCE, sit_key[0], sit_key[1]};
      int s = 0, t = glide;
      while (s < 3 && t > SIT_SEG[s]) t -= SIT_SEG[s++];
      for (int i = 0; i < N; i++) goal[i] = K[s][i] + ((int)K[s + 1][i] - (int)K[s][i]) * t / SIT_SEG[s];
      if (s == 3 && t >= SIT_SEG[3]) { glide = -1; Serial.println("sit: holding"); }
    } else {
      for (int i = 0; i < N; i++) goal[i] = from[i] + ((int)STANCE[i] - (int)from[i]) * glide / GLIDE_STEPS;
      if (glide >= GLIDE_STEPS) { glide = -1; Serial.println("stance: holding"); }
    }
  } else if (holding) {  // head stick: offset from stance (or the sit), rate-limited; stale phone -> back to it
    for (int k = 0; k < 3; k++) {  // pitch, yaw, and roll mixed from the yaw stick
      int i = k == 0 ? HP : k == 1 ? HY : HR;
      float f = k == 2 ? constrain(head_f[1] * ROLL_MIX + head_f[2], -1.0f, 1.0f) : head_f[k];  // roll total +-0.6 rad
      int want = (sitting ? sit_key[1][i] : STANCE[i]) + lroundf(f * HEAD_MAX);
      goal[i] += constrain(want - (int)goal[i], -head_rate(), head_rate());
    }
  }
  if (holding && steptest >= 0 && !policy && glide < 0) {
    const int CAP[] = {0, 50, 40}, OFF[] = {70, 0, -70, 0, 140, 0, -140, 0}, SEG = 60;
    int ph = steptest / (8 * SEG), sg = steptest / SEG % 8;
    if (ph >= 3) {
      goal[3] = STANCE[3]; write2(IDS[3], 32, jspeed_reg()); steptest = -1; Serial.println("steptest: done");
    } else {
      if (steptest % (8 * SEG) == 0) write2(IDS[3], 32, CAP[ph] ? lroundf(CAP[ph] * 8.594f) : 0);
      goal[3] = STANCE[3] + OFF[sg];
      Serial.printf("T %lu %d %d %d %d\n", millis(), CAP[ph], goal[3], pos[3], load[3]);
      steptest++;
    }
  }
  if (holding && steptest >= 0 && !policy && glide < 0) {
    const int CAP[] = {0, 50, 40}, OFF[] = {70, 0, -70, 0, 140, 0, -140, 0}, SEG = 60;
    int ph = steptest / (8 * SEG), sg = steptest / SEG % 8;
    if (ph >= 3) {
      goal[3] = STANCE[3]; write2(IDS[3], 32, jspeed_reg()); steptest = -1; Serial.println("steptest: done");
    } else {
      if (steptest % (8 * SEG) == 0) write2(IDS[3], 32, CAP[ph] ? lroundf(CAP[ph] * 8.594f) : 0);
      goal[3] = STANCE[3] + OFF[sg];
      Serial.printf("T %lu %d %d %d %d\n", millis(), CAP[ph], goal[3], pos[3], load[3]);
      steptest++;
    }
  }
  if (holding && sinetest >= 0 && !policy && glide < 0) {
    const int CAP[] = {0, 40, 0, 40}, AMP[] = {40, 40, 80, 80}, SEG = 200;
    int ph = sinetest / SEG;
    if (ph >= 4) {
      goal[sj] = STANCE[sj]; write2(IDS[sj], 32, jspeed_reg()); sinetest = -1; Serial.println("sinetest: done");
    } else {
      if (sinetest % SEG == 0) write2(IDS[sj], 32, CAP[ph] ? lroundf(CAP[ph] * 8.594f) : 0);
      goal[sj] = STANCE[sj] + lroundf(AMP[ph] * sinf(2 * PI * 2.0f * (sinetest % SEG) * 0.02f));
      Serial.printf("T %lu %d %d %d %d\n", millis(), CAP[ph] + AMP[ph] * 1000, goal[sj], pos[sj], load[sj]);
      sinetest++;
    }
  }
  if (holding) sync_goal();
  uint32_t dt = micros() - t0;
  bus_sum += dt; bus_max = max(bus_max, dt); cycles++;
  if ((int32_t)(micros() - next) > 0) late++;

  if (cm_req >= 0) {  // servo dead band from the page: write it now, keep it for the next boot
    cmargin = cm_req; cm_req = -1; prefs.putUChar("cm", cmargin);
    for (int i = 0; i < N; i++) if (!is_head(i) && i != MO) { write1(IDS[i], 26, cmargin); write1(IDS[i], 27, cmargin); }
    Serial.printf("servo margin %d counts\n", cmargin);
  }
  if (cs_req >= 0) {  // leg servo compliance slope from the page: the servo keeps only the highest set bit (2..128)
    uint8_t v = 2; while (v < 128 && v * 2 <= cs_req) v *= 2;
    cslope = v; cs_req = -1; prefs.putUChar("cs", cslope);
    for (int i = 0; i < 10; i++) { write1(IDS[i], 28, cslope); write1(IDS[i], 29, cslope); }
    Serial.printf("leg slope %d\n", cslope);
  }
  if (js_req >= 0) {  // joint speed cap from the page
    jspeed = js_req; js_req = -1; prefs.putUChar("js", jspeed);
    for (int i = 0; i < 10; i++) write2(IDS[i], 32, jspeed_reg());  // legs only (2026-11-08)
    Serial.printf("joint speed cap %.1f rad/s (reg %d)\n", jspeed / 10.0f, jspeed_reg());
  }
  if (legs_req >= 0) {
    if (legs_req == 0 && holding && !policy) {
      legs_limp = true; for (int i = 0; i < 10; i++) { write1(IDS[i], 24, 0); tq_en[i] = 0; }
      Serial.println("legs limp (head / neck / mouth holding)");
    } else if (legs_req == 1 && legs_limp) {
      for (int i = 0; i < 10; i++) goal[i] = pos[i];   // back on where they are: no jump
      legs_limp = false; sync_goal(); for (int i = 0; i < 10; i++) { write1(IDS[i], 24, 1); tq_en[i] = 1; }
      Serial.println("legs on");
    }
    legs_req = -1;
  }
  if (legs_limp && policy) { legs_limp = false; torque_all(1); Serial.println("legs on (a net started)"); }
  if (sid_req >= 0) { if (holding && !policy && glide < 0 && !sitting) run_sysid(); else { sid_req = -1; sid_state = -1; } }
  if (mouth_req != 999) { mouth_goal = mouth_counts(mouth_req); mouth_req = 999; }  // mouth slider (page)
  if (mouth_raw != 999) { mouth_goal = 512 + lroundf(mouth_raw / 0.2933f); mouth_raw = 999; }  // calibration step
  if (mcl_req != 999) {
    mouth_closed = mcl_req; prefs.putFloat("mcl", mouth_closed); mouth_goal = mouth_counts(mouth_closed); mcl_req = 999;
    Serial.printf("mouth: closed at %.1f deg (saved)\n", mouth_closed);
  }
  if (hcs_req >= 0 || hcm_req >= 0 || hjs_req >= 0) {  // head settings from the page
    if (hcs_req >= 0) { uint8_t v = 2; while (v < 128 && v * 2 <= hcs_req) v *= 2; hslope = v; prefs.putUChar("hcs", hslope); }
    if (hcm_req >= 0) { hmargin = hcm_req; prefs.putUChar("hcm", hmargin); }
    if (hjs_req >= 0) { hspeed = hjs_req; prefs.putUChar("hjs", hspeed); }
    hcs_req = hcm_req = hjs_req = -1; apply_head();
    Serial.printf("head: slope %d (yaw %d), dead band %d, speed cap %.1f rad/s\n", hslope, min(128, hslope * 2), hmargin, hspeed / 10.0f);
  }
  if (tm_req >= 0) { turn_max = tm_req; tm_req = -1; prefs.putUChar("tm", turn_max); Serial.printf("turn cap %.2f rad/s\n", turn_max / 100.0f); }
  if (vol_req >= 0) { vol = vol_req; vol_req = -1; prefs.putUChar("vol", vol); }
  if (syn_dirty) { syn_dirty = false; uint8_t sy[6]; for (int k = 0; k < 6; k++) sy[k] = syn[k]; prefs.putBytes("syn", sy, 6); prefs.putBool("mel", song_mel); prefs.putChar("tr", song_tr); prefs.putUChar("sp", song_sp); }
  if (vm_req >= 0) { stick_top = vm_req; vm_req = -1; prefs.putUChar("vm", stick_top); }
  if (nt_req >= 0) { neck_trim = nt_req; nt_req = -1; prefs.putUChar("nt", neck_trim); Serial.printf("neck trim %d deg\n", neck_trim); }
  if (bk_req >= 0) { back_max = bk_req; bk_req = -1; prefs.putUChar("bk", back_max); Serial.printf("backward cap %.2f m/s\n", back_max / 100.0f); }
  if (hs_req >= 0) {  // head stick speed from the page
    head_speed = hs_req; hs_req = -1; prefs.putUChar("hs", head_speed);
    apply_head();
    Serial.printf("head speed %d deg/s\n", head_speed);
  }
  char c = web_act ? web_act : Serial.available() ? Serial.read() : 0;
  web_act = 0;
  if (c) {
    if (c == 's' || c == 'h' || c == 'o') policy = false;
    bool imu_ok = imu_cal && millis() - imu_ok_ms < 100 && isfinite(grav[0] + grav[1] + grav[2]);
    if ((c == 'w' || c == 'K') && !imu_ok) Serial.println("walk refused: IMU not reading");
    bool sat = sitting && holding && glide < 0;  // on the cradle: a glide to stance falls over; the stand net gets up
    if ((c == 'w' || c == 's') && sat && pol_err < 1e-3f && imu_ok) {
      memset(last_act, 0, sizeof last_act); memset(prev_act, 0, sizeof prev_act); net = 1; policy = true; sitting = false; Serial.println("sit: stand net getting up");
    } else if (c == 'w' && holding && !sitting && glide < 0 && pol_err < 1e-3f && imu_ok) {
      memset(last_act, 0, sizeof last_act); memset(prev_act, 0, sizeof prev_act); net = 0; policy = true; Serial.println("walk: policy on");
    } else if (c == 'K' && holding && !sitting && glide < 0 && pol_err < 1e-3f && imu_ok) {
      memset(last_act, 0, sizeof last_act); memset(prev_act, 0, sizeof prev_act); net = 2; skate_tick = 0; policy = true; Serial.println("skate: policy on");
    } else if (c == 's' && sat) Serial.println("stand refused: IMU not reading (o to go limp)");
    else if (c == 's') start_stance();
    if (c == 'k') { policy = false; start_stance(true); }
    if (c == 'h') { glide = -1; memcpy(goal, pos, sizeof pos); torque_all(1); holding = true; Serial.println("hold: torque on at current positions"); }
    if (c == 'o') { holding = false; glide = -1; torque_all(0); Serial.println("torque off"); }
    if (c == 't') {  // time one read of the first servo: send / first reply byte / done
      uint8_t pkt[8] = {0xFF, 0xFF, (uint8_t)IDS[0], 4, 0x02, 36, 4, 0}; pkt[7] = chk(pkt, 7);
      while (bus.available()) bus.read();
      uint32_t a = micros(); bus.write(pkt, 8); bus.flush(); uint32_t b = micros();
      while (!bus.available() && micros() - b < 2000) {} uint32_t c1 = micros();
      int got = 0; while (got < 10 && micros() - b < 3000) if (bus.available()) { bus.read(); got++; }
      Serial.printf("send+flush %lu us, wait first byte %lu us, rest %lu us (%d bytes)\n", b - a, c1 - b, micros() - c1, got);
    }
    if (c == 'i') imu_print = !imu_print;
    if (c == 'l') pol_log = !pol_log;
    if (c == 'O') obs_dump = true;
    if (c >= '1' && c <= '9') anim_play(c - '1');
    if (c == 'P') pos_log = !pos_log;
    if ((c == 'S' || c == 'H') && holding && !policy) { sj = c == 'S' ? 3 : 2; sinetest = 0; Serial.printf("sinetest: index %d\n", sj); }
    if (c == 'T' && holding && !policy) { steptest = 0; Serial.println("steptest: left knee"); }
    if (c == 'n') {  // neck (71) compliance slope 32 <-> 2 (stiff): play test, gear play vs servo spring
      static bool stiff = false; stiff = !stiff; int i = 0; while (IDS[i] != 71) i++;
      write1(IDS[i], 28, stiff ? 2 : 32); write1(IDS[i], 29, stiff ? 2 : 32); Serial.printf("neck slope %d\n", stiff ? 2 : 32);
    }
    if (c == 'r' && !policy)  // servo settings (pauses the loop ~20 ms)
      for (int i = 0; i < N; i++) {
        uint8_t t[50];
        if (read_reg(IDS[i], 0, 50, t, 3000) != 50) { Serial.printf("REG %d no reply\n", IDS[i]); continue; }
        Serial.printf("REG %d fw %d baud %d delay %d cw %d ccw %d maxtq %d alarmLED 0x%02x shutdown 0x%02x | "
                      "torque %d margin %d/%d slope %d/%d speed %d tlim %d punch %d\n", IDS[i], t[2], t[4], t[5],
                      t[6] | t[7] << 8, t[8] | t[9] << 8, t[14] | t[15] << 8, t[17], t[18], t[24], t[26], t[27], t[28],
                      t[29], t[32] | t[33] << 8, t[34] | t[35] << 8, t[48] | t[49] << 8);
      }
    if (c == 'c' && !policy) imu_calibrate();
    if (c == 'v' && holding && !policy && glide < 0) imu_level();
    if (c == 'V' && !policy && glide < 0) imu_level(G_FLAT);   // limp or hold: trunk resting flat on the yaw servos
    if (c == 'd') policy_step(false, true);
    if (c == 'p') { for (int i = 0; i < N; i++) Serial.printf("%d:%d ", IDS[i], pos[i]); Serial.println(); }
  }
  if (pos_log) {  // every step: "P ms" + positions in IDS order (counts)
    Serial.printf("P %lu", millis()); for (int i = 0; i < N; i++) Serial.printf(" %d", pos[i]); Serial.println();
  }
  if (imu_print && cycles % 10 == 0)
    Serial.printf("gyro %+6.2f %+6.2f %+6.2f  grav %+5.2f %+5.2f %+5.2f\n", gyro[0], gyro[1], gyro[2], grav[0], grav[1], grav[2]);
  if (cycles == 250) {  // every 5 s
    bus_mean = bus_sum / cycles;
    {  // the 5 s summary also goes to the WiFi log (2026-11-11: servo read misses / voltage dips were USB-only)
      char b[400]; int n = snprintf(b, sizeof b, "step %4lu us mean, %4lu max (policy %lu) | late %lu | %s | missed:", bus_sum / cycles,
                                    bus_max, pol_us, late, policy ? (net == 2 ? "SKATE" : net ? "GETUP" : "WALK") : glide >= 0 ? "GLIDE" : holding ? "HOLD" : "limp");
      for (int i = 0; i < N && n < (int)sizeof b; i++) if (miss[i]) n += snprintf(b + n, sizeof b - n, " %d:%lu", IDS[i], miss[i]);
      if (n < (int)sizeof b) n += snprintf(b + n, sizeof b - n, " | imu err %lu | log drop %lu | status reads %d/250 | ", imu_err, log_dropped, st_ok); st_ok = 0;
      if (n < (int)sizeof b) n += volt_min == 255 ? snprintf(b + n, sizeof b - n, "vmin -- | vmax --\n")
                                                  : snprintf(b + n, sizeof b - n, "vmin %.1f V | vmax %.1f V\n", volt_min / 10.0, volt_max / 10.0);
      log_line(b, n, sizeof b);
    }
    imu_err = 0; volt_min = 255; volt_max = 0; log_dropped = 0;
    if (holding) for (int i = 0; i < N; i++)
      if (!tq_en[i] || tq_lim[i] < 1023 || err_seen[i]) {
        char b[64];
        log_line(b, snprintf(b, sizeof b, "  ID %d: torque %s, limit %u, error 0x%02x\n", IDS[i], tq_en[i] ? "on" : "OFF",
                             tq_lim[i], err_seen[i]), sizeof b);
      }
    memcpy(last_report, err_seen, N); memset(err_seen, 0, N);
    cycles = bus_sum = bus_max = late = 0; memset(miss, 0, sizeof miss);
  }
}
