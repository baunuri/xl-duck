# RX-28 system identification (2026-10-22)

Dynamixel RX-28, Protocol 1, 1 Mbps, via CH340 USB-RS485 dongle. Host loop ~330 Hz
(one READ per cycle + broadcast SYNC_WRITE goal). Servo internal settings at factory
default: compliance margin 1, slope 32, punch 32, torque limit 1023.

## Recommended Isaac Lab actuator (servo ID 22, 15.2 V, with 364 g arm)

```python
RX28_ACTUATOR = DCMotorCfg(
    joint_names_expr=[".*"],
    stiffness=13.1,          # N·m/rad   (static gravity sweep: 14.5)
    damping=0.292,           # N·m·s/rad = back-EMF 0.271 + viscous 0.021
    saturation_effort=2.24,  # N·m stall torque
    effort_limit=2.24,
    velocity_limit=7.66,     # rad/s no-load speed
    armature=2.97e-3,        # kg·m², reflected motor inertia only
    friction=0.065,          # N·m Coulomb; PhysX friction is a coefficient, re-tune in sim
)
```

DCMotor with kd = stall_torque / no_load_speed is exactly a voltage-driven motor with duty
proportional to position error, i.e. how the RX-28 compliance controller behaves.

Domain randomization: stall torque ±15%, armature 2.5e-3 to 5.5e-3, stiffness 13-15 N·m/rad,
action delay 0-1 physics steps, backlash 1-2 deg if modeled.

Test arm link: mass 0.364 kg, COM 157 mm from servo axis (in line), inertia about servo
axis 1.015e-2 kg·m² (geometry), about COM 1.16e-3 kg·m². Peak gravity torque 0.561 N·m.

## Results by experiment

| Experiment | Servo / V | Stall torque | kp | No-load speed | Armature | Fit RMS (train / val) |
|---|---|---|---|---|---|---|
| Bare horn dynamic (`fit.py`) | 53 / 13.4 V | 3.1 (datasheet anchor, assumed) | 20.9 | 6.64 | 3.3e-3 | 0.44 / 0.73 deg |
| Gravity sweep (`gfit2.py`) | 22 / 13.4 V | 2.51 | 13.6 | - | - | 0.45 deg |
| Gravity sweep after remount (`gfit3.py`) | 22 / 15.2 V | 2.68 | 14.5 | - | - | 0.20 deg |
| Loaded dynamic, free (`fitarm.py`) | 22 / 15.2 V | 2.24 | 13.1 | 7.66 | 2.97e-3 | 0.94 / 1.67 deg |
| Loaded dynamic, S & kp pinned (`fitarm2.py`) | 22 / 15.2 V | 2.68 (fixed) | 14.5 (fixed) | 7.73 | 5.3e-3 | 0.98 / 1.63 deg |

Bare-servo values for servo 53 used the datasheet stall torque as the absolute reference; the gravity
sweeps show the datasheet is ~20% optimistic, so rescale servo 53 numbers by ~0.8.

Loaded dynamic data determines stall_torque / total_inertia ≈ 172 rad/s² tightly but not the
split between the two. Free fit preferred: its armature matches the bare-horn result and its
speed matches voltage scaling. The static-sweep torque relies on the load register being linear in
torque, which is the likely source of the 16% gap.

Remaining error (val median 0.9 deg, p99 5 deg) is most likely gearbox backlash (~1-2 deg), which
is not modeled.

## Files

Scripts (run from this folder; port hardcoded to `/dev/cu.usbserial-10` in `dxl.py`):
- `dxl.py` - Protocol 1 packet build/parse helpers
- `record.py` / `fit.py` - bare-horn servo 53 experiment and fit
- `gsweep.py` / `gfit2.py` - first gravity sweep (13.4 V); fit uses only |angle| <= 100 deg
- `dyn.py <out.npy> gravity|dynamic` - servo 22 gravity sweep / dynamic tests, centre = 506
- `gfit3.py <grav.npy>` - gravity sweep fit; `fitarm.py <dyn.npy> 41` and `fitarm2.py` - loaded dynamic fits

Data (`data/`); log rows are `(t_s, goal_counts, pos_counts, speed_reg, load_reg, segment_tag)`
unless noted. Counts: 0-1023 over 300 deg. Speed/load are signed register values.
- `sysid_log.npy` - servo 53, bare horn, 13.4 V, centre 512; steps, chirps, random (tags > 51 = validation)
- `fit.npy` - its params `[w_rad, vmax, J, fc, b, delay]`
- `gsweep22.npy` - servo 22, first gravity sweep, 13.4 V, arm with 28 mm lateral offset, centre 512.
  Rows `(goal, dir, mean_pos, mean_load)`. **Hit obstructions beyond ~+108/-111 deg; discard those points.**
  Servo may also have slipped in the vise.
- `grav152.npy` - servo 22, 15.2 V, before remount (offset arm). Superseded.
- `grav152b.npy` - servo 22, 15.2 V, after remount, arm in line, centre 506. Use this.
- `dyn152.npy` - servo 22, 15.2 V, loaded dynamic; tags <= 41 train, > 41 random-target validation
- `dyn152_fit.npy` / `dyn152_pinned.npy` - `[S, w_rad, vmax, J_total, fc, b, phi, delay]`
- `*_sim.npy` - simulated position (rad from centre) at each log sample, for plotting against data

Model used in fits: `J q'' = S*clip((goal(t-delay)-q)/w, -1, 1) - (S/vmax + b) q' - fc*tanh(q'/0.05) - A sin(q + phi)`
with `A = m g r_com` from the arm geometry.

Mechanical range with the test arm: keep within ±100 deg of centre (obstructions at ~+108 / -111 deg).

## Fleet check and no-load sysid (2026-10-23)

Supply 15.2 V, all servos loose on the bench, horns bare. EEPROM normalized: max torque 1023 on all
(was 1000 on 11, 21, 31, 41, 42, 43, 51, 61). Everything else is factory default except return delay = 0
(factory 250), kept on purpose for bus speed.

Fleet status:
- Good (16): 11, 12, 21, 22, 23, 32, 33, 41, 43, 51, 52, 53, 61, 62, 63, 71
- Retire: 31 (worn potentiometer: ~400 single-sample position spikes up to 115 counts in a 37 s run,
  all within counts 300-700), 13 (high friction and noise; still sticky after a gear swap, so likely the motor; 2026-10-28: motor replaced, smoked
  and went silent on the first torque-on at 20 % limit: dead, parts only),
  unit labelled "22" whose real ID is unknown (never answers, LED stays solid red)
- Repair or use for parts: 42 (jammed: no motion, stalls at high current)
  - 2026-10-28: motor replaced. Runs smoothly (no stall, clean pot), bench fit added to `fits.json`: stall 2.37 N·m
    and kp 15.5 (fleet mean), but friction 0.179 N·m (highest in the fleet), no-load speed 7.13 rad/s (slowest) and
    validation RMS 1.68 deg; warmed 32 -> 44 C idle. Re-test after run-in before using it on a loaded joint.
- Label fixes: the servo labelled "33" is ID 71; the unlabelled one is ID 33; "3?" is ID 23
- Wiring: 61 sagged to 12.0 V during its own moves; 21 lost power once. Check those connectors.

No-load fit (`fit_bare.py`): stall torque/inertia is the only absolute quantity a no-load test can measure.
Converted to N·m by assuming every servo has the same armature as servo 22's loaded fit, 2.97e-3 kg·m².
Check: servo 22's no-load torque/inertia, 1.323e-3, matches its loaded-arm fit, 1.326e-3.

Fleet mean (16 servos, excluding 31), with the range across servos:

| Parameter | Mean | Range | Std dev |
|---|---|---|---|
| Stall torque | 2.36 N·m | 1.93 - 3.08 | ±12% |
| Stiffness kp | 15.7 N·m/rad | 12.8 - 23.4 | ±15% |
| Damping | 0.309 N·m·s/rad | 0.253 - 0.376 | ±12% |
| No-load speed | 7.64 rad/s | 7.25 - 8.31 | ±4% |
| Coulomb friction | 0.127 N·m | 0.08 - 0.18 | ±19% |

Per-servo values are in `data/bare/fits.json`: keys S, kp, band (deg), damping, vel, fc, jn (J/S),
train/val RMS in degrees. Strongest: 71, 41. Weakest: 62, 21. 71 and 32 fit less well (validation RMS 2.1 and 1.6 deg),
though they settle fine.

Per-servo extremes are wider than the std dev: stall -19 / +30 % (71), kp -18 / +49 % (71), friction ±38 %. So a
±15 % randomization doesn't cover 71, 62 or 21: either stall about -20 / +30 %, kp -20 / +50 %, friction ±40 %, or use
per-joint values (see the assignment below).

## Joint assignment (suggested 2026-10-23)

Servo ranking (strength first, then low friction, then fit consistency; from `data/bare/fits.json`):
11, 52, 41, 23, 33, 53 best; 12, 61, 43, 51, 22, 63 average; 71 strongest but an outlier (kp 23.4 = +49 %, worst
fit, val 2.1 deg); 62, 21, 32 weakest / roughest.

Joint loads (RX robot, MuJoCo; ×stall): knee 0.30 static in single support, about 0.7 peak getting up; hip pitch
0.16 static, about 0.7 getting up; ankle and hip roll 0.05-0.07 static; neck pitch peaks 0.83 getting up; hip yaw,
head and mouth light. (Walking-policy torques were left out: the policy measured was bracing its hips against the
end stops, fixed since.)

Strongest servos on the heaviest joints, matched left / right pairs (a symmetric gait), the outlier on a single
joint:

| Joint | Left | Right | Why |
|---|---|---|---|
| knee | 11 | 52 | best two, nearly identical (2.48 / 2.54 N·m, lowest friction) |
| hip pitch | 23 | 41 | strong pair (2.70 / 2.80 N·m) |
| ankle | 33 | 53 | good matched pair |
| hip roll | 12 | 61 | average pair; check 61's connector (sagged to 12.0 V) |
| hip yaw | 43 | 22 | average pair; 43 replaced 51 (horn screw head broke off), nearly identical fit |
| neck pitch | 71 | | strongest; a single joint, so its outlier stiffness unbalances nothing |
| head pitch / yaw / roll | 63 / 62 / 21 | | light loads; check 21's connector (lost power once) |
| mouth | 32 | | roughest fit, no load |
| spare | 51 | | broken horn screw; usable once the screw stub is out |

Provisional: re-check joint loads once trained policies stop bracing. Machine-readable: `data/bare/assignment.json`
(joint -> servo ID), for per-joint actuator values in sim.

Files (run from `data/`, they read and write `bare/...` relative to it):
- `busscan.py [baud...]` - ping every ID 0-253 at each baud rate given
- `health.py [ids...]` - read-only status dump
- `functest.py ids...` - torque on in place, slow ±10 deg moves, full-speed 10 deg step, torque off
- `centerall.py [ids...]` - slow move to 512, then hold with torque on
- `record_bare.py ids...` - record no-load sysid runs to `bare/bare_<id>.npy`
- `fit_bare.py ids...` - fit those runs in parallel
- `data/bare/bare_<id>.npy` rows: `(t, goal, pos, speed_reg, load_reg, tag, V, T)`; `bare_<id>_trainend.npy` holds the last training tag
