# XL-Duck

A 40 cm walking duck (XL as in extra large: a bigger cousin of [MicroDuck](https://github.com/pollen-robotics/microduck)), built as a toy for a one-year-old from Dynamixel RX-28 servos left over from a hexapod. Its
walking, getting-up and skating policies were trained in simulation (MuJoCo / mjlab, on
[MicroDuck](https://github.com/pollen-robotics/microduck)'s recipe) and run on the robot's own microcontroller, an
ESP32-S3: no computer attached. It quacks and sings in a voice synthesized from a measured mallard quack, and is
driven from a phone page it hosts itself.

Photos, videos and the story: **[baunuri.com/xlduck](https://baunuri.com/xlduck/)**.

## What's here
| Path | What |
|---|---|
| `sim/` | the MuJoCo model (`xl_duck_rx.xml`, `scene_xl_duck_rx.xml`) built from the CAD, stance fitting, collision checks |
| `train/` | training on [mjlab](https://github.com/mujocolab/mjlab): `src/xl_duck_md/` (MicroDuck's recipe on this robot: walk, stand up, skate), `src/xl_duck_rl/` (the robot and actuator model), tests, the deployed checkpoints in `policies/`, and the run log `RUNS.md` (what worked and what didn't) |
| `firmware/duck/` | the robot's firmware (Arduino, ESP32-S3): servo bus, IMU, the nets (int8, `policy.h` from `gen_policy.py`), Wi-Fi phone page, gamepad, voice and songs |
| `cad/` | FreeCAD layout and build scripts, the printable parts (`print/*.stl`), servo meshes |
| `analysis/` | RX-28 system identification (scripts and fitted results), torque budget, torso FEM |
| `tools/` | bench tools: servo scan / centering, accelerometer and mouth calibration, Wi-Fi log, sysid runs |
| `music/`, `tools/midi2song.py` | the songs it sings (Bach, from the Mutopia Project; see `music/README.md`) |
| `web/` | a browser playground for the sim (with a demo of the phone page driving it, `?app`) and a CAD viewer |
| `docs/` | the design notes (`design-notes.md`, the build log from the first XL430 design on), the torso (`torso.md`), the voice |

## Hardware
- 15 × Dynamixel RX-28 (legs 5 per side, neck, head pitch / yaw / roll, beak), on RS485 at 1 Mbps, Protocol 1.0
- Controller: the [Baunuri HAT](https://github.com/baunuri/baunuri-hat) (ESP32-S3, RS485, LSM6DS3TR-C IMU, MAX98357A
  amp). The firmware's pin map is for that board.
- 4S battery, printed parts in `cad/print/`

## Quick start
**Look at it in the sim:**
```
cd train && uv venv -p 3.12 .venv && uv pip install -p .venv -e .      # once
.venv/bin/python -m xl_duck_md.play --help                              # play a checkpoint in plain MuJoCo
```

**Train** (tasks `XlDuckMD-{Velocity,StandUp,VelStand,Skate}-{Flat,Rough}`):
```
cd train && MUJOCO_GL=egl .venv/bin/train XlDuckMD-Velocity-Flat
```
`train/RUNS.md` has the runs, settings and results that led to the deployed nets.

**Flash the robot:** bake the nets into the firmware, then build for the ESP32-S3 with the
[Bluepad32](https://github.com/ricardoquesada/bluepad32) Arduino core (`esp32-bluepad32`, for the gamepad):
```
cd train && .venv/bin/python ../firmware/duck/gen_policy.py walk=policies/md_walk_night_35250.pt \
    stand=policies/md_stand_cap5_29248.pt skate=policies/md_skate22_grip_1000.pt
cd ../firmware/duck && arduino-cli compile --fqbn esp32-bluepad32:esp32:esp32s3:PartitionScheme=min_spiffs,CDCOnBoot=cdc,FlashSize=16M,PSRAM=opi .
```
Then join the robot's Wi-Fi (`xl-duck`) and open http://192.168.4.1; updates also go over Wi-Fi at `/update`.
The firmware's header comment lists the serial commands (stance, walk, sit, calibration).

## Credits and licenses
- **Code** (firmware, training, tools, scripts): [MIT](LICENSE).
- **Mechanical design** (`cad/`: layout, printable parts): [CERN-OHL-S-2.0](LICENSE-hardware).
- **Docs and images:** [CC BY 4.0](LICENSE-docs).
- **MicroDuck** (Pollen Robotics): the training recipe, vendored in `train/vendor/microduck_rl/` and adapted in
  `train/src/xl_duck_md/`, and the reference model in `reference/`: Apache-2.0, their licence files kept alongside.
- **RX-28 model** (`cad/vendor/RX28_local.brep`, the servo meshes): from a community model on GrabCAD. The XL430 meshes
  come from ROBOTIS' published CAD.
- **The voice:** fitted from a mallard recording by Jonathon Jongsma (xeno-canto XC62258, CC BY-SA 3.0); only the
  fitted filter numbers are in the firmware (`firmware/duck/quack_lpc.h`, `gen_quack.py`).
- **Music:** Mutopia Project, public domain / CC BY-SA 3.0; the eight chorales (Craig Stuart Sapp's edition) are
  **CC BY-NC-SA 4.0, non-commercial only**. Details in `music/README.md` and `music/popm/README.md`.
