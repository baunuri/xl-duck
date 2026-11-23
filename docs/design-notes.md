# XL-Duck design notes

The build log as it went, oldest designs first (XL430 robot, then the RX-28 one). The current robot is the RX-28
version; see the [README](../README.md) for the overview.

> RX-28 version: torso design, loads, BOM and assembly in [docs/torso.md](torso.md). Build: `cad/build_all.sh`.

A small bipedal duck robot in the style of MicroDuck, built around the Dynamixel servos already on hand:
XL430-W250-T and 2XL430-W250-T. The walking policy will be our own (trained in MuJoCo).

## Layout (MicroDuck + ankle roll)

Inventory: 6× 2XL430 (metal gears) and 8 working XL430 (plastic; 4 of the original 12 have stripped gears).

One 2XL430 drives two consecutive joints with perpendicular axes. To use more 2XLs, we **add an ankle roll** (as in Rhoban's 19-DOF MicroDuck variant).
Each leg is then hip yaw → hip roll → hip pitch → knee → ankle pitch → **ankle roll** (6 joints, 16 joints total).
Ankle roll is at the bottom, next to the foot, which is the usual humanoid order (OP3, Darwin-OP, ToddlerBot).

| Joint | Servo | Gears |
|---|---|---|
| hip yaw + hip roll | 2XL430 ×2 | metal |
| ankle roll + ankle pitch | 2XL430 ×2 | metal |
| head pitch + head yaw | 2XL430 ×1 | metal |
| hip pitch ×2 (body = thigh), knee ×2, neck pitch, head roll | XL430 ×6 | plastic |

Spares: 1× 2XL430 and 2× XL430. The knee is the only heavily loaded joint left on plastic gears.

The 2XL430's two output axes are **perpendicular but offset by 24 mm**. They do not intersect.
This was measured from a 2XL430 model in a third-party assembly. Driven horns are the ones with the Phillips screw.

The layout uses **straight, square legs** built from the servo stack, not from MicroDuck's crouched pose.
Every servo is at 0° or 90°, MicroDuck's ~5° inward home hip roll is dropped, and each leg is one vertical column
(hip pitch, knee, ankle, foot) at x = 8.2 mm, y = ±87.2 mm.
- **hip:** the 2XL430 sits under the trunk. Yaw is at y = ±24 mm, with its driven horn up into the trunk.
  Roll is 24 mm outboard, at y = ±48 mm.
- **hip pitch:** an XL430 beside the hip module, with its axis at the roll axis height (the axes cross, as in
  MicroDuck). Its horn faces inboard, `HIP_BRACKET_GAP` = 9 mm from the module's outer face, which leaves room for
  the roll bracket. Its body hangs down as the top half of the thigh. Over ±22° of hip roll, the closest the servo
  bodies get is 2.3 mm (box check).
- **knee:** an XL430 **perpendicular** to the hip-pitch servo. It lies flat with its body pointing forward, its
  top face against the bottom of the hip-pitch servo, and its front end **flush with the hip-pitch servo's front
  face**. Together they make a compact L-shaped thigh block. The knee axis therefore sits 21 mm **behind** the
  hip-pitch axis and 49.5 mm below it, so the thigh is ~53.8 mm axis to axis. That suits the backward-bent
  (MicroDuck-style) knee. `KNEE_SERVO = "back"` mirrors it, putting the knee 21 mm forward.
- **shin:** vertical. The ankle 2XL430 is moved forward so its pitch axis is directly below the knee axis
  (x ≈ −13 mm), and the foot stays centred under the ankle. The feet are therefore ~21 mm behind the hip axes in the
  straight CAD pose; the stance fit moves the centre of mass over them. Switch with `KNEE_SERVO` = "back" / "forward" / "up" (upright gives a 70.5 mm straight thigh).
- shin length: 55 mm from knee axis to ankle pitch axis (`SHIN`, the knob that sets hip height: hip pitch at z = 149 mm).
- **feet:** moved out under the columns. The stance is 174 mm (MicroDuck scaled: ~114 mm with its inward roll).
  The single-support hip-roll lever is now ~39 mm (foot centre to roll axis), giving roughly 0.65 N·m, ~45–50% of
  2XL430 stall. This is a hand estimate, on metal gears.
- ankle roll sits 24 mm **below** the ankle pitch, with the module sitting on the foot (the foot hangs from
  the roll horns). The module is upright: a home ankle roll of ±5° cancels the leg tilt. Its height is the lowest
  at which the real 2XL430 geometry clears the foot plate by 1 mm over ±20° of roll: roll axis at z = 20.4 mm,
  pitch axis at z = 44.4 mm (MicroDuck's ankle pitch is at 30.7 mm). Knee and hip are unchanged, so the shin is
  57 mm instead of 67.5 mm. Knobs in `build_layout.py`: `ROLL_RANGE_DEG`, `FOOT_T`, `FOOT_GAP`.
- **neck pitch:** the whole neck + head assembly sits `NECK_FORWARD` = 15 mm forward of the hips. The neck-pitch
  servo is an upright XL430 on the centreline. Its horn is at the bottom, on the trunk, and its body goes
  up as the neck. Its axis is directly below the head-pitch axis (vertical neck), and its top is `NECK_GAP` = 8 mm
  below the head module.
- **head roll:** an XL430 mounted **upside down** (`HEAD_ROLL_FLIPPED`): body up, roll axis near its bottom, horn
  facing back. It is centred on the yaw axis and stands on a mounting plate on the head 2XL430's yaw horn
  (`HEAD_MOUNT_GAP` = 4 mm to the plate top). A ~4.75 mm riser lifts it so the roll axis sits
  `HEAD_ROLL_AXIS_ABOVE_PLATE` = 16 mm above the plate, leaving room for the head bracket around the roll horn
  (horn radius 10 + bracket 3 + clearance 3). The roll axis is ~19 mm lower than with the servo upright.
- **head 2XL430:** turned around so head pitch is at the front. Head yaw sits 24 mm **behind** the head-pitch
  axis, putting the head's mass over the neck (`HEAD_YAW_SIDE`).

## Reference geometry

The geometry comes from `reference/microduck_robot_walk.xml`, the alpha walk model from
[pollen-robotics/microduck](https://github.com/pollen-robotics/microduck) @ `d7560ef`, licensed Apache-2.0
(see `reference/LICENSE.microduck`). It is measured in their home pose.

| | MicroDuck (XL330) | ours, scaled ×1.37 (estimate) |
|---|---|---|
| Mass | 744 g | ~2.0 kg (pessimistic; target ≤ 1.6 kg) |
| Hip-pitch height | 97 mm | ~133 mm |
| Hip pitch → knee → ankle → sole | 42 / 49 / 28 mm | 58 / 68 / 38 mm |
| Stance width | 84 mm | ~115 mm |

Note: the build tutorial repo ([AI-FanGe/Microduck-build-tutorial](https://github.com/AI-FanGe/Microduck-build-tutorial))
ships a different 19-DOF MJCF (it has arms and ankle roll). It does not match its own 14-servo walking code, so don't use it.

## Torque budget

Run it with `python analysis/torque_budget.py`. It computes static single-support torque and assumes walking peaks
are about 1.7× static.

| Joint | Servo | Ours (N·m) | % of stall (static) | Peak |
|---|---|---|---|---|
| hip roll | 2XL430 | 0.58 | 41% | ~70% |
| knee | XL430 | 0.48 | 34% | ~58% |
| ankle pitch, ZMP at foot edge | 2XL430 | 0.70 | 50% | ~85% |
| ankle roll, ZMP at foot side edge | 2XL430 | 0.62 | 44% | ~75% |
| hip pitch | 2XL430 | 0.08 | 6% | — |

Estimated mass is about 2.09 kg (servos 836 g).

MicroDuck runs its XL330s at about 25–35% of stall static. We have less margin, because the torque a joint needs
grows ∝ s⁴ while the XL430 only gives about 2.7× the XL330's torque. To close the gap:

- keep mass ≤ 1.6 kg (the head is about 28% of MicroDuck's mass, so keep ours light)
- keep the stance narrow
- keep knees nearly straight

## RX-28 version (current direction)

The inventory changed to 7× XL430, 3× 2XL430 and 14× RX-28. The new robot is `cad/build_layout_rx.py`; the XL design
above is kept for reference.
- **Legs: 5 joints, all RX-28 (10 servos), like MicroDuck.** Order: hip yaw (under the trunk) → hip roll (hanging
  below the yaw horn) → hip pitch (lying flat, body back; the yaw, roll and pitch axes cross at one point) → knee
  (standing, flush against the back end of the hip-pitch servo) → ankle pitch (61 mm below the knee). The ankle servo
  and foot are slid 15 mm inward (`ANKLE_INWARD`).
- **Head:** X-series (1× 2XL430 + 2× XL430), built by `cad/build_head_rx.py` (run after the legs; settings
  `TRUNK_H`, `NECK_FORWARD`, `NECK_GAP`, `MOUTH_*` at its top). `cad/build_all.sh` runs the whole chain.
- **Settings at the top of the script:** `YAW_Y`, `SHIN`, `BRACKET_GAP` (9 mm, the minimum for ±22° of hip roll),
  `KNEE_DROP`, `ANKLE_INWARD`, `FOOT_*`.
- **Run it headless** (~5 s; the FreeCAD GUI is slow and can hang on it):
  `~/Downloads/FreeCAD_1.1.1-Linux-x86_64-py311.AppImage freecadcmd cad/build_layout_rx.py`
  It writes `cad/robot_layout_rx.json` and `cad/xl_duck_rx_layout.FCStd`. To view it in the GUI, run
  `exec(open("cad/show_rx.py").read())`, which opens it visible and coloured.
- **Then:** `MUJOCO_GL=egl .venv/bin/python sim/build_mjcf.py --layout cad/robot_layout_rx.json --name xl_duck_rx`.
- **Current result (2026-10-16):** 1635 g (4S 1300 mAh battery). Stance: hip axes 116 mm up, hip +10°, knee −26°,
  ankle +16°; it stands. Torques as % of RX-28 stall (2.9 N·m at 14.8 V, estimated), both feet / one foot: knee 11/22%,
  hip roll 5/14%, ankle 7/14%. Tightest gaps in the stance: knee ↔ ankle servo 3.4 mm, hip yaw ↔ hip roll 4.0 mm.

### RX-28 brackets, feet and motion ranges

- **Printed parts** (`cad/rx_parts.py` building blocks, composed in `build_layout_rx.py`), designed for FDM in
  PLA/PETG and written as print STLs to `cad/print/`:
  - **Horn/idler pad:** Ø26 × 3 mm disc on the horn or idler disc. It has a Ø8.4 hub bore and 8 × M2 clearance holes
    on a Ø16 circle (4 of the horn's 8 are used), counterbored for socket heads. (The hole start angle is a guess: check it
    on a real horn.)
  - **Face plate:** sits on the case's screw-hole **rim** and is **flush with the raised centre** (horn side: rim
    z = −4.75, centre −2.0; idler side: −34.75 / −37.5; 2.75 mm thick). The cut-out is traced from the raised centre
    plus 0.3 mm. The outline is a rounded hull of only the case holes that plate uses, plus where it joins the rest of
    the part, so it doesn't follow the octagon. Case holes: x = ±15 at y = −4.5, 12.5, 29.5; x = ±8.5 at y = 35.8.
  - **Conformal fill:** each part starts as a generous block, minus the servo keepout (`rp.servo_keepout`: the case
    body octagon between the rims, the raised centres, the rotating horn/idler discs and hubs, each + clearance). Parts
    therefore hug the servos, chamfers included, and fill the free space.
  - **Leg parts (each side):**
    - **yaw saddle:** one solid clamp round the top of the roll servo, with the yaw-horn pad in its top. The servo
      slides up into it: rails run in the case's side grooves (0.6 mm clear of the face plates). Inboard, lips on the
      plates' outer faces take four M2.5 self-tappers (two per face) into the rail; outboard there is only the rail,
      since the roll U's side web swings in there. It is filled 3 mm on the inboard side; vertical corners are rounded
      at 8 mm so the two saddles clear each other when the hips yaw.
    - **roll U:** 4 mm pads and arms. Two ridges per arm, ramped down before the pad screw circle. Gussets into the
      side web, which carries the Ø23 hip-pitch pad.
    - **thigh:** the hip-pitch (lying) and knee (standing) servos form an L. There is a rounded triangular plate in
      each corner (inner: under the hip-pitch servo in front of the knee servo; outer: above the knee servo behind the
      hip-pitch servo), on both faces, so 4 per leg. Each covers case holes of both servos. Long M2 bolts tie the
      inner-face and outer-face plates together through the cases, with head pockets outboard. Inboard plates are
      flush with the raised centre (the shin and roll U pads turn just outside); outboard ones run 3 mm past the idler
      disc face, over the hubs.
    - **shin (one smooth part):** 5 mm pad on the knee's inner horn, a strap straight down, a rounded S-jog inward just
      above the ankle servo's inner top edge (it doesn't cover the top), and a plate on the ankle's inner face bolted
      to its case holes. The profile is rounded in 2D (3D fillets crash OpenCascade on these shapes). With no plate on
      the ankle top, the shin is back to the minimum length the knee servo needs (62.5 mm).
    - **foot U:** pads on the ankle horn and idler, uprights to the sole, flanges with gussets.
  - Parts that slide past each other in a plane get a 0.5 mm gap (`SLIDE_GAP`).
  - The head and neck brackets are still simple plates.
  - In the sim model, each part's mesh gives its looks and mass (PLA, 80% fill). Its convex pieces are the clearance
    shapes: a U-bracket's hull would otherwise swallow its servo.
- **Feet:** rounded-rectangle soles, 90 × 60 × 6 mm, 22 mm corner radius, flat bottom. In the sim model the sole mesh
  is the foot's collision shape.
- **Derived lengths:** the shin is the shortest length at which the knee servo swings clear of the shin bracket
  (65.5 mm). The yaw horn sits high enough that the yaw servo clears the lying hip-pitch servo as the hip yaws.

Clearance shapes: each servo body is an **octagonal prism** along its output axis, measured from its CAD outline with
the flanges and corner chamfers (RX-28 chamfers ~5.3 mm, XL430 ~2 mm). Each horn is a disc. Brackets are boxes; the
feet are the rounded soles.

Motion ranges (`sim/check_collisions.py --scene sim/scene_xl_duck_rx.xml`, 2026-10-16). Servos are zeroed in the CAD
pose; the RX-28 travel is ±150°.

| Joint | Collision-free from CAD zero | Stance | Limited by |
|---|---|---|---|
| hip yaw | −57° … +97° | 0° | feet hit each other ; roll U-bracket ↔ other leg's hip roll |
| hip roll | **−26° … +27°** | 0° | foot ↔ other leg's ankle bracket ; thigh servo ↔ hip-yaw servo |
| hip pitch | **full ±150°** | −11° | — |
| knee | −110° … +68° | +25° | knee servo ↔ shin bracket ; ankle ↔ hip-roll servo |
| ankle | −104° … +94° | −14° | ankle servo ↔ foot |
| neck pitch | −95° … +146° | −3° | head ↔ hip-yaw servos |
| head pitch | **−59°** (looking up) … +166° | +3° | neck U bottom plate ↔ head module's bottom horn |
| head yaw, head roll | full ±180° | 0° | — |

The hip-pitch limit (±47° with plain boxes) was an artifact of treating the horn as covering the whole servo face. The
head-pitch limit was real: `NECK_GAP` went from 8 to 20 mm and the neck U bottom plate now sits only under the front of
the head module.

## CAD layout (FreeCAD)

`cad/build_layout.py` places the servos at MicroDuck's joint frames (scaled ×1.37), draws joint-to-joint
"bones" and feet, and reports any servo-servo interference. Run it inside FreeCAD with
`exec(open("cad/build_layout.py").read())`.
The joint frames come from `analysis/export_frames.py` and are written to `cad/joint_frames.json`.

The interference check uses each servo's bounding box as a solid. The vendor CAD imports as open shells, so a
direct boolean check always reports zero volume. The script resolves collisions by pushing the colliding joint
(and everything after it) away. It never moves the legs below the hip, because walking depends on that geometry.

Current result: no overlaps and no collision pushes needed. Every servo is placed explicitly and square. Only the
home pose is checked, plus the hip-roll sweep.
The resolved joint positions are written to `cad/joint_frames_resolved.json`.
There are no brackets yet: this is a packaging check, not a printable design.

Servo CAD lives in `cad/vendor/`, which is gitignored because it is third-party geometry:
- `XL430_W250_T.step`: from [jess-moss/koch-v1-1](https://github.com/jess-moss/koch-v1-1) `hardware/follower/STEP/Robotis_DYNAMIXEL_XL430_W250_T.STEP`.
  This is the ROBOTIS model; the ROBOTIS download links are currently 404.
- `RX28_local.brep`: one RX-28 from `cad/reference/roboticarm.STEP` (a third-party arm, gitignored), extracted by
  `cad/extract_rx28.py` (run headless). The output side is the face with the raised Ø10 spline boss. The model has no
  horn, so the real horn is added: a Ø22 × 2 mm disc with a Ø8 hub standing 3 mm proud. Frame: output axis = local Z,
  horn **disc** face at z=0 (the hub goes into a hole in the bracket), body toward −Z (38.5 mm), long end toward +Y,
  case squared to x/y (the arm had it 9.4° off).
- `2XL430_local.brep`: extracted from `cad/reference/balancing-plate-1.snapshot.1/Main assembly.STEP`
  (also gitignored), re-framed so that axis A = local Z through the origin and axis B ∥ Y through (24, *, 0).

## MuJoCo model + stance

```
# 1. in FreeCAD (Python console or MCP): rebuild the layout and export cad/robot_layout.json + servo meshes
exec(open("cad/build_layout.py").read())
# 2. build the MuJoCo model, fit the standing pose, check that it stands, save sim/stance.png
uv venv .venv && uv pip install -p .venv -r requirements.txt   # once
MUJOCO_GL=egl .venv/bin/python sim/build_mjcf.py
# 3. look at it
.venv/bin/python sim/view.py
```

To iterate, change the link lengths and servo placement in `cad/build_layout.py` (`SHIN`, `HIP_BRACKET_GAP`,
`KNEE_SERVO`, `NECK_GAP`, `HEAD_MOUNT_GAP`, ...) and redo steps 1–2. The mass and stance settings are at the top of
`sim/build_mjcf.py`.

- **Model:** every link is named after the joint that drives it, and in the CAD zero pose (straight legs) every body
  frame is aligned with the world frame.
  - **Inertia** is explicit per body: each servo is a solid box at its datasheet mass. Brackets are rods from joint
    to joint (`BRACKET_BASE_G` + `BRACKET_G_PER_MM`). The trunk carries an electronics block (`TRUNK_EXTRA_G` = 230 g),
    the head a shell (`HEAD_SHELL_G` = 90 g), and each foot is a PLA plate plus a sole.
  - **Joint dynamics** (damping 0.12, armature 0.0042, friction loss 0.292) come from ToddlerBot's 2XL430 system
    identification (same W250 motor as the XL430). Stall is 1.4 N·m. The position actuators are a rough `KP` = 8 N·m/rad.
  - **Contacts:** only the feet collide; servo meshes are visual only.
- **Masses:** the trunk carries its shell and wiring (`TRUNK_EXTRA_G` = 105 g). A **backpack** behind it holds a
  **battery** (3S 1000 mAh, 90 g, lower) and a **compute** stack (Pi Zero 2W + bus adapter + buck + IMU, 45 g, above
  it); see `BACKPACK`.
- **Stance fit:**
  - The trunk is held at `TRUNK_PITCH_DEG` (0 = upright) and the hip-pitch axis at `HIP_HEIGHT_RATIO` (90%) of
    straight-leg height. Feet stay flat, the centre of mass sits over the feet, and the head stays level.
  - With `FEET_UNDER_HIP_ROLL`, each **foot is rolled in under its hip-roll axis**: the hip rolls, and the ankle
    rolls back to keep the foot flat. The CAD stays square; the roll only exists in the pose.
  - Within those constraints the fit minimises Σ(τ/τ_stall)² for static gravity torques. `KNEE_BEND` = "forward"
    (gentle), "backward" (MicroDuck-like fold) or `None` (whichever is cheaper).
  - The result becomes the `home` keyframe in `sim/xl_duck.xml`.
- **Clearance:** every servo box keeps at least `MIN_CLEARANCE` = 2 mm from every servo box on another link in the
  stance (`mj_geomDistance` on non-colliding check boxes). This is enforced in the fit, and the 3 tightest pairs are
  printed.
- **Check:** the script fails if the robot doesn't hold the `home` pose on its actuators for 3 s.

Current result (2026-10-16): **1498 g**. Stance, backward knee: hip +18°, knee −44°, ankle +26°, hip height 134 mm,
trunk upright, **hip roll 19° inward** (stance width 96 mm), neck nearly vertical (−1.5°). It holds the pose in simulation. Static torques, as % of stall:

| Joint | Both feet down | All weight on one foot |
|---|---|---|
| knee | 9% | 21% |
| hip roll | 3% | 3% |
| hip pitch | ≤ 5% | ≤ 10% |
| neck pitch, head pitch | 3% | 3% |

All other joints are ≤ 5%. With the feet under the roll axes, hip-roll load is nearly gone; with the feet under the
leg columns, it was 33% on one foot.

**Open issue:** the 19° home roll uses almost all of the roll range I'd checked: ±22° at the hip (thigh vs hip module)
and ±20° at the ankle (module vs foot). Around that home pose, the legs need roughly 19° ± 20° of roll. Re-run those two
CAD sweeps for the real range, or bring the leg column closer in so less roll is needed.

## Self-collision check

`.venv/bin/python sim/check_collisions.py` starts from the `home` stance and sweeps every joint through its range
(1° steps). It reports each joint's collision-free range and the limiting pair, then sweeps the leg joint pairs that
move together on a 5° grid. Geometry is servo bounding boxes (conservative, horns included) plus foot plates;
brackets aren't modelled yet.

Result (2026-10-16), left leg (the right leg is a mirror):
- **Ankle module ↔ its own foot touches in the standing pose** (box check −0.1 mm; the real mesh has ~1 mm). The
  stance's 19° ankle roll uses almost all of the ±20° the foot clearance was designed for, so the foot can barely
  roll further that way.
- **Hip roll** stands at −19° in a ±22° range, leaving 3° further inward. No collisions anywhere in the range.
- **Knee** is collision-free up to +83° (home +45°), limited by knee servo ↔ ankle module. 18% of knee × ankle-pitch
  combinations collide.
- **Ankle pitch** is free down to −86°, limited by the thigh servo hitting the foot in a deep crouch.
- **Head pitch** is free down to −23°, limited by neck servo ↔ head module.
- **Hip yaw, hip pitch, neck pitch, head yaw, head roll:** no collisions anywhere in their ranges.

## Training (mjlab)

```
cd train && uv venv -p 3.12 .venv && uv pip install -p .venv -e .     # once
MUJOCO_GL=egl .venv/bin/train XlDuck-Velocity-Flat --env.scene.num-envs 512 --agent.max-iterations 200
```

- **Task:** `train/src/xl_duck_rl/` uses mjlab's base velocity-tracking task on flat ground, with the robot loaded
  from `sim/xl_duck.xml`. The `home` keyframe is the starting pose and only the feet collide.
- **Actuators:** rough PD (`KP` 8, `KD` 0.3), limited to 1.4 N·m. Action scale is 0.5 rad around `home`.
- **Commands:** forward/back −0.2…0.3 m/s, sideways ±0.15 m/s, turning ±0.75 rad/s.
- **Logs:** written to `train/logs/rsl_rl/xl_duck_velocity/` in tensorboard format.
- **First test (2026-10-16):** 512 envs, 200 iterations, 4 min 43 s, sharing the GPU with an Isaac run. It used about
  0.7 GB of GPU memory. Falls dropped to 0 by about iteration 100 and episode length reached ~890/1000 steps, so it
  stands and survives. Velocity tracking is still poor at that point (xy error ~0.4 m/s), as expected for 200 iterations.

### RX-28 robot

```
MUJOCO_GL=egl .venv/bin/train XlDuckRx-Velocity-Flat --env.scene.num-envs 1024 --agent.max-iterations 3000
DISPLAY=:1 MUJOCO_GL=egl .venv/bin/play XlDuckRx-Velocity-Flat --agent trained --checkpoint-file <run>/model_2999.pt --num-envs 1 --video True --video-length 600
```

- **Task:** `XlDuckRx-Velocity-Flat`, loaded from `sim/xl_duck_rx.xml`. Forward commands go up to 0.4 m/s.
- **RX-28 model** (`train/src/xl_duck_rl/robot.py`), from the ROBOTIS e-Manual and the older user manual:

  | | Value | Source |
  |---|---|---|
  | Gear ratio | 193:1 | e-Manual |
  | Stall torque | 2.8 N·m @ 12 V, 3.7 @ 16 V, 3.7 @ 18.5 V → **3.2 N·m** on the 4S pack under load | manuals |
  | No-load speed | 60 rpm @ 12 V, 79 @ 16 V, 85 @ 18.5 V → **7.3 rad/s** | manuals |
  | Control | no PID: "compliance slope" ramps torque over 32 units (9.3°) of error by default → **kp ≈ 20 N·m/rad** | e-Manual |
  | Damping | back-EMF: stall / no-load speed → **kd ≈ 0.44 N·m·s/rad** | derived |
  | Torque vs speed | linear drop to 0 at no-load speed (mjlab `DcMotorActuatorCfg`) | DC motor |
  | Armature | ~0.86 g·cm² rotor × 193² → **0.0032 kg·m²** | estimate |
  | Friction loss | **0.15 N·m** | guess |
  | Resolution | 0.29° (1024 units over 300°); Moving Speed 0.111 rpm/unit | e-Manual |

  The head and mouth XL430s get the same DC-motor model (1.4 N·m, 57 rpm @ 12 V, kp 8). Every motor has a
  1–3 step (5–15 ms) command delay for the Pi → ESP32 → RS-485 path. Training randomizes gains ±20 %, torque
  limits −15/+10 % and joint friction ½–2×, since nothing here is measured yet. A pendulum sysID of one RX-28
  would replace the armature and friction guesses.
- **First run (2026-10-17):** 1024 envs, 3000 iterations, 75 min on a GPU shared with another run (1.2 GB).
  It stands by iteration 250 but learns slower than the XL robot, with the heavier, forward head. At the end
  episodes last 961/1000 steps, linear tracking reward is 1.66 (XL 1.79), turning 1.01 (XL 1.58). In the
  play video (`train/logs/rsl_rl/xl_duck_rx_velocity/<run>/videos/play/`) it walks without falling.

- **Runs since (2026-10-17)**, scored with `play_mujoco.py --check 8` (plain MuJoCo, course on):

  | Run | What changed | Walk 0.2 m/s | Turn on the spot | Stand |
  |---|---|---|---|---|
  | `rx_dc_scratch` | datasheet RX-28 model, from scratch, 6000 it | 0.19 m/s (flat) | 0.48 rad/s | steps in place |
  | `rx_still` | + stand-still penalty, 25 % zero commands | 0.16 m/s | **frozen** | still |
  | `rx_rough2` | + rough terrain, curriculum per robot | 0.06 m/s on the course | frozen | still; turning unlearned past it 9000 |
  | `rx_rough3` | + terrain capped at 70 %, 35 % flat | 0.16 m/s (it 10500) | frozen | still |
  | `rx_turn` | + 15 % turn-in-place commands | 0.21 m/s flat, 0.06 over the 2 cm steps | **0.49 rad/s** | still |

  `rx_turn/model_11999` is the current best: it walks, turns in place and while walking, stands still and
  shrugs off training-size pushes. Its weak spot is the 2 cm steps at the top of the capped range.
  Training metrics hid two of these problems (the frozen turn, unlearned turning), so check every run with
  `--check`.

## Electronics

- **Bus:** the XL430 and 2XL430 are both TTL (3-pin JST-EH: GND, VDD, DATA). They use Protocol 2.0 and share
  one bus. The 2XL430 takes 2 IDs and shares one baud rate between them.
- **Controller:** ESP32 + 74LVC2G241 half-duplex buffer (at 3.3 V), or the Waveshare Bus Servo Adapter (A).
  Library: Dynamixel2Arduino.
- **Power:** 3S, with the rail kept ≤ 12 V (XL430 range 6.5–12 V). Servos are about 1.4 A each at stall.
  Put a 470–1000 µF capacitor on the rail.

## Next

- [ ] Identify the XL430 motor model (BAM pendulum rig) at the battery voltage we'll actually use
- [ ] Hip CAD around the 2XL430
- [ ] Our own MJCF from that CAD
- [ ] Train policy
