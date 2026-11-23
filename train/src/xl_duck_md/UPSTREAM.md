# xl_duck_md: MicroDuck's training setup on the RX robot

Source: [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) @ `b02fdea`
(2026-10-12), Apache-2.0. The pristine files we build on are in `train/vendor/microduck_rl/` (with `LICENSE`,
`AGENTS.md`, `COMMIT`); never edit them. See what we changed with

```
diff -r train/vendor/microduck_rl/src/mjlab_microduck/tasks train/src/xl_duck_md/tasks
```

Every change in `tasks/` carries an `# XL-DUCK:` comment; this file lists them with the reason. The rule: only the
robot is ours. MicroDuck's task design (rewards, weights, curricula, commands, randomization, observations, PPO,
teachers) is copied as is.

## Layout

| path | what |
|---|---|
| `robot.py` | the only robot-specific module; stands in for `mjlab_microduck/robot/microduck_constants.py` |
| `calibrate.py` -> `calibration.json` | our robot's stand height, sit height and sitting pose, measured in sim |
| `tasks/` | MicroDuck's task files (`mdp.py`, `distill.py`, `symmetry.py`, velocity / standup / velstand cfgs) |
| `tasks/__init__.py` | their registry cut to the 3 tasks below; their runner class verbatim |

Tasks: `XlDuckMD-Velocity-{Flat,Rough}`, `XlDuckMD-StandUp-{Flat,Rough}`, `XlDuckMD-VelStand-{Flat,Rough}`.
Pipeline (as theirs): Velocity (walk) -> StandUp (stand expert) -> VelStand warm-started from the walk, with the
stand expert and the walk as frozen BC teachers. Chosen checkpoints live in `train/policies/md_walk.pt` and
`md_stand.pt` (VelStand reads them there).

```
cd train
MUJOCO_GL=egl .venv/bin/train XlDuckMD-Velocity-Flat --env.scene.num-envs 4096 --agent.logger tensorboard
MUJOCO_GL=egl .venv/bin/train XlDuckMD-StandUp-Flat  --env.scene.num-envs 4096 --agent.logger tensorboard
MICRODUCK_WARM_START=1 MUJOCO_GL=egl .venv/bin/train XlDuckMD-VelStand-Flat --env.scene.num-envs 4096 \
    --agent.logger tensorboard --agent.resume True --agent.load-run <velocity run> --agent.load-checkpoint <walk ckpt>
```
`--agent.logger tensorboard`: their cfgs log to wandb (not set up here, and it would send data out).

## The robot (`robot.py`)

Our robot is built from `sim/xl_duck_rx.xml` (unchanged on disk) so that MicroDuck's code finds what it expects:

| MicroDuck expects | how |
|---|---|
| body names `trunk_base`, `yaw2roll`, `hip_l`, ..., `jaw_soft`, `bearing_roll`, ... | renamed (`BODY_NAMES`); joint names already match |
| joint order 0-4 left leg, 5-8 neck/head, 9-13 right leg | right leg moved after the neck in the tree |
| 14 actuated joints, 61-D actor obs | mouth joint removed (jaw welded to the head); their jaw is passive too. On the robot the mouth servo holds closed |
| `left_foot_collision` / `right_foot_collision` | foot geoms renamed |
| collision families walk / groundcontact / allcollisions | one mesh per clearance part (`box_*` RX-28 housing, `brk_*` bracket or shell; MuJoCo collides it as its convex hull, as MicroDuck's one mesh per part), hulls capped at 64 vertices; housings named `<body>_<k>_servo_collision` on allcollisions. Look: `python -m xl_duck_md.view <family>` |
| BAM actuator (XL330) | **ours**: RX-28 sysID DC motor and command delay (`xl_duck_rl/robot.py`, fleet means of 16 servos, `analysis/sysid_rx28`), their target regex. `ServoDcMotorActuator` clamps the goal to the joint range first, as the servo firmware does with its angle limits (without it the policy held hip roll at the end stop at full stall, target +237 deg) |
| joint ranges that keep legs off the body (their AGENTS.md: "with proper joint-range limits the policy can't actually reach the body") | hip yaw -15..+25 (toe-out 15: the roll brackets meet on the robot; toe-in 25: they touch in the clearance geometry at 30) / neck pitch -75..60 (U-bracket meets the body shell at -77; head-pose command back capped at -0.87 rad, theirs -1.10) / hip roll -22..+2 / hip pitch -45..+90 deg (left; right mirrored), `sim/build_mjcf.py` RANGE_DEG_RX, from a self-collision map. Per-joint limits can't separate our nested leg and shell fully (knee / ankle / yaw combinations still collide); the walk family stays MicroDuck's (shins + battery holder self-collision-only); the all-parts-self-collide variant was tried and reverted |

Collision geoms: walk 5 (2 feet + shins and battery holder self-collision-only, as theirs), groundcontact 18,
allcollisions 45 (theirs 5 / 11 / 70). The battery holder (backpack) is
self-collision-only in every family, as their power_support (XL-DUCK: in groundcontact / allcollisions the other
parts are contype 3, so they hit it; with 1/1 the knees folded through it, `robot.py` BODY_CONTYPE). Body pairs whose hulls already
overlap in the CAD or home pose get an exclude (only head roll / head pitch).

## Robot-physical constants

Their tasks hold numbers measured on their robot (0.74 kg, trunk at 0.115 m standing). Each is wrapped in a
mapping from `robot.py`, MicroDuck's value kept visible:

| wrapper | rule | used for |
|---|---|---|
| `R.z(v)` | their sit..stand trunk-height span mapped linearly onto ours (0.0814..0.1573 m, measured) | absolute trunk heights: gates, targets, spawn heights, caps |
| `R.dz(v)` | span ratio (x1.38) | height differences: command ranges, height stds, spawn offsets |
| `R.force(v)` | body-weight ratio (x2.73) | contact-force thresholds (servo / head / trunk impact) |
| `R.torque(v)` | stall-torque ratio, RX-28 2.24 / XL330 0.96 N*m (x2.33) | servo stall threshold |
| `SIT_JOINTS` | our stable folded-leg sit (calibrate.py), same joint indices | StandUp sitting reset, VelStand sitting spawns |

## All changes in `tasks/`

| file | change | why |
|---|---|---|
| all | `mjlab_microduck.*` imports -> `xl_duck_md.*` | package name |
| `__init__.py` | registry cut to Velocity / StandUp / VelStand, ids `XlDuckMD-*` | only the VelStand pipeline is used |
| `backlash.py` | not copied | no backlash robot variants |
| `mdp.py` `randomize_bam_friction` | scales MJCF joint frictionloss (same per-env scalar, non-accumulating) instead of BAM's friction budget | no BAM actuator; our sysID friction lives in frictionloss |
| `mdp.py` defaults | height defaults of `set_random_ground_state`, `maybe_set_random_prone_orientation`, `fallen_too_long`, `recovery_success`, `body_pose_tracking_locomotion`, `com_upward_velocity`, `height_progress`, `head_pose_bias_penalty` wrapped in `z()` / `dz()` | robot-physical |
| `microduck_standup_env_cfg.py` | `SIT_Z`, `STAND_Z` measured; `SITTING_JOINT_OVERRIDES` ours; heights / height stds / body-command z ranges / spawn heights wrapped | robot-physical |
| `microduck_velstand_env_cfg.py` | gates, nominal height, z ranges, spawn heights wrapped; impact thresholds `force()`, stall `torque()`; `SIT_JOINT_OVERRIDES` ours | robot-physical |
| `microduck_velstand_env_cfg.py` | warm start and BC teachers from `train/policies/md_walk.pt` / `md_stand.pt` | their checkpoints are their robot's |
| `microduck_velstand_env_cfg.py` | `ENABLE_ANCHOR_YAW_REMAP = False` | the table is their walk policy's measured yaw response; ours needs measuring (open, below) |
| `microduck_velocity_env_cfg.py` | spawn `reset_base` z, foot clearance / swing targets, body-pose nominal height wrapped in `z()` / `dz()` | robot-physical (spawn was absolute: ours started 3-4 cm in the floor) |
| `mdp.py` `self_collision_contacts`; velocity + standup `self_collisions` use it | counts robot-robot contacts from the contact buffer | mjlab's subtree-vs-itself contact sensor reads 0 on mujoco_warp (CPU: 6, GPU: 0 in the same pose), so their -1.0 term never fired, theirs included |
| velocity + standup: `ENABLE_KP/KD_RANDOMIZATION` on, kp (0.82, 1.49), kd (0.82, 1.22), joint friction (0.6, 1.4), new `randomize_servo_stall` (0.82, 1.30) | our RX-28 fleet's servo-to-servo spread | theirs is BAM's (kp DR off, friction +-10 %, supply-voltage DR inside BAM) |
| `mdp.py` `randomize_delayed_actuator_gains` | per-joint `dr.pd_gains` on our actuator | BAM-only otherwise (silently skips other actuators) |
| `microduck_velocity_env_cfg.py` `ENABLE_SYMMETRY = True` (their mirror loss, coeff 0.5) | on | without it rx_md_walk settled into a constant clockwise spin; their mirror table verified on our robot (legs and head mirror exactly) |
| `microduck_velocity_env_cfg.py` turn-in-place bucket 20 %, \|wz\| ≥ 0.2 (`TURN_IN_PLACE_FRACTION` / `_MIN_FRAC`, upstream velstand v8b; recipe 15 %, ≥ 0.4) | on | same reason as `track_yaw_fine` below |
| `microduck_velocity_env_cfg.py` `air_time` → `feet_air_time_single_support` (also in VelStand's `feet_air_time_upright`), `feet_flight` −2 (`FLIGHT_WEIGHT`) | on | mjlab's feet_air_time pays each foot separately, so flight paid double: rx_md_walk_yaw15 ran (29–41 % of steps both feet up, 0 % double support) |
| `microduck_velocity_env_cfg.py` / `microduck_standup_env_cfg.py` head-pose command: neck back −0.87 rad (theirs −1.10), head pitch clamped into `HEAD_PITCH_BAND` per neck pitch (`mdp.UniformPoseCommandCfg.pitch_band`) | on | our head hits the trunk in 7.3 % of their command box (neck back + head back, or neck forward + chin down), up to 42 mm; the walk model has no head collision, so training drove it there |
| `microduck_velocity_env_cfg.py` `head_vel` −0.05 (`HEAD_VEL_WEIGHT`, `mdp.head_joint_vel_upright`) | on | head shook while walking (head yaw 28–33° peak-to-peak); the servo targets swing too, so it's the policy's choice and escapable, unlike the tight head_pose_tracking their notes warn against |
| `microduck_velstand_env_cfg.py` `del cfg.rewards["head_vel"]` | on | upright-gated, so in VelStand (falling does not end the episode) lying down escaped it; v3 collapsed to 98 % fallen |
| `microduck_velocity_env_cfg.py` `track_yaw_fine` reward (upstream's `track_yaw_rate_fine`, std 0.35, weight 2, from their velstand v8b) | on | rx_md_walk_sym @5000: turning in place flat, yaw drift swinging ±1 rad/s between checkpoints (`yaw_sweep.py`); resumed from @5000 as rx_md_walk_yaw (local) / rx_md_walk_yaw_s2 (server, seed 2) |

## Open (to do before VelStand is trained)

- Measure our walk anchor's yaw response and rebuild `ANCHOR_YAW_REMAP` (their procedure: fed vs achieved yaw rate
  per linear-speed knot, 8 envs per cell), then re-enable it.
- Check the topple-push ramp (+-0.6 -> +-1.2 m/s) knocks our heavier, taller robot over about as often as theirs
  ("1 m/s topples it ~100 %").
- Re-measure `BODY_NOMINAL_Z` under our walk policy standing still (theirs: measured under their policies; ours is
  mapped from the HOME settle).
- MuJoCo deployment rehearsal for these policies (their `scripts/infer_policy.py` uses BAM): `play_mujoco.py` /
  `safety_check.py` build the original robot (15 joints, our order) and need the `robot.py` model.
| `microduck_velocity_env_cfg.py` actor `hidden_dims` from `MICRODUCK_ACTOR_HIDDEN` (default 512,256,128) | on | ESP32-sized actor (128,128,64) fine-tune; tyro could not override it on the command line |
| `microduck_velocity_env_cfg.py` `MICRODUCK_WALK_BC=<coef>`: PPO + BC on every frame to `policies/md_walk.pt` (distill.py walk anchor, gates at 180°) | off unless set | the small actor lost the teacher's turning under plain RL |
| `distill.py` `load_expert_from` rebuilds the expert MLP from the checkpoint's shapes when they differ from the student | on | big teacher, small student |
| `robot.py` joint ranges: MJCF range = servo goal limit (`GOAL_RANGE`, clamped by the actuator / play / web); physics unlimited except the real stops (`HARD_STOP_DEG`: neck back −77, hip yaw toe-out ±17) | on | the range acted as a hard stop the robot lacks: hip roll leaned on it at 37–264 % stall; mjlab's `joint_pos_limits` reward is off on unlimited joints |
| `microduck_velstand_env_cfg.py` `MICRODUCK_ONE_POLICY=<coef>`: one policy, md_walk.pt teaches tilt < 35°, md_stand.pt tilt > 35°, both at <coef>; no body-pose control, unmasked stand teacher, symmetry on (velocity SYMMETRY_CFG; VelStand had none); actor `hidden_dims` from `MICRODUCK_ACTOR_HIDDEN` | off unless set | one ESP32-sized walk + get-up policy |
| `tasks/distill.py` `fake_quant_int8` / `MICRODUCK_QAT=1`: PpoWithExpertBc runs the actor with int8-rounded weights (per row, amax / 127, straight-through gradient); experts stay float | off unless set | int8-aware fine-tune for the ESP32 w8 path |
| `mdp.py` `randomize_servo_joints_uniform` samples the servo goal range (`GOAL_RANGE`), not `joint_pos_limits` | on | unlimited joints have ±inf limits: VelStand's wide spawns gave NaN observations |
