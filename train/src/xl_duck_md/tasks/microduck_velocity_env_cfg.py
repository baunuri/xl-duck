"""Microduck velocity (walking) environment.

The main locomotion task: velocity-command tracking + head-pose commands.
The reward/regularization recipe is locomotion-focused (lean tracking +
gait/feet terms, curriculum-ramped action-rate smoothing), with:

  - foot_slip kept at -0.1 (deliberately weak — stronger was too restrictive
    for this robot's pivot-heavy turning)
  - fixed, modest command ranges (ang ±1.0 makes turning learnable) instead of
    a widening curriculum that outpaced the robot's capability
  - turn-in-place: 15% of envs get lin=0 + |ang| ∈ [0.4, 1.0] (2026-07 audit:
    independent uniform sampling makes spin-on-the-spot ~2% of data → untrained)
  - head_pose_tracking as a primary objective, plus an EMA-based head_pose_bias
    penalty that prices only the escapable DC head droop (see below)
  - body_pose tracking infra kept intact but DISABLED (weight 0) so the obs
    slot stays alive for envs that use it
"""

import math
import os
from pathlib import Path
from copy import deepcopy

NUM_STEPS_PER_ENV = 24

# Fraction of envs commanded to spin on the spot (lin=0, |ang| ∈ [0.4·max, max]).
TURN_IN_PLACE_FRACTION = 0.2  # XL-DUCK: upstream velstand v8b (was 0.15)
TURN_IN_PLACE_MIN_FRAC = 0.2  # XL-DUCK: upstream velstand v8b (default 0.4: |wz| < 0.4 in place never trained)
FLIGHT_WEIGHT = -2.0  # XL-DUCK: both feet off the floor; rx_md_walk_yaw15 ran (29-41 % flight, 0 % double support)
HEAD_VEL_WEIGHT = -0.05  # XL-DUCK: neck/head joint speed² while upright; rx_md_walk_yaw15 swung head yaw 28 deg walking
# XL-DUCK: neck and head pitch together hit the trunk before either joint's limit: neck back + head tilted back (back of
# the head), neck forward + head pitched down (jaw on the chest). Collision-free head pitch band per neck pitch (absolute
# deg; clearance geometry, worst case over the commanded head yaw ±80 / roll ±18), 3 deg margin. Head-pose commands are
# clamped into it (mdp.UniformPoseCommandCfg.pitch_band).
_PITCH_BAND_DEG = ((-75, 10, 82), (-60, -7, 82), (-45, -21, 82), (-30, -36, 82), (-15, -56, 82), (0, -73, 82),
                   (10, -82, 82), (15, -86, 81), (30, -86, 77), (45, -86, 72), (60, -86, 65))
HEAD_PITCH_BAND = tuple((math.radians(n), math.radians(lo + 3), math.radians(hi - 3)) for n, lo, hi in _PITCH_BAND_DEG)

# Symmetry
ENABLE_SYMMETRY = True  # XL-DUCK: rx_md_walk (no symmetry) settled into a constant clockwise spin; mirror table verified on our robot

# Domain randomization toggles
ENABLE_COM_RANDOMIZATION = True
ENABLE_HEAD_COM_RANDOMIZATION = True  # Randomize CoM of the head assembly bodies
ENABLE_KP_RANDOMIZATION = True  # XL-DUCK: RX-28 fleet sysID spread (analysis/sysid_rx28), not MicroDuck's
ENABLE_KD_RANDOMIZATION = True  # XL-DUCK: RX-28 fleet sysID spread (analysis/sysid_rx28), not MicroDuck's
ENABLE_MASS_INERTIA_RANDOMIZATION = True  # Can enable once walking is stable
ENABLE_JOINT_FRICTION_RANDOMIZATION = True  # Scales BAM's friction budget per-env via FrictionDRBamActuator.friction_scale
ENABLE_JOINT_DAMPING_RANDOMIZATION = False
ENABLE_ARMATURE_RANDOMIZATION = True  # Reflected rotor inertia (microban-style). DOES affect BAM (armature is set, not zeroed).
ENABLE_VELOCITY_PUSHES = True  # Velocity-based pushes for robustness training
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True  # Simulates mounting errors
ENABLE_ENCODER_BIAS = True  # Per-env joint encoder calibration offset (actor obs sees joint_pos + bias)
ENABLE_BASE_ORIENTATION_RANDOMIZATION = False  # Randomize initial tilt to force reactive behavior

# Head/body pose command tracking (replaces the old neck-offset disturbance scheme).
# Head pose: 4D deltas-from-HOME on neck/head joints; vel env tracks these as a
# primary objective. Body pose: 6D delta in [x, y, z, roll, pitch, yaw]; vel env
# samples small ranges + tiny reward weight so input neurons stay alive but
# tracking isn't the priority (standup env raises the weight).
HEAD_POSE_CMD_RESAMPLE_S = (2.0, 5.0)
BODY_POSE_CMD_RESAMPLE_S = (2.0, 5.0)

# Observation configuration
USE_PROJECTED_GRAVITY = True  # If True, use projected gravity instead of raw accelerometer

# Domain randomization ranges (adjust as needed)
# Conservative ranges proven to be stable - can increase gradually if needed
COM_RANDOMIZATION_RANGE = 0.003  # ±3mm initial, ramped to ±8mm via curriculum
# Head CoM randomization: applied per-episode to every body of the head assembly
# (neck → neck_pitch → yaw_roll_motion → head-roll body). Same non-accumulating
# mechanism as the trunk CoM randomization above. The head-roll body is named
# bottom_head_shell in the walk model and jaw_soft in the 2026-07 roller model,
# hence the alternation. NOTE: bearing_roll is NOT a head body — in both models
# it is the right-hip-yaw link (child of trunk_base); it has always been listed
# here by mistake and is kept only to preserve existing DR behavior.
HEAD_COM_RANDOMIZATION_RANGE = 0.003  # ±3mm initial, ramped via curriculum
HEAD_BODY_NAMES = (
    "neck",
    "neck_pitch",
    "yaw_roll_motion",
    "(bottom_head_shell|jaw_soft)",
    "bearing_roll",
)
MASS_INERTIA_RANDOMIZATION_RANGE = (0.95, 1.05)  # ±5% applied to BOTH mass and inertia together.
KP_RANDOMIZATION_RANGE = (0.82, 1.49)  # XL-DUCK: RX-28 fleet sysID spread (analysis/sysid_rx28), not MicroDuck's: kp 12.8-23.4 about 15.7
KD_RANDOMIZATION_RANGE = (0.82, 1.22)  # XL-DUCK: RX-28 fleet sysID spread (analysis/sysid_rx28), not MicroDuck's: damping 0.253-0.376 about 0.309
JOINT_FRICTION_RANDOMIZATION_RANGE = (0.6, 1.4)  # XL-DUCK: RX-28 fleet sysID spread (analysis/sysid_rx28), not MicroDuck's: friction +-38 %
JOINT_DAMPING_RANDOMIZATION_RANGE = (0.9, 1.1)
ARMATURE_RANDOMIZATION_RANGE = (0.9, 1.1)  # ±10% reflected rotor inertia (microban: dr.joint_armature, same range)
VELOCITY_PUSH_INTERVAL_S = (3.0, 6.0)  # Apply pushes every 3-6 seconds
VELOCITY_PUSH_RANGE = (-0.3, 0.3)  # Velocity change range in m/s. Was ±0.5 — an
# ADDITIVE kick larger than max walk speed (0.4) every 3-6 s trains a permanently
# nervous fall-recovery gait (2026-07 audit). ±0.3 keeps push robustness while
# letting a calmer gait be optimal.
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0  # up-to-6° random-axis IMU mounting error. NOTE: zero-centered (random axis) — trains tolerance to misalignment *magnitude*, NOT a pitch bias. The real board's systematic ~5° pitch offset is corrected at the source in the runtime (imu-pitch-offset), not here.
ENCODER_BIAS_RANGE = (-0.015, 0.015)  # ±0.86° per-joint encoder offset (constant per env)
BASE_ORIENTATION_MAX_PITCH_DEG = 10.0  # ±10° forward/backward tilt at episode start
BASE_ORIENTATION_MAX_ROLL_DEG = 5.0  # ±5° side-to-side tilt at episode start

import mujoco as _mujoco
import mjlab.terrains as terrain_gen
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlModelCfg,
)
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from xl_duck_md.robot import MICRODUCK_WALK_ROBOT_CFG  # XL-DUCK: our robot as MicroDuck
from xl_duck_md import robot as R  # XL-DUCK: z / dz mappings
from xl_duck_md.tasks import mdp as microduck_mdp
from xl_duck_md.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG
from xl_duck_md.tasks.distill import PpoWithExpertBcCfg, default_bc_cfg
from xl_duck_md.tasks.cenet import CENET_MODE, HIST as CENET_HIST, CenetModelCfg, PpoWithCenetCfg


# Microduck-specific rough terrain: much gentler than the default ROUGH_TERRAINS_CFG.
# The robot can only lift its feet ~1-2 cm, so steps are capped at 1.5 cm.
MICRODUCK_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    sub_terrains={
        "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.25),
        "pyramid_stairs": terrain_gen.BoxPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.0, 0.015),  # max 1.5 cm (vs 10 cm default)
            step_width=0.15,
            platform_width=2.0,
            border_width=1.0,
        ),
        # NOTE: BoxInvertedPyramidStairsTerrainCfg removed — it sets env_origin_z to the pit
        # bottom (negative), causing resets at root_z = 0.12 + env_origin_z ≈ −0.10 m which
        # places the robot below the pit floor and makes it fall through the ground.
        # Uneven cobblestone-like ground: random per-cell height offsets.
        # grid_width=0.12 on an 8m patch = 66×66 = 4 356 boxes/patch → ~261 K total → OOM.
        # 0.45 m gives 17×17 = 289 boxes/patch → ~17 K total (border = 0.35 m ✓).
        # Must not divide evenly into terrain size (8.0 m): 0.45 × 17 = 7.65 ✓
        "random_grid": terrain_gen.BoxRandomGridTerrainCfg(
            proportion=0.30,
            grid_width=0.45,
            grid_height_range=(0.0, 0.010),  # max 1 cm
            platform_width=1.5,
        ),
        # Gentle slopes (heightfield pyramid, platform on TOP — robot spawns on
        # the flat platform and walks down/up/across the slope as commands
        # resample). slope_range is rise/run: 0.03→0.10 ≈ 1.7°→5.7° by
        # difficulty — small robot, small slopes. NOT inverted (see the
        # inverted-pyramid env_origin note above — same pit-spawn risk class).
        # vertical_scale=0.001 keeps quantization steps at 1 mm so a gentle
        # slope is smooth instead of a staircase of 5 mm ledges.
        "pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.20,
            slope_range=(0.03, 0.10),
            platform_width=2.0,
            vertical_scale=0.001,
        ),
    },
    add_lights=False,
)


# XL-DUCK (MICRODUCK_TERRAIN=bumps, rough task): a living-room floor, 2026-11-07: mm-scale unevenness (rug, boards,
# cables) on 40 %, the 1 cm block grid and the gentle slopes kept, the stairs dropped (not our floor).
MICRODUCK_BUMPS_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0), border_width=20.0, num_rows=10, num_cols=20,
    sub_terrains={
        "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.2),
        "bumps": terrain_gen.HfRandomUniformTerrainCfg(proportion=0.4, noise_range=(0.0, 0.006), noise_step=0.001,
                                                       downsampled_scale=0.2, horizontal_scale=0.05,
                                                       vertical_scale=0.001, border_width=0.25),
        "random_grid": terrain_gen.BoxRandomGridTerrainCfg(proportion=0.2, grid_width=0.45,
                                                          grid_height_range=(0.0, 0.010), platform_width=1.5),
        "pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(proportion=0.2, slope_range=(0.03, 0.10),
                                                               platform_width=2.0, vertical_scale=0.001),
    },
    add_lights=False,
)


def _soften_terrain_contacts(spec: _mujoco.MjSpec) -> None:
    """Soften terrain box geom contacts to reduce edge-contact NaN instability.

    Box terrains place adjacent geoms at different heights. The hard edges where
    heights change cause contact normal instability when feet land on them, which
    can produce impulsive NaN forces in the MuJoCo solver.

    Doubling the solref time constant (0.02 → 0.04 s) makes contact springs
    2× softer — enough to damp the instability without noticeably changing the
    macro-level walking physics. Applied to all geoms in the "terrain" body,
    which contains every box generated by TerrainGenerator.
    """
    body = spec.body("terrain")
    count = 0
    for geom in body.geoms:
        geom.solref = [0.04, 1.0]   # 2× softer time constant (default: 0.02)
        geom.solimp = [0.85, 0.95, 0.001, 0.5, 2.0]  # slightly softer impedance
        count += 1
    print(f"[rough terrain] spec_fn: softened {count} terrain geoms (solref=0.04)")


def make_microduck_velocity_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Create Microduck velocity tracking environment configuration."""

    std_standing = {
        # Lower body — tighter to keep the robot in home pose when standing
        r".*hip_yaw.*": 0.1,
        r".*hip_roll.*": 0.05,  # 0.1→0.06→0.05 — hold the 5°-inward stance (sole sits flat), stop leg splay
        r".*hip_pitch.*": 0.15,
        r".*knee.*": 0.15,
        r".*ankle.*": 0.1,
    }

    std_walking = {
        # Lower body
        r".*hip_yaw.*": 0.3,
        r".*hip_roll.*": 0.05,  # 0.1→0.06→0.05 — hold the 5°-inward stance, stop the leg splay to vertical
        r".*hip_pitch.*": 0.4,
        r".*knee.*": 0.4,
        r".*ankle.*": 0.25, # was 0.15
    }

    site_names = ["left_foot", "right_foot"]

    # Contact sensor for feet - LEFT, RIGHT order
    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",  # LEFT foot first, RIGHT foot second
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    # mjlab 1.3.0: foot_height obs + foot_clearance/foot_swing_height rewards are
    # now driven by a per-foot terrain-height ray sensor (was site_pos based).
    # Mirrors microban's foot_height_scan.
    foot_height_scan_cfg = TerrainHeightSensorCfg(
        name="foot_height_scan",
        frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in site_names),
        pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=2),
        ray_alignment="yaw",
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=False,
    )

    foot_frictions_geom_names = (
        "left_foot_collision",
        "right_foot_collision",
    )

    # Base configuration
    cfg = make_velocity_env_cfg()

    # Robot setup
    cfg.scene.entities = {"robot": MICRODUCK_WALK_ROBOT_CFG}
    cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg, foot_height_scan_cfg)
    cfg.viewer.body_name = "trunk_base"

    # Action configuration
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0
    from xl_duck_md import robot as _robot
    if _robot.MOUTH:   # the mouth servo is not the policy's: its 14 actions, and the jaw moved at random under the walk
        joint_pos_action.actuator_names = (r"^(?!passive_).*",)
        cfg.events["mouth_motion"] = EventTermCfg(func=microduck_mdp.mouth_motion, mode="interval", interval_range_s=(0.2, 3.0),
                                                  params={"asset_cfg": SceneEntityCfg("robot", joint_names=("passive_mouth",))})

    # === REWARDS ===
    # Pose reward configuration
    cfg.rewards["pose"].params["std_standing"] = std_standing  # tight when command=0
    cfg.rewards["pose"].params["std_walking"] = std_walking
    cfg.rewards["pose"].params["std_running"] = std_walking
    # Pose reward operates on LEG joints only. Head/neck are command-driven
    # (head_pose_tracking) — if they were in this reward too, it would pull
    # them to HOME while head_pose_tracking pulls them to the command, and the
    # policy converges to "ignore the command" because pose reward dominates
    # once head_pose_tracking's gradient dies at large commands.
    cfg.rewards["pose"].params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=(r"^(?!passive_|.*neck.*|.*head.*).*",)
    )
    cfg.rewards["pose"].params["walking_threshold"] = 0.01
    cfg.rewards["pose"].weight = 1.0

    # Body-specific reward configurations
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
    # upright: deliberately strong (2.0 / std²=0.05, was 1.0 / std²=0.1).
    # 2026-07 pitch-vs-speed eval: the policy walks with a +2-4° steady forward
    # lean (p90 ~6-8°) and ~2/3 of push-induced falls at speed are FORWARD. At
    # weight 1.0 / std²=0.1 a 4° lean cost ~0.05/step — effectively free. At
    # 2.0 / std²=0.05 it costs ~0.19/step: enough gradient to hold the trunk
    # level in steady gait while transient lean (push recovery, accel) stays
    # affordable.
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["upright"].params["std"] = math.sqrt(0.05)

    # Foot-specific configurations. In mjlab 1.3.0 foot_swing_height is fully
    # sensor-driven (no asset_cfg); only foot_clearance/foot_slip still carry an
    # asset_cfg whose site_names select the feet.
    for reward_name in ["foot_clearance", "foot_slip"]:
        cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names

    # Body-specific configurations
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)

    # foot_slip deliberately weak (-0.1, not -1.0): -1.0 was too restrictive
    # for this robot's pivot-heavy turning.
    cfg.rewards["foot_slip"].weight = -0.1
    cfg.rewards["foot_slip"].params["command_threshold"] = 0.01

    cfg.rewards.pop("soft_landing", None)

    # Self-collision penalty: discourages legs from crashing into the trunk
    # battery holder (the self_collision_only-classed geoms on leg, leg_2,
    # battery_holder). With proper joint-range limits the policy can't actually
    # reach the body, but a positive signal here keeps it well clear.
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=microduck_mdp.self_collision_contacts,  # XL-DUCK: mjlab's sensor-based cost reads 0 on mujoco_warp (mdp.py)
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )


    # air_time window [0.125, 0.300] s. NOTE: standing still at zero command is
    # taught by the standing_envs curriculum (→25% standing envs by ~iter 2000),
    # not by an explicit stillness/no-stepping term.
    cfg.rewards["air_time"].func = microduck_mdp.feet_air_time_single_support  # XL-DUCK: walk, don't run (mdp.py)
    cfg.rewards["air_time"].weight = 3.0
    cfg.rewards["air_time"].params["command_threshold"] = 0.01
    cfg.rewards["air_time"].params["threshold_min"] = 0.125
    cfg.rewards["air_time"].params["threshold_max"] = 0.300

    # XL-DUCK: flight-phase cost (both feet off the floor); with air_time above, a flight step now loses
    # FLIGHT_WEIGHT instead of earning a second air-time bonus.
    cfg.rewards["feet_flight"] = RewardTermCfg(
        func=microduck_mdp.feet_flight, weight=FLIGHT_WEIGHT, params={"sensor_name": feet_ground_cfg.name})

    # XL-DUCK: head shake (mdp.head_joint_vel_upright): walking the head made ~11.7 rad²/s², so ~-0.6 at HEAD_VEL_WEIGHT.
    cfg.rewards["head_vel"] = RewardTermCfg(
        func=microduck_mdp.head_joint_vel_upright, weight=HEAD_VEL_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"^(neck_pitch|head_pitch|head_yaw|head_roll)$",))})

    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.02

    # Velocity tracking rewards
    # XL-DUCK: MICRODUCK_TRACK_W raises it (backlash fine-tune stood still at 2.0, RUNS.md 2026-10-29)
    cfg.rewards["track_linear_velocity"].weight = float(os.environ.get("MICRODUCK_TRACK_W", 2.0))
    cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.1)
    # XL-DUCK: MICRODUCK_YAW_W scales both yaw terms (default 2.0 each)
    cfg.rewards["track_angular_velocity"].weight = float(os.environ.get("MICRODUCK_YAW_W", 2.0))
    cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.5)
    # XL-DUCK: upstream's velstand yaw fix (track_yaw_rate_fine, std 0.35, weight 2) in the walk too: by iter 5000 the
    # stock term alone left turning in place flat and yaw drift swinging +-1 rad/s between checkpoints (yaw_sweep.py).
    cfg.rewards["track_yaw_fine"] = RewardTermCfg(
        func=microduck_mdp.track_yaw_rate_fine,
        weight=float(os.environ.get("MICRODUCK_YAW_W", 2.0)),
        params={"std": 0.35, "command_name": cfg.rewards["track_angular_velocity"].params["command_name"]},
    )
    # XL-DUCK: MICRODUCK_STILL_W > 0 penalizes standing still on a move command (mdp.still_when_commanded)
    if float(os.environ.get("MICRODUCK_STILL_W", 0)) > 0:
        cfg.rewards["still_when_commanded"] = RewardTermCfg(
            func=microduck_mdp.still_when_commanded, weight=-float(os.environ["MICRODUCK_STILL_W"]),
            params={"command_name": cfg.rewards["track_angular_velocity"].params["command_name"]})

    # XL-DUCK, 2026-11-09: from scratch, the nets settled into a leaned-back stilt pose (trunk pitch -49 deg, hips +1.56
    # rad, knees straight): legal under the 70 deg fall rule, and the narrow upright reward pays ~0 there, so no pull
    # back. MICRODUCK_TILT_W: smooth penalty on the trunk's gravity x / y (sin^2 of the tilt); MICRODUCK_FALL_DEG: the
    # fell_over angle.
    if float(os.environ.get("MICRODUCK_TILT_W", 0)) > 0:
        cfg.rewards["tilt_l2"] = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-float(os.environ["MICRODUCK_TILT_W"]))
    if os.environ.get("MICRODUCK_FALL_DEG"):
        cfg.terminations["fell_over"].params["limit_angle"] = math.radians(float(os.environ["MICRODUCK_FALL_DEG"]))

    # XL-DUCK, 2026-11-10: from scratch the nets step in place at zero command (the air-time / swing terms switch off there
    # and nothing pays stillness; v08 inherited it from its calm-walk teacher). MICRODUCK_IDLE_W: mdp.stillness_at_zero_command
    # (exp(-body speed^2 / 0.1^2) when the twist is zero). (joint_vel_l2_when_standing hard-codes joint indices 0-4 / 9-13:
    # wrong with the backlash hinges in the model, not used.)
    if float(os.environ.get("MICRODUCK_IDLE_FEET_W", 0)) > 0:   # both feet down at zero command (mdp)
        cfg.rewards["idle_feet"] = RewardTermCfg(func=microduck_mdp.feet_planted_at_zero_command,
                                                 weight=float(os.environ["MICRODUCK_IDLE_FEET_W"]),
                                                 params={"sensor_name": feet_ground_cfg.name})
    if float(os.environ.get("MICRODUCK_IDLE_W", 0)) > 0:
        cfg.rewards["idle_still"] = RewardTermCfg(func=microduck_mdp.stillness_at_zero_command,
                                                  weight=float(os.environ["MICRODUCK_IDLE_W"]))

    # XL-DUCK: MICRODUCK_OOR_W > 0 penalizes joint targets past the servo goal range (mdp.target_out_of_range)
    if float(os.environ.get("MICRODUCK_OOR_W", 0)) > 0:
        cfg.rewards["target_out_of_range"] = RewardTermCfg(
            func=microduck_mdp.target_out_of_range, weight=-float(os.environ["MICRODUCK_OOR_W"]))

    # XL-DUCK: MICRODUCK_OOR_NECK_W (2026-11-11): the neck's target past its goal range only (the board stop; the nets ask
    # for -70 deg on a stumble, free since the clamp makes it a no-op). MICRODUCK_BACK_TRIP=<m/s>: trips walking backwards
    if float(os.environ.get("MICRODUCK_OOR_NECK_W", 0)) > 0:
        cfg.rewards["neck_out_of_range"] = RewardTermCfg(func=microduck_mdp.target_out_of_range,
                                                         weight=-float(os.environ["MICRODUCK_OOR_NECK_W"]),
                                                         params={"only": "neck_pitch"})
    if os.environ.get("MICRODUCK_BACK_TRIP") and not play:
        cfg.events["back_trip"] = EventTermCfg(func=microduck_mdp.back_trip, mode="interval", interval_range_s=(2.0, 5.0),
                                               params={"top": float(os.environ["MICRODUCK_BACK_TRIP"]),
                                                       "asset_cfg": SceneEntityCfg("robot")})

    # Action smoothness: stage-0 value; the action_rate_weight curriculum below
    # ramps it -0.1 → -1.0 by iter 1500.
    cfg.rewards["action_rate_l2"].weight = -0.1

    cfg.rewards["foot_clearance"].params["command_threshold"] = 0.01
    cfg.rewards["foot_clearance"].params["target_height"] = R.dz(0.02)  # Increased from 0.01 to penalize dragging  # XL-DUCK: robot-physical, MicroDuck value mapped onto our robot (robot.py)

    cfg.rewards["foot_swing_height"].params["command_threshold"] = 0.01
    cfg.rewards["foot_swing_height"].params["target_height"] = R.dz(0.02)  # Increased from 0.01 to force foot lifting  # XL-DUCK: robot-physical, MicroDuck value mapped onto our robot (robot.py)

    # NOTE: no neck-only action-rate term — the shared action_rate_l2 sums over
    # ALL action dims (neck included), and head_pose_tracking below gives the
    # 4 neck/head DOFs a position objective, so the neck is fully shaped.

    # Events
    # BAM (mjlab_frictionloss branch) writes per-env dof_frictionloss/dof_damping
    # every step; this no-op event registers those fields for per-world expansion.
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=microduck_mdp.expand_bam_friction_fields,
        mode="startup",
    )

    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history,
        mode="reset",
    )

    cfg.events["foot_friction"].params[
        "asset_cfg"
    ].geom_names = foot_frictions_geom_names
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)  # Grippier footpad — narrowed from (0.3, 1.2)
    if os.environ.get("MICRODUCK_FOOT_FRICTION"):   # XL-DUCK, 2026-11-11: lo,hi (slips now and then for fall robustness)
        cfg.events["foot_friction"].params["ranges"] = tuple(float(x) for x in os.environ["MICRODUCK_FOOT_FRICTION"].split(","))
    # Terminate environments that have gone numerically unstable (NaN physics).
    # MuJoCo can produce NaN joint positions on extreme contact impulses.
    # Terminating immediately resets to a valid state before NaN propagates
    # into the observation buffer and corrupts network weights.
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": (feet_ground_cfg.name,)},
    )

    cfg.events["reset_base"].params["pose_range"]["z"] = (R.z(0.12), R.z(0.13))  # XL-DUCK: robot-physical, MicroDuck value mapped onto our robot (robot.py)
    # (absolute trunk z: robot.HOME_FRAME has a zero init pos, as theirs. Unmapped, ours spawned 3-4 cm into the floor)

    # Velocity-based pushes for robustness training
    if ENABLE_VELOCITY_PUSHES:
        # In play mode, use shorter interval for better visibility
        interval = (0.5, 1.0) if play else VELOCITY_PUSH_INTERVAL_S

        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=interval,
            params={
                "velocity_range": {
                    "x": VELOCITY_PUSH_RANGE,
                    "y": VELOCITY_PUSH_RANGE,
                },
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )

    # XL-DUCK: MICRODUCK_BIG_PUSH=<m/s> (2026-11-10): + a rare big shove every 6-12 s for fall robustness, its top ramping
    # 0.3 -> BIG_PUSH over MICRODUCK_BIG_PUSH_RAMP iterations (default 1000) from this run's start (mdp.push_big)
    if os.environ.get("MICRODUCK_BIG_PUSH") and not play:
        cfg.events["push_big"] = EventTermCfg(
            func=microduck_mdp.push_big, mode="interval", interval_range_s=(6.0, 12.0),
            params={"top": float(os.environ["MICRODUCK_BIG_PUSH"]),
                    "ramp_iters": int(os.environ.get("MICRODUCK_BIG_PUSH_RAMP", "1000")),
                    "steps_per_it": NUM_STEPS_PER_ENV, "asset_cfg": SceneEntityCfg("robot")})

    # Domain randomization — re-sampled per episode at reset. In mjlab 1.3.0 the
    # stock dr.* ops with operation="add"/"scale" read from the compile-time
    # default field each reset (Operation.uses_defaults=True), so they are
    # NON-accumulating natively — this upstream behavior replaces microduck's old
    # custom restore-then-add functions that worked around the accumulation footgun.
    if ENABLE_COM_RANDOMIZATION:
        cfg.events["randomize_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "operation": "add",
                "ranges": (-COM_RANDOMIZATION_RANGE, COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_HEAD_COM_RANDOMIZATION:
        # Randomize the CoM of the head assembly bodies (per-body fresh offset each reset).
        cfg.events["randomize_head_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODY_NAMES),
                "operation": "add",
                "ranges": (-HEAD_COM_RANDOMIZATION_RANGE, HEAD_COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_KP_RANDOMIZATION or ENABLE_KD_RANDOMIZATION:
        # Randomize motor PD gains
        # Uses custom function that handles DelayedActuator
        kp_range = KP_RANDOMIZATION_RANGE if ENABLE_KP_RANDOMIZATION else (1.0, 1.0)
        # MICRODUCK_KP_RANGE=lo,hi: fitting the sim to real walk logs (replay_logs, 2026-10-29) gave kp x0.7, below the
        # bench sysID spread
        if os.environ.get("MICRODUCK_KP_RANGE"):
            kp_range = tuple(float(x) for x in os.environ["MICRODUCK_KP_RANGE"].split(","))
        kd_range = KD_RANDOMIZATION_RANGE if ENABLE_KD_RANDOMIZATION else (1.0, 1.0)
        cfg.events["randomize_motor_gains"] = EventTermCfg(
            func=microduck_mdp.randomize_delayed_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "operation": "scale",
                "kp_range": kp_range,
                "kd_range": kd_range,
            },
        )

    # XL-DUCK: servo-to-servo stall spread of the RX-28 fleet (stall 1.93-3.08 about 2.36 N*m); MicroDuck's equivalent
    # is BAM's supply-voltage randomization (mdp.randomize_servo_stall; the voltage itself: MICRODUCK_VOLT_RANGE below).
    cfg.events["randomize_servo_stall"] = EventTermCfg(
        func=microduck_mdp.randomize_servo_stall,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": (0.82, 1.30)},
    )
    microduck_mdp.add_voltage_dr(cfg, MicroduckRlCfg.num_steps_per_env)   # MICRODUCK_VOLT_RANGE=lo,hi (see mdp)
    if os.environ.get("MICRODUCK_SOFT_FLOOR") == "1":   # rug / carpet under the feet (mdp.SOFT_FLOOR)
        cfg.events["randomize_foot_softness"] = EventTermCfg(
            func=microduck_mdp.randomize_foot_softness, mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", geom_names=foot_frictions_geom_names)})

    if ENABLE_MASS_INERTIA_RANDOMIZATION:
        # Physics-consistent mass + inertia randomization via mjlab's pseudo_inertia:
        # alpha scales BOTH mass and inertia by e^(2*alpha) with the CoM unchanged
        # (so it does NOT conflict with randomize_com). alpha_range is derived from
        # the ±5% mass scale range: e^(2*alpha) ∈ [0.95, 1.05].
        # Replaces the old custom randomize_mass_and_inertia, which was a silent
        # no-op under mjlab 1.3.0 (direct per-env body_mass/body_inertia writes are
        # not expanded and collapse to a single shared value). Startup mode = fixed
        # per env for the whole run (standard for mass DR; no accumulation).
        _mi_lo, _mi_hi = MASS_INERTIA_RANDOMIZATION_RANGE
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),
            },
        )
    # MICRODUCK_HEAD_MASS=hi: head (above the neck servo) mass + inertia x U(1, hi) at each reset, COM kept, the upper
    # bound ramped 1 -> hi over 1000 iterations. The robot fell forward once the printed head parts were on (2026-10-29):
    # their mass is a CAD volume x 80 % fill guess.
    if os.environ.get("MICRODUCK_HEAD_MASS"):
        *_lo, _hm = (float(x) for x in os.environ["MICRODUCK_HEAD_MASS"].split(","))   # "hi" or "lo,hi"
        _lo = _lo[0] if _lo else 1.0
        cfg.curriculum["head_mass"] = CurriculumTermCfg(
            func=microduck_mdp.head_mass_curriculum,
            params={"event_name": "randomize_head_mass",
                    "stages": [{"step": (microduck_mdp.DR_DELAY * (i > 0) + i * (microduck_mdp.DR_RAMP // 5 or 200)) * 24, "hi": 1 + (_hm - 1) * (i + 1) / 5}
                               for i in range(5)]})
        cfg.events["randomize_head_mass"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("neck_pitch", "yaw_roll_motion", "jaw_soft", "jaw")),
                "alpha_range": (math.log(_lo) / 2.0, math.log(_hm) / 2.0),
            },
        )

    if ENABLE_JOINT_FRICTION_RANDOMIZATION:
        # Joint-friction DR under BAM: scales BAM's velocity-independent friction
        # budget (Coulomb + Stribeck + load) per-env via the FrictionDRBamActuator
        # friction_scale hook. MuJoCo's dof_frictionloss is zeroed under BAM, so the
        # stock dr.dof_frictionloss is a no-op — this is the BAM-native path.
        cfg.events["randomize_joint_friction"] = EventTermCfg(
            func=microduck_mdp.randomize_bam_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "scale_range": JOINT_FRICTION_RANDOMIZATION_RANGE,
            },
        )

    if ENABLE_JOINT_DAMPING_RANDOMIZATION:
        # Randomize joint damping (lubrication, temperature effects).
        # Custom non-accumulating scaler. NOTE: no-op under BAM (dof_damping
        # zeroed in edit_spec); only affects the XML position actuator.
        cfg.events["randomize_joint_damping"] = EventTermCfg(
            func=microduck_mdp.randomize_dof_field_scaled,
            mode="reset",
            domain_randomization=True,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                "field": "dof_damping",  # required by domain_randomization=True
                "scale_range": JOINT_DAMPING_RANDOMIZATION_RANGE,
            },
        )

    if ENABLE_ARMATURE_RANDOMIZATION:
        # Randomize reflected rotor inertia (armature), microban-exact
        # (dr.joint_armature, scale, ±10%). Non-accumulating (uses_defaults). DOES
        # affect the BAM actuator — BAM sets dof_armature (~0.0018), it isn't zeroed.
        cfg.events["randomize_armature"] = EventTermCfg(
            func=dr.joint_armature,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                "operation": "scale",
                "ranges": ARMATURE_RANDOMIZATION_RANGE,
            },
        )

    # IMU orientation randomization (mounting error) is applied at the OBSERVATION
    # level below (per-env constant rotation of projected_gravity + base_ang_vel).
    # The old event-based randomize_imu_orientation wrote site_quat, which under
    # mjlab 1.3.0 is neither per-env expanded nor read by these obs — a no-op.

    # Base orientation randomization (forces reactive behavior)
    if ENABLE_BASE_ORIENTATION_RANDOMIZATION:
        cfg.events["randomize_base_orientation"] = EventTermCfg(
            func=microduck_mdp.randomize_base_orientation,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "max_pitch_deg": BASE_ORIENTATION_MAX_PITCH_DEG,
                "max_roll_deg": BASE_ORIENTATION_MAX_ROLL_DEG,
            },
        )

    # Observations
    del cfg.observations["actor"].terms["base_lin_vel"]
    # mjlab 1.3.0 adds a height_scan term (terrain ray scan) to both groups by
    # default. The microduck has no such body-mounted terrain sensor for the
    # policy, so drop it from both (mirrors microban).
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

    # Add base_lin_vel to critic only (privileged information)
    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel,
        scale=1.0,
    )

    # Determine gravity/accelerometer term name based on flag
    gravity_term_name = "projected_gravity" if USE_PROJECTED_GRAVITY else "raw_accelerometer"

    # Replace projected_gravity with raw_accelerometer if flag is False
    if not USE_PROJECTED_GRAVITY:
        # Remove projected_gravity and add raw_accelerometer
        del cfg.observations["actor"].terms["projected_gravity"]
        cfg.observations["actor"].terms["raw_accelerometer"] = ObservationTermCfg(
            func=microduck_mdp.raw_accelerometer,
            scale=1.0,
        )

    cfg.observations["actor"].terms[gravity_term_name] = deepcopy(
        cfg.observations["actor"].terms[gravity_term_name]
    )
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )

    cfg.observations["actor"].terms["base_ang_vel"].delay_min_lag = 0
    cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag = 1  # was 3 (=60 ms worst case); real dxl IMU path is fast — ±20 ms envelope (2026-07 audit)
    cfg.observations["actor"].terms["base_ang_vel"].delay_update_period = 64

    cfg.observations["actor"].terms[gravity_term_name].delay_min_lag = 0
    cfg.observations["actor"].terms[gravity_term_name].delay_max_lag = 1  # was 3 (=60 ms worst case); real dxl IMU path is fast — ±20 ms envelope (2026-07 audit)
    cfg.observations["actor"].terms[gravity_term_name].delay_update_period = 64

    # The critic's sensor-derived terms are the one obs path `nan_state` cannot
    # protect (it checks joint + root state; these read raycast/contact sensor
    # data, which MuJoCo can return non-finite for while the state is still
    # clean). A single NaN here kills the whole run via rsl_rl's check_nan —
    # that is the 2026-08-21 Velocity2-Rough-Backlash crash. Critic-only, so
    # sanitizing costs the policy nothing.
    for _term, _safe in (
        ("foot_contact_forces", microduck_mdp.foot_contact_forces_safe),
        ("foot_height", microduck_mdp.foot_height_safe),
        ("foot_air_time", microduck_mdp.foot_air_time_safe),
    ):
        if _term in cfg.observations["critic"].terms:
            cfg.observations["critic"].terms[_term].func = _safe

    # Observation noise configuration (edit these values as needed)
    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.03, n_max=0.03) # was 0.2
    cfg.observations["actor"].terms[gravity_term_name].noise = Unoise(n_min=-0.01, n_max=0.01)  # was 0.15
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.001, n_max=0.001)  # was 0.05
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)  # was 2.0

    # IMU mounting-misalignment DR (per-env constant rotation of the IMU-derived
    # observations). Applied to the ACTOR only (the policy sees a slightly rotated
    # IMU frame, like a real mounting error); the critic keeps the true values.
    if ENABLE_IMU_ORIENTATION_RANDOMIZATION:
        av = cfg.observations["actor"].terms["base_ang_vel"]
        av.func = microduck_mdp.base_ang_vel_imu_misaligned
        av.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}
        if USE_PROJECTED_GRAVITY:
            g = cfg.observations["actor"].terms[gravity_term_name]
            g.func = microduck_mdp.projected_gravity_imu_misaligned
            g.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}

    # 1-ctrl-step lag on joint_vel: the Dynamixel firmware computes
    # present_velocity via a moving-average over the previous position-sample
    # window, so the value the policy actually reads is ~1 control period old.
    # Matches reality and stops the policy relying on instantaneous qdot feedback.
    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    # Exclude passive_* joints (jaw linkage) from joint_pos/vel obs so the
    # observation dim matches the action dim (14) instead of the raw articulation (16).
    # Deepcopy each joint_pos/joint_vel term first — actor and critic share the
    # same term objects/params dicts from the base template, so mutating one would
    # leak into the other (e.g. the encoder-bias `biased` flag below).
    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    for grp in ("actor", "critic"):
        for term in ("joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term] = deepcopy(cfg.observations[grp].terms[term])
            cfg.observations[grp].terms[term].params["asset_cfg"] = deepcopy(passive_excluded)

    # Encoder-bias DR: the base template samples a per-env constant joint-encoder
    # offset (startup event "encoder_bias"), but joint_pos_rel ignores it unless
    # biased=True. Feed the biased joint pos to the ACTOR only (what the real
    # encoders report); the critic keeps the true joint pos (privileged).
    if ENABLE_ENCODER_BIAS:
        cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False
    else:
        cfg.events.pop("encoder_bias", None)

    # XL-DUCK: gearbox backlash (MICRODUCK_BACKLASH=1, robot.BACKLASH): hinges in the model; the encoders read through
    # them (obs), joint-limit penalty on the servo joints only (the hinges sit at their stops), and a wider encoder
    # offset + per-step noise for the play the hinge model misses (servo give, unequal play per joint).
    if R.BACKLASH:
        for grp in ("actor", "critic"):
            cfg.observations[grp].terms["joint_pos"].func = microduck_mdp.joint_pos_rel_backlash
            cfg.observations[grp].terms["joint_vel"].func = microduck_mdp.joint_vel_rel_backlash
        cfg.rewards["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
        cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.005, n_max=0.005)  # RX-28 step 0.0051 rad
        # MICRODUCK_HEAD_CMD=1: the actor reads its head joints (neck, head pitch / yaw / roll) as its last command, not
        # the encoder. The walk net's head output follows its measured head, so on the robot (the neck sits ~0.02 rad
        # off its target, the other way from the sim) it ratcheted the head 1.4 rad forward and fell (RUNS.md
        # 2026-10-29). The critic keeps the real head. Firmware: same for this net (gen_policy head_cmd).
        if os.environ.get("MICRODUCK_HEAD_CMD") == "1":
            for t in ("joint_pos", "joint_vel"):
                cfg.observations["actor"].terms[t].params["head_cmd"] = True
        if ENABLE_ENCODER_BIAS:
            cfg.events["encoder_bias"].params["bias_range"] = (-0.022, 0.022)  # +-1.25 deg
        # play ramps in: 20 % -> 100 % of the measured gap by iter 1000 (counted from launch, so also on a resume)
        cfg.events["backlash_scale"] = EventTermCfg(
            func=dr.joint_limits, mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"^passive_.*_backlash$",)),
                    "operation": "scale", "ranges": (0.2, 0.2)})
        # MICRODUCK_BL_RAND=1: no ramp, each reset draws 5-100 % of the gap (the ramp to the full gap for every env
        # unlearned turning, RUNS.md 2026-10-29)
        if os.environ.get("MICRODUCK_BL_RAND") == "1":
            cfg.events["backlash_scale"].params["ranges"] = (0.05, 1.0)
            if microduck_mdp.DR_RAMP:   # the draw's upper bound 5 % -> 100 % of the gap
                cfg.curriculum["backlash_scale"] = CurriculumTermCfg(
                    func=microduck_mdp.backlash_scale_curriculum,
                    params={"event_name": "backlash_scale", "scale_stages": [
                        {"step": (microduck_mdp.DR_DELAY + i * microduck_mdp.DR_RAMP // 10) * 24, "lo": 0.05, "scale": 0.05 + 0.095 * i} for i in range(11)]})
        else:
            cfg.curriculum["backlash_scale"] = CurriculumTermCfg(
                func=microduck_mdp.backlash_scale_curriculum,
                params={"event_name": "backlash_scale",
                        "scale_stages": [{"step": i * 250 * 24, "scale": 0.2 + 0.2 * i} for i in range(5)]})

    # Commands — deepcopy to avoid shared-state corruption from other env cfgs
    # (make_velocity_env_cfg() returns objects with shared mutable references;
    # standup/ground_pick envs mutate commands["twist"] in place, zeroing ranges)
    command: UniformVelocityCommandCfg = deepcopy(cfg.commands["twist"])
    cfg.commands["twist"] = command
    command.rel_standing_envs = 0.02  # small but non-zero from the start, ramped up by curriculum
    # MICRODUCK_STAND_FRAC=<f>: constant standing fraction, no curriculum (a warm start resets the step counter, so the
    # ramp below would restart at 0.02 and reach 0.25 only after 48000 steps).
    if os.environ.get("MICRODUCK_STAND_FRAC"):
        command.rel_standing_envs = float(os.environ["MICRODUCK_STAND_FRAC"])
    command.rel_heading_envs = 0.0
    # Modest, FIXED command ranges (no widening curriculum): a ramp to
    # lin ±0.4 / ang ±2.0 outpaced the robot's capability and tracked a
    # post-iter-1000 reward/episode-length decline. ang ±1.0 is the big
    # change — it makes turning learnable.
    # MICRODUCK_VX_MAX: forward/back command cap (the phone sends <= 0.3). MICRODUCK_CMD_RESAMPLE=lo,hi: shorter command
    # resampling (default mjlab's (3, 8) s) gives mid-episode steps, to zero with rel_standing_envs.
    _vx = float(os.environ.get("MICRODUCK_VX_MAX", 0.4))
    command.ranges.lin_vel_x = (-_vx, _vx)
    if os.environ.get("MICRODUCK_CMD_RESAMPLE"):
        command.resampling_time_range = tuple(float(x) for x in os.environ["MICRODUCK_CMD_RESAMPLE"].split(","))
    command.ranges.lin_vel_y = (-0.3, 0.3)
    command.ranges.ang_vel_z = (-1.0, 1.0)
    command.viz.z_offset = 0.5
    cfg.commands["twist"] = microduck_mdp.VelocityCommandCommandOnlyCfg(**vars(command))
    # Explicit turn-in-place bucket (see TURN_IN_PLACE_FRACTION above).
    cfg.commands["twist"].rel_turn_in_place_envs = TURN_IN_PLACE_FRACTION
    cfg.commands["twist"].turn_in_place_min_frac = TURN_IN_PLACE_MIN_FRAC

    # Head pose command (4D deltas from HOME, in joint order:
    #   neck_pitch, head_pitch, head_yaw, head_roll). Tracked as a primary
    # reward — see "head_pose_tracking" added below. Initial ranges are small
    # non-zero so input neurons stay alive from step 0; curriculum widens them.
    # Per-joint final caps reflect each joint's mechanically reachable delta
    # from HOME (XML limits minus HOME offset, with ~10% safety margin):
    #   neck_pitch / head_pitch: ±1.10 rad (limit ±π/2 with HOME=±20°)
    #   head_yaw                : ±1.40 rad (limit ±π/2 with HOME=0)
    #   head_roll               : ±0.31 rad (limit ±20°)
    # Initial ranges are small non-zero so input neurons stay alive from step 0.
    cfg.commands["head_pose"] = microduck_mdp.UniformPoseCommandCfg(
        resampling_time_range=HEAD_POSE_CMD_RESAMPLE_S,
        pitch_band=HEAD_PITCH_BAND,  # XL-DUCK
        pitch_home=(R.HOME_FRAME.joint_pos["^neck_pitch$"], R.HOME_FRAME.joint_pos["^head_pitch$"]),
        # XL-DUCK: MICRODUCK_HEAD_CMD_SLEW=lo,hi (rad/s): the head command slews to each sample (mdp.UniformPoseCommand)
        slew_rate=tuple(float(v) for v in os.environ["MICRODUCK_HEAD_CMD_SLEW"].split(",")) if os.environ.get("MICRODUCK_HEAD_CMD_SLEW") else None,
        ranges=(
            (-0.05, 0.05),    # neck_pitch
            (-0.05, 0.05),    # head_pitch
            (-0.07, 0.07),    # head_yaw
            (-0.015, 0.015),  # head_roll (tighter — much smaller mechanical range)
        ),
    )
    # Body pose command (6D delta from nominal standing: [x, y, z, roll, pitch, yaw]).
    # Vel env carries this slot for runtime obs-shape parity; tracked at a tiny
    # weight to keep the input neurons alive but not steer the policy. The
    # standup env raises the weight + widens the ranges.
    cfg.commands["body_pose"] = microduck_mdp.UniformPoseCommandCfg(
        resampling_time_range=BODY_POSE_CMD_RESAMPLE_S,
        ranges=(
            (-0.005, 0.005),  # x (m)
            (-0.005, 0.005),  # y (m)
            (-0.005, 0.005),  # z (m)
            (-0.05, 0.05),    # roll (rad)
            (-0.05, 0.05),    # pitch (rad)
            (-0.05, 0.05),    # yaw (rad)
        ),
    )

    # Append head + body command obs terms to both policy and critic groups.
    # Order matters for the runtime obs layout: [twist(3), head_pose(4), body_pose(6)].
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "head_pose"},
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "body_pose"},
        )

    # === Pose tracking rewards ===
    # head_pose: primary objective in vel env — the whole point of the rewrite.
    # std=0.5 with per-joint Gaussian (see head_pose_tracking in mdp.py): at the
    # full ±1.0 rad command, a non-tracking policy still sees per-joint reward
    # exp(-(1/0.5)²)=exp(-4)≈0.018 — a small but non-zero gradient — so the
    # curriculum widening doesn't kill the signal. Final reward is the mean
    # over 4 joints, so partial tracking is partial reward (no all-or-nothing).
    cfg.rewards["head_pose_tracking"] = RewardTermCfg(
        func=microduck_mdp.head_pose_tracking,
        weight=2.0,
        params={"command_name": "head_pose", "std": 0.5},
    )
    # body_pose: infra kept intact but DISABLED (weight 0) — the obs slot and
    # command stay alive for envs that raise the weight (standup).
    cfg.rewards["body_pose_tracking"] = RewardTermCfg(
        func=microduck_mdp.body_pose_tracking_6d,
        weight=0.0,
        params={
            "command_name": "body_pose",
            "nominal_height": R.z(0.095),  # XL-DUCK: robot-physical, MicroDuck value mapped onto our robot (robot.py)
            "xy_std": 0.05,
            "z_std": 0.02,
            "angle_std": math.radians(15),
        },
    )

    # Head droop fix (2026-08-20). The head walks pitched ~15° down (measured:
    # run ww1g2198 head_pose_tracking 1.544/2.0 → 14.6° mean joint error).
    # DO NOT fix this by tightening head_pose_tracking's std: run 5yay13u4 tried
    # fine_std=0.1 and the policy stopped walking entirely by iter 300 (air_time
    # 1.01 → 0.02, peak foot height 15 mm → 2 mm, entropy collapsed 10.9 → 1.9).
    # An instantaneous tight tolerance taxes walking 0.77/step — 76% of the whole
    # air_time reward — and is UNESCAPABLE, since a 280 g head (38% of robot
    # mass) must oscillate while stepping. Standing still scored higher, so it
    # stood still.
    # The DC bias, unlike the oscillation, IS escapable (bias the neck command up
    # to cancel gravity sag), so price only that: L1 on a 1 s EMA of the error.
    # At the optimum this costs a walking policy nothing.
    cfg.rewards["head_pose_bias"] = RewardTermCfg(
        func=microduck_mdp.head_pose_bias_penalty,
        weight=0.0,  # ramped by the head_pose_bias_weight curriculum below
        params={"command_name": "head_pose", "tau_s": 1.0},
    )
    _hx = float(os.environ.get("MICRODUCK_HEAD_EXCESS_W", "0"))   # mdp.head_goal_excess, per rad past the range
    if _hx:
        cfg.rewards["head_goal_excess"] = RewardTermCfg(func=microduck_mdp.head_goal_excess, weight=-_hx)

    # Terrain
    if not rough:
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
    else:
        cfg.scene.terrain.terrain_type = "generator"
        cfg.scene.terrain.terrain_generator = (MICRODUCK_BUMPS_TERRAINS_CFG if os.environ.get("MICRODUCK_TERRAIN") == "bumps"
                                               else MICRODUCK_ROUGH_TERRAINS_CFG)

        # Soften terrain box contacts: adjacent boxes at different heights create
        # hard edges that destabilise the contact solver and produce NaN forces.
        cfg.scene.spec_fn = _soften_terrain_contacts

        # The velocity env default nconmax=35 is tight for rough terrain: when the
        # robot falls and multiple body links hit multiple boxes simultaneously,
        # contacts overflow → some are silently dropped → sudden decompression → NaN.
        cfg.sim.nconmax = 200   # was 35

        # The velocity env uses only 10 solver iterations (vs the default 100),
        # which is too few to resolve edge contacts on rough box terrain.
        # Tripling iterations significantly reduces contact resolution failures
        # with a modest compute cost on GPU (MJWarp parallelises across envs).
        cfg.sim.mujoco.iterations = 30    # was 10
        cfg.sim.mujoco.ls_iterations = 50  # was 20

        if play:
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.scene.terrain.terrain_generator.num_cols = 5
            cfg.scene.terrain.terrain_generator.num_rows = 5

    # action_rate weight ramp: gentle smoothing while the gait bootstraps, then
    # tighten to -1.0 by iter 1500.
    # XL-DUCK: MICRODUCK_ACTION_RATE_W=<w> (2026-11-11): the final weight (the stages scale with it; default 1). The nets
    # fine-tuned on the fitted servo model (dead band: small wiggles cost nothing in the sim) jitter ~2x 28500 walking,
    # ~10x standing, and the robot buzzes (contact 31250)
    _arw = float(os.environ.get("MICRODUCK_ACTION_RATE_W", "1"))
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.1 * _arw},
                {"step": 500 * NUM_STEPS_PER_ENV, "weight": -0.2 * _arw},
                {"step": 750 * NUM_STEPS_PER_ENV, "weight": -0.4 * _arw},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -0.6 * _arw},
                {"step": 1250 * NUM_STEPS_PER_ENV, "weight": -0.8 * _arw},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": -1.0 * _arw},
            ],
        },
    )

    # Gradually increase standing env fraction after walking is established
    cfg.curriculum["standing_envs"] = CurriculumTermCfg(
        func=microduck_mdp.standing_envs_curriculum,
        params={
            "command_name": "twist",
            "standing_stages": [
                {"step": 0,           "rel_standing_envs": 0.02},
                {"step": 500 * 24,    "rel_standing_envs": 0.05},
                {"step": 750 * 24,    "rel_standing_envs": 0.1},
                {"step": 1000 * 24,   "rel_standing_envs": 0.15},
                {"step": 1500 * 24,   "rel_standing_envs": 0.2},
                {"step": 2000 * 24,   "rel_standing_envs": 0.25},
            ],
        },
    )
    if os.environ.get("MICRODUCK_STAND_FRAC"):
        del cfg.curriculum["standing_envs"]   # held constant (see the twist command)

    # NOTE: no velocity-command-range curriculum — ranges are fixed (see the
    # command section above).

    # Head pose command range curriculum — per-joint, scaled to each joint's
    # reachable delta from HOME (with ~10% margin from XML limits). Same 5-stage
    # shape as before (5% → 15% → 35% → 65% → 100% of each joint's final cap).
    # neck/head pitch final ±1.10 rad, head_yaw ±1.40, head_roll ±0.31.
    # XL-DUCK: neck pitch back capped at -0.87 rad: our neck stops at -75 deg (U-bracket meets the body shell at -77),
    # 55 deg behind HOME (-20), less ~10 %; MicroDuck's -1.10 would command -83 deg. Same stage fractions.
    cfg.curriculum["head_pose_range"] = CurriculumTermCfg(
        func=microduck_mdp.pose_command_range_curriculum,
        params={
            "command_name": "head_pose",
            "range_stages": [
                # step,                ranges = ((neck_pitch), (head_pitch), (head_yaw),  (head_roll))
                {"step": 0,         "ranges": ((-0.05, 0.05),  (-0.05, 0.05),  (-0.07, 0.07),  (-0.015, 0.015))},
                {"step": 500 * 24,  "ranges": ((-0.13, 0.17),  (-0.17, 0.17),  (-0.21, 0.21),  (-0.047, 0.047))},
                {"step": 1000 * 24, "ranges": ((-0.30, 0.39),  (-0.39, 0.39),  (-0.49, 0.49),  (-0.11, 0.11))},
                {"step": 1500 * 24, "ranges": ((-0.57, 0.72),  (-0.72, 0.72),  (-0.91, 0.91),  (-0.20, 0.20))},
                {"step": 2000 * 24, "ranges": ((-0.87, 1.10),  (-1.10, 1.10),  (-1.40, 1.40),  (-0.31, 0.31))},
            ],
        },
    )

    # Body pose command range curriculum: stay small in vel env. Standup env
    # overrides this curriculum with wide ranges + heavy reward weight.
    cfg.curriculum["body_pose_range"] = CurriculumTermCfg(
        func=microduck_mdp.pose_command_range_curriculum,
        params={
            "command_name": "body_pose",
            "range_stages": [
                {"step": 0, "ranges": (
                    (-0.005, 0.005),  # x (m)
                    (-0.005, 0.005),  # y (m)
                    (-0.005, 0.005),  # z (m)
                    (-0.05, 0.05),    # roll
                    (-0.05, 0.05),    # pitch
                    (-0.05, 0.05),    # yaw
                )},
            ],
        },
    )

    # CoM randomization range curriculum - start small, ramp up
    if ENABLE_COM_RANDOMIZATION:
        cfg.curriculum["com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_com",
                "range_stages": [
                    # Capped at ±15 mm (2026-07 audit): the previous ramp to ±30 mm
                    # exceeded the foot support polygon (heel is only 20 mm behind
                    # the ankle) — the randomized CoM could sit entirely outside
                    # support, forcing a wide/fast hyper-reactive gait and making
                    # BACKWARD balance untrainable. Regression timeline matched the
                    # ramp increases: 0.015 → 0.02 → 0.03 as policies got worse.
                    {"step": 0,          "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24,  "range": 0.01},
                    {"step": 1500 * 24,  "range": 0.015},
                ],
            },
        )

    # Head CoM randomization range curriculum - start small, ramp up
    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.curriculum["head_com_range"] = CurriculumTermCfg(
            func=microduck_mdp.com_range_curriculum,
            params={
                "event_name": "randomize_head_com",
                "range_stages": [
                    # Capped at ±10 mm (2026-07 audit — same over-conservatism
                    # concern as trunk CoM; head is a large lever arm).
                    {"step": 0,          "range": 0.003},
                    {"step": 500 * 24,  "range": 0.005},
                    {"step": 1000 * 24,  "range": 0.01},
                ],
            },
        )

    # Disable default curriculum
    # XL-DUCK: MICRODUCK_TERRAIN_FIXED=1 (2026-11-11): no terrain-level curriculum on the rough task either: each env keeps
    # its starting level (spread over the rows). mjlab promotes past half the 8 m tile and demotes under half the
    # commanded distance; at <= 0.4 m/s with standing / turning commands nearly no env is ever promoted, so every rough
    # run collapsed onto the flattest row within ~300 its (terrain level mean 0.002): the bumps were not being trained
    if not rough or os.environ.get("MICRODUCK_TERRAIN_FIXED") == "1":
        del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]

    # head_pose_bias ramp: OFF until iter 600, then 1.0 → 3.0 by iter 1500.
    # Held at 0 early because a posture-precision term is a distraction before
    # a gait exists. At weight 3.0 a 15° residual bias costs 0.79/step and a
    # 2° bias costs 0.10/step.
    # XL-DUCK: MICRODUCK_HEAD_BIAS_W = the final weight (default 3.0; the stages scale with it). 2026-11-06: the walk pick
    # idles with the neck +3.5-4 deg and the head roll +1-2 deg off home in sim and on the robot alike at weight 3.
    hb = float(os.environ.get("MICRODUCK_HEAD_BIAS_W", "3.0")) / 3.0
    cfg.curriculum["head_pose_bias_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "head_pose_bias",
            # MICRODUCK_HEAD_BIAS_NOW=1: full weight from the start (a resume restarts this ramp at 0: the 12 V runs had
            # it weak for nearly all of their 1500 iterations and parked the head roll at its limit)
            "weight_stages": [{"step": 0, "weight": 3.0 * hb}] if os.environ.get("MICRODUCK_HEAD_BIAS_NOW") == "1" else [
                {"step": 0, "weight": 0.0},
                {"step": 600 * NUM_STEPS_PER_ENV, "weight": 1.0 * hb},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": 2.0 * hb},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": 3.0 * hb},
            ],
        },
    )

    # XL-DUCK: MICRODUCK_QD_FD=1, 2026-11-10: the actor's joint speed as the firmware computes it (encoder position change
    # over the last step, mdp.joint_vel_findiff_backlash), no extra lag. Was the true speed one step late; the robot's is
    # the 20 ms average (~half a step late). From-scratch nets' turning moved 2.9 -> 1.9 rad/s on that alone (plain MuJoCo)
    if os.environ.get("MICRODUCK_QD_FD") == "1":
        jv = cfg.observations["actor"].terms["joint_vel"]
        jv.func = microduck_mdp.joint_vel_findiff_backlash
        jv.delay_min_lag = jv.delay_max_lag = 0

    # XL-DUCK (MICRODUCK_PREV_ACTION=1), 2026-11-07: the action from two steps back, appended last (after body_command: here, after every other term is added) (obs
    # 61-74), so a 61-input net extends with zero weights (extend_obs.py). Under the speed cap the servos carry out
    # commands 15-30 ms late (sine tests), i.e. still the t-2 one; the net only saw t-1 (walk_12v failed under that delay).
    if os.environ.get("MICRODUCK_PREV_ACTION") == "1":
        cfg.observations["actor"].terms["prev_actions"] = ObservationTermCfg(
            func=lambda env: env.action_manager.prev_action)

    # XL-DUCK: MICRODUCK_UPRIGHT_WIDE=<its>, 2026-11-09: the upright reward starts wide (std^2 0.5) and narrows to 0.05
    # by this iteration. From scratch every walk fell into a leaned-back stilt pose (trunk -45..-50 deg): at std^2 0.05
    # upright pays ~0 past ~25 deg, so nothing pulled it back, though upright posture pays ~1.6 / step more (simeval)
    if os.environ.get("MICRODUCK_UPRIGHT_WIDE"):
        n_w = int(os.environ["MICRODUCK_UPRIGHT_WIDE"])
        cfg.rewards["upright"].params["std"] = math.sqrt(0.5)
        cfg.curriculum["upright_std"] = CurriculumTermCfg(
            func=microduck_mdp.reward_param_stages,
            params={"reward_name": "upright", "param": "std", "stages": [
                {"step": i * n_w // 5 * NUM_STEPS_PER_ENV, "value": math.sqrt(0.5 * (0.1 ** (i / 5)))} for i in range(6)]})

    # XL-DUCK: MICRODUCK_REW_RAMP=1 (with MICRODUCK_DR_RAMP): the reward knobs (TRACK_W / YAW_W / STILL_W) start at the
    # defaults (2 / 2 / 0) and ramp to their values over the DR window (DR_DELAY .. DR_DELAY + DR_RAMP). Bisect 2026-11-09:
    # the knobs from iteration 0 with the DR or the bumps terrain stall a from-scratch run (~130-230-step episodes)
    if os.environ.get("MICRODUCK_REW_RAMP") == "1" and microduck_mdp.DR_RAMP:
        for term, w0 in (("track_linear_velocity", 2.0), ("track_angular_velocity", 2.0), ("track_yaw_fine", 2.0),
                         ("still_when_commanded", 0.0)):
            if term not in cfg.rewards:
                continue
            w1 = cfg.rewards[term].weight
            cfg.rewards[term].weight = w0
            cfg.curriculum[f"{term}_weight"] = CurriculumTermCfg(
                func=microduck_mdp.reward_weight,
                params={"reward_name": term, "weight_stages": [
                    {"step": (microduck_mdp.DR_DELAY + i * microduck_mdp.DR_RAMP // 10) * NUM_STEPS_PER_ENV,
                     "weight": w0 + (w1 - w0) * i / 10} for i in range(11)]})

    # XL-DUCK (MICRODUCK_CENET=vel|full, tasks/cenet.py): the estimator's input, every actor term with a 6-frame
    # history, frame-major (N, 6, D) (flatten_history_dim=False, terms concatenated on the last dim); mjlab backfills
    # the history with the first frame after a reset (the firmware must do the same). Its target: the true body
    # velocity (privileged, critic-only before).
    if CENET_MODE:
        a = cfg.observations["actor"]
        cfg.observations["estimator"] = ObservationGroupCfg(
            terms=deepcopy(a.terms), enable_corruption=a.enable_corruption, history_length=CENET_HIST + 1,
            flatten_history_dim=False)
        cfg.observations["est_vel"] = ObservationGroupCfg(terms={"v": ObservationTermCfg(func=mdp.base_lin_vel)})

    # XL-DUCK: MICRODUCK_BODY_CTRL=1 (2026-11-12): body pose (crouch z, roll, pitch) commanded while standing, for
    # animating the body over the walk net. velstand's recipe (_add_body_control: standing-gated command + tracking,
    # relaxed leg pose and command-relative upright when a body command is active), PPO only. Height measured above
    # the feet (bumps terrain), nominal = night 35250 standing at zero command in plain MuJoCo (130.9 mm, bodychk).
    if os.environ.get("MICRODUCK_BODY_CTRL") == "1":
        from .microduck_velstand_env_cfg import _add_body_control
        _add_body_control(cfg, play)
        cfg.rewards["body_pose_tracking"].params.update(nominal_height=0.1309, z_from_feet=True)
        # MICRODUCK_BODY_Z_STD (m): the z Gaussian's width. velstand's 13.8 mm pays ~0.001 at the 25-45 mm errors of
        # an unlearned crouch: no gradient, crouch never learned (rx_md_body / _sf40, and velstand 2026-10)
        if os.environ.get("MICRODUCK_BODY_Z_STD"):
            cfg.rewards["body_pose_tracking"].params["z_std"] = float(os.environ["MICRODUCK_BODY_Z_STD"])
        # MICRODUCK_BODY_W: body tracking weight (velstand's 2.0). 2026-11-13: bodyf35 36500 walked worse on the robot
        if os.environ.get("MICRODUCK_BODY_W"):
            cfg.rewards["body_pose_tracking"].weight = float(os.environ["MICRODUCK_BODY_W"])
    return cfg


_WALK_TEACHER = Path(__file__).resolve().parents[3] / "policies" / "md_walk.pt"

MicroduckRlCfg = RslRlOnPolicyRunnerCfg(
    actor=(CenetModelCfg if CENET_MODE else RslRlModelCfg)(
        **({"cenet_latent_dim": 16 if CENET_MODE == "full" else 0} if CENET_MODE else {}),
        # XL-DUCK: MICRODUCK_ACTOR_HIDDEN=128,128,64 for the ESP32-sized actor (tyro's --agent.actor.hidden-dims fails)
        hidden_dims=tuple(int(h) for h in os.environ.get("MICRODUCK_ACTOR_HIDDEN", "512,256,128").split(",")),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    # XL-DUCK: MICRODUCK_WALK_BC=<coef> anchors every frame to policies/md_walk.pt (distill.py's walk anchor, gates
    # opened to 180 deg): the small actor lost the teacher's turning under plain RL (0.47 -> ~0.25 rad/s for 0.5).
    algorithm=(PpoWithExpertBcCfg if os.environ.get("MICRODUCK_WALK_BC") else PpoWithCenetCfg if CENET_MODE else PpoWithSymmetryCfg)(
        **({"bc_cfg": {**default_bc_cfg(), "checkpoint_path": str(_WALK_TEACHER), "anchor_checkpoint_path": str(_WALK_TEACHER),
                       "gate_tilt_deg": 180.0, "anchor_tilt_deg": 180.0, "anchor_coef": float(os.environ["MICRODUCK_WALK_BC"])}}
           if os.environ.get("MICRODUCK_WALK_BC") else {}),
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="velocity",  # Directory name
    run_name="velocity",  # Appended to datetime in wandb: <datetime>_velocity
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=50_000,
)
