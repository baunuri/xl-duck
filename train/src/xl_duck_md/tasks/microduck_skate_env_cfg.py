"""XL-DUCK: skating on the skate soles (cad/build_skate_rx.py, robot.MICRODUCK_SKATE_ROBOT_CFG).

Our walk env (RX-28 actuator, DR, 61-D obs + a 2-D swizzle clock, symmetry) with MicroDuck's roller recipe on top: their
microduck_velocity_rollers_env_cfg.py @ b02fdea (not vendored; upstream pollen-robotics/microduck_rl), its rewards,
commands and curricula verbatim, trunk heights mapped onto ours (robot.z) plus the skate soles' ground offset.
  Ours: cmd_x > 0 forward, < 0 backward, ~0 stop (theirs: 0 coast, < 0 brake); ang_vel_z turns.
Differences from theirs: symmetry stays on (our mirror table, the wheels are outside the obs) so no critic wheel_vel;
our self-collision term; the walk env's head / body pose commands zero-padded as theirs.
"""
import os
from copy import deepcopy
from dataclasses import fields, replace

from mjlab.envs import mdp as mjlab_mdp
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg, ObservationTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch

from xl_duck_md import robot as R
from xl_duck_md.tasks import mdp as microduck_mdp
from xl_duck_md.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg

MD_WHEEL_DZ = 0.0135   # their rollers raise their trunk this much (reset z 0.1335-0.1435 vs their walk's 0.12-0.13)


def make_microduck_skate_env_cfg(play: bool = False, rough: bool = False):
    cfg = make_microduck_velocity_env_cfg(play=play)
    cfg.scene.entities = {"robot": R.MICRODUCK_SKATE_ROBOT_CFG}
    feet, *rest = cfg.scene.sensors                      # feet = foot subtrees (sole + wheels), left first
    cfg.scene.sensors = (replace(feet, primary=ContactMatch(mode="subtree", pattern=r"^(ankle_left|ankle_right)$",
                                                            entity="robot")), *rest)

    # === REWARDS (theirs) ===
    keep = {"pose", "upright", "body_ang_vel", "angular_momentum", "action_rate_l2", "self_collisions"}
    for name in list(cfg.rewards):
        if name not in keep:
            del cfg.rewards[name]
    legs = r".*(hip|knee|ankle).*"
    cfg.rewards["pose"].params["std_standing"] = {legs.replace("(hip|knee|ankle)", j): 0.05
                                                  for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")}
    cfg.rewards["pose"].params["std_walking"] = {r".*hip_yaw.*": 0.3, r".*hip_roll.*": 0.6, r".*hip_pitch.*": 0.4,
                                                 r".*knee.*": 0.4, r".*ankle.*": 0.25}
    cfg.rewards["pose"].params["std_running"] = {r".*hip_yaw.*": 0.5, r".*hip_roll.*": 0.8, r".*hip_pitch.*": 0.8,
                                                 r".*knee.*": 0.8, r".*ankle.*": 0.5}
    cfg.rewards["pose"].params["walking_threshold"] = 0.01
    cfg.rewards["pose"].params["running_threshold"] = 0.5
    cfg.rewards["pose"].weight = 2.0
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.02
    cfg.rewards["action_rate_l2"].weight = -1.0
    cfg.rewards["com_height_target"] = RewardTermCfg(
        func=microduck_mdp.com_height_target, weight=2.0,
        params={"target_height_min": R.z(0.0935 - MD_WHEEL_DZ) + R.SKATE_DZ,
                "target_height_max": R.z(0.1235 - MD_WHEEL_DZ) + R.SKATE_DZ})
    cfg.rewards["feet_flat"] = RewardTermCfg(
        func=microduck_mdp.feet_flat_penalty, weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
                "sensor_name": "feet_ground_contact"})
    cfg.rewards["neck_action_rate_l2"] = RewardTermCfg(func=microduck_mdp.neck_action_rate_l2, weight=-0.5)
    # ours -5 (theirs -0.5) + neck joint velocity: skate7 swung the head as a counterweight (neck pitch 34, head pitch 28,
    # head yaw 61 deg p-p, head 31 mm up-down at 1.2 Hz)
    cfg.rewards["neck_joint_pos_l2"] = RewardTermCfg(func=microduck_mdp.neck_joint_pos_l2, weight=-5.0)
    cfg.rewards["neck_vel"] = RewardTermCfg(func=mjlab_mdp.joint_vel_l2, weight=-0.05,
                                            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"^(neck|head)_.*",))})
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(func=microduck_mdp.joint_torques_l2, weight=-1e-3)
    cfg.rewards["action_over_limit"] = RewardTermCfg(func=microduck_mdp.action_over_limit_penalty, weight=-0.5,
                                                     params={"action_name": "joint_pos", "overshoot": 0.3})
    cfg.rewards["goal_over_limit"] = RewardTermCfg(func=microduck_mdp.action_over_limit_penalty, weight=-5.0,   # ours
                                                   params={"action_name": "joint_pos", "overshoot": 0.05, "goal_range": True})
    # MICRODUCK_HIP_ROLL_W: the swizzle spreads the feet with hip roll; -2 held skate20 at 41 of 76 mm sep p-p
    cfg.rewards["hip_roll_neutral"] = RewardTermCfg(func=microduck_mdp.joint_deviation_l1, weight=-float(os.environ.get("MICRODUCK_HIP_ROLL_W", 2)),
                                                    params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r".*hip_roll.*",))})
    # theirs: wheel_speed 10 (any speed pays): ours tracks cmd_x with push_speed instead (skate10 went 0.7 at cmd 0.4-0.6)
    cfg.rewards["push_speed"] = RewardTermCfg(func=microduck_mdp.push_speed_reward, weight=6.0,   # ours: go cmd_x
                                              params={"command_name": "twist", "std": 0.15})   # std 0.1 + 0.15 |cmd| / 0.6
    # theirs: braking (cmd_x < 0 = brake): ours cmd_x < 0 skates backward, ~0 stops (push_speed)
    contact = {"sensor_name": "feet_ground_contact", "command_name": "twist"}
    # theirs rewarded a stride (single support, 0.15-0.45 s air time, one-blade glide): ours stepped like walking. Wheels down
    cfg.rewards["feet_grounded"] = RewardTermCfg(func=microduck_mdp.feet_grounded_reward, weight=3.0,
                                                 params={"sensor_name": "feet_ground_contact",
                                                         "command_name": "twist"})   # off while turning: may step
    # skate5 pushed by shaking (hip yaw 27 deg p-p at 4.6 Hz): make fast leg motion cost (4.6 Hz ~13x the qd^2 of a
    # ~1.2 Hz swizzle). The toes follow the clock, +-10 deg (skate8 pinned the yaws at the toe-out limit; the coupling
    # term swizzle_reward never swung them back); stop: toes in (snowplow)
    # MICRODUCK_SKATE_TOE: toe swing (rad); wider pushes harder against wheel drag (v = lateral foot speed / tan(toe)).
    # Toe-out caps it: the hip-roll brackets meet at ~15-17 deg (robot.py), and steering adds up to 0.1 rad
    TOE = float(os.environ.get("MICRODUCK_SKATE_TOE", 0.17))
    cfg.rewards["swizzle_yaw"] = RewardTermCfg(func=microduck_mdp.swizzle_yaw_reward, weight=3.0,
                                               params={"command_name": "twist", "hz": R.SKATE_SWIZZLE_HZ,
                                                       "amp": TOE, "std": 0.1})
    # skate6 still shook (4.4 Hz, the yaw servos couldn't follow): a clock sets the swizzle's rhythm
    cfg.rewards["swizzle_clock"] = RewardTermCfg(func=microduck_mdp.swizzle_clock_reward, weight=float(os.environ.get("MICRODUCK_CLOCK_W", 4)),
                                                 params={"command_name": "twist", "hz": R.SKATE_SWIZZLE_HZ, "sep0": 0.12,
                                                         "toe_amp": TOE,
                                                         "a_scale": float(os.environ.get("MICRODUCK_SEP_SCALE", 1))})
    cfg.rewards["leg_vel"] = RewardTermCfg(func=mjlab_mdp.joint_vel_l2, weight=-0.02,
                                           params={"asset_cfg": SceneEntityCfg("robot", joint_names=(legs,))})
    cfg.rewards["gait_symmetry"] = RewardTermCfg(func=microduck_mdp.gait_symmetry_penalty, weight=-1.0,
                                                 params={"sensor_name": "feet_ground_contact"})
    cfg.rewards["forward_lean"] = RewardTermCfg(func=microduck_mdp.forward_lean_reward, weight=1.5,
                                                params={"command_name": "twist", "target_pitch": 0.262, "std": 0.1})
    cfg.rewards["alive"] = RewardTermCfg(func=mjlab_mdp.is_alive, weight=3.0)   # ours: stopping (little task
    # reward) must still beat dying; skate3 dove within 0.3 s at cmd <= 0 (action_rate alone outweighed staying up)
    cfg.rewards["termination"] = RewardTermCfg(func=mjlab_mdp.is_terminated, weight=-200.0)   # ours: a fall must cost (x dt = -4)
    # ours: yaw rate (the policy sees the gyro, not the heading; skate7 curved ~0.5 rad/s with heading_hold alone,
    # which also fought turn commands and is gone)
    cfg.rewards["yaw_rate"] = RewardTermCfg(func=microduck_mdp.track_yaw_rate_fine, weight=6.0,   # tracks the turn cmd
                                            params={"std": 0.35, "command_name": "twist"})

    # === EVENTS ===
    cfg.events.pop("foot_friction", None)                # wheels roll; their friction lives in the model
    z0, z1 = cfg.events["reset_base"].params["pose_range"]["z"]
    cfg.events["reset_base"].params["pose_range"]["z"] = (z0 + R.SKATE_DZ, z1 + R.SKATE_DZ)
    cfg.events["randomize_wheel_friction"] = EventTermCfg(
        func=dr.dof_frictionloss, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"^passive_.*wheel",)), "operation": "abs",
                "ranges": (0.0, 0.0)})                   # ramped by the wheel_friction curriculum
    if "randomize_armature" in cfg.events:               # the bearings' armature stays 0
        cfg.events["randomize_armature"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))

    # === COMMANDS: forward / backward / stop, turning ===
    for c in ("head_pose", "body_pose"):
        cfg.commands.pop(c, None)
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(func=microduck_mdp.zero_command_padding, params={"dim": 4})
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(func=microduck_mdp.zero_command_padding, params={"dim": 6})
        cfg.observations[group].terms["gait_clock"] = ObservationTermCfg(func=microduck_mdp.gait_clock,
                                                                          params={"hz": R.SKATE_SWIZZLE_HZ})   # obs 61-62
    command = deepcopy(cfg.commands["twist"])
    base = {f.name for f in fields(microduck_mdp.RelativeHeadingVelocityCommandCfg)}
    command = microduck_mdp.RelativeHeadingVelocityCommandCfg(**{k: v for k, v in vars(command).items() if k in base})
    command.rel_standing_envs = 0.2                      # ours: stop (all zero)
    command.rel_heading_envs = 0.0
    command.heading_command = False
    command.ranges.heading = None
    command.ranges.lin_vel_x = (-0.4, 0.6)               # ours: < 0 skates backward (theirs: brake)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.ang_vel_z = (-0.8, 0.8)               # ours: turn (theirs: heading held)
    cfg.commands["twist"] = command

    # === CURRICULA (theirs) ===
    for c in ("standing_envs", "head_pose_range", "body_pose_range", "head_pose_bias_weight"):
        cfg.curriculum.pop(c, None)
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={"reward_name": "action_rate_l2", "weight_stages": [
            {"step": 0, "weight": -1.0}, {"step": 250 * 24, "weight": -1.5}, {"step": 500 * 24, "weight": -2.0}]})
    cfg.curriculum["wheel_friction"] = CurriculumTermCfg(
        func=microduck_mdp.wheel_friction_curriculum,
        params={"event_name": "randomize_wheel_friction", "ranges_stages": [
            {"step": 0, "ranges": (0.0, 0.0)}, {"step": 2000 * 24, "ranges": (0.0005, 0.0005)},
            {"step": 3500 * 24, "ranges": (0.0010, 0.0010)}, {"step": 5000 * 24, "ranges": (0.0015, 0.0015)}]})
    # MICRODUCK_TIRE_MU=lo,hi: tire friction (the wheels' priority makes theirs the contact's) uniform per wheel;
    # MICRODUCK_SIDE_SLIP=w: penalty on the wheels' sideways scrub (the real tires skid there, mujoco mu 1 held them)
    if mu := os.environ.get("MICRODUCK_TIRE_MU"):
        cfg.events["randomize_tire_friction"] = EventTermCfg(
            func=dr.geom_friction, mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", geom_names=(r"^[LR][FR]wheel_collision$",)), "operation": "abs",
                    "axes": [0], "ranges": tuple(float(v) for v in mu.split(","))})
    if w := os.environ.get("MICRODUCK_SIDE_SLIP"):
        cfg.rewards["wheel_side_slip"] = RewardTermCfg(func=microduck_mdp.wheel_side_slip_penalty, weight=-float(w),
                                                       params={"radius": R.SKATE["wheel_radius"]})
    # MICRODUCK_WHEEL_FL=lo,hi: wheel friction (Nm) uniform per env from step 0, no curriculum (the curriculum's step
    # counter restarts on every warm start: no run got past stage 0, and 6 mNm stalled skate16; the real wheels bind)
    if fl := os.environ.get("MICRODUCK_WHEEL_FL"):
        del cfg.curriculum["wheel_friction"]
        cfg.events["randomize_wheel_friction"].params["ranges"] = tuple(float(v) for v in fl.split(","))
    return cfg


MicroduckSkateRlCfg = replace(MicroduckRlCfg, algorithm=replace(MicroduckRlCfg.algorithm, entropy_coef=0.01),   # theirs 0.03: action std sat at 0.37 rad
                              experiment_name="skate", run_name="skate")
