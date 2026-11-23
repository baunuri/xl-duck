"""xl-duck flat-ground velocity tracking: mjlab's base velocity task, scaled to a ~1.5 kg, 0.35 m biped.
Reward shaping follows mjlab's G1 flat config, with MicroDuck's small-robot numbers where they differ."""
import os
from pathlib import Path
from dataclasses import dataclass, fields, replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RingPatternCfg, TerrainHeightSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains import config as terrains
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from .robot import (FOOT_BODIES, FOOT_BODIES_RX, FOOT_GEOMS, FOOT_SITES, HOME_Z_RX, TRUNK, get_robot_cfg,
                    get_robot_cfg_rx, joint_box_rx)

ACTION_SCALE = 0.5  # rad per unit action, around the home pose
BACKLASH_MAX = 0.035  # rad (2 deg): gearbox backlash stand-in, see DeadbandJointPositionAction


@dataclass(kw_only=True)
class DeadbandJointPositionActionCfg(JointPositionActionCfg):
    band_max: float = BACKLASH_MAX
    getup_box: bool = False   # robot.joint_box_rx(getup=...)

    def build(self, env):
        return DeadbandJointPositionAction(self, env)


class DeadbandJointPositionAction(JointPositionAction):
    """Position targets clamped to the self-collision-free joint box (robot.joint_box_rx, safe_joint_box.py; the
    robot's servo angle limits), then through a play (dead-band) operator: the applied target only moves once the
    command pushes past +-band/2 of it, band uniform 0..band_max per env and joint, resampled on reset.
    ponytail: cheap backlash stand-in (lag on reversals); a stacked gap hinge in the MJCF is the faithful upgrade."""

    def __init__(self, cfg, env):
        import torch
        super().__init__(cfg, env)
        self._half = torch.rand_like(self._raw_actions) * cfg.band_max / 2
        self._held = torch.full_like(self._raw_actions, float("nan"))
        box = joint_box_rx(getup=cfg.getup_box)
        self._lo, self._hi = (torch.tensor([box[n][i] for n in self._target_names], device=self.device) for i in (0, 1))

    def process_actions(self, actions):
        import torch
        super().process_actions(actions)
        p = self._processed_actions = torch.clamp(self._processed_actions, self._lo, self._hi)
        self._held = torch.where(self._held.isnan(), p, torch.clamp(self._held, p - self._half, p + self._half))
        self._processed_actions = self._held

    def reset(self, env_ids=None):
        import torch
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._half[ids] = torch.rand_like(self._half[ids]) * self.cfg.band_max / 2
        self._held[ids] = float("nan")
LEG_JOINTS = r"(left|right)_(hip_yaw|hip_roll|hip_pitch|knee|ankle).*"


SPEED_SOFT_MAX = 5.0   # rad/s, ~60 % of the RX-28's no-load speed (robot.RX_V0 8.27)


def joint_speed_over(env, limit: float = SPEED_SOFT_MAX):
    """Sum over joints of the squared joint speed above `limit`: free below it, so it leaves a gait alone and
    targets the near-no-load bursts (rx_getup_falls: 7-9 rad/s getting up)."""
    import torch
    return torch.sum(torch.relu(env.scene["robot"].data.joint_vel.abs() - limit) ** 2, dim=1)


def stand_still(env, command_name: str, command_threshold: float, asset_cfg: SceneEntityCfg):
    """Sum of squared leg joint velocities while the command is ~zero (mjlab has no stand-still term:
    with the gait rewards off at zero command, stepping in place cost nothing)."""
    import torch
    cmd = env.command_manager.get_command(command_name)
    still = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])) < command_threshold
    qd = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    return torch.sum(qd ** 2, dim=1) * still.float()


# Indoor-floor rough terrain for a robot with its hips at ~0.15 m: mjlab's ROUGH set (built for G1/Go1:
# 8 m tiles, 10 cm steps, 45 deg slopes) scaled down. Rows = difficulty (curriculum), one column per type.
# Capped at 70 % of each terrain's range and 35 % flat: uncapped, the curriculum kept every robot at its
# limit and turning was unlearned (rx_rough2: turn reward 0.62 -> 0.14 over 2000 iterations).
RX_ROUGH = TerrainGeneratorCfg(
    size=(4.0, 4.0), border_width=5.0, num_rows=10, num_cols=20, curriculum=True, add_lights=True,
    difficulty_range=(0.0, 0.7),
    sub_terrains={
        "flat": terrains.flat(proportion=0.35),
        "stairs": terrains.pyramid_stairs(proportion=0.125, step_height_range=(0.0, 0.03), step_width=0.15,
                                          platform_width=1.0, border_width=0.5),
        "stairs_inv": terrains.pyramid_stairs_inv(proportion=0.125, step_height_range=(0.0, 0.03), step_width=0.15,
                                                  platform_width=1.0, border_width=0.5),
        "slope": terrains.hf_pyramid_slope(proportion=0.1, slope_range=(0.0, 0.2), platform_width=1.0),     # <= ~11 deg
        "slope_inv": terrains.hf_pyramid_slope_inv(proportion=0.1, slope_range=(0.0, 0.2), platform_width=1.0),
        "bumps": terrains.random_rough(proportion=0.15, noise_range=(0.005, 0.02), noise_step=0.005),
        "waves": terrains.wave_terrain(proportion=0.05, amplitude_range=(0.0, 0.03)),
    },
)


@dataclass(kw_only=True)
class TurnVelocityCommandCfg(UniformVelocityCommandCfg):
    """mjlab's twist command plus a share of turn-in-place commands (zero linear velocity). With commands
    sampled per axis, "turn, don't move" almost never came up, and after the stand-still fine-tune a
    stopped robot froze on a turn-only command (play_mujoco --check)."""
    rel_turn_envs: float = 0.0
    min_turn: float = 0.25          # rad/s: a turn-only command that is actually a turn

    def build(self, env):
        return TurnVelocityCommand(self, env)


class TurnVelocityCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        import torch
        super()._resample_command(env_ids)
        ids = env_ids[torch.rand(len(env_ids), device=self.device) < self.cfg.rel_turn_envs]
        if len(ids):
            self.vel_command_b[ids, :2] = 0.0
            self.vel_command_w[ids, :2] = 0.0
            wz = self.vel_command_b[ids, 2]
            self.vel_command_b[ids, 2] = torch.where(wz < 0, -1.0, 1.0) * wz.abs().clamp(min=self.cfg.min_turn)
            self.is_standing_env[ids] = False


def terrain_levels_rx(env, env_ids, command_name: str, up_m: float = 1.0, down_frac: float = 0.3):
    """mjlab's terrain_levels_vel, retuned for a slow robot with 25 % standing commands: its "half a tile
    (2 m)" bar to move up was rarely reachable whatever the terrain. Up: walked >= up_m and didn't fall.
    Down: fell, or walked < down_frac of the commanded distance."""
    import torch
    asset, terrain = env.scene["robot"], env.scene.terrain
    cmd = env.command_manager.get_command(command_name)
    dist = torch.norm(asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
    fell = env.termination_manager.terminated[env_ids]
    move_up = (dist > up_m) & ~fell
    move_down = (fell | (dist < torch.norm(cmd[env_ids, :2], dim=1) * env.max_episode_length_s * down_frac)) & ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    levels = terrain.terrain_levels.float()
    out = {"mean": levels.mean(), "max": levels.max()}
    for i, name in enumerate(terrain.cfg.terrain_generator.sub_terrains):
        mask = terrain.terrain_types == i
        if mask.any():
            out[name] = levels[mask].mean()
    return out


def xl_duck_flat_env_cfg(play: bool = False, rx: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    """rx: the RX-28 robot (1.9 kg, hips at ~0.15 m) instead of the XL one. rough: RX_ROUGH terrain with
    mjlab's terrain-level curriculum, still blind (no height scan: same observation as flat)."""
    cfg = make_velocity_env_cfg()
    cfg.scene.entities = {"robot": get_robot_cfg_rx() if rx else get_robot_cfg()}
    foot_bodies = FOOT_BODIES_RX if rx else FOOT_BODIES

    # blind: no terrain raycast in the observation
    cfg.scene.sensors = tuple(s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan")
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]
    if rough:
        cfg.scene.terrain.terrain_generator = RX_ROUGH
        cfg.scene.terrain.max_init_terrain_level = 2
        cfg.curriculum = {"terrain_levels": replace(cfg.curriculum["terrain_levels"], func=terrain_levels_rx)}   # (mjlab's command stages are G1 speeds)
    else:   # flat ground
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
        cfg.terminations.pop("out_of_terrain_bounds", None)
        cfg.curriculum = {}
    cfg.sim.njmax = 200
    cfg.sim.nconmax = None

    for sensor in cfg.scene.sensors:
        if sensor.name == "foot_height_scan":
            assert isinstance(sensor, TerrainHeightSensorCfg)
            sensor.frame = tuple(ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES)
            sensor.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=4)
    cfg.scene.sensors = cfg.scene.sensors + (
        ContactSensorCfg(
            name="feet_ground_contact",
            primary=ContactMatch(mode="subtree", pattern=rf"^({'|'.join(foot_bodies)})$", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            track_air_time=True,
        ),
    )

    action = cfg.actions["joint_pos"]
    assert isinstance(action, JointPositionActionCfg)
    action.scale = ACTION_SCALE
    if rx:   # backlash stand-in: the RX-28 sysID leaves ~1-2 deg unmodelled
        action = cfg.actions["joint_pos"] = DeadbandJointPositionActionCfg(
            **{f.name: getattr(action, f.name) for f in fields(action) if f.init})

    twist = cfg.commands["twist"]
    assert isinstance(twist, UniformVelocityCommandCfg)
    if rx:   # 15 % turn-in-place commands
        twist = cfg.commands["twist"] = TurnVelocityCommandCfg(
            **{f.name: getattr(twist, f.name) for f in fields(twist)}, rel_turn_envs=0.15)
    twist.ranges.lin_vel_x = (-0.2, 0.4) if rx else (-0.2, 0.3)
    twist.ranges.lin_vel_y = (-0.15, 0.15)
    twist.ranges.ang_vel_z = (-0.75, 0.75)
    twist.rel_heading_envs = 0.0
    twist.rel_standing_envs = 0.25 if rx else 0.1
    twist.viz.z_offset = 0.55 if rx else 0.45

    # events, scaled down for a small robot
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.005)
    cfg.events["push_robot"].params["velocity_range"] = {
        "x": (-0.3, 0.3), "y": (-0.3, 0.3), "z": (-0.2, 0.2),
        "roll": (-0.3, 0.3), "pitch": (-0.3, 0.3), "yaw": (-0.5, 0.5),
    }
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
    cfg.events["base_com"].params["asset_cfg"].body_names = (TRUNK,)
    cfg.events["base_com"].params["ranges"] = {0: (-0.01, 0.01), 1: (-0.01, 0.01), 2: (-0.01, 0.01)}

    if rx and os.environ.get("XL_DUCK_ACTUATOR_DR", "1") != "0":  # actuator DR around the RX-28 sysID (analysis/sysid_rx28)
        robot = SceneEntityCfg("robot")
        cfg.events["actuator_gains"] = EventTermCfg(mode="reset", func=dr.pd_gains, params={   # kp 12.4-15.1 (sweep: 14.5)
            "asset_cfg": robot, "kp_range": (0.95, 1.15), "kd_range": (0.8, 1.2), "operation": "scale"})
        cfg.events["actuator_effort"] = EventTermCfg(mode="reset", func=dr.effort_limits, params={   # stall +-15 %
            "asset_cfg": robot, "effort_limit_range": (0.85, 1.15), "operation": "scale"})
        cfg.events["joint_armature"] = EventTermCfg(mode="startup", func=dr.joint_armature, params={   # 2.5e-3 .. 5.5e-3
            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)), "ranges": (0.85, 1.85), "operation": "scale"})
        cfg.events["joint_friction"] = EventTermCfg(mode="startup", func=dr.joint_friction, params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)), "ranges": (0.5, 2.0), "operation": "scale"})

    # rewards
    cfg.rewards["upright"].params["asset_cfg"].body_names = (TRUNK,)
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (TRUNK,)
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.02
    cfg.rewards["pose"].params["std_standing"] = {".*": 0.08}
    walking = {
        r".*hip_pitch.*": 0.4, r".*knee.*": 0.4, r".*ankle$": 0.25, r".*hip_yaw.*": 0.2,
        r".*hip_roll.*": 0.1, r"neck.*|head.*": 0.12,
        **({r"mouth": 0.12} if rx else {r".*ankle_roll.*": 0.1}),   # (every pattern must match a joint)
    }
    cfg.rewards["pose"].params["std_walking"] = walking
    cfg.rewards["pose"].params["std_running"] = walking
    cfg.rewards["pose"].params["walking_threshold"] = 0.02
    for name in ("foot_clearance", "foot_slip"):
        cfg.rewards[name].params["asset_cfg"].site_names = FOOT_SITES
    for name in ("foot_clearance", "foot_swing_height"):
        cfg.rewards[name].params["target_height"] = 0.03 if rx else 0.025
    for name in ("foot_clearance", "foot_swing_height", "foot_slip", "soft_landing"):
        cfg.rewards[name].params["command_threshold"] = 0.02
    cfg.rewards["air_time"].weight = 1.0
    if rx:   # hardware: no bursts near the servo's no-load speed
        # -0.3 (rx_walk_safe2): walks at 5.7-5.9 rad/s peak, but 6.8 rad/s hip roll catching a 0.8 m/s shove
        cfg.rewards["joint_speed_over"] = RewardTermCfg(func=joint_speed_over, weight=-1.0)
    if rx:   # zero command: stand, don't step in place
        cfg.rewards["stand_still"] = RewardTermCfg(func=stand_still, weight=-0.02, params={
            "command_name": "twist", "command_threshold": 0.05,
            "asset_cfg": SceneEntityCfg("robot", joint_names=(LEG_JOINTS,))})
    cfg.rewards["air_time"].params.update(threshold_min=0.1, threshold_max=0.3, command_threshold=0.02)

    cfg.terminations["too_low"] = TerminationTermCfg(func=mdp.root_height_below_minimum,
                                                     params={"minimum_height": 0.10 if rx else 0.08})

    cfg.viewer.body_name = TRUNK
    cfg.viewer.distance = 0.7

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
    return cfg


def trunk_up(env):
    """0 upside down .. 1 upright, from the trunk's projected gravity (mjlab's upright only scores tilt, so it
    pays lying flat on the back as much as standing)."""
    return (1 - env.scene["robot"].data.projected_gravity_b[:, 2]) / 2


def trunk_height(env):
    """Trunk height as a fraction of the home pose's, capped at 1."""
    return (env.scene["robot"].data.root_link_pos_w[:, 2] / HOME_Z_RX).clamp(0, 1)


def standing(env, tilt: float = 0.03):
    """~1 only with the trunk near vertical and at home height: 10 deg tilt 0.6, 45 deg ~0. The linear trunk_up
    paid 0.85 at 45 deg, and rx_getup (it 200) learned to stand nose-down propped on its head."""
    import torch
    cos_tilt = -env.scene["robot"].data.projected_gravity_b[:, 2]
    return torch.exp(-(1 - cos_tilt) / tilt) * trunk_height(env) ** 4


def home_pose_standing(env, std: float):
    """Joints at home, paid only while standing (else it holds the home pose lying down)."""
    import torch
    asset = env.scene["robot"]
    err = torch.mean(torch.square(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    return torch.exp(-err / std ** 2) * standing(env)


_LYING = {}


def reset_lying(env, env_ids, fraction: float):
    """Runs after reset_base / reset_robot_joints (standing at home): `fraction` of the resets start instead from a
    settled lying pose (make_lying_poses.py: already on the floor, no drop impact), turned to a random yaw."""
    import numpy as np
    import torch
    from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = env_ids[torch.rand(len(env_ids), device=env.device) < fraction]
    if not len(ids):
        return
    asset = env.scene["robot"]
    if not _LYING:
        b = np.load(Path(__file__).with_name("lying_poses_rx.npz"))
        order = [list(b["joint_names"]).index(n) for n in asset.joint_names]
        _LYING.update({k: torch.tensor(v, device=env.device) for k, v in
                       (("q", b["joint_pos"][:, order]), ("z", b["root_z"]), ("quat", b["root_quat"]))})
    k = torch.randint(len(_LYING["z"]), (len(ids),), device=env.device)
    n = len(ids)
    zero = torch.zeros(n, device=env.device)
    yaw = quat_from_euler_xyz(zero, zero, (torch.rand(n, device=env.device) * 2 - 1) * torch.pi)
    pos = env.scene.env_origins[ids].clone()
    pos[:, :2] += (torch.rand(n, 2, device=env.device) - 0.5)            # +-0.5 m, as reset_base
    pos[:, 2] += _LYING["z"][k]
    asset.write_root_link_pose_to_sim(torch.cat([pos, quat_mul(yaw, _LYING["quat"][k])], dim=-1), env_ids=ids)
    asset.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids=ids)
    asset.write_joint_state_to_sim(_LYING["q"][k], torch.zeros_like(_LYING["q"][k]), env_ids=ids)


def xl_duck_getup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """RX get-up: half the episodes start lying on the floor (settled poses), half standing and get shoved hard
    enough to fall; no fall terminations; rewarded for trunk up, trunk height and then the home pose. Same
    observation and action as the walking policy (zero command)."""
    cfg = xl_duck_flat_env_cfg(play=play, rx=True)
    cfg.scene.entities = {"robot": get_robot_cfg_rx(body_collision=True)}
    cfg.sim.njmax = 600   # body boxes on the floor: more contacts than two feet
    cfg.actions["joint_pos"].getup_box = True
    cfg.episode_length_s = 10.0 if not play else cfg.episode_length_s

    twist = cfg.commands["twist"]
    twist.rel_standing_envs, twist.rel_turn_envs = 1.0, 0.0

    # resets: standing at home (reset_base as walking), then half moved to a lying pose. rx_getup2 / rx_getup_slow
    # instead dropped every reset from 0.17 m in a random orientation: impacts no real fall has (knee 14.7 rad/s).
    cfg.events["reset_lying"] = EventTermCfg(func=reset_lying, mode="reset", params={"fraction": 0.5})
    if "push_robot" in cfg.events:   # shoves that can knock it over: 1.5 m/s did in plain MuJoCo (sideways, back)
        cfg.events["push_robot"].interval_range_s = (2.0, 4.0)
        cfg.events["push_robot"].params["velocity_range"].update({"x": (-1.5, 1.5), "y": (-1.5, 1.5)})

    cfg.rewards = {
        "trunk_up": RewardTermCfg(func=trunk_up, weight=0.5),            # shaping while lying down
        "trunk_height": RewardTermCfg(func=trunk_height, weight=0.5),
        "standing": RewardTermCfg(func=standing, weight=2.0),
        "home_pose": RewardTermCfg(func=home_pose_standing, weight=1.0, params={"std": 0.3}),
        "action_rate_l2": cfg.rewards["action_rate_l2"],
        "dof_pos_limits": cfg.rewards["dof_pos_limits"],
        "joint_vel_l2": RewardTermCfg(func=mdp.joint_vel_l2, weight=-1e-2),   # -1e-3 (rx_getup2): a 0.5 s flip up
        # rx_getup_safe2 at -0.3: 7.2 rad/s driven getting up, and stood holding the neck at 85 % stall;
        # rx_getup_safe3 at -1.0: still 6.8-7.8 rad/s in 5 of 9 safety_check episodes; rx_getup_safe4 at -3.0 (and
        # the neck / head-yaw caps) stopped getting up at all (standing 1.0 -> 0.19)
        "joint_speed_over": RewardTermCfg(func=joint_speed_over, weight=-1.0),
        "joint_torques_l2": RewardTermCfg(func=mdp.joint_torques_l2, weight=-0.05),
    }
    for name in ("fell_over", "too_low"):
        cfg.terminations.pop(name, None)
    return cfg


def xl_duck_ppo_cfg(rx: bool = False, rough: bool = False) -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
                            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                                              "std_type": "scalar"}),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.01,
            num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
            gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0),
        experiment_name="xl_duck_rx_velocity" if rx else "xl_duck_velocity",   # (rough runs too: they resume flat ones)
        logger="tensorboard",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=10_000,
    )
