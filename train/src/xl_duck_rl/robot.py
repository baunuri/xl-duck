"""xl-duck as an mjlab entity, from the generated MJCF (run sim/build_mjcf.py first): the XL design
(sim/xl_duck.xml) and the RX-28 one (sim/xl_duck_rx.xml)."""
import os
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg, DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

SIM = Path(__file__).resolve().parents[3] / "sim"
XML = SIM / "xl_duck.xml"
XML_RX = SIM / "xl_duck_rx.xml"
TRUNK = "trunk"
FOOT_SITES = ("left_foot", "right_foot")
FOOT_GEOMS = ("left_foot", "right_foot")
FOOT_BODIES = ("left_ankle_roll", "right_ankle_roll")

# XL430 / 2XL430 W250 @ 11.1 V. Armature: ToddlerBot 2XL430 sysID (same as the MJCF defaults).
# ponytail: kp/kd are rough, not matched to the Dynamixel P/D gain registers yet.
STALL_TORQUE = 1.4  # N*m
KP, KD = 8.0, 0.3
ARMATURE = 0.0042


def get_spec(xml=XML) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(xml))
    for a in list(spec.actuators):  # mjlab adds its own actuators
        spec.delete(a)
    for k in list(spec.keys):
        spec.delete(k)
    for g in list(spec.geoms):  # clearance-check geoms (sim/check_collisions.py): never collide, just slow
        if g.name.startswith(("box_", "brk_")):
            spec.delete(g)
    return spec


FOOT_BODIES_RX = ("left_ankle", "right_ankle")    # no ankle roll: the foot rides on the ankle link


def add_body_boxes(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """A collision box "col_<body>" per body: the body-frame bounding box of its visual meshes. Massless, and
    contype 2 / conaffinity 1 so they hit the floor and feet (1/1) but not each other: no self-collision.
    ponytail: boxes, not convex hulls (1-4k hull vertices per body: slow on GPU); hulls if the get-up gait leans
    on the duck's rounded shell."""
    import numpy as np
    m = spec.compile()
    for b in range(1, m.nbody):
        if m.body(b).name in FOOT_BODIES_RX:   # the foot meshes already collide
            continue
        pts = []
        for g in np.where(m.geom_bodyid == b)[0]:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 2:
                i = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, m.geom_quat[g])
                pts.append(v @ R.reshape(3, 3).T + m.geom_pos[g])
        if pts:
            p = np.vstack(pts)
            lo, hi = p.min(0), p.max(0)
            spec.body(m.body(b).name).add_geom(
                name=f"col_{m.body(b).name}", type=mujoco.mjtGeom.mjGEOM_BOX, size=(hi - lo) / 2, pos=(hi + lo) / 2,
                contype=2, conaffinity=1, group=3, density=0, mass=0)
    return spec


class SelfCollisionFilter:
    """Self-collision guard for position targets, for the robot's controller (and play_mujoco / safety_check): the
    RX model's clearance geometry (servo boxes with horns, bracket and shell pieces, feet: sim/check_collisions.py),
    contacts already present in the CAD pose (bolted parts) excluded, parent-child pairs included. Plain MuJoCo,
    ~0.5 ms a check. filter(target, prev) returns target if that pose is free, else the furthest free point on the
    way there from prev (bisection, 6 checks), and whether it stepped in. Joint angles in `names` order.
    It works on the pose the servos are sent to; impacts can still push parts together."""

    def __init__(self, names, tol=5e-4):
        spec = mujoco.MjSpec.from_file(str(SIM / "scene_xl_duck_rx.xml"))
        for a in list(spec.actuators):
            spec.delete(a)
        for k in list(spec.keys):
            spec.delete(k)
        for g in spec.geoms:
            probe = g.name.startswith(("box_", "brk_")) or g.name.endswith("_foot")
            g.contype = g.conaffinity = 4 if probe else 0
        self.m = spec.compile()
        self.m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_FILTERPARENT
        self.d = mujoco.MjData(self.m)
        self.qadr = [self.m.jnt_qposadr[self.m.joint(n).id] for n in names]
        self.tol = tol
        self.bolted = {self._key(c) for c in self._contacts(self.m.qpos0)}

    @staticmethod
    def _key(c):
        return (c.geom1, c.geom2) if c.geom1 < c.geom2 else (c.geom2, c.geom1)

    def _contacts(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        return self.d.contact[:self.d.ncon]

    def contacts(self, q=None, qpos=None):
        """Penetrating (depth m, geom1, geom2) beyond the bolted ones, at joint angles q or a full qpos."""
        if qpos is None:
            qpos = self.m.qpos0.copy()
            qpos[self.qadr] = q
        return [(-c.dist, c.geom1, c.geom2) for c in self._contacts(qpos) if c.dist < 0 and self._key(c) not in self.bolted]

    def collides(self, q):
        return any(depth > self.tol for depth, _, _ in self.contacts(q))

    def filter(self, target, prev):
        if not self.collides(target):
            return target, False
        a, b = 0.0, 1.0
        for _ in range(6):
            mid = (a + b) / 2
            if self.collides(prev + mid * (target - prev)):
                b = mid
            else:
                a = mid
        return prev + a * (target - prev), True


def joint_box_rx(getup: bool = False):
    """{joint: (lo, hi) rad}: the self-collision-free target limits of safe_joint_box.py, one box per policy
    (joint_box_rx.json walking, joint_box_rx_getup.json get-up)."""
    import json
    import math
    box = json.load(open(Path(__file__).with_name("joint_box_rx_getup.json" if getup else "joint_box_rx.json")))["box"]
    return {k: (math.radians(lo), math.radians(hi)) for k, (lo, hi) in box.items()}


def home_pose(xml=XML):
    """Root height and joint angles of the fitted 'home' keyframe."""
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    joints = {m.joint(j).name: float(d.qpos[m.jnt_qposadr[j]]) for j in range(1, m.njnt)}
    return float(d.qpos[2]), joints


HOME_Z, HOME_JOINTS = home_pose()

ACTUATORS = BuiltinPositionActuatorCfg(
    target_names_expr=(".*",),
    stiffness=KP,
    damping=KD,
    effort_limit=STALL_TORQUE,
    armature=ARMATURE,
)

FEET_ONLY_COLLISION = CollisionCfg(
    geom_names_expr=FOOT_GEOMS,
    contype=1,
    conaffinity=1,
    condim=3,
    priority=1,
    friction=(1.0,),
)


def get_robot_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, HOME_Z + 0.002),
            joint_pos={f"^{k}$": v for k, v in HOME_JOINTS.items()},
            joint_vel={".*": 0.0},
        ),
        collisions=(FEET_ONLY_COLLISION,),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(actuators=(ACTUATORS,), soft_joint_pos_limit_factor=0.95),
    )


# --- RX-28 robot: all 15 joints RX-28 (legs, neck, head, mouth) -----------------------------------------
# System ID of the RX-28 fleet (analysis/sysid_rx28, README "Fleet check and no-load sysid", data/bare/fits.json):
# 16 servos no-load @ 15.2 V, mean values; spread per servo: stall -19/+30 %, kp -18/+49 %, damping -18/+21 %,
# friction +-38 % (training randomizes over it). Model:
#   tau = S*clip(err/w, -1, 1) - (S/vmax)*qd - b*qd - fc*sgn(qd)
# S = 2.36 N*m, kp = S/w = 15.7, total damping S/vmax + b = 0.309 split as servo 22's loaded-arm fit
# (dyn152_fit.npy: kd 0.271 back-EMF + b 0.0215 viscous, 7.4 % viscous) -> kd = S/vmax = 0.287, vmax = 8.25 rad/s,
# b = 0.0227; fc = 0.127 Coulomb (servo 22: 0.143 no-load vs 0.065 loaded fit, unresolved); armature 2.97e-3
# kg*m^2 (servo 22's loaded fit; the no-load fits measure only stall/inertia and assume it). DcMotor = PD clipped to
# S*(1 -+ v/vmax): back-EMF in kd + velocity_limit, b in the joint's passive damping; 2 ms delay in DELAY.
# Previous model (servo 22 loaded only): S 2.24, kp 13.1, kd 0.271, vmax 8.27, b 0.0215, fc 0.065.
RX_STALL, RX_V0, RX_KP, RX_KD = 2.36, 8.25, 15.7, 0.287
RX_ARMATURE, RX_FRICTION, RX_VISCOUS = 2.97e-3, 0.127, 0.0227
DELAY = (1, 3)                      # command delay, physics steps (5 ms): Pi -> ESP32 -> RS-485 bus
HOME_Z_RX, HOME_JOINTS_RX = home_pose(XML_RX)


BODY_BOX_COLLISION = CollisionCfg(   # feet as FEET_ONLY_COLLISION, plus add_body_boxes' boxes for lying on the floor
    geom_names_expr=(*FOOT_GEOMS, r"col_.*"),
    contype={r"col_.*": 2, r"(left|right)_foot": 1},
    conaffinity=1,
    condim=3,
    priority={r"col_.*": 0, r"(left|right)_foot": 1},
    friction={r"col_.*": (0.6,), r"(left|right)_foot": (1.0,)},
)


def get_robot_cfg_rx(body_collision: bool = False) -> EntityCfg:
    rx = dict(target_names_expr=(".*",), stiffness=RX_KP, damping=RX_KD, effort_limit=RX_STALL, armature=RX_ARMATURE,
              frictionloss=RX_FRICTION, viscous_damping=RX_VISCOUS, delay_min_lag=DELAY[0], delay_max_lag=DELAY[1])
    if os.environ.get("XL_DUCK_RX_ACTUATOR", "dc") == "builtin":   # experiment: MuJoCo's implicit position servo, no speed curve
        act = BuiltinPositionActuatorCfg(**rx)
    else:
        # ponytail: curve at 1.15 x stall so env_cfg's effort_limits DR (it only moves the cap) spans stall +-15 %;
        # the curve then sits up to 15 % strong at speed. Subclass DcMotor to scale the curve itself if that matters.
        act = DcMotorActuatorCfg(**rx, saturation_effort=1.15 * RX_STALL, velocity_limit=RX_V0)
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, HOME_Z_RX + 0.002),
            joint_pos={f"^{k}$": v for k, v in HOME_JOINTS_RX.items()},
            joint_vel={".*": 0.0},
        ),
        collisions=(BODY_BOX_COLLISION if body_collision else FEET_ONLY_COLLISION,),
        spec_fn=(lambda: add_body_boxes(get_spec(XML_RX))) if body_collision else (lambda: get_spec(XML_RX)),
        articulation=EntityArticulationInfoCfg(actuators=(act,), soft_joint_pos_limit_factor=0.95),
    )
