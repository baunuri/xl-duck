"""The RX robot presented as MicroDuck (stands in for mjlab_microduck/robot/microduck_constants.py).

MicroDuck's task code addresses its robot by name and by joint index (vendor/microduck_rl AGENTS.md: 14 servos,
0-4 left leg, 5-8 neck/head, 9-13 right leg; trunk_base, *_foot_collision, *_servo_collision ...). Rather than edit
those literals throughout their code, this module builds our robot (sim/xl_duck_rx.xml, unchanged on disk) so it
answers to them:
- bodies renamed to MicroDuck's (BODY_NAMES; joint names already match), free joint trunk_base_freejoint;
- right leg moved after the neck in the tree, so mjlab's joint order is MicroDuck's;
- the mouth joint removed (jaw welded to the head): MicroDuck's jaw is passive and outside the action, so the
  action stays 14-D and the actor obs 61-D. On the robot the mouth servo holds closed;
- collision models as MicroDuck's three families, built from our clearance geometry (box_* servo housings,
  brk_* bracket and shell pieces; the same parts sim/check_collisions.py and train/safety_check.py use):
    walk           feet + self-collision-only shins and battery backpack (their: feet + leg/leg_2/power_support)
    groundcontact  feet + the parts that meet the floor in body-on-ground tasks (shins, thighs, hip brackets,
                   trunk shells, backpack, head shell, jaw)
    allcollisions  every clearance part; RX-28 housings named <body>_<k>_servo_collision
  Each part collides as boxes / cylinders fitted to its vertices (collision_prims.py), the head shell, jaw, body
  shell halves and the feet as their hull mesh; in groundcontact the parts outside GROUNDCONTACT_PARTS (and the
  battery) are there too, floor-only (*_floor_collision); the INSIDE_HULLS parts (inside the hull parts) collide in
  no family.
  Collision geoms of different bodies that already overlap in the CAD or home pose (bolted parts, nested shells)
  get a body-pair exclude, so they don't push each other apart at rest.
Ours, not MicroDuck's: the RX-28 sysID actuator (DC-motor curve, command delay) from xl_duck_rl.robot.
"""
import os
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from dataclasses import dataclass, replace

import torch
from mjlab.actuator import BuiltinPositionActuatorCfg, DcMotorActuatorCfg
from mjlab.actuator.dc_actuator import DcMotorActuator
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from xl_duck_rl import robot as rx
from xl_duck_md.collision_prims import HULL_PARTS, MIRRORED, PRIMITIVES, _corners, _rot, primitives_for

XML_RX = rx.XML_RX
# ours -> MicroDuck's (their robot_walk.xml). Joint names are the same on both robots.
BODY_NAMES = {
    "trunk": "trunk_base",
    "left_hip_yaw": "yaw2roll", "left_hip_roll": "hip_l", "left_hip_pitch": "upper_leg_left",
    "left_knee": "leg", "left_ankle": "ankle_left",
    "right_hip_yaw": "bearing_roll", "right_hip_roll": "hip_l_2", "right_hip_pitch": "upper_leg_right",
    "right_knee": "leg_2", "right_ankle": "ankle_right",
    "neck_pitch": "neck", "head_pitch": "neck_pitch", "head_yaw": "yaw_roll_motion", "head_roll": "jaw_soft",
}
JOINT_ORDER = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
               "neck_pitch", "head_pitch", "head_yaw", "head_roll",
               "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")
SERVO_GEOM_SUFFIX = "_servo_collision"
# Growth (m) of the hip yaw-to-roll servo housing hulls (body yaw2roll, box / cylinder half-sizes) in the allcollisions
# family: the shin stops this far short of the housing. 2026-11-06: the robot wedged its left shin on that housing in every failed back get-up
# while the stand nets slid through the same contact in sim with ~1.2 mm penetration. 0 = the old model.
HIP_MARGIN = float(os.environ.get("MICRODUCK_HIP_MARGIN", "0.004"))
# Servo speed cap (rad/s, 0 = off): the RX-28 moving-speed register (32), which the firmware writes to the joints so the
# servo's own speed governor holds the joint under the cap at any supply voltage (2026-11-06: gentler, quieter
# motion; the nets peaked at 7-8 rad/s). Modelled as a governor that ramps the torque limit from full to zero over
# SPEED_BAND below the cap and brakes above it. ponytail: assumed shape, refit after the register step test.
SPEED_CAP = float(os.environ.get("MICRODUCK_SPEED_CAP", "0"))
SPEED_BAND = 0.5
# 2026-11-08: legs only (the firmware caps the 10 leg servos; the head runs free): every 12 V walk checkpoint under a
# whole-body cap parked the head roll at its -25 deg limit at idle
HEAD = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
LEG_MASK = __import__("numpy").array([n not in HEAD for n in JOINT_ORDER])
# Command delay, physics steps (5 ms), training range "lo,hi" (default rx.DELAY 1-3) and the gate tools' fixed value
# (default 2). 2026-11-07: under the speed cap the real servo lags 10-30 ms more than the governor model (knee / hip
# pitch sine tests, analysis/sysid_rx28/sinetest_*); +15 ms brought the sim's step rate 2.25 -> 1.72 Hz (real 1.57).
_DL = os.environ.get("MICRODUCK_DELAY")
DELAY_RANGE = tuple(int(x) for x in _DL.split(",")) if _DL else None
PLAY_DELAY = (DELAY_RANGE[0] + DELAY_RANGE[1]) // 2 if DELAY_RANGE else 2


class CmdDelay:
    """Per-physics-step command delay for the plain-MuJoCo tools: push this step's target, get the one n steps ago."""

    def __init__(self, n=None):
        self.n, self.q = PLAY_DELAY if n is None else n, []

    def __call__(self, target):
        self.q.append(target)
        if len(self.q) > self.n + 1: self.q.pop(0)
        return self.q[0]


def speed_governor(tau, qd, lim, mask=None):
    """Clip torque tau (numpy or torch) to the speed governor at joint velocity qd, torque scale lim (stall), on the
    joints where mask is true (default LEG_MASK: qd in JOINT_ORDER)."""
    if SPEED_CAP <= 0:
        return tau
    hi, lo = lim * (SPEED_CAP - qd) / SPEED_BAND, lim * (-SPEED_CAP - qd) / SPEED_BAND
    if hasattr(tau, "clamp"):
        import torch
        mx, mn, where = torch.maximum, torch.minimum, torch.where
    else:
        import numpy as np
        mx, mn, where = np.maximum, np.minimum, np.where
    return where(LEG_MASK if mask is None else mask, mn(mx(tau, mn(mx(lo, -lim), lim)), mn(mx(hi, -lim), lim)), tau)


FLOOR_ONLY_SUFFIX = "_floor_collision"   # groundcontact: parts that meet the floor only (contype 1, conaffinity 0)
# clearance parts (name without box_/brk_ and ~k) per collision family
# walk family, as MicroDuck's: feet on the floor + the shins and battery holder self-collision-only (their leg / leg_2 /
# power_support); joint ranges keep the rest apart. (Every part self-colliding was tried and set aside 2026-10-23.)
SELF_COLLISION_ONLY_WALK = ("left_shin", "right_shin", "torso_cradle")
# was ("torso_cradle",), as MicroDuck's power_support: but ours hangs 35 mm below the body shell at the back-bottom, so
# self-collision-only let it sink through the floor lying on the back / side or sitting, where on the robot it props
# the trunk up (2026-10-31). groundcontact / allcollisions now give it a floor contact like the shell halves.
SELF_COLLISION_ONLY_ALL = ()
# XL-DUCK: self-colliding *_collision geoms are contype 3 (= 1 | 2) / conaffinity 2: they meet the floor (1/1) and
# each other, never the floor-only parts (1/0). (Was 1/1 with the battery 2/2: knees / thigh brackets folded through it,
# VelStand @1500.) Walk's self-collision-only parts stay 2/2.
BODY_CONTYPE = 3
GROUNDCONTACT_PARTS = ("left_shin", "right_shin", "left_thigh_in", "left_thigh_out", "right_thigh_in", "right_thigh_out",
                       "left_roll_u", "right_roll_u", "left_yaw_saddle", "right_yaw_saddle", "torso_body_left",
                       "torso_body_right", "torso_cradle", "head_shell", "head_jaw")
# Parts whose every mesh point lies inside the HULL_PARTS (head shell, jaw, body shell halves; within 1 mm, CAD and home
# pose; python -m xl_duck_md.check_prims --inside) get no collision geometry in any family: they cannot meet the floor
# or another body before a hull does, and their boxes poked through it (head_frame_floor_collision propped the robot at
# fe4378e; torso_body_key's boxes, 2 mm past the shell halves, on its back).
INSIDE_HULLS = ("head_arm_front", "head_arm_rear", "head_eye", "head_face", "head_frame", "jaw_hub_left",
                "jaw_hub_right", "jaw_support", "mouth", "torso_body_key", "torso_carrier", "torso_cell_holder_top")
MAX_HULL_VERT = 64   # ponytail: hull vertex cap for the HULL_PARTS meshes (GPU collision speed), as before f985a32
# (CAD names: torso_cradle = battery sleeve, MicroDuck's power_support; torso_body_* = the body shell halves.
# _spec fails if any listed part is missing, so a CAD rename can't silently drop it.)


# XL-DUCK: the MJCF joint range (sim/build_mjcf.py RANGE_DEG_RX) is the servo's goal limit, its CW/CCW angle-limit
# registers: ServoDcMotorActuator / play.Robot clamp targets to GOAL_RANGE. It is not a hard stop: past it under load
# only the servo pushes back. As a stop it carried load the robot has nothing to carry (2026-10-25, xl_duck_md.safety:
# left hip roll standing 37-40 % stall, hip rolls getting up from sitting 175-264 %). So the physics gets only the real
# stops; everything else is unlimited and parts meet through the collision geometry.
GOAL_RANGE = {j.get("name"): tuple(np.radians([float(v) for v in j.get("range").split()]))
              for j in ET.parse(XML_RX).getroot().iter("joint") if j.get("name") in JOINT_ORDER}
# The nets' goal clamp keeps the hip ranges every net so far was trained with (roll out to 2, pitch forward to 90). The
# MJCF / servo ranges opened to roll 22 / pitch 145 for the scripted sit only (firmware Sit, not clamped by this): with
# them the walk nets held the hips ~30 deg rolled out (the old clamp had been cutting that off) and walked no better.
POLICY_RANGE_DEG = {"left_hip_roll": (-22, 2), "right_hip_roll": (-2, 22), "left_hip_pitch": (-45, 90),
                    "right_hip_pitch": (-90, 45),
                    # 2026-11-10: tilted back past -48 (servo 710) the neck hits the controller board and flips its USB /
                    # ESP32 switch (servo bus cut). The firmware clamps it at servo 693 = -43.1 (and writes it to the
                    # servo's angle limit); the nets had learned a head-throw back to ~-75 to catch backward stumbles
                    "neck_pitch": (-43.1, 60)}
GOAL_RANGE.update({n: tuple(np.radians(r)) for n, r in POLICY_RANGE_DEG.items()})
HARD_STOP_DEG = {
    "neck_pitch": (-48, None),     # tilting back the neck meets the controller board at -48 (servo 710, 2026-11-10; the
                                   # pitch U-bracket would meet the shell at -77, CAD)
    "left_hip_yaw": (-17, None),   # toe-out: the hip-roll brackets of the two legs meet at ~15 on the robot (eyeballed;
    "right_hip_yaw": (None, 17),   # the clearance geometry only meets at ~30), servo limit 15
}
# Gearbox backlash (MICRODUCK_BACKLASH=1): a free hinge passive_<joint>_backlash in series after each servo joint, the
# total play measured on the robot 2026-10-28 (servo holding, joint wiggled by hand; tools: firmware 'P' log): legs
# 1.8-2.6 deg -> 2.5, neck pitch 4.7 -> 5, head roll 3.8 -> 4, head pitch / yaw 2.3 -> 2.5. The RX-28 pot is on the
# output shaft, so the servo and the policy read servo + backlash (ServoDcMotorActuator.get_command, mdp *_backlash obs).
BACKLASH = os.environ.get("MICRODUCK_BACKLASH") == "1"
# MICRODUCK_MOUTH=1 (2026-11-10): the mouth servo (ID 32) is back on the robot and moves (page slider, quack animations:
# firmware MOUTH_MAX_DEG 30, torque limit 400 / 1023). The jaw keeps its joint (passive_mouth: outside the policy's obs
# and action, so a 14-joint net continues) on an RX-28 position servo; training moves it at random
# (mdp.mouth_motion). Unset: the jaw welded closed (its mass is there either way).
MOUTH = os.environ.get("MICRODUCK_MOUTH") == "1"
MOUTH_RANGE_DEG = (-2.0, 32.0)   # the jaws meet ~-2 (user 2026-11-11: -3 clenches; mouth_cal.py said ~-3), the open stop ~32
MOUTH_OPEN = np.radians(30.0)
MOUTH_TQ = 400 / 1023


def _servo_fit():
    """MICRODUCK_SERVO_FIT=1 (or a fit.json path), 2026-11-10: the installed-servo sysid (analysis/sysid_rx28/
    fit_installed.py, robot hanging / held flat, slope 32 + dead band 2 = how the robot runs): per joint kp / kd scales on
    RX_KP / RX_KD, a backlash-hinge range scale and the servo's dead band (2 counts: no drive inside it). The legs take
    the left / right average per joint class (geometric for kp / kd; the two legs' spread is for the per-joint gain DR to
    cover), so the model stays mirror-symmetric. Unset: the bench model (all 1, no dead band)."""
    src = os.environ.get("MICRODUCK_SERVO_FIT", "")
    if not src:
        return None
    import json
    # fit_dyn.json: kp fixed per class by standing sag (fit_static.json: the dynamic data alone could not tell kp from kd),
    # kd / backlash / delay refitted on chirp + steps
    path = Path(__file__).resolve().parents[3] / "analysis/sysid_rx28/installed/2026-11-10/fit_dyn.json" if src == "1" else Path(src)
    rows = {r["joint"]: r for r in json.loads(path.read_text()) if r["slope"] == 32 and r["margin"] == 2}
    kp, kd, bl, spread = {}, {}, {}, {}
    for n, r in rows.items():
        cls = n.replace("left_", "").replace("right_", "")
        pair = [rows[x] for x in (f"left_{cls}", f"right_{cls}") if x in rows] if cls != n else [r]
        kp[n] = float(np.exp(np.mean([np.log(p["kp_x"]) for p in pair])))
        kd[n] = float(np.exp(np.mean([np.log(p["kd_x"]) for p in pair])))
        bl[n] = float(np.mean([p["backlash_x"] for p in pair]))
        if len(pair) == 2:
            spread[cls] = (pair[0]["kp_x"], pair[1]["kp_x"], pair[0]["kd_x"], pair[1]["kd_x"])
    return {"kp": kp, "kd": kd, "bl": bl, "spread": spread, "margin": np.radians(2 * 0.2933), "path": str(path)}


SERVO_FIT = _servo_fit()
# MICRODUCK_SUPPLY_V (V), 2026-11-10: the servo rail is a 12 V buck now. The RX-28 constants were fitted on the bench at
# 15.2 V: stall torque x V / 15.2, no-load speed x (0.5 + 0.5 V / 15.2) (speed sags less than torque, replay_logs
# 2026-11-05). kp is not scaled here: the installed-servo fit (SERVO_FIT) was measured at 12 V.
SUPPLY_V = float(os.environ.get("MICRODUCK_SUPPLY_V", "0"))
STALL_X = SUPPLY_V / 15.2 if SUPPLY_V else 1.0
V0_X = 0.5 + 0.5 * SUPPLY_V / 15.2 if SUPPLY_V else 1.0
KP_V = np.array([SERVO_FIT["kp"].get(n, 1.0) for n in JOINT_ORDER]) if SERVO_FIT else np.ones(len(JOINT_ORDER))
KD_V = np.array([SERVO_FIT["kd"].get(n, 1.0) for n in JOINT_ORDER]) if SERVO_FIT else np.ones(len(JOINT_ORDER))
DEADBAND = SERVO_FIT["margin"] if SERVO_FIT else 0.0
# MICRODUCK_COM_X (m, default 0.008), 2026-11-10: the trunk's COM this far forward of the CAD. After the accelerometer
# calibration + "Level flat" the real robot holds its stance 5.8 deg nose down (5.5-6.1 over 3 setdowns), the sim 1.5;
# a hold-pose sweep gives 5.7 at kp x0.55 (the 12 V replay fit) with COM +8 mm (the walk-log replay fit, 2026-10-29).
# Lumps the head / backlash sag the CAD misses. 0 = the CAD.
COM_X = float(os.environ.get("MICRODUCK_COM_X", "0.015" if os.environ.get("MICRODUCK_SERVO_FIT") else "0.008"))
# (with MICRODUCK_SERVO_FIT the default is 15 mm: with the installed-servo stiffness the stance sag per joint and the hip
# pitch flexing match at COM +15 mm (fit_static.json); the 8 mm was fitted with the softer kp x0.55 replay guess)
BACKLASH_DEG = {n: 2.5 for n in JOINT_ORDER} | {"neck_pitch": 5.0, "head_roll": 4.0}
# MICRODUCK_BL_NO_YAW=1: no hip-yaw play (diagnostic: does hip-yaw backlash cost turning?)
if os.environ.get("MICRODUCK_BL_NO_YAW") == "1":
    BACKLASH_DEG = {n: v for n, v in BACKLASH_DEG.items() if not n.endswith("hip_yaw")}
# grease / gear-mesh drag inside the gap: frictionless hinges rattle standing still and walking md_walk_small swings the
# neck 1.5 rad; with these it stands still and swings 0.7 rad / trunk 12 deg at 0.2 m/s, as the robot (scratchpad
# bl_jitter.py sweep, 2026-10-28)
BACKLASH_DAMPING, BACKLASH_FRICTION = 0.005, 0.01


def _add_backlash(root):
    """Each servo joint's body B becomes B_servo (the servo joint and a tiny inertial) with a child named B carrying the
    passive hinge (same axis, +-play/2, light damping / friction) and everything else (inertial, geoms, sites, child
    bodies), so every reference to B by name (COM randomization, excludes, visuals) still means the moving link."""
    for body in list(root.iter("body")):
        j = body.find("joint")
        if j is None or j.get("name") not in BACKLASH_DEG:
            continue
        half = BACKLASH_DEG[j.get("name")] / 2
        out = ET.Element("body", name=body.get("name"))
        body.set("name", body.get("name") + "_servo")
        hinge = ET.SubElement(out, "joint", name=f"passive_{j.get('name')}_backlash", type="hinge", axis=j.get("axis"),
                              limited="true", range=f"{-half} {half}", damping=str(BACKLASH_DAMPING),
                              armature="1e-5", frictionloss=str(BACKLASH_FRICTION), stiffness="0")
        if j.get("pos"):
            hinge.set("pos", j.get("pos"))
        for el in [e for e in body if e is not j]:
            body.remove(el); out.append(el)
        ET.SubElement(body, "inertial", pos="0 0 0", mass="1e-4", diaginertia="1e-9 1e-9 1e-9")
        body.append(out)


@lru_cache(maxsize=None)
def _xml() -> str:
    """xl_duck_rx.xml with MicroDuck's body names, joint order and no mouth joint."""
    tree = ET.parse(XML_RX)
    root = tree.getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((XML_RX.parent / compiler.get("meshdir")).resolve()))
    for tag in ("actuator", "keyframe"):                 # mjlab adds its own actuators; keys hold the mouth dof
        for el in root.findall(tag):
            root.remove(el)
    trunk = root.find("worldbody").find("body[@name='trunk']")
    children = [b for b in trunk.findall("body")]
    right = next(b for b in children if b.get("name") == "right_hip_yaw")
    neck = next(b for b in children if b.get("name") == "neck_pitch")
    trunk.remove(right)
    trunk.insert(list(trunk).index(neck) + 1, right)
    for parent in root.iter():
        for j in list(parent.findall("joint")):
            if j.get("name") == "mouth":
                if MOUTH:   # a joint outside the policy (passive_: no obs / action), driven by its own servo
                    j.set("name", "passive_mouth"); j.set("range", f"{MOUTH_RANGE_DEG[0]} {MOUTH_RANGE_DEG[1]}")
                else:
                    parent.remove(j)
            elif j.get("name") in GOAL_RANGE:            # MJCF range = servo goal limit; the physics gets the stops
                lo, hi = HARD_STOP_DEG.get(j.get("name"), (None, None))
                if lo is None and hi is None:
                    j.set("limited", "false")
                    del j.attrib["range"]
                else:
                    j.set("range", f"{-180 if lo is None else lo} {180 if hi is None else hi}")
    if BACKLASH:
        _add_backlash(root)
    names = {**BODY_NAMES, "mouth": "jaw"}
    for el in root.iter():                               # bodies, and every reference to one (sensors, excludes)
        attrs = ("name",) if el.tag == "body" else ("body", "objname", "body1", "body2")
        for a in attrs:
            if el.get(a) in names:
                el.set(a, names[el.get(a)])
    for el in root.iter():
        if el.tag in ("freejoint", "joint") and el.get("name") == "root":
            el.set("name", "trunk_base_freejoint")
        if el.tag == "geom" and el.get("name") in rx.FOOT_GEOMS:
            el.set("name", el.get("name") + "_collision")
    return ET.tostring(root, encoding="unicode")


def _part(name: str) -> str:
    return name.removeprefix("box_").removeprefix("brk_").partition("~")[0]


def _part_points(spec: mujoco.MjSpec) -> dict[tuple[str, str, bool], "np.ndarray"]:
    """Body-frame points of every clearance part, all its convex pieces together (horn discs left out), keyed
    (body, part, is RX-28 housing): housings are the box_*~0 meshes, brackets / shells the brk_* pieces. The vertices
    plus points every 2 mm along the mesh edges, so a slab of the part (collision_prims.fit_slabs) has points out to
    where its cut planes meet the edges."""
    import numpy as np
    m = spec.compile()
    pts: dict[tuple[str, str], list] = {}
    for g in range(m.ngeom):
        name = m.geom(g).name
        if not name.startswith(("box_", "brk_")) or (name.startswith("box_") and not name.endswith("~0")):
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            key = (m.body(m.geom_bodyid[g]).name, _part(name), name.startswith("box_"))
            pts.setdefault(key, []).append(_mesh_edge_points(m, g))
    return {k: np.vstack(v) for k, v in pts.items()}


def _mesh_edge_points(m: mujoco.MjModel, g: int, step: float = 0.002) -> np.ndarray:
    """A mesh geom's vertices and points about step apart along its face edges, body frame."""
    v = _mesh_verts(m, g)
    i = m.geom_dataid[g]
    f = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]
    e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0)
    a, b = v[e[:, 0]], v[e[:, 1]]
    n = np.ceil(np.linalg.norm(b - a, axis=1) / step).astype(int)
    keep = n > 1
    t = [np.arange(1, k) / k for k in n[keep]]
    mid = np.concatenate([a_ + np.outer(t_, b_ - a_) for a_, b_, t_ in zip(a[keep], b[keep], t)]) if keep.any() \
        else np.zeros((0, 3))
    return np.vstack([v, mid])


def _mesh_verts(m: mujoco.MjModel, g: int) -> np.ndarray:
    """A mesh geom's vertices in its body frame."""
    i = m.geom_dataid[g]
    return m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]] @ _rot(m.geom_quat[g]).T + m.geom_pos[g]


def _spec(family: str) -> mujoco.MjSpec:
    """family: walk | groundcontact | allcollisions. Each clearance part collides as boxes / cylinders
    (collision_prims.primitives_for) or, HULL_PARTS, as its convex hull; the feet as their mesh; INSIDE_HULLS parts not
    at all. Contact bits: self-colliding parts contype 3 / conaffinity 2
    (meet the floor 1/1 and each other), floor-only parts 1/0, walk's self-collision-only parts 2/2; feet 1/1 in walk,
    3/2 elsewhere like the self-colliding parts (so floor-only parts pass through them, the feet still meet each other)."""
    spec = mujoco.MjSpec.from_string(_xml())
    if COM_X:
        spec.body("trunk_base").ipos[0] += COM_X
    if SERVO_FIT:   # the fitted backlash per joint (0 on hips / knees / neck: the servo takes up its gear play)
        for nm, x in SERVO_FIT["bl"].items():
            j = next((j for j in spec.joints if j.name == f"passive_{nm}_backlash"), None)
            if j is not None:
                j.range = [r * max(x, 1e-3) for r in j.range]
    parts = _part_points(spec)
    missing = set(SELF_COLLISION_ONLY_WALK + SELF_COLLISION_ONLY_ALL + GROUNDCONTACT_PARTS) - {p for _, p, _ in parts}
    if missing:
        raise ValueError(f"collision parts not in the model (renamed in CAD?): {sorted(missing)}")
    m = spec.compile()
    horns = {_part(n): ("cylinder", tuple(m.geom(n).size[:2]), tuple(m.geom(n).pos), tuple(m.geom(n).quat))
             for n in (m.geom(g).name for g in range(m.ngeom)) if n.startswith("box_") and n.endswith("~1")}
    for foot in rx.FOOT_GEOMS:
        # the soles stay their mesh (hull): as boxes (f985a32) the stand net got up from its side at the lowest derate
        # 2/10, from the back at kp x0.5 6/10; as meshes 10/10, 10/10 (check_prims.getup, Task 3 fix 1)
        g = spec.geom(f"{foot}_collision")
        if family != "walk":
            g.contype, g.conaffinity = BODY_CONTYPE, 2
    for g in list(spec.geoms):
        if g.name.startswith(("box_", "brk_")):
            spec.delete(g)                                 # replaced by primitives below
    by_part = {part: verts for (_, part, _), verts in parts.items()}
    items = [(body, part, housing, [("mesh", (), (0, 0, 0), (1, 0, 0, 0))] if part in HULL_PARTS else
              primitives_for(part, verts, housing, horns.get(part), by_part.get(MIRRORED.get(part))))
             for (body, part, housing), verts in sorted(parts.items())]
    items.append(("trunk_base", "battery", False, PRIMITIVES["battery"]))   # not a clearance part: the cells
    servo_k: dict[str, int] = {}
    for body, part, servo_housing, prims in items:
        if part in rx.FOOT_GEOMS:                          # clearance copy of the foot plate: the sole already collides
            continue
        if family == "walk" and part not in SELF_COLLISION_ONLY_WALK:
            continue
        if part in INSIDE_HULLS:                           # inside a hull part: no geometry in any family
            continue
        for i, (kind, size, pos, quat) in enumerate(prims):
            if kind == "mesh":                             # HULL_PARTS: the part's convex hull
                mesh = spec.add_mesh(name=f"hull_{part}", uservert=_corners(by_part[part]).flatten().tolist(),
                                     maxhullvert=MAX_HULL_VERT)
                g = spec.body(body).add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, group=3,
                                             density=0, mass=0)
            else:
                if family == "allcollisions" and servo_housing and body == "yaw2roll" and HIP_MARGIN > 0:
                    size = tuple(x + HIP_MARGIN for x in size)   # grown hull (mujoco_warp rejects geom margins)
                g = spec.body(body).add_geom(type=getattr(mujoco.mjtGeom, f"mjGEOM_{kind.upper()}"), size=size,
                                             pos=pos, quat=quat, group=3, density=0, mass=0)
            if family == "walk" or part in SELF_COLLISION_ONLY_ALL:
                g.contype = g.conaffinity = 2              # unnamed, as theirs: mjlab leaves self-collision-only on
            elif family == "groundcontact" and part not in GROUNDCONTACT_PARTS:
                g.contype, g.conaffinity = 1, 0
                g.name = f"{part}{'' if i == 0 else f'_{i}'}{FLOOR_ONLY_SUFFIX}"
            else:
                g.contype, g.conaffinity = BODY_CONTYPE, 2
                if family == "allcollisions" and servo_housing:
                    k = servo_k[body] = servo_k.get(body, -1) + 1
                    g.name = f"{body}_{k}{SERVO_GEOM_SUFFIX}"
                else:
                    g.name = f"{part}{'' if i == 0 else f'_{i}'}_collision"
    _exclude_resting_overlaps(spec)
    return spec


def _exclude_resting_overlaps(spec: mujoco.MjSpec) -> None:
    m = spec.compile()
    d = mujoco.MjData(m)
    pairs = set()
    home = m.qpos0.copy()
    for name, q in rx.HOME_JOINTS_RX.items():
        if name != "mouth":
            home[m.jnt_qposadr[m.joint(name).id]] = q
    for qpos in (m.qpos0, home):                         # CAD pose (all joints 0), then home
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 and b2 and b1 != b2:
                pairs.add(tuple(sorted((m.body(b1).name, m.body(b2).name))))
    for b1, b2 in sorted(pairs):
        spec.add_exclude(bodyname1=b1, bodyname2=b2)


def sim_model(family: str, timestep: float = 0.005) -> mujoco.MjModel:
    """Plain-MuJoCo model of a family on a floor, contacts as mjlab sets them from FULL_COLLISION (feet condim 3,
    priority 1, sliding friction 1.0; other *_collision geoms condim 3, friction 0.8). For calibrate / view / play; no
    actuators: drive joints with qfrc_applied (the RX-28 model, see play.py)."""
    m = sim_spec(family).compile()
    m.opt.timestep = timestep
    return m


def sim_spec(family: str) -> mujoco.MjSpec:
    """sim_model's spec, uncompiled (export_web strips the visual meshes from it)."""
    spec = {"walk": get_walk_spec, "groundcontact": get_standup_spec, "allcollisions": get_allcollisions_spec,
            "skate": get_skate_spec}[family]()
    for g in spec.geoms:
        if g.name.endswith("_collision"):
            foot = g.name.startswith(("left_foot", "right_foot")) or g.name.endswith("wheel_collision")
            g.condim, g.priority, g.friction[0] = (3, 1, 1.0) if foot else (3, 0, 0.8)
    spec.add_texture(name="checker", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.55, 0.57, 0.62], rgb2=[0.25, 0.27, 0.31], width=256, height=256)
    spec.add_material(name="checker", texrepeat=[5, 5], texuniform=True, textures=["", "checker"])   # 10 cm squares
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1,
                            material="checker")
    spec.worldbody.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1], diffuse=[0.9, 0.9, 0.9])
    return spec


def get_walk_spec() -> mujoco.MjSpec:
    return _spec("walk")


def get_standup_spec() -> mujoco.MjSpec:
    return _spec("groundcontact")


def get_allcollisions_spec() -> mujoco.MjSpec:
    return _spec("allcollisions")


# Skate soles (cad/build_skate_rx.py, cad/skate_rx.json): a drop-in for the TPU pad, two inline 688-bearing wheels per
# foot. The robot stands SKATE_DZ higher. Wheel joints are named as MicroDuck's rollers (passive_LFwheel ...) so their
# roller rewards find them. The sole/frame collides as the json's collision_boxes (named <side>_foot*_collision, so the
# foot's contact settings apply): slab, flare, narrow frame; ~58 deg of roll (v3) on the wheel line before the slab touches.
SKATE = __import__("json").load(open(XML_RX.parents[1] / "cad" / "skate_rx.json"))
SKATE_DZ = SKATE["ground_offset"]
SKATE_WHEEL_MASS = SKATE["mass_kg"]["wheel_rotating_each"]   # hub + tire + part of the 688
SKATE_SWIZZLE_HZ = 1.2   # the skate policy's swizzle clock (obs 61-62); firmware: ticks since the skate policy started
SKATE_FIXED_MASS = SKATE["mass_kg"]["added_per_foot_est"] - 2 * SKATE_WHEEL_MASS   # sole + bolts minus the old pad
# Not FULL_COLLISION: the skate family's only *_collision geoms are the soles (slab / flare / frame) and the wheels, all
# as FULL_COLLISION's feet (condim 3, priority 1, friction 1.0) with contype / conaffinity 1/1; the catch-all entries match
# nothing and every other geom is disabled (the skate net trained on this; not changed)
SKATE_COLLISION = CollisionCfg(geom_names_expr=[".*_collision"],
                          condim={r"^(left|right)_foot.*_collision$": 3, r"^[LR][FR]wheel_collision$": 3, ".*_collision": 1},
                          priority={r"^(left|right)_foot.*_collision$": 1, r"^[LR][FR]wheel_collision$": 1},
                          friction={r"^(left|right)_foot.*_collision$": (1.0,), r"^[LR][FR]wheel_collision$": (1.0,)})


def _add_skates(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    r, half_w = SKATE["wheel_radius"], SKATE["tire_width_contact"] / 2
    for side, body_name in (("L", "ankle_left"), ("R", "ankle_right")):
        foot = spec.body(body_name)
        site = next(s for s in foot.sites if s.name.endswith("_foot"))
        foot.mass += SKATE_FIXED_MASS     # ponytail: CoM / inertia of the foot left as the pad's
        pad = spec.geom(site.name + "_collision")
        contype, conaffinity = pad.contype, pad.conaffinity
        spec.delete(pad)
        sole = SKATE[site.name]
        for i, box in enumerate(sole["collision_boxes"]):   # the frame box spans the wheel slots: parent-child, filtered
            foot.add_geom(name=site.name + ("" if i == 0 else f"_{box['name']}") + "_collision",
                          type=mujoco.mjtGeom.mjGEOM_BOX, pos=(np.array(site.pos) + box["center"]).tolist(),
                          size=box["half_size"], contype=contype, conaffinity=conaffinity, density=0, mass=0, group=3)
        for w in sole["wheels"]:
            name = f"{side}{w['name'][0].upper()}wheel"
            b = foot.add_body(name=name, pos=(np.array(site.pos) + w["center"]).tolist(), mass=SKATE_WHEEL_MASS,
                              inertia=[SKATE_WHEEL_MASS * r * r / 4, SKATE_WHEEL_MASS * r * r / 2, SKATE_WHEEL_MASS * r * r / 4])
            b.add_joint(name=f"passive_{name}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=1e-5,
                        armature=0, frictionloss=0)   # not the servo defaults
            b.add_geom(name=f"{name}_collision", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, half_w, 0],
                       quat=[0.7071068, -0.7071068, 0, 0], contype=1, conaffinity=1, density=0, mass=0,
                       solref=[0.01, 1],   # stiffest at dt 5 ms: default 0.02 sank 2.2 mm, the fairing dragged
                       rgba=[0.15, 0.15, 0.15, 1])
    return spec


def get_skate_spec() -> mujoco.MjSpec:
    return _add_skates(_spec("walk"))


HOME_FRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.0),   # MicroDuck spawns with reset_base z (0.12, 0.13) on a zero init pos; see md tasks
    joint_pos={f"^{k}$": v for k, v in rx.HOME_JOINTS_RX.items() if k != "mouth"},
    joint_vel={".*": 0.0},
)
HOME_Z = rx.HOME_Z_RX

# MicroDuck's, plus friction on body contacts (theirs condim 1: bodies slid on the floor like ice) and the contact bits
# _spec sets (mjlab overwrites them from here). Dicts resolve first match wins (mjlab.utils.string.resolve_expr), so the
# floor-only and feet patterns come before the catch-all.
_FEET = r"^(left|right)_foot_collision$"
FULL_COLLISION = CollisionCfg(
    geom_names_expr=[".*_collision"],
    condim={r"^(left|right)_foot.*_collision$": 3, ".*_collision": 3},
    priority={_FEET: 1},
    friction={_FEET: (1.0,), ".*_collision": (0.8,)},
    contype={f".*{FLOOR_ONLY_SUFFIX}$": 1, _FEET: 1, ".*_collision": BODY_CONTYPE},
    conaffinity={f".*{FLOOR_ONLY_SUFFIX}$": 0, _FEET: 1, ".*_collision": 2},
)
# groundcontact / allcollisions: feet 3/2 like the self-colliding parts, so the floor-only parts (1/0) pass through them
BODY_COLLISION = replace(FULL_COLLISION, contype={**FULL_COLLISION.contype, _FEET: BODY_CONTYPE},
                         conaffinity={**FULL_COLLISION.conaffinity, _FEET: 2})

@dataclass(kw_only=True)
class ServoDcMotorActuatorCfg(DcMotorActuatorCfg):
    def build(self, entity, target_ids, target_names):
        return ServoDcMotorActuator(self, entity, target_ids, target_names)


class ServoDcMotorActuator(DcMotorActuator):
    """DC-motor PD with the goal position clamped to the joint's range first, as the RX-28 firmware clamps the goal to
    its CW/CCW angle-limit registers (GOAL_RANGE = the MJCF joint ranges of sim/xl_duck_rx.xml). Without it the policy learned to command hip roll to
    +237 deg and hold the leg at the end stop at full stall torque (rx_md_walk model_2750: hip roll stalled 97 % of
    the time), which the real servo can't do: past its limit it just holds the limit."""

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        ids = [next(j for j in range(mj_model.njnt) if mj_model.joint(j).name.split("/")[-1] == n) for n in self._target_names]
        rng = torch.tensor([GOAL_RANGE[n] for n in self._target_names], dtype=torch.float32, device=device)
        self._goal_lo, self._goal_hi = rng[:, 0], rng[:, 1]
        if SERVO_FIT:   # fitted per-joint gains (the gain DR scales from these defaults)
            kpx = torch.tensor([SERVO_FIT["kp"].get(n.split("/")[-1], 1.0) for n in self._target_names], device=device)
            kdx = torch.tensor([SERVO_FIT["kd"].get(n.split("/")[-1], 1.0) for n in self._target_names], device=device)
            self.stiffness *= kpx; self.damping *= kdx
            self.default_stiffness = self.stiffness.clone(); self.default_damping = self.damping.clone()
        self._default_saturation = self.saturation_effort.clone()
        self._default_force_limit = self.force_limit.clone()
        self._default_velocity_limit = self.velocity_limit_motor.clone()

    def set_stall_scale(self, env_ids, scale):
        """Scale the whole torque-speed curve (stall and saturation) per env and joint, from the defaults (no
        accumulation): servo-to-servo stall spread for domain randomization (mdp.randomize_servo_stall)."""
        self.saturation_effort[env_ids] = self._default_saturation[env_ids] * scale
        self.force_limit[env_ids] = self._default_force_limit[env_ids] * scale
        self.velocity_limit_motor[env_ids] = self._default_velocity_limit[env_ids]
        self._vel_at_effort_lim[env_ids] = self.velocity_limit_motor[env_ids] * (
            1 + self.force_limit[env_ids] / self.saturation_effort[env_ids])

    def set_voltage_scale(self, env_ids, v: torch.Tensor) -> None:
        """One supply-voltage factor v per env (shape (len(env_ids),)) on top of the gains and stall already set this
        reset: kp, stall and saturation x v, no-load speed x (0.5 + 0.5 v) from its default (mdp.randomize_servo_voltage;
        speed sags less than torque in the robot logs, replay_logs 2026-11-05)."""
        v = v[:, None]
        self.stiffness[env_ids] *= v
        self.saturation_effort[env_ids] *= v
        self.force_limit[env_ids] *= v
        self.velocity_limit_motor[env_ids] = self._default_velocity_limit[env_ids] * (0.5 + 0.5 * v)
        self._vel_at_effort_lim[env_ids] = self.velocity_limit_motor[env_ids] * (
            1 + self.force_limit[env_ids] / self.saturation_effort[env_ids])

    def get_command(self, data):
        """The RX-28 reads its pot on the output shaft: servo joint + backlash hinge, when the model has one."""
        cmd = super().get_command(data)
        if not hasattr(self, "_bl_ids"):
            names = self.entity.joint_names
            self._bl_ids = [names.index(f"passive_{n}_backlash") if f"passive_{n}_backlash" in names else None
                            for n in self._target_names]
            self._bl_has = [i for i, b in enumerate(self._bl_ids) if b is not None]
            self._bl_ids = [b for b in self._bl_ids if b is not None]
        if not self._bl_ids:
            return cmd
        pos, vel = cmd.pos.clone(), cmd.vel.clone()
        pos[:, self._bl_has] += data.joint_pos[:, self._bl_ids]
        vel[:, self._bl_has] += data.joint_vel[:, self._bl_ids]
        return replace(cmd, pos=pos, vel=vel)

    def compute(self, cmd):
        tgt = torch.clamp(cmd.position_target, self._goal_lo, self._goal_hi)
        if SERVO_FIT:   # the RX-28 dead band: inside it the servo does not drive
            tgt = torch.where((tgt - cmd.pos).abs() <= SERVO_FIT["margin"], cmd.pos, tgt)
        return super().compute(replace(cmd, position_target=tgt))

    def _clip_effort(self, effort):
        if not hasattr(self, "_cap_mask"):
            self._cap_mask = torch.tensor([n.split("/")[-1] not in HEAD for n in self._target_names], device=effort.device)
        return speed_governor(super()._clip_effort(effort), self._joint_vel_clipped, self.saturation_effort,
                              self._cap_mask)


# Ours: RX-28 sysID (xl_duck_rl/robot.py) in MicroDuck's actuator slot, goal clamped to the joint range; their regex.
actuators = ServoDcMotorActuatorCfg(
    target_names_expr=(r"^(?!passive_).*",), stiffness=rx.RX_KP, damping=rx.RX_KD, effort_limit=rx.RX_STALL * STALL_X,
    armature=rx.RX_ARMATURE, frictionloss=rx.RX_FRICTION, viscous_damping=rx.RX_VISCOUS,
    delay_min_lag=(DELAY_RANGE or rx.DELAY)[0], delay_max_lag=(DELAY_RANGE or rx.DELAY)[1], saturation_effort=rx.RX_STALL * STALL_X, velocity_limit=rx.RX_V0 * V0_X)


# --- MicroDuck's robot-physical constants mapped onto ours ---------------------------------------------------------
# Their tasks hold trunk heights, forces and torques measured on their robot. Every such literal in our copy of their
# code is wrapped in one of these, its MicroDuck value kept visible: z(0.09), dz(0.04), force(15.0), torque(0.4).
# Ours come from calibrate.py (calibration.json); theirs from their cfgs and model.
MD_STAND_Z, MD_SIT_Z = 0.115, 0.060   # standup cfg STAND_Z / SIT_Z (trunk z standing at HOME / sitting)
MD_MASS = 0.737                       # kg, robot_walk.xml
MD_STALL = 0.96                       # N*m, chosen_actuator forcerange (XL330 under BAM)
_CAL = __import__("json").load(open(Path(__file__).with_name("calibration.json")))
STAND_Z, SIT_Z = _CAL["stand_z"], _CAL["sit_z"]
SIT_JOINTS = _CAL["sit_joints"]       # stable folded-leg sit at 52 % of stand height, as theirs
MASS = float(mujoco.MjModel.from_xml_path(str(XML_RX)).body_subtreemass[1])
# The sit on the battery cradle (2026-10-31, picked with the user from settled-pose renders): hips flexed 140 deg, rolled
# out 20 / toed out 15, knees bent 100 the reverse way, soles facing forward on their heel edges, neck forward 25 with the
# head pitched back to level. Rests on the cradle + both heel edges, trunk 20 deg back, 16 % stall. SIT_CRADLE_Z: trunk z.
SIT_CRADLE_JOINTS = {"left_hip_yaw": -0.2618, "left_hip_roll": 0.3491, "left_hip_pitch": 2.4435, "left_knee": -1.7453,
                     "left_ankle": 0.5236, "neck_pitch": 0.4363, "head_pitch": -0.0873, "head_yaw": 0.0, "head_roll": 0.0,
                     "right_hip_yaw": 0.2618, "right_hip_roll": -0.3491, "right_hip_pitch": -2.4435, "right_knee": 1.7453,
                     "right_ankle": -0.5236}
SIT_CRADLE_Z = 0.051
# Way into it: squat first (hips 120, knees 90 the normal way, ankles -75; rest as the sit), then the sit, 1 s each. A
# straight joint-space glide or ramp folds forward onto the face; through the squat it lands 8/8 open loop, nominal,
# kp 0.6 / stall 0.65 and head x1.6.
SIT_SQUAT_JOINTS = {**SIT_CRADLE_JOINTS, "left_hip_pitch": 2.0944, "left_knee": 1.5708, "left_ankle": -1.309,
                    "right_hip_pitch": -2.0944, "right_knee": -1.5708, "right_ankle": 1.309}

_SPAN = (STAND_Z - SIT_Z) / (MD_STAND_Z - MD_SIT_Z)


def z(z_md: float) -> float:
    """Absolute trunk height: their sit..stand span mapped linearly onto ours."""
    return SIT_Z + (z_md - MD_SIT_Z) * _SPAN


def dz(dz_md: float) -> float:
    """Height difference (command ranges, offsets): scaled by the span ratio."""
    return dz_md * _SPAN


mouth_actuator = BuiltinPositionActuatorCfg(target_names_expr=("passive_mouth",), stiffness=rx.RX_KP, damping=rx.RX_KD,
                                            effort_limit=rx.RX_STALL * STALL_X * MOUTH_TQ)


def force(f_md: float) -> float:
    """Contact-force threshold: scaled by body weight (theirs are set against it, e.g. head 15 N ~ 2x weight)."""
    return f_md * MASS / MD_MASS


def torque(t_md: float) -> float:
    """Servo torque threshold: scaled by stall torque (RX-28 sysID vs XL330)."""
    return t_md * rx.RX_STALL / MD_STALL


def _cfg(spec_fn, collision=FULL_COLLISION):
    return EntityCfg(spec_fn=spec_fn, init_state=HOME_FRAME, collisions=(collision,),
                     articulation=EntityArticulationInfoCfg(actuators=(actuators,) + ((mouth_actuator,) if MOUTH else ()),
                                                                           soft_joint_pos_limit_factor=0.9))


MICRODUCK_WALK_ROBOT_CFG = _cfg(get_walk_spec)
MICRODUCK_ALLCOLLISIONS_ROBOT_CFG = _cfg(get_allcollisions_spec, BODY_COLLISION)
MICRODUCK_SKATE_ROBOT_CFG = _cfg(get_skate_spec, SKATE_COLLISION)
