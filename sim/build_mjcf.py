"""cad/robot_layout.json -> MuJoCo model + fitted standing pose.

    .venv/bin/python sim/build_mjcf.py            # writes sim/xl_duck.xml, sim/scene.xml, sim/stance.png
    .venv/bin/python sim/build_mjcf.py --layout cad/robot_layout_rx.json --name xl_duck_rx   # RX-28 version
                                                  # -> sim/xl_duck_rx.xml, sim/scene_xl_duck_rx.xml, ...
    .venv/bin/python sim/view.py                  # interactive viewer, standing in the fitted pose

Iterate: change knobs in cad/build_layout.py (link lengths, servo placement) and re-run it in
FreeCAD (it re-exports cad/robot_layout.json), and/or change the mass / stance knobs below.

Model conventions: every link is named after the joint that drives it ("trunk" is the root).
All body frames are world-aligned in the CAD zero pose (straight legs), so joint axes and
geometry come straight from the layout. Inertia is explicit per body (servo boxes + rough
brackets + extras); meshes are visual only. Only the feet collide.
"""
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "sim"
G = 9.81

# --- rough masses (calibration knobs: weigh the real parts and update) --------------
BRACKET_BASE_G = 8.0     # g per link: horn adapters, screws, inserts
BRACKET_G_PER_MM = 0.20  # g per mm of link (joint-to-joint): ~2 PLA plates 3x20 mm
TRUNK_EXTRA_G = 105.0    # trunk shell 75 + wiring 30, centred in the trunk
# backpack behind the trunk: name -> (g, size m (thick x, wide y, tall z), centre height vs trunk centre)
BACKPACK = {
    "battery": (90.0, (0.025, 0.070, 0.035), -0.005),  # 3S 1000 mAh LiPo
    "compute": (45.0, (0.018, 0.065, 0.032), 0.035),   # Pi Zero 2W, servo bus adapter, buck, IMU
}
BACKPACK_GAP = 0.003  # m, trunk back face -> backpack
HEAD_SHELL_G = 90.0      # head shell + camera, centred HEAD_SHELL_OFFSET from the head-roll servo
HEAD_SHELL_OFFSET = (0.015, 0.0, 0.0)  # m
HEAD_SHELL_SIZE = (0.12, 0.10, 0.07)   # m
FOOT_EXTRA_G = 0.0       # foot bracket is its own printed part now
PLA_G_PER_MM3 = 1.24e-3
BRACKET_FILL = 0.8       # printed bracket plates: mostly walls (layout-supplied brackets only)
FOOT_FILL = 1.0          # TPU sole pad, solid (~PLA density)

# --- actuators: XL430/2XL430 W250 @ 11.1 V. Joint dynamics from ToddlerBot's 2XL430 sysID
# (hshi74/toddlerbot descriptions/sysID_2XL430/config_dynamics.json); same motor in the XL430.
STALL = {"XL430": 1.4, "2XL430": 1.4,  # N*m @ 11.1 V
         "RX28": 2.36}  # sysID, RX-28 fleet mean @ 15.2 V (analysis/sysid_rx28); see train/src/xl_duck_rl/robot.py
KP = {"XL430": 8.0, "2XL430": 8.0, "RX28": 15.7}   # N*m/rad, position actuator (XL rough; RX = stall / compliance width)
JOINT_DYN = dict(damping=0.12, armature=0.0042, frictionloss=0.292)
# RX-28 sysID: viscous b, reflected armature, Coulomb friction. Back-EMF damping lives in the actuator (mjlab DcMotor).
JOINT_DYN_TYPE = {"RX28": dict(damping=0.0227, armature=0.00297, frictionloss=0.127)}
RANGE_DEG = {  # by joint suffix; zero = CAD pose (straight legs). RX-28 travel is +-150 deg about its centre
    "hip_yaw": (-30, 30), "hip_roll": (-22, 22), "hip_pitch": (-90, 90), "knee": (-120, 120),
    "ankle": (-90, 90), "ankle_roll": (-20, 20),
    "neck_pitch": (-90, 60), "head_pitch": (-90, 90), "head_yaw": (-150, 150), "head_roll": (-25, 25),
    "mouth": (-40, 40),  # zero = closed (CAD); opens one way, sign set by the hinge axis
}
# RX layout: per-joint overrides of RANGE_DEG (left, right mirrored), from a self-collision map on the clearance
# geometry (train/safety_check.py): spreading the leg out or swinging it far back drives knee / thigh / shin into the
# side shell, rear shell and backpack. Hip roll out to +2 deg (10 past home) kept hip pitch free from -45 deg
# forward. 2026-10-31: roll out to 22 and hip flex to 145 (the RX-28 ends at 150) for the sit on the battery cradle
# (clearance geometry, single joint from stance: roll free to 26, flex to 173); rolled out, swinging back can reach
# the shell: training's self-collision covers it. Knee / ankle / hip-yaw combinations can still collide (the leg nests too closely for per-joint limits);
# training's self-collision and the controller's SelfCollisionFilter cover those.
# Hip yaw toe-out (left -, right +) stops at 15 deg: further out the hip-roll brackets of the two legs hit each other
# on the robot (eyeballed 2026-10-24; the clearance geometry only meets at ~30). Toe-in 25: at 30 the roll brackets
# touch in the clearance geometry (1.5 mm).
RANGE_DEG_RX = {"left_hip_yaw": (-15, 25), "right_hip_yaw": (-25, 15),
                "left_hip_roll": (-22, 22), "right_hip_roll": (-22, 22),
                # neck back: the pitch U-bracket meets the right body shell at -77 (clearance geometry, head at home;
                # any head pitch); -75 leaves 2 mm
                "neck_pitch": (-75, 60),
                "left_hip_pitch": (-45, 145), "right_hip_pitch": (-145, 45)}

# --- stance fit ------------------------------------------------------------------------
HIP_HEIGHT_RATIO = 0.90  # crouch: hip-pitch axis height / straight-leg height (knob)
TRUNK_PITCH_DEG = 0.0    # trunk lean in the stance (+ = nose down); None lets the fit choose it
NECK_STANCE_DEG = -20.0  # neck lean in the stance (+ = forward): MicroDuck leans its neck back 20 deg at home (head
                         # pitched +20 to keep the face level; their HOME_FRAME); None lets the fit choose (least torque)
KNEE_BEND = "backward"   # "forward" (gentle, human-like) | "backward" (MicroDuck-like fold) | None = cheaper one
HIP_ROLL_IN_DEG = 8.0      # stance legs rolled in (feet tilt onto the crowned soles): single-support hip-roll
                           # load 15% -> 5% of stall (stance sweep, 2026-10-16); 0 = upright legs
FEET_UNDER_HIP_ROLL = True  # roll the legs in (hip roll, ankle rolls back) so each foot sits under its hip-roll axis
MIN_CLEARANCE = 0.001    # m, servo/bracket boxes on different links, in the stance (bolted contacts excluded)
SIDES = ("left", "right")


def suffix(j):
    for s in SIDES:
        if j.startswith(s + "_"):
            return j[len(s) + 1:]
    return j


def box_inertia(m, size):
    x, y, z = size
    return m / 12 * np.diag([y * y + z * z, x * x + z * z, x * x + y * y])


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def combine(parts):
    """parts: [(mass, com(3), inertia about com in world frame (3x3))] -> mass, com, I."""
    M = sum(p[0] for p in parts)
    c = sum(p[0] * p[1] for p in parts) / M
    I = np.zeros((3, 3))
    for m, pc, Ip in parts:
        r = pc - c
        I += Ip + m * (r @ r * np.eye(3) - np.outer(r, r))
    return M, c, I


AXIS_QUAT = {"z": np.array([1.0, 0, 0, 0]),  # rotate local z onto x / y (cylinder axes)
             "x": np.array([np.sqrt(0.5), 0, np.sqrt(0.5), 0]),
             "y": np.array([np.sqrt(0.5), -np.sqrt(0.5), 0, 0])}


def joint_range(j, servo=None):
    """Joint range in degrees: RANGE_DEG by suffix, RANGE_DEG_RX overrides on RX-28 joints."""
    return RANGE_DEG_RX.get(j) if servo == "RX28" and j in RANGE_DEG_RX else RANGE_DEG[suffix(j)]


def build(L):
    J = L["joints"]
    mm = lambda v: np.asarray(v, float) / 1000.0  # noqa: E731
    origin = {j: mm(J[j]["pos"]) for j in J}
    hy = mm(J["left_hip_yaw"]["pos"])
    origin["trunk"] = np.array([hy[0], 0.0, hy[2]])
    children = {b: [j for j in J if J[j]["parent"] == b] for b in ["trunk", *J]}

    parts = {b: [] for b in children}
    geoms = {b: [] for b in children}
    # servos: solid boxes of their local bbox for inertia, meshes for looks
    for key, s in L["servos"].items():
        t = L["servo_types"][s["type"]]
        lo, hi = mm(t["bbox"][0]), mm(t["bbox"][1])
        R, p = quat_to_mat(s["quat_wxyz"]), mm(s["pos"])
        parts[s["link"]].append((t["mass"], p + R @ ((lo + hi) / 2), R @ box_inertia(t["mass"], hi - lo) @ R.T))
        rel = p - origin[s["link"]]
        if "check" in t:  # octagonal-prism body (mesh "chk_<type>") + horn discs, all non-colliding
            geoms[s["link"]].append(
                f'<geom name="box_{key}~0" class="checkbox" type="mesh" mesh="chk_{s["type"]}" '
                f'pos="{fmt(p - origin[s["link"]])}" quat="{fmt(s["quat_wxyz"])}"/>')
            for i, h in enumerate(t["check"]["horns"], 1):
                hq = np.zeros(4)  # servo frame * (local z -> horn axis)
                mujoco.mju_mulQuat(hq, np.asarray(s["quat_wxyz"], float), AXIS_QUAT[h["axis"]])
                geoms[s["link"]].append(
                    f'<geom name="box_{key}~{i}" class="checkbox" type="cylinder" '
                    f'size="{h["radius"] / 1000:.5g} {h["half"] / 1000:.5g}" '
                    f'pos="{fmt(p + R @ mm(h["center"]) - origin[s["link"]])}" quat="{fmt(hq)}"/>')
        else:  # older layouts: one bounding box per servo
            geoms[s["link"]].append(
                f'<geom name="box_{key}" class="checkbox" type="box" size="{fmt((hi - lo) / 2)}" '
                f'pos="{fmt(p + R @ ((lo + hi) / 2) - origin[s["link"]])}" quat="{fmt(s["quat_wxyz"])}"/>')
        geoms[s["link"]].append(
            f'<geom class="visual" type="mesh" mesh="{s["type"]}" pos="{fmt(rel)}" '
            f'quat="{fmt(s["quat_wxyz"])}" material="{s["type"]}"/>')
    # brackets: a rod from the link's joint to each child joint (rough mass, visual capsule)
    for b, kids in children.items():
        if "brackets" in L:  # the layout models its brackets: use those instead of rods
            break
        for k in kids:
            a, c = origin[b], origin[k]
            n = np.linalg.norm(c - a)
            if n < 1e-4:  # crossed axes: the link is just a cross bracket at the joint
                m = BRACKET_BASE_G / 1000
                parts[b].append((m, a, box_inertia(m, np.full(3, 0.03))))
                continue
            m = (BRACKET_BASE_G + BRACKET_G_PER_MM * n * 1000) / 1000
            u = (c - a) / n
            parts[b].append((m, (a + c) / 2, m * n * n / 12 * (np.eye(3) - np.outer(u, u))))
            geoms[b].append(f'<geom class="visual" type="capsule" size="0.004" '
                            f'fromto="{fmt(a - origin[b])} {fmt(c - origin[b])}" material="bracket"/>')
    # trunk electronics: box between the hip modules and the neck servo
    hip_top = max(servo_world_bbox(L, k)[1][2] for k in L["servos"] if "hip_yaw" in k)
    neck_bot = servo_world_bbox(L, "neck_pitch")[0][2]
    tc = np.array([origin["trunk"][0], 0.0, (hip_top + neck_bot) / 2])
    tsize = np.array([0.07, 0.10, max(neck_bot - hip_top, 0.02)])
    extra = L.get("trunk_extra_g", TRUNK_EXTRA_G) / 1000   # a layout with a real torso frame counts only wiring
    parts["trunk"].append((extra, tc, box_inertia(extra, tsize)))
    if "trunk_extra_g" not in L:   # a layout with a real torso frame: its wiring is mass only, no placeholder box
        geoms["trunk"].append(f'<geom class="visual" type="box" size="{fmt(tsize / 2)}" '
                              f'pos="{fmt(tc - origin["trunk"])}" material="shell"/>')
    for name, spec in L.get("backpack", BACKPACK).items():  # a layout may bring its own
        g, size, dz = spec[:3]
        size = np.array(size)
        # optional 4th field: absolute centre (m, e.g. the torso's battery tray); else behind the trunk box
        c = np.array(spec[3]) if len(spec) > 3 else tc + [-(tsize[0] / 2 + BACKPACK_GAP + size[0] / 2), 0, dz]
        parts["trunk"].append((g / 1000, c, box_inertia(g / 1000, size)))
        geoms["trunk"].append(f'<geom name="{name}" class="visual" type="box" size="{fmt(size / 2)}" '
                              f'pos="{fmt(c - origin["trunk"])}" material="{name}"/>')
    geoms["trunk"].append(f'<site name="imu" pos="{fmt(tc - origin["trunk"])}"/>')
    # head shell on the head-roll link (a placeholder box unless the layout models the head shell)
    if not any(br["name"].startswith("head_shell") for br in L.get("brackets", [])):
        lo, hi = servo_world_bbox(L, "head_roll")
        hc = (lo + hi) / 2 + np.array(HEAD_SHELL_OFFSET)
        parts["head_roll"].append((HEAD_SHELL_G / 1000, hc, box_inertia(HEAD_SHELL_G / 1000, HEAD_SHELL_SIZE)))
        geoms["head_roll"].append(f'<geom class="visual" type="box" size="{fmt(np.array(HEAD_SHELL_SIZE) / 2)}" '
                                  f'pos="{fmt(hc - origin["head_roll"])}" material="shell"/>')
    for br in L.get("brackets", []):  # layout brackets / shells: mass + a (non-colliding) check geom
        size, c, link = mm(br["size"]), mm(br["center"]), br["link"]
        if "check_meshes" in br:  # printed part: visual mesh + one check geom per convex piece
            m = br["volume_mm3"] * PLA_G_PER_MM3 * BRACKET_FILL / 1000
            geoms[link].append(f'<geom class="visual" type="mesh" mesh="brk_{br["name"]}" material="{br.get("material", "bracket")}" '
                               f'pos="{fmt(-origin[link])}"/>')
            for i in range(len(br["check_meshes"])):
                geoms[link].append(f'<geom name="brk_{br["name"]}~{i}" class="checkbox" type="mesh" '
                                   f'mesh="brk_{br["name"]}~{i}" pos="{fmt(-origin[link])}"/>')
        elif "mesh" in br:  # real shape: mesh in CAD coordinates, so the geom sits at -link origin
            m = br["volume_mm3"] * PLA_G_PER_MM3 * BRACKET_FILL / 1000
            geoms[link].append(f'<geom name="brk_{br["name"]}" class="bracketbox" type="mesh" '
                               f'mesh="brk_{br["name"]}" pos="{fmt(-origin[link])}"/>')
        else:
            m = np.prod(br["size"]) * PLA_G_PER_MM3 * BRACKET_FILL / 1000
            geoms[link].append(f'<geom name="brk_{br["name"]}" class="bracketbox" type="box" '
                               f'size="{fmt(size / 2)}" pos="{fmt(c - origin[link])}"/>')
        parts[link].append((m, c, box_inertia(m, size)))
    # feet: the only colliding geoms
    for s in SIDES:
        f = L["feet"][s]
        size, c = mm(f["size"]), mm(f["center"]) + np.array([0, 0, f["size"][2] / 2000])
        b = f"{s}_ankle_roll" if f"{s}_ankle_roll" in J else f"{s}_ankle"  # foot rides on the last leg joint
        if "mesh" in f:  # rounded sole: mesh, origin at the bottom centre
            m = (f["volume_mm3"] * PLA_G_PER_MM3 * FOOT_FILL + FOOT_EXTRA_G) / 1000
            geoms[b].append(f'<geom name="{s}_foot" class="foot" type="mesh" mesh="foot" '
                            f'pos="{fmt(mm(f["center"]) - origin[b])}"/>')
        else:
            m = (np.prod(f["size"]) * PLA_G_PER_MM3 + FOOT_EXTRA_G) / 1000
            geoms[b].append(f'<geom name="{s}_foot" class="foot" type="box" size="{fmt(size / 2)}" '
                            f'pos="{fmt(c - origin[b])}"/>')
        parts[b].append((m, c, box_inertia(m, size)))
        geoms[b].append(f'<site name="{s}_foot" pos="{fmt(c - origin[b] - [0, 0, size[2] / 2])}"/>')

    def body(b, indent):
        pad = "  " * indent
        if not parts[b]:    # nothing modelled on this link (e.g. the all-RX head's jaw while its shell is shelved)
            parts[b].append((0.005, origin[b], box_inertia(0.005, [0.01, 0.01, 0.01])))
        M, c, I = combine(parts[b])
        I += np.eye(3) * 1e-7
        rel = origin[b] - (origin[J[b]["parent"]] if b in J else 0)
        out = [f'{pad}<body name="{b}" pos="{fmt(rel)}">']
        if b == "trunk":
            out.append(f'{pad}  <freejoint name="root"/>')
        else:
            lo, hi = joint_range(b, servo_of.get(b))
            out.append(f'{pad}  <joint name="{b}" axis="{fmt(J[b]["axis"])}" range="{lo} {hi}"'
                       + "".join(f' {k}="{v}"' for k, v in JOINT_DYN_TYPE.get(servo_of.get(b), {}).items()) + '/>')
        out.append(f'{pad}  <inertial pos="{fmt(c - origin[b])}" mass="{M:.5f}" '
                   f'fullinertia="{I[0,0]:.4e} {I[1,1]:.4e} {I[2,2]:.4e} {I[0,1]:.4e} {I[0,2]:.4e} {I[1,2]:.4e}"/>')
        out += [pad + "  " + g for g in geoms[b]]
        for k in children[b]:
            out += body(k, indent + 1)
        out.append(f"{pad}</body>")
        return out

    servo_of = {}  # joint -> servo type driving it
    for key, s in L["servos"].items():
        for j in key.split("+"):
            servo_of[j] = s["type"]
    acts = [f'<position name="{j}" joint="{j}" kp="{KP[servo_of[j]]}" forcerange="-{STALL[servo_of[j]]} {STALL[servo_of[j]]}" '
            f'ctrlrange="{np.radians(joint_range(j, servo_of[j])[0]):.4f} {np.radians(joint_range(j, servo_of[j])[1]):.4f}"/>'
            for j in J]
    colors = {"XL430": "0.15 0.15 0.15 1", "2XL430": "0.2 0.35 0.8 1", "RX28": "0.24 0.24 0.27 1"}
    foot_mesh = next((f["mesh"] for f in L["feet"].values() if "mesh" in f), None)
    prisms = "".join(
        f'<mesh name="chk_{t}" vertex="'
        + " ".join(fmt(np.array([x, y, z]) / 1000) for z in v["check"]["prism"]["z"] for x, y in v["check"]["prism"]["poly"])
        + '"/>\n    ' for t, v in L["servo_types"].items() if "check" in v)
    prisms += "".join(f'<mesh name="brk_{br["name"]}" file="{Path(br["mesh"]).name}" scale="0.001 0.001 0.001"/>\n    '
                      for br in L.get("brackets", []) if "mesh" in br)
    prisms += "".join(f'<mesh name="brk_{br["name"]}~{i}" file="{Path(f).name}" scale="0.001 0.001 0.001"/>\n    '
                      for br in L.get("brackets", []) for i, f in enumerate(br.get("check_meshes", [])))
    meshes = prisms + (f'<mesh name="foot" file="{Path(foot_mesh).name}" scale="0.001 0.001 0.001"/>\n    '
              if foot_mesh else "") + "\n    ".join(
        f'<mesh name="{t}" file="{t}.stl" scale="0.001 0.001 0.001" inertia="shell"/>'
        f'<material name="{t}" rgba="{colors.get(t, "0.5 0.5 0.5 1")}"/>' for t in L["servo_types"])
    xml = f"""<mujoco model="xl_duck">
  <!-- generated by sim/build_mjcf.py from cad/robot_layout.json; do not edit by hand -->
  <compiler angle="degree" inertiafromgeom="false" meshdir="../cad/vendor/meshes"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <default>
    <joint damping="{JOINT_DYN['damping']}" armature="{JOINT_DYN['armature']}" frictionloss="{JOINT_DYN['frictionloss']}"/>
    <default class="visual"><geom contype="0" conaffinity="0" group="2" density="0"/></default>
    <default class="checkbox"><geom contype="0" conaffinity="0" group="4" density="0" rgba="1 0 0 0.2"/></default>
    <default class="bracketbox"><geom contype="0" conaffinity="0" group="2" density="0" rgba="0.95 0.55 0.15 1"/></default>
    <default class="foot"><geom contype="1" conaffinity="1" friction="1.0 0.02 0.01" rgba="0.8 0.12 0.1 1"/></default>
  </default>
  <asset>
    {meshes}
    <material name="bracket" rgba="0.9 0.5 0.1 1"/>
    <material name="white" rgba="0.93 0.93 0.9 1"/>
    <material name="orange" rgba="0.95 0.4 0.1 1"/>
    <material name="yellow" rgba="0.95 0.75 0.1 1"/>
    <material name="grey" rgba="0.6 0.6 0.6 1"/>
    <material name="black" rgba="0.12 0.12 0.12 1"/>
    <material name="red" rgba="0.8 0.12 0.1 1"/>
    <material name="shell" rgba="0.95 0.95 0.95 0.35"/>
    <material name="battery" rgba="0.85 0.15 0.15 1"/>
    <material name="compute" rgba="0.1 0.6 0.25 1"/>
    <material name="power" rgba="0.15 0.3 0.8 1"/>
  </asset>
  <worldbody>
{chr(10).join(body("trunk", 2))}
  </worldbody>
  <actuator>
    {(chr(10) + '    ').join(acts)}
  </actuator>
  <sensor>  <!-- names follow mjlab's velocity task -->
    <framequat name="orientation" objtype="site" objname="imu"/>
    <gyro name="imu_ang_vel" site="imu"/>
    <velocimeter name="imu_lin_vel" site="imu"/>
    <accelerometer name="imu_accel" site="imu"/>
    <subtreeangmom name="root_angmom" body="trunk"/>
  </sensor>
</mujoco>
"""
    return xml


def servo_world_bbox(L, key):
    """World AABB (m) of a servo's local bbox corners."""
    s = L["servos"][key]
    t = L["servo_types"][s["type"]]
    lo, hi = np.asarray(t["bbox"][0]) / 1000, np.asarray(t["bbox"][1]) / 1000
    R, p = quat_to_mat(s["quat_wxyz"]), np.asarray(s["pos"]) / 1000
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    w = corners @ R.T + p
    return w.min(0), w.max(0)


def fmt(v):
    return " ".join(f"{x:.5g}" for x in np.ravel(v))


SCENE = """<mujoco model="xl_duck scene">
  <include file="{name}.xml"/>
  <visual><global offwidth="1280" offheight="960"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".85 .85 .85" rgb2=".75 .75 .75" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
  </asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.01" material="grid"/>
  </worldbody>
</mujoco>
"""


# --- stance fit -------------------------------------------------------------------------
def pitch_sign(m, j):
    """+1 if joint j's axis is world +y in the zero pose (so q = sign * pitch angle about +y)."""
    return float(np.sign(m.jnt_axis[m.joint(j).id][1]))


def subtree_bodies(m, root):
    return [b for b in range(m.nbody) if any(a == root for a in ancestors(m, b))]


def ancestors(m, b):
    out = [b]
    while b > 0:
        b = m.body_parentid[b]
        out.append(b)
    return out


def static_torques(m, d, support):
    """Gravity-holding torque at every hinge, feet carrying `support` = {side: weight fraction}
    as vertical forces at the foot centres. Leg joints: reaction at the foot minus the weight
    of everything between the joint and the foot. Other joints: weight of what they hold."""
    W = m.body_subtreemass[1] * G
    tau = {}
    for jid in range(1, m.njnt):  # 0 is the freejoint
        name = m.joint(jid).name
        p, ax = d.xanchor[jid], d.xaxis[jid]
        child = m.jnt_bodyid[jid]
        t = np.zeros(3)
        for b in subtree_bodies(m, child):
            t += np.cross(d.xipos[b] - p, [0, 0, -m.body_mass[b] * G])
        side = next((s for s in SIDES if name.startswith(s)), None)
        if side and side in support:
            t += np.cross(d.site(f"{side}_foot").xpos - p, [0, 0, support[side] * W])
        tau[name] = float(ax @ t)
    return tau


class Stance:
    """Stance: trunk pitch, hip/knee pitch per leg (mirrored), ankle pitch keeps the foot flat;
    hip roll per leg (mirrored), ankle roll undoes it so the foot stays flat; neck free, head
    pitch keeps the head level. Everything else zero. x = [trunk, hip, knee, neck, roll]."""

    def __init__(self, m):
        self.m, self.d = m, mujoco.MjData(m)
        self.s = {j: pitch_sign(m, j) for s in SIDES for j in (f"{s}_hip_pitch", f"{s}_knee", f"{s}_ankle")}
        self.s.update(neck_pitch=pitch_sign(m, "neck_pitch"), head_pitch=pitch_sign(m, "head_pitch"))
        self.has_ankle_roll = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "left_ankle_roll") >= 0
        boxes = [g for g in range(m.ngeom) if m.geom(g).name.startswith(("box_", "brk_"))]
        pairs = [(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1:] if m.geom_bodyid[a] != m.geom_bodyid[b]]
        # parts already touching in the CAD zero pose are bolted together (bracket on a horn): skip them
        d0 = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d0)
        dist0 = {(a, b): mujoco.mj_geomDistance(m, d0, a, b, 0.05, None) for a, b in pairs}
        self.box_pairs = [p for p in pairs if dist0[p] > 5e-4]
        # pairs designed closer than MIN_CLEARANCE (e.g. a bracket 1 mm off a horn) may stay as close
        self.min_gap = np.array([min(MIN_CLEARANCE, dist0[p] - 1e-4) for p in self.box_pairs])
        self.stall = {}
        for a in range(m.nu):
            self.stall[m.joint(m.actuator_trnid[a][0]).name] = m.actuator_forcerange[a][1]

    def qpos(self, x):
        phi, hip, knee, neck, roll = x
        m, q = self.m, np.zeros(self.m.nq)
        q[3:7] = [np.cos(phi / 2), 0, np.sin(phi / 2), 0]  # trunk pitch about +y
        ang = {"hip_pitch": hip, "knee": knee, "ankle": -(phi + hip + knee)}
        for s in SIDES:
            for k, a in ang.items():
                q[m.jnt_qposadr[m.joint(f"{s}_{k}").id]] = self.s[f"{s}_{k}"] * a
        for s, sgn in zip(SIDES, (1, -1)):  # both roll axes are +x: mirror by sign
            q[m.jnt_qposadr[m.joint(f"{s}_hip_roll").id]] = sgn * roll
            if self.has_ankle_roll:
                q[m.jnt_qposadr[m.joint(f"{s}_ankle_roll").id]] = -sgn * roll
        q[m.jnt_qposadr[m.joint("neck_pitch").id]] = self.s["neck_pitch"] * neck
        q[m.jnt_qposadr[m.joint("head_pitch").id]] = self.s["head_pitch"] * -(phi + neck)
        # put the soles on the ground
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        q[2] -= min(self.d.site(f"{s}_foot").xpos[2] for s in SIDES)
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return q

    def cost(self, x):
        self.qpos(x)
        tau = static_torques(self.m, self.d, {s: 0.5 for s in SIDES})
        return sum((t / self.stall[j]) ** 2 for j, t in tau.items())

    def com_x_err(self, x):
        self.qpos(x)
        foot_x = np.mean([self.d.site(f"{s}_foot").xpos[0] for s in SIDES])
        return self.d.subtree_com[1][0] - foot_x

    def clearances(self, x):
        """Signed distance (m) for every servo-box pair on different links, in pose x."""
        self.qpos(x)
        return np.array([mujoco.mj_geomDistance(self.m, self.d, a, b, 0.05, None) for a, b in self.box_pairs])

    def foot_under_roll_err(self, x):
        self.qpos(x)
        return self.d.site("left_foot").xpos[1] - self.d.xanchor[self.m.joint("left_hip_roll").id][1]

    def hip_height(self, x):
        self.qpos(x)
        return self.d.xanchor[self.m.joint("left_hip_pitch").id][2] - self.d.site("left_foot").xpos[2]

    def fit(self, roll_in_deg=None):
        straight = self.hip_height(np.zeros(5))
        target = HIP_HEIGHT_RATIO * straight
        cons = [dict(type="eq", fun=self.com_x_err),
                dict(type="eq", fun=lambda x: self.hip_height(x) - target)]
        roll_ok = FEET_UNDER_HIP_ROLL and self.has_ankle_roll  # without ankle roll the foot can't stay flat
        if roll_ok:
            cons.append(dict(type="eq", fun=self.foot_under_roll_err))
        cons.append(dict(type="ineq", fun=lambda x: self.clearances(x) - self.min_gap))
        phi = None if TRUNK_PITCH_DEG is None else np.radians(TRUNK_PITCH_DEG)
        best = None
        starts = {"forward": (0.6,), "backward": (-0.6,), None: (0.6, -0.6)}[KNEE_BEND]
        for knee0 in starts:  # the knee can bend either way; None tries both, keeps the cheaper
            neck0 = 0.0 if NECK_STANCE_DEG is None else np.radians(NECK_STANCE_DEG)
            r = minimize(self.cost, [phi or 0.0, -knee0 / 2, knee0, neck0, 0.0], method="SLSQP", constraints=cons,
                         bounds=[(-0.6, 0.6) if phi is None else (phi, phi), (-1.5, 1.5), (-2.0, 2.0),
                                 (-1.0, 1.0) if NECK_STANCE_DEG is None else (np.radians(NECK_STANCE_DEG),) * 2,
                                 (-0.6, 0.6) if roll_ok else (0, 0) if roll_in_deg is None
                                 else (-np.radians(roll_in_deg),) * 2],   # left q < 0: foot toward the centreline
                         options=dict(maxiter=300, ftol=1e-10))
            if r.success and (best is None or r.fun < best.fun):
                best = r
        if best is None:
            raise RuntimeError("stance fit failed")
        return best.x, straight, target


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="cad/robot_layout.json")
    ap.add_argument("--name", default="xl_duck")
    ap.add_argument("--hip-roll", type=float, default=HIP_ROLL_IN_DEG,
                    help="fix the stance with the legs rolled in by this many degrees (feet tilt onto their outer edges)")
    args = ap.parse_args()
    model_xml = OUT / f"{args.name}.xml"
    scene_xml = OUT / ("scene.xml" if args.name == "xl_duck" else f"scene_{args.name}.xml")
    png = OUT / ("stance.png" if args.name == "xl_duck" else f"stance_{args.name}.png")
    L = json.loads((REPO / args.layout).read_text())
    model_xml.write_text(build(L))
    scene_xml.write_text(SCENE.replace("{name}", args.name))
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    print(f"model: {m.nbody - 1} bodies, {m.njnt - 1} joints, mass {m.body_subtreemass[1] * 1000:.0f} g")

    st = Stance(m)
    x, straight, target = st.fit(args.hip_roll)
    q = st.qpos(x)
    print(f"stance: hip height {target * 1000:.0f} mm ({HIP_HEIGHT_RATIO:.0%} of {straight * 1000:.0f}), "
          f"trunk pitch {np.degrees(x[0]):+.1f}, hip {np.degrees(x[1]):+.1f}, knee {np.degrees(x[2]):+.1f}, "
          f"ankle {np.degrees(-(x[0] + x[1] + x[2])):+.1f}, neck {np.degrees(x[3]):+.1f} deg (pitch about +y); "
          f"hip roll {np.degrees(x[4]):+.1f} (left q), stance width "
          f"{abs(st.d.site('left_foot').xpos[1] - st.d.site('right_foot').xpos[1]) * 1000:.0f} mm")
    cl = st.clearances(x)
    for i in np.argsort(cl)[:3]:
        a, b = st.box_pairs[i]
        nm = lambda g: m.geom(g).name[4:].split("~")[0]  # noqa: E731  (servo/bracket name)
        print(f"  clearance {nm(a)} <-> {nm(b)}: {cl[i] * 1000:.1f} mm")
    st.qpos(x)
    dbl = static_torques(m, st.d, {s: 0.5 for s in SIDES})
    sgl = static_torques(m, st.d, {"left": 1.0})
    print(f"{'joint':18s} {'double support':>16s} {'on left foot':>16s}   (N*m, % of stall)")
    for j in dbl:
        print(f"  {j:16s} {dbl[j]:+7.3f} {abs(dbl[j]) / st.stall[j]:5.0%}  {sgl[j]:+7.3f} {abs(sgl[j]) / st.stall[j]:5.0%}")

    # write the stance into the model as the "home" keyframe
    ctrl = [q[m.jnt_qposadr[m.actuator_trnid[a][0]]] for a in range(m.nu)]
    key = f'  <keyframe>\n    <key name="home" qpos="{fmt(q)}" ctrl="{fmt(ctrl)}"/>\n  </keyframe>\n</mujoco>'
    model_xml.write_text(model_xml.read_text().replace("</mujoco>", key))

    # check: it actually stands on its actuators for 3 s
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    z0 = d.qpos[2]
    for _ in range(int(3.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    up = d.xmat[1].reshape(3, 3)[2, 2]
    stands = abs(d.qpos[2] - z0) < 0.01 and up > 0.95
    print(f"3 s hold: trunk z {z0 * 1000:.0f} -> {d.qpos[2] * 1000:.0f} mm, uprightness {up:.3f} -> "
          f"{'STANDS' if stands else 'FALLS'}")

    try:  # snapshot (needs an OpenGL context; skipped if none)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        import PIL.Image as Image  # noqa: E402
        views = []
        with mujoco.Renderer(m, 960, 720) as r:   # three-quarter front, side, front
            for az, el in ((135, -15), (90, -5), (180, -5)):
                cam = mujoco.MjvCamera()
                cam.lookat[:] = d.subtree_com[1]
                cam.distance, cam.azimuth, cam.elevation = 0.75, az, el
                r.update_scene(d, cam)
                views.append(r.render())
        Image.fromarray(np.concatenate(views, axis=1)).save(png)
        print(f"snapshot: {png.relative_to(REPO)}")
    except Exception as e:  # noqa: BLE001
        print(f"snapshot skipped ({e})")
    return stands


if __name__ == "__main__":
    assert main(), "robot does not stand in its fitted stance"
