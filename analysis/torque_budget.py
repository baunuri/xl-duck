"""Static torque budget: MicroDuck geometry, scaled up to our XL430 / 2XL430 servos.

Loads MicroDuck's walk model (reference/microduck_robot_walk.xml, pollen-robotics/microduck
@ d7560ef), poses it in their home stance, and computes the torque each stance-leg joint
holds in single support. Then scales the robot by the servo-size ratio and compares each
joint against the stall torque of the servo we put there.

    python analysis/torque_budget.py
"""
from pathlib import Path

import mujoco
import numpy as np

XML = Path(__file__).resolve().parents[1] / "reference" / "microduck_robot_walk.xml"
G = 9.81

# Home pose: duck-control/src/model.rs DEFAULT_POSITION (mouth is not in this MJCF)
HOME = {
    "left_hip_yaw": 0.0, "left_hip_roll": -0.0873, "left_hip_pitch": -0.4579,
    "left_knee": -0.0049, "left_ankle": 0.4530,
    "neck_pitch": 0.3491, "head_pitch": 0.3491, "head_yaw": 0.0, "head_roll": 0.0,
    "right_hip_yaw": 0.0, "right_hip_roll": 0.0873, "right_hip_pitch": 0.4579,
    "right_knee": 0.0049, "right_ankle": -0.4530,
}
LEG = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"]

# Datasheet values. stall in N*m. 2XL430 mass is per module (2 axes).
SERVOS = {
    "XL330": dict(mass=0.018, dims=(20, 34, 26), stall=0.52),     # M288 @ 5 V
    "XL430": dict(mass=0.0575, dims=(28.5, 46.5, 34), stall=1.4),  # W250 @ 11.1 V
    "2XL430": dict(mass=0.0982, dims=(36, 46.5, 36), stall=1.4),   # W250 @ 11.1 V, per axis
}

# Our build (inventory: 6x 2XL430, 8 working XL430). One 2XL430 module per pair:
# hip roll+pitch, ankle pitch+roll (ankle roll is ADDED vs MicroDuck), head pitch+yaw.
# -> 5x 2XL430 + 6x XL430 (hip yaw x2, knee x2, neck pitch, head roll); 1 + 2 spare.
OUR_JOINT_SERVO = {j: "XL430" for j in LEG + ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]}
OUR_JOINT_SERVO.update(hip_roll="2XL430", hip_pitch="2XL430", ankle="2XL430", ankle_roll="2XL430",
                       head_pitch="2XL430", head_yaw="2XL430")
N_2XL, N_XL = 5, 6

FOOT_HALF = 0.025  # m, rough half-length of MicroDuck foot (MJCF has no geoms)
FOOT_HALF_W = 0.022  # m, rough half-width
DYNAMIC = 1.7      # walking peak / static, rule of thumb


def load():
    m = mujoco.MjModel.from_xml_path(str(XML))
    d = mujoco.MjData(m)
    for name, q in HOME.items():
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = q
    mujoco.mj_forward(m, d)
    return m, d


def in_subtree(m, b, root):
    while b > 0 and b != root:
        b = m.body_parentid[b]
    return b == root


def stance_torques(m, d, frac=1.0):
    """|torque| per left-leg joint carrying `frac` of body weight, reaction at the foot site."""
    M = m.body_subtreemass[1]
    pf = d.site("left_foot").xpos
    F = np.array([0, 0, frac * M * G])
    out = {}
    for j in LEG:
        jid = m.joint("left_" + j).id
        p, ax, child = d.xanchor[jid], d.xaxis[jid], m.jnt_bodyid[jid]
        tau = np.cross(pf - p, F)
        for b in range(m.nbody):  # distal links hang off the joint
            if in_subtree(m, b, child):
                tau += np.cross(d.xipos[b] - p, [0, 0, -m.body_mass[b] * G])
        out[j] = abs(ax @ tau)
    out["ankle@edge"] = M * G * FOOT_HALF  # ZMP at foot edge: worst case for the ankle
    out["ankle_roll@edge"] = M * G * FOOT_HALF_W  # added joint; ZMP at the foot's side edge
    return out


def geometry(m, d):
    P = lambda j: d.xanchor[m.joint(j).id]
    fl, fr = d.site("left_foot").xpos, d.site("right_foot").xpos
    chain = ["left_" + j for j in LEG]
    segs = {f"{a[5:]}->{b[5:]}": np.linalg.norm(P(b) - P(a)) for a, b in zip(chain, chain[1:])}
    segs["ankle->sole"] = np.linalg.norm(fl - P("left_ankle"))
    return dict(
        mass=m.body_subtreemass[1],
        com_height=d.subtree_com[1][2] - fl[2],
        hip_pitch_height=P("left_hip_pitch")[2] - fl[2],
        stance_width=abs(fl[1] - fr[1]),
        segments=segs,
    )


def our_robot(base_mass):
    """Scale factor and estimated mass for the MicroDuck layout built with our servos."""
    xl330, xl430 = SERVOS["XL330"], SERVOS["XL430"]
    s = float(np.mean(np.array(xl430["dims"]) / np.array(xl330["dims"])))
    other = base_mass - 14 * xl330["mass"]  # MicroDuck has 14 XL330
    servo_mass = N_2XL * SERVOS["2XL430"]["mass"] + N_XL * xl430["mass"]
    # ponytail: all non-servo mass scales with volume (pessimistic; battery/Pi don't really)
    return s, servo_mass, other * s**3


def main():
    m, d = load()
    geo = geometry(m, d)
    M = geo["mass"]
    print(f"MicroDuck: {M*1e3:.0f} g, CoM {geo['com_height']*1e3:.0f} mm, "
          f"hip-pitch height {geo['hip_pitch_height']*1e3:.0f} mm, stance {geo['stance_width']*1e3:.0f} mm")
    for k, v in geo["segments"].items():
        print(f"  {k:20s} {v*1e3:5.1f} mm")

    s, servo_m, other_m = our_robot(M)
    M_new = servo_m + other_m
    print(f"\nours: scale s={s:.2f}, mass ≈ {M_new*1e3:.0f} g "
          f"(servos {servo_m*1e3:.0f} g + rest {other_m*1e3:.0f} g), "
          f"hip-pitch height ≈ {s*geo['hip_pitch_height']*1e3:.0f} mm")

    single = stance_torques(m, d)
    k = (M_new / M) * s  # torque ∝ mass × lever arm
    print(f"\nsingle-support static torque (peak ≈ ×{DYNAMIC}):")
    print(f"  {'joint':11s} {'MicroDuck':>9s} {'%XL330':>7s} | {'ours':>6s} {'servo':>6s} {'%stall':>7s} {'peak%':>6s}")
    for j, t in single.items():
        servo = OUR_JOINT_SERVO[j.split("@")[0]]
        t_ref = 100 * t / SERVOS["XL330"]["stall"] if j != "ankle_roll@edge" else float("nan")
        pct = 100 * t * k / SERVOS[servo]["stall"]
        print(f"  {j:11s} {t:9.3f} {t_ref:6.0f}% | "
              f"{t*k:6.3f} {servo:>6s} {pct:6.0f}% {pct*DYNAMIC:5.0f}%")
    return M


if __name__ == "__main__":
    M = main()
    assert abs(M - 0.744) < 0.005, "reference model changed; re-check HOME pose and numbers"
