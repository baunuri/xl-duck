"""Dump MicroDuck joint frames (home pose), scaled to our servo size, for CAD layout.

    python analysis/export_frames.py > cad/joint_frames.json
"""
import json
import mujoco
from torque_budget import HOME, load, our_robot

# CAD layout uses straight legs: drop MicroDuck's ~5 deg inward home hip roll
HOME.update(left_hip_roll=0.0, right_hip_roll=0.0)
m, d = load()
s, _, _ = our_robot(m.body_subtreemass[1])
foot_z = d.site("left_foot").xpos[2]
out = {"scale": s, "joints": {}, "sites": {}}
for j in HOME:
    jid = m.joint(j).id
    parent_body = m.body_parentid[m.jnt_bodyid[jid]]
    pj = [k for k in range(m.njnt) if m.jnt_bodyid[k] == parent_body]
    p = d.xanchor[jid].copy(); p[2] -= foot_z  # z=0 at foot site
    out["joints"][j] = dict(
        pos_mm=[round(v * 1000 * s, 2) for v in p],
        axis=[round(v, 4) for v in d.xaxis[jid]],
        parent=m.joint(pj[0]).name if pj else "trunk",
    )
for name in ("left_foot", "right_foot", "imu"):
    p = d.site(name).xpos.copy(); p[2] -= foot_z
    out["sites"][name] = [round(v * 1000 * s, 2) for v in p]
p = d.subtree_com[1].copy(); p[2] -= foot_z
out["com_mm"] = [round(v * 1000 * s, 2) for v in p]
print(json.dumps(out, indent=1))
