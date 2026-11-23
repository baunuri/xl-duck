"""Joint -> RX-28 servo map for the robot's controller: servo ID, direction, zero, angle limits in servo units.

    cd train && .venv/bin/python -m xl_duck_md.servo_map        # -> src/xl_duck_md/servo_map.json, prints the table

Sources: cad/robot_layout_rx.json (each servo's horn direction and the link its case is bolted to; each joint's axis
and parent), sim/xl_duck_rx.xml (joint ranges), analysis/sysid_rx28/data/bare/assignment.json (which servo ID sits on
which joint). Conventions:
- joint angle q (rad) is the sim's: zero = CAD pose, positive = right-hand rotation about the MJCF joint axis.
- RX-28 position p: 0..1023 over 300 deg (0.2933 deg / count), centre 512, increasing counter-clockwise looking at
  the horn face. Zero is the CAD pose at p = 512 (the horn is fitted that way at assembly).
- direction +1: the joint axis is the horn direction and the servo case is on the joint's parent (horn drives the
  child), so q and p turn the same way. It flips once if the axis is opposite the horn, once if the case rides on the
  child (the servo turns its own case against a horn fixed to the parent).
So p = 512 + direction * q / UNIT. cw/ccw_limit = the joint range in counts (the firmware's angle-limit registers).
"""
import json
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[3]
LAYOUT = REPO / "cad" / "robot_layout_rx.json"
XML = REPO / "sim" / "xl_duck_rx.xml"
ASSIGN = REPO / "analysis" / "sysid_rx28" / "data" / "bare" / "assignment.json"
OUT = Path(__file__).with_name("servo_map.json")
UNIT = np.radians(300 / 1023)
CENTER = 512


def horn_dir(quat_wxyz):
    """Servo local +z (its horn direction) in the layout frame."""
    w, x, y, z = quat_wxyz
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def build():
    L = json.load(open(LAYOUT))
    m = mujoco.MjModel.from_xml_path(str(XML))
    ids = json.load(open(ASSIGN))["assignment"]
    out = {}
    for name, j in L["joints"].items():
        s = L["servos"][name]
        h, ax = horn_dir(s["quat_wxyz"]), np.array(j["axis"])
        if np.allclose(h, ax, atol=1e-6):
            sign = 1
        elif np.allclose(h, -ax, atol=1e-6):
            sign = -1
        else:
            raise ValueError(f"{name}: joint axis {ax} is not along its servo's horn {h}")
        direction = sign * (1 if s["link"] == j["parent"] else -1)
        lo, hi = m.jnt_range[m.joint(name).id]
        c = sorted(CENTER + direction * v / UNIT for v in (lo, hi))
        counts = (int(np.ceil(c[0] - 1e-9)), int(np.floor(c[1] + 1e-9)))   # whole counts inside the range
        if counts[0] < 0 or counts[1] > 1023:
            raise ValueError(f"{name}: range {np.degrees([lo, hi])} deg exceeds the RX-28's travel")
        out[name] = {"servo_id": ids.get(name), "direction": direction, "zero": CENTER,
                     "cw_limit": counts[0], "ccw_limit": counts[1],
                     "range_deg": [round(float(np.degrees(lo)), 1), round(float(np.degrees(hi)), 1)],
                     "case_on": s["link"]}
    return out


def main():
    out = build()
    json.dump({"units": "RX-28 counts: 0..1023 over 300 deg, 512 = CAD pose; p = zero + direction * q / (300/1023 deg)",
               "assignment_status": json.load(open(ASSIGN)).get("status"), "joints": out}, open(OUT, "w"), indent=1)
    print(f"{'joint':16s} {'ID':>3s} {'dir':>4s} {'range deg':>14s} {'cw..ccw limit':>14s}  case on")
    for n, v in out.items():
        print(f"{n:16s} {str(v['servo_id']):>3s} {v['direction']:+4d} {str(v['range_deg']):>14s} {v['cw_limit']:6d}..{v['ccw_limit']:<6d}  {v['case_on']}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
