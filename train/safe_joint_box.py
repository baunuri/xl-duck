"""Per-joint target limits ("safety box") inside which every combination of joint angles is free of self-collision,
by the clearance geometry of sim/check_collisions.py (servo boxes, bracket and shell pieces; bolted CAD contacts
excluded). Training clamps the policy's position targets to it (env_cfg.DeadbandJointPositionAction), so do
play_mujoco and safety_check; the robot's controller clamps to the active policy's box in software, and the RX-28
CW/CCW angle-limit registers (EEPROM: not rewritten per policy switch) hold the outer, walking (--loose) one.

    cd train && .venv/bin/python safe_joint_box.py --loose  # -> src/xl_duck_rl/joint_box_rx.json (walking)
    .venv/bin/python safe_joint_box.py --getup              # -> joint_box_rx_getup.json

The collision-free set is not a box (coupled joints: hip roll with hip pitch, the two legs, neck with head), so a
box trades range between joints, one per policy. Walking (--loose): each joint's own collision-free range from home
less MARGIN, no coupled search; robot.SelfCollisionFilter covers the combinations. No coupled box fits the walking
gait: a box with 2.6 deg of outward hip roll stopped rx_walk_safe (0.05 m/s), one keeping roll/yaw wide collapsed
hip pitch to +-0.6 deg, and rx_turn's own gait envelope collides in 2.7 % of its combinations though the gait
itself reaches 2.4 mm. Get-up (--getup): coupled search keeping hip pitch / knee / ankle / neck wide, hip roll /
yaw and head give way.

Search: start from each joint's own collision-free range (swept from home, the others at home) less MARGIN, within its
MJCF range; then repeatedly sample the box (biased to faces and corners). For each colliding sample, the joints
that alone resolve it when put back at home are to blame; the one furthest out (relative to its half-range) gets
its bound pulled in to just inside that sample. Stops when a fresh SAMPLES-point sample is clean.
ponytail: sampled, not proven; the final check samples 4x more. MARGIN covers PD overshoot past a target.
"""
import argparse
import json

import mujoco
import numpy as np

import play_mujoco as P
import safety_check as S

MARGIN = np.radians(5)
SAMPLES, SHRINK = 4000, np.radians(2)
# Get-up: joints that lose range only when no other joint in the collision can (pitch chain and neck).
KEEP_WIDE = r"(hip_pitch|knee|ankle|neck_pitch)"
# Get-up: caps (deg, absolute) on ranges it has no use for. rx_getup_safe3 flung the head back past the neck's range
# (momentum, > 5 deg beyond a 55 deg target) and spun head yaw at 7+ rad/s. Shrinking a free box keeps it free.
# rx_getup_safe5 with neck (-20, 40): got up from only 3 of 6 lying starts, so the forward neck range is kept.
# rx_getup_safe6 with head yaw +-30 too: still 4 of 9; the yaw cap was for speed, which recovery bursts may now use
# (safety_check: bursts up to no-load speed), so head yaw keeps its box range.
CAP_GETUP = {"neck_pitch": (-90, 40)}



def main():
    import re
    ap = argparse.ArgumentParser()
    ap.add_argument("--getup", action="store_true")
    ap.add_argument("--loose", action="store_true", help="single-joint sweeps only (walking)")
    args = ap.parse_args()
    out_path = P.HERE / "src" / "xl_duck_rl" / ("joint_box_rx_getup.json" if args.getup else "joint_box_rx.json")
    weight = np.array([3.0 if args.getup and re.search(KEEP_WIDE, n) else 1.0 for n in S.NAMES])
    filt = P.R.SelfCollisionFilter(S.NAMES)
    pm = filt.m
    jid = [pm.joint(n).id for n in S.NAMES]
    collides = filt.collides
    m = P.build_model(course=False)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    home = d.qpos[[m.jnt_qposadr[m.joint(n).id] for n in S.NAMES]].copy()
    lo, hi = pm.jnt_range[jid, 0] + MARGIN, pm.jnt_range[jid, 1] - MARGIN


    assert not collides(home), "home pose collides"
    for j in range(len(jid)):                                  # each joint alone, swept from home
        for sign, bound in ((1, hi), (-1, lo)):
            q, step = home.copy(), np.radians(1)
            while sign * (q[j] + sign * step - bound[j]) <= 0:
                q[j] += sign * step
                if collides(q):
                    bound[j] = q[j] - sign * (step + MARGIN)
                    break
        lo[j], hi[j] = min(lo[j], home[j]), max(hi[j], home[j])
    rng = np.random.default_rng(0)
    for it in range(200):
        u = rng.uniform(size=(SAMPLES, len(jid)))
        u = np.where(rng.uniform(size=u.shape) < 0.3, np.round(u), u)    # bias to faces/corners
        qs = lo + u * (hi - lo)
        bad = [q for q in qs if collides(q)]
        print(f"iter {it}: {len(bad)} of {SAMPLES} samples collide", flush=True)
        if not bad or args.loose:
            break
        for q in bad:
            if not ((q >= lo) & (q <= hi)).all():
                continue                                       # an earlier shrink this round already excluded it
            out = np.where(q > home, (q - home) / (hi - home + 1e-9), (home - q) / (home - lo + 1e-9))
            blame = [j for j in range(len(q)) if not collides(np.where(np.arange(len(q)) == j, home, q))]
            if blame:
                out = np.where(np.isin(np.arange(len(q)), blame), out, -1)
            out = out / weight
            j = int(np.argmax(out))
            if q[j] > home[j]:
                hi[j] = max(home[j], q[j] - SHRINK)
            else:
                lo[j] = min(home[j], q[j] + SHRINK)
    for i, n in enumerate(S.NAMES):
        if args.getup and n in CAP_GETUP:
            lo[i], hi[i] = max(lo[i], np.radians(CAP_GETUP[n][0])), min(hi[i], np.radians(CAP_GETUP[n][1]))
    for i, n in enumerate(S.NAMES):                            # mirror-symmetric robot: keep what both sides allow
        if n.startswith("left_"):
            r = S.NAMES.index(n.replace("left_", "right_"))   # right = -left for every leg joint (home: hip_roll -8/+8)
            lo[i], hi[i] = max(lo[i], -hi[r]), min(hi[i], -lo[r])
            lo[r], hi[r] = -hi[i], -lo[i]
    u = rng.uniform(size=(4 * SAMPLES, len(jid)))
    final_bad = sum(collides(lo + x * (hi - lo)) for x in u)
    print(f"final check: {final_bad} of {4 * SAMPLES} collide" + (" (loose: expected, the filter covers it)" if args.loose else ""))
    box = {n: [round(float(np.degrees(a)), 1), round(float(np.degrees(b)), 1)] for n, a, b in zip(S.NAMES, lo, hi)}
    json.dump({"units": "deg, joint angle (0 = CAD pose)", "margin_deg": float(np.degrees(MARGIN)), "box": box},
              open(out_path, "w"), indent=1)
    print(f"{'joint':16s} {'MJCF range':>14s} {'safe box':>16s} {'home':>6s}")
    for n, j, a, b, h in zip(S.NAMES, jid, lo, hi, home):
        r = np.degrees(pm.jnt_range[j])
        print(f"{n:16s} {r[0]:+6.0f}..{r[1]:+5.0f}  {np.degrees(a):+7.1f}..{np.degrees(b):+6.1f}  {np.degrees(h):+5.0f}")
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
