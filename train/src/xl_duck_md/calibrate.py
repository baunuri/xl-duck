"""Measure the robot-physical constants MicroDuck's tasks need on our robot (AGENTS.md: "measure target heights off
the actual robot in sim, never carry them across model revisions"; "a target/rest pose must be a stable
equilibrium: hold its ctrl for 3 s from noisy inits and check TILT, not just height").

    cd train && .venv/bin/python -m xl_duck_md.calibrate      # -> src/xl_duck_md/calibration.json

Plain MuJoCo on the ground-contact model (robot.get_standup_spec), the RX-28 actuator model (PD + DC-motor curve)
holding a pose:
- STAND_Z: trunk height holding HOME for 3 s.
- sitting pose: MicroDuck's is knees deeply bent, hip pitch nearly at home, hip roll and ankles at 0, trunk sitting
  at 52 % of stand height. Swept here over knee flexion (in the knee's home bend direction) and hip-pitch offset
  (mirrored legs, head at home); kept: stable from 8 noisy starts (trunk tilt < 20 deg and still after 3 s), then the
  trunk height closest to 52 % of STAND_Z. (Lowest-stable picked a kneel on the shins at 23 %.)
"""
import json
from pathlib import Path

import mujoco
import numpy as np

from xl_duck_md import robot as R
from xl_duck_rl import robot as rx

OUT = Path(__file__).with_name("calibration.json")
DT, SECS = 0.005, 3.0


def _model():
    return R.sim_model("groundcontact", DT)


def settle(m, target, rng=None, noise=0.0):
    """Drop at home height with the joints at target (+ noise), hold target with the RX-28 model for SECS.
    Returns (trunk z, tilt deg, max |qvel| at the end)."""
    d = mujoco.MjData(m)
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    qadr = np.array([m.jnt_qposadr[j] for j in hinges])
    dadr = np.array([m.jnt_dofadr[j] for j in hinges])
    q0 = target + (rng.uniform(-noise, noise, len(target)) if rng is not None else 0)
    d.qpos[3] = 1.0
    d.qpos[qadr] = q0
    d.qpos[2] = R.HOME_Z + 0.01
    mujoco.mj_forward(m, d)
    d.qpos[2] -= min(0.0, min(d.geom_xpos[g][2] - m.geom_rbound[g] for g in range(m.ngeom)
                             if m.geom_contype[g] and m.geom_bodyid[g])) - 0.005   # lowest part just above the floor
    for _ in range(int(SECS / DT)):
        qd = d.qvel[dadr]
        tau = rx.RX_KP * (target - d.qpos[qadr]) - rx.RX_KD * qd
        tau = np.clip(tau, rx.RX_STALL * (-1 - qd / rx.RX_V0), rx.RX_STALL * (1 - qd / rx.RX_V0))
        d.qfrc_applied[dadr] = np.clip(tau, -rx.RX_STALL, rx.RX_STALL)
        mujoco.mj_step(m, d)
    tilt = np.degrees(np.arccos(np.clip(d.xmat[1][8], -1, 1)))
    return d.xpos[1][2], tilt, np.abs(d.qvel).max()


def main():
    m = _model()
    names = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    home = np.array([rx.HOME_JOINTS_RX[n] for n in names])
    idx = {n: i for i, n in enumerate(names)}
    stand_z, stand_tilt, _ = settle(m, home)
    print(f"STAND_Z {stand_z:.4f} m (tilt {stand_tilt:.1f} deg)")

    rng = np.random.default_rng(0)
    best = None
    for knee in np.radians(np.arange(40, 125, 5)):
        for dhip in np.radians(np.arange(-30, 31, 5)):
            for knee_sign in (np.sign(home[idx["left_knee"]]),):   # bend the way home bends
                t = home.copy()
                for side, s in (("left", 1), ("right", -1)):
                    t[idx[f"{side}_hip_roll"]] = 0.0
                    t[idx[f"{side}_ankle"]] = 0.0
                    t[idx[f"{side}_knee"]] = s * knee_sign * knee
                    t[idx[f"{side}_hip_pitch"]] = home[idx[f"{side}_hip_pitch"]] + s * dhip
                lo, hi = np.array([R.GOAL_RANGE[n] for n in names]).T
                if np.any(t < lo) or np.any(t > hi):
                    continue
                runs = [settle(m, t, rng, 0.05) for _ in range(8)]
                z = np.array([r[0] for r in runs])
                if all(r[1] < 20 and r[2] < 0.05 for r in runs) and np.ptp(z) < 0.01:
                    if best is None or abs(z.mean() / stand_z - 0.52) < abs(best[0] / stand_z - 0.52):
                        best = (z.mean(), np.degrees(knee * knee_sign), np.degrees(dhip), t.copy(), max(r[1] for r in runs))
    if best is None:
        raise SystemExit("no stable sitting pose found")
    sit_z, knee_deg, dhip_deg, sit, tilt = best
    print(f"SIT_Z {sit_z:.4f} m: left knee {knee_deg:+.0f} deg, hip pitch home {dhip_deg:+.0f} deg, worst tilt {tilt:.1f} deg "
          f"({sit_z / stand_z:.0%} of stand; MicroDuck 52 %)")
    out = {"stand_z": round(float(stand_z), 4), "sit_z": round(float(sit_z), 4),
           "sit_joints": {n: round(float(v), 4) for n, v in zip(names, sit)}, "joint_order": names}
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
