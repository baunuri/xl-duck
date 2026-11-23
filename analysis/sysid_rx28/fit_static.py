"""Static stage of the servo refit: per joint class, the servo stiffness (kp x RX_KP) that makes the sim's robot,
standing in its stance on the floor (firmware hold: goals = home), sag at each joint as the real one does
(installed/<date>/stance.json, encoder - goal in joint coordinates). The dynamic fit could not tell stiffness from
damping (chirp / steps); standing sag pins stiffness. Runs with the fitted servo model on (MICRODUCK_SERVO_FIT=1:
dead band, backlash per joint), 12 V (MICRODUCK_SUPPLY_V=12) and the CAD COM (MICRODUCK_COM_X=0).

    cd train && MICRODUCK_BACKLASH=1 MICRODUCK_SERVO_FIT=1 MICRODUCK_SUPPLY_V=12 MICRODUCK_COM_X=0 \\
        .venv/bin/python ../analysis/sysid_rx28/fit_static.py [DATA_DIR]
Writes DATA_DIR/fit_static.json: {class: kp_x}, the sim's sag per joint and its stance pitch.
"""
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../train/src"))
from xl_duck_md import play, robot as R   # noqa: E402

CLASSES = ["hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle", "neck_pitch", "head_pitch"]
FIT = [i for i, n in enumerate(R.JOINT_ORDER) if any(n.endswith(c) for c in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"))
       or n in ("neck_pitch",)]   # the loaded joints the fit matches (head pitch carries little: its kp only follows)


class Hold:   # the firmware's hold: every goal at home
    mean = torch.zeros(1, 61); enc = None

    def __call__(self, o):
        return np.zeros(14)


def cls_of(n):
    return next(c for c in CLASSES if n.endswith(c)) if any(n.endswith(c) for c in CLASSES) else None


def stand(kpx):
    kp0 = R.KP_V.copy()
    for i, n in enumerate(R.JOINT_ORDER):
        c = cls_of(n)
        if c:
            R.KP_V[i] = kpx[CLASSES.index(c)]
    rob = play.Robot("walk"); rob.reset("stand")
    errs, pitch = [], []
    for i in range(200):   # 4 s
        rob.step(Hold(), np.zeros(3))
        if i >= 150:
            errs.append(rob.enc()[0] - rob.home)
            g = rob.d.xmat[1].reshape(3, 3).T @ np.array([0, 0, -1.0]); pitch.append(np.degrees(np.arctan2(g[0], -g[2])))
    R.KP_V[:] = kp0
    return np.mean(errs, 0), float(np.mean(pitch)), rob.fallen()


def main():
    from scipy.optimize import minimize
    data = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.join(HERE, "installed/*")))[-1]
    st = json.load(open(os.path.join(data, "stance.json")))
    assert st["joints"] == list(R.JOINT_ORDER)
    meas = np.array(st["err_rad"])
    x0 = np.log([R.SERVO_FIT["kp"].get(f"left_{c}", R.SERVO_FIT["kp"].get(c, 1.0)) if R.SERVO_FIT else 1.0 for c in CLASSES])

    def cost(x):
        e, _, fell = stand(np.exp(x))
        return float(np.degrees(np.sqrt(np.mean((e[FIT] - meas[FIT]) ** 2)))) + (10.0 if fell else 0.0)

    print(f"start (dynamic-fit kp): sag RMS error {cost(x0):.2f} deg")
    res = minimize(cost, x0, method="Nelder-Mead", options={"maxfev": 200, "xatol": 0.01, "fatol": 0.005,
                                                              "initial_simplex": np.vstack([x0] + [x0 + 0.5 * np.eye(len(x0))[i] for i in range(len(x0))])})
    kpx = np.exp(res.x)
    e, pitch, fell = stand(kpx)
    out = {"kp_x": dict(zip(CLASSES, kpx.round(3).tolist())), "sag_rms_deg": res.fun, "sim_pitch_deg": pitch,
           "real_imu_pitch_deg": st["imu_pitch_deg"], "fell": bool(fell),
           "per_joint_deg": {n: [round(float(np.degrees(a)), 2), round(float(np.degrees(b)), 2)] for n, a, b in zip(R.JOINT_ORDER, e, meas)}}
    json.dump(out, open(os.path.join(data, "fit_static.json"), "w"), indent=1)
    print(f"fitted: sag RMS error {res.fun:.2f} deg | sim stance pitch {pitch:+.1f} (real IMU {st['imu_pitch_deg']:+.1f})")
    for c, k in out["kp_x"].items():
        print(f"  {c:11s} kp x{k:.2f}")
    print("per joint sag, sim / real (deg):")
    for n, (a, b) in out["per_joint_deg"].items():
        print(f"  {n:16s} {a:+5.2f} / {b:+5.2f}")


if __name__ == "__main__":
    main()
