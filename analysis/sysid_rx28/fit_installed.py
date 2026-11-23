"""Fit the sim's servo model to the installed-servo sysid data (tools/sysid_run.py, analysis/sysid_rx28/installed/<date>/).

Per joint and setting (slope / dead band): the sim's robot (play.py's RX-28 model, backlash hinges) hangs with the trunk
fixed and gravity along the IMU's recorded direction; every other joint holds its stance goal; the tested joint replays
the recorded goals (400 Hz, the physics rate here). The measured encoder position (servo + hinge) is matched by scaling
the servo's kp and kd, adding joint friction, scaling the backlash gap and a goal delay (the dead band is the known
register value: inside it the servo does not drive). Fitted on chirp + steps, checked on the slow sweep.

    cd train && MICRODUCK_BACKLASH=1 .venv/bin/python ../analysis/sysid_rx28/fit_installed.py [DATA_DIR] [--jobs 8]
Writes DATA_DIR/fit.json and prints a table (RMS counts: CAD/default model vs fitted).
"""
import glob
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../train/src"))
UNIT = np.radians(0.2933)
HZ = 400

H = open(os.path.join(HERE, "../../firmware/duck/policy.h")).read()
NAMES = re.search(r"// policy joint order: (.*)", H).group(1).split()
arr = lambda k: [int(x) for x in re.search(rf"{k}\[14\] = \{{([^}}]*)\}}", H).group(1).split(",")]
ID2J = {i: (n, d, z) for i, n, d, z in zip(arr("pol_id"), NAMES, arr("pol_dir"), arr("pol_zero"))}


def load(path):
    lines = open(path).read().splitlines()
    meta = json.loads(lines[0][2:])
    d = np.array([[float(x) for x in l.split(",")[:3]] for l in lines[1:]])
    return meta, d


class Rig:
    def __init__(self):
        import mujoco
        from xl_duck_md import play, robot as R
        self.mj, self.R, self.play = mujoco, R, play
        self.rob = play.Robot("walk")
        self.m, self.d = self.rob.m, self.rob.d
        self.m.opt.timestep = 1.0 / HZ
        self.fric0 = self.m.dof_frictionloss.copy()
        self.range0 = self.m.jnt_range.copy()
        names = [self.m.joint(j).name for j in range(self.m.njnt)]
        self.hinge = {n: names.index(f"passive_{n}_backlash") for n in R.JOINT_ORDER if f"passive_{n}_backlash" in names}

    def run(self, jname, goal_q, q0, grav, p, margin):
        """Simulated encoder angle of joint jname (rad) at each recorded sample; p = (kp x, kd x, +friction N*m,
        backlash x, delay s)."""
        m, d, R, rob = self.m, self.d, self.R, self.rob
        kps, kds, fr, bls, dly = p
        k = R.JOINT_ORDER.index(jname)
        m.dof_frictionloss[:] = self.fric0
        m.dof_frictionloss[rob.dadr[k]] = self.fric0[rob.dadr[k]] + fr
        m.jnt_range[:] = self.range0
        if jname in self.hinge:
            m.jnt_range[self.hinge[jname]] = self.range0[self.hinge[jname]] * bls
        m.opt.gravity[:] = 9.81 * np.asarray(grav) / np.linalg.norm(grav)
        self.mj.mj_resetData(m, d)
        d.qpos[3:7] = (1, 0, 0, 0)
        d.qpos[rob.qadr] = rob.home
        d.qpos[rob.qadr[k]] = q0
        n = len(goal_q)
        t = np.arange(n) / HZ
        tgt_k = np.interp(t - dly, t, goal_q)
        lim, v0 = R.rx.RX_STALL, R.rx.RX_V0
        kp = np.full(14, R.rx.RX_KP); kp[k] *= kps
        kd = np.full(14, R.rx.RX_KD); kd[k] *= kds
        out = np.empty(n)
        tgt = rob.home.copy()
        for i in range(-int(0.5 * HZ), n):   # 0.5 s settle on the first goal, then the replay
            tgt[k] = tgt_k[max(i, 0)]
            q, qd = rob.enc()
            e = tgt - q
            ptm = np.where(np.abs(e) <= margin * UNIT, 0.0, e)   # the dead band: no drive inside it
            tau = kp * ptm - kd * qd
            tau = np.clip(tau, lim * (-1 - qd / v0), lim * (1 - qd / v0))
            d.qfrc_applied[:] = 0
            d.qfrc_applied[rob.dadr] = np.clip(tau, -lim, lim)
            d.qpos[0:3] = (0, 0, 1.0); d.qpos[3:7] = (1, 0, 0, 0); d.qvel[0:6] = 0   # trunk held by the fixture
            self.mj.mj_step(m, d)
            if i >= 0:
                out[i] = rob.enc()[0][k]
        return out


RIG = None


def job(args):
    global RIG
    jid, files = args
    from scipy.optimize import minimize
    if RIG is None:
        RIG = Rig()
    jname, sign, zero = ID2J[jid]
    tests = {}
    for f in files:
        meta, d = load(f)
        g = sign * (d[:, 0] - zero) * UNIT
        pos = np.where(d[:, 1] >= 0, sign * (d[:, 1] - zero) * UNIT, np.nan)
        tests[meta["k"]] = (g, pos, meta)
    meta = next(iter(tests.values()))[2]
    grav, margin = meta["imu_before"]["grav"], meta["mg"]

    def rms(p, keys):
        e = []
        for kk in keys:
            g, pos, _ = tests[kk]
            q0 = pos[~np.isnan(pos)][0]
            sim = RIG.run(jname, g, q0, grav, p, margin)
            ok = ~np.isnan(pos)
            e.append((sim[ok] - pos[ok]) / UNIT)
        return float(np.sqrt(np.mean(np.concatenate(e) ** 2)))

    KPF = os.environ.get("FIT_KP")   # json {class: kp_x}: stiffness fixed (the static stage), fit the other four
    kp_fixed = None
    if KPF:
        cls = jname.replace("left_", "").replace("right_", "")
        kp_fixed = json.loads(KPF).get(cls)

    def unpack(x):
        if kp_fixed is not None:
            return (kp_fixed, np.exp(x[0]), max(0.0, x[1]), max(0.0, x[2]), max(0.0, x[3]))
        return (np.exp(x[0]), np.exp(x[1]), max(0.0, x[2]), max(0.0, x[3]), max(0.0, x[4]))

    fit_keys = [kk for kk in ("c", "s") if kk in tests]
    base = (1.0, 1.0, 0.0, 1.0, 0.010)   # the current play.py model (10 ms command delay)
    x0 = np.array([0.0, 0.0, 0.0, 1.0, 0.010])
    steps = np.array([0.4, 0.5, 0.05, 0.5, 0.012])   # kp x / kd x (log), friction N*m, backlash x, delay s
    if kp_fixed is not None:
        x0, steps = x0[1:] + np.array([0.7, 0, 0, 0]), steps[1:]
    nd = len(x0)
    simplex = np.vstack([x0] + [x0 + np.eye(nd)[i] * steps[i] for i in range(nd)])
    res = minimize(lambda x: rms(unpack(x), fit_keys), x0, method="Nelder-Mead",
                   options={"maxfev": 160, "xatol": 1e-3, "fatol": 0.02, "initial_simplex": simplex})
    p = unpack(res.x)
    out = {"id": jid, "joint": jname, "slope": meta["sl"], "margin": margin, "grav": grav,
           "kp_x": p[0], "kd_x": p[1], "friction_add": p[2], "backlash_x": p[3], "delay_ms": 1000 * p[4],
           "rms_default": {kk: rms(base, [kk]) for kk in tests}, "rms_fit": {kk: rms(p, [kk]) for kk in tests}}
    return out


def main():
    data = next((a for a in sys.argv[1:] if not a.startswith("--")), None) or sorted(glob.glob(os.path.join(HERE, "installed/*")))[-1]
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 8
    groups = {}
    for f in sorted(glob.glob(os.path.join(data, "*.csv"))):
        m = re.match(r"(\d+)_([csw])_sl(\d+)_mg(\d+)\.csv", os.path.basename(f))
        if m and int(m[1]) in ID2J:
            groups.setdefault((int(m[1]), int(m[3]), int(m[4])), []).append(f)
    only = {int(x) for x in sys.argv[sys.argv.index("--ids") + 1].split(",")} if "--ids" in sys.argv else None
    work = [(jid, files) for (jid, sl, mg), files in sorted(groups.items()) if only is None or jid in only]
    with Pool(jobs) as pool:
        res = pool.map(job, work)
    path = os.path.join(data, os.environ.get("FIT_OUT", "fit.json"))
    if only is not None and os.path.exists(path):   # merge: replace just the refitted joints
        res = [r for r in json.load(open(path)) if r["id"] not in only] + res
    json.dump(res, open(path, "w"), indent=1)
    print(f"{'joint':16s} {'sl':>3s} {'mg':>2s} | {'kp x':>5s} {'kd x':>5s} {'+fric':>6s} {'bl x':>5s} {'delay':>6s} | "
          f"RMS counts default -> fit: chirp / steps / sweep(check)")
    for r in res:
        rd, rf = r["rms_default"], r["rms_fit"]
        print(f"{r['joint']:16s} {r['slope']:3d} {r['margin']:2d} | {r['kp_x']:5.2f} {r['kd_x']:5.2f} {r['friction_add']:6.3f} "
              f"{r['backlash_x']:5.2f} {r['delay_ms']:5.1f}ms | " +
              " / ".join(f"{rd.get(k, float('nan')):5.1f}->{rf.get(k, float('nan')):4.1f}" for k in ("c", "s", "w")))
    print("written", os.path.join(data, "fit.json"))


if __name__ == "__main__":
    main()
