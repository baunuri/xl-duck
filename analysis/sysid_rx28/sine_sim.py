# Fixed-base hanging robot (pitched ~80 deg nose down), left knee follows the firmware's sine; same actuator as play.Robot.
import os, sys, numpy as np, mujoco
sys.path.insert(0, "src")
from xl_duck_md import play, robot as R
rx = R.rx; CNT = 0.2933 * np.pi / 180
kp_d = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
rob = play.Robot("walk", kp=kp_d, stall=0.79, speed=0.9); m, d = rob.m, rob.d
rob.reset("stand"); d.qpos[2] = 1.0; quat = np.zeros(4); mujoco.mju_euler2Quat(quat, np.array([0, np.radians(80), 0]), "xyz")
K = int(os.environ.get("JOINT", 3))  # 3 left knee, 2 left hip pitch
for cap in [0, 4]:
    R.SPEED_CAP = cap
    for amp in [40, 80]:
        ts, gs, ps = [], [], []
        target = rob.home.copy(); q0 = target.copy()
        for n in range(200):
            target[K] = q0[K] + amp * CNT * np.sin(2 * np.pi * 2 * n * 0.02)
            for k in range(play.DECIMATION):
                d.qpos[:3] = [0, 0, 1.0]; d.qpos[3:7] = quat; d.qvel[:6] = 0
                q, qd = rob.enc(); lim = rob.stall * rx.RX_STALL; v0 = rob.speed * rx.RX_V0
                tau = rob.kp * rx.RX_KP * (target - q) - rx.RX_KD * qd
                tau = np.clip(tau, lim * (-1 - qd / v0), lim * (1 - qd / v0))
                d.qfrc_applied[:] = 0; d.qfrc_applied[rob.dadr] = R.speed_governor(np.clip(tau, -lim, lim), qd, lim)
                mujoco.mj_step(m, d)
            ts.append(n * 0.02); gs.append(target[K]); ps.append(rob.enc()[0][K])
        t, g, p = (np.array(x)[50:] for x in (ts, gs, ps)); w = 4 * np.pi
        A = np.c_[np.sin(w * t), np.cos(w * t), np.ones_like(t)]
        cg, cp = (np.linalg.lstsq(A, x, rcond=None)[0] for x in (g, p))
        ph = (np.arctan2(cp[1], cp[0]) - np.arctan2(cg[1], cg[0]) + np.pi) % (2 * np.pi) - np.pi
        v = np.gradient(p, t)
        print(f"kp {kp_d} amp {amp} cap {cap}: gain {np.hypot(*cp[:2]) / np.hypot(*cg[:2]):.2f} lag {-ph / w * 1000:5.1f} ms peak v {np.abs(v).max():.2f}")
