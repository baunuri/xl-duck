"""Stance study (run: .venv/bin/python sim/optimize_stance.py). Sweep stance (hip height ratio x hip roll-in), trunk pitch/hip/knee/neck free (SLSQP, COM over
feet, clearances), objective = sum (tau/stall)^2 over double support + each single support.
Then hold the best poses in MuJoCo and read the real actuator torques (contacts included)."""
import sys, numpy as np, mujoco
sys.path.insert(0, "sim")
import build_mjcf as B
from scipy.optimize import minimize

m = mujoco.MjModel.from_xml_path("sim/scene_xl_duck_rx.xml")
st = B.Stance(m)
straight = st.hip_height(np.zeros(5))
SUP = ({s: 0.5 for s in B.SIDES}, {"left": 1.0}, {"right": 1.0})

def cost(x):
    st.qpos(x)
    return sum(sum((t / st.stall[j]) ** 2 for j, t in B.static_torques(m, st.d, sup).items()) for sup in SUP)

def worst(x):
    st.qpos(x)
    return max(abs(t) / st.stall[j] for sup in SUP for j, t in B.static_torques(m, st.d, sup).items())

def fit(ratio, roll):
    cons = [dict(type="eq", fun=st.com_x_err), dict(type="eq", fun=lambda x: st.hip_height(x) - ratio * straight),
            dict(type="ineq", fun=lambda x: st.clearances(x) - st.min_gap)]
    best = None
    for k0 in (-0.6, -0.3):
        r = minimize(cost, [0, -k0 / 2, k0, 0, -np.radians(roll)], method="SLSQP", constraints=cons,
                     bounds=[(-0.5, 0.5), (-1.5, 1.5), (-2, 2), (-1, 1), (-np.radians(roll),) * 2],
                     options=dict(maxiter=300, ftol=1e-10))
        if r.success and (best is None or r.fun < best.fun):
            best = r
    return best

def hold(x, secs=2.0):
    d = mujoco.MjData(m)
    q = st.qpos(x)
    d.qpos[:] = q
    d.qpos[2] += 0.002
    d.ctrl[:] = [q[m.jnt_qposadr[m.actuator_trnid[a][0]]] for a in range(m.nu)]
    taus = []
    for i in range(int(secs / m.opt.timestep)):
        mujoco.mj_step(m, d)
        if i * m.opt.timestep > secs - 0.5:
            taus.append(np.abs(d.actuator_force.copy()))
    up = d.xmat[1].reshape(3, 3)[2, 2]
    t = np.mean(taus, 0)
    stall = np.array([st.stall[m.joint(m.actuator_trnid[a][0]).name] for a in range(m.nu)])
    legs = [a for a in range(m.nu) if m.joint(m.actuator_trnid[a][0]).name.startswith(("left", "right"))]
    return up > 0.95, (t[legs] / stall[legs]).max(), ((t[legs] / stall[legs]) ** 2).sum()

rows = []
for ratio in (0.80, 0.85, 0.90, 0.95, 0.98):
    for roll in (0, 2, 4, 6, 8):
        r = fit(ratio, roll)
        if r is None:
            print(f"ratio {ratio:.2f} roll {roll}: no fit"); continue
        ok, smax, ssq = hold(r.x)
        rows.append((ratio, roll, r.fun, worst(r.x), ok, smax, ssq, r.x))
        print(f"ratio {ratio:.2f} roll {roll}: static cost {r.fun:.3f} worst {worst(r.x):.0%} | sim {'stands' if ok else 'FALLS'} "
              f"legs max {smax:.0%} sumsq {ssq:.3f} | trunk {np.degrees(r.x[0]):+.1f} hip {np.degrees(r.x[1]):+.1f} "
              f"knee {np.degrees(r.x[2]):+.1f} neck {np.degrees(r.x[3]):+.1f}", flush=True)
