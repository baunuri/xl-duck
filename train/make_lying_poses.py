"""Settled lying poses for the get-up task's resets (env_cfg.reset_lying): the RX robot dropped in plain MuJoCo
in a random orientation with the training collision boxes, servos holding random targets inside the safety box
(robot.joint_box_rx(getup=True); torque on, as after a real fall), run until it comes to rest. Keeps poses that end lying
(trunk tilted > 45 deg) and free of self-collision (robot.SelfCollisionFilter's geometry, <= 1 mm).

    cd train && .venv/bin/python make_lying_poses.py          # -> src/xl_duck_rl/lying_poses_rx.npz
"""
import mujoco
import numpy as np

import play_mujoco as P

N, SECS = 2000, 2.5
OUT = P.HERE / "src" / "xl_duck_rl" / "lying_poses_rx.npz"


def main():
    m = P.build_model(course=False, getup=True)
    d = mujoco.MjData(m)
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    names = [m.joint(j).name for j in hinges]
    qadr = np.array([m.jnt_qposadr[j] for j in hinges])
    dadr = np.array([m.jnt_dofadr[j] for j in hinges])
    act = np.array([m.actuator(n).id for n in names])
    box = P.R.joint_box_rx(getup=True)
    lo, hi = np.array([box[n][0] for n in names]), np.array([box[n][1] for n in names])
    filt = P.R.SelfCollisionFilter(names)

    def self_colliding():
        return any(depth > 1e-3 for depth, _, _ in filt.contacts(qpos=d.qpos))
    key, trunk = m.key("home").id, m.body("trunk").id
    rng = np.random.default_rng(0)
    joints, root, kept, tries = [], [], 0, 0
    while kept < N:
        tries += 1
        mujoco.mj_resetDataKeyframe(m, d, key)
        target = np.clip(d.qpos[qadr] + rng.uniform(-0.6, 0.6, len(hinges)), lo, hi)
        d.qpos[qadr] = target
        d.qpos[2] += 0.2
        d.qpos[3:7] = P._quat_from_euler(rng.uniform(-np.pi, np.pi, 3))
        for _ in range(int(SECS / P.DT)):
            qd = d.qvel[dadr]
            tau = P.R.RX_KP * (target - d.qpos[qadr]) - P.R.RX_KD * qd
            tau = np.clip(tau, P.R.RX_STALL * (-1 - qd / P.R.RX_V0), P.R.RX_STALL * (1 - qd / P.R.RX_V0))
            d.ctrl[act] = np.clip(tau, -P.R.RX_STALL, P.R.RX_STALL)
            mujoco.mj_step(m, d)
        up = d.xmat[trunk][8]                                  # trunk z-axis . world z
        if np.abs(d.qvel).max() < 0.05 and up < 0.7 and not self_colliding():   # at rest, lying, no self-contact
            joints.append(d.qpos[qadr].copy())
            root.append(d.qpos[2:7].copy())                    # z, quat (wxyz)
            kept += 1
    np.savez(OUT, joint_names=np.array(names), joint_pos=np.array(joints, np.float32),
             root_z=np.array(root, np.float32)[:, 0], root_quat=np.array(root, np.float32)[:, 1:])
    print(f"{kept} lying poses of {tries} drops -> {OUT}")
    z = np.array(root)[:, 0]
    print(f"trunk z {z.min():.3f}..{z.max():.3f} m (median {np.median(z):.3f})")


if __name__ == "__main__":
    main()
