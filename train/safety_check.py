"""Hardware-safety check of an RX policy in plain MuJoCo: play_mujoco's model and RX-28 motor model (sysID), with
the servo/bracket clearance boxes of sim/check_collisions.py watched for self-collision.

    cd train && .venv/bin/python safety_check.py --getup            # newest get-up checkpoint
    .venv/bin/python safety_check.py --ckpt logs/rsl_rl/xl_duck_rx_velocity/<run>/model_N.pt

Episodes. Get-up: shoved over from standing (1.5 m/s sideways / back / forward at 1 s) and started from 6 settled
lying poses, 6 s each. Walking: walk 0.2 m/s, turn 0.5 rad/s, walk+turn, stand, and a 0.8 m/s shove while
standing, 8 s each. Exit 1 if any limit below is broken or an episode doesn't end standing.

Limits (per joint, any episode):
  driven speed    peak joint speed while the motor drives the motion (tau*qd > 0). Steady motion (walk, turn,
                  stand): <= 80 % of no-load speed. Recovery bursts (shoved, getting up): <= no-load speed;
                  catching a shove or getting up takes short full-speed bursts, and capping them below the
                  servo's own limit made the get-up give up (rx_getup_safe4) and the shove step faster, not
                  slower (rx_walk_safe3). The other limits apply to bursts in full.
                  Back-driven speed (impacts) is reported, not limited: the motor can only brake it.
  stall run       longest stretch at >= 95 % stall torque, <= 0.5 s (heat, gearbox).
  hold torque     RMS torque over the last 2 s of a zero-command episode (standing still), <= 30 % stall: the
                  RX-28 heats up holding more than a fraction of stall. Walking episodes: reported, not limited.
  self-collision  servo/bracket boxes (conservative: horns included) penetrating each other, <= 2 mm.
  limit margin    closest approach to a joint's MJCF range, >= 3 deg (hard stops).
  jitter          RMS change of the servo target per 20 ms step over the same still window, <= 0.01 rad
                  (zero-command episodes; walking reports its gait's target steps).
Targets go through what the controller does: the policy's joint box, then robot.SelfCollisionFilter. "filter" is
the share of steps it had to step in: training has no filter, so a policy that leans on it is not what it learned.
ponytail: no backlash or command delay here (training has both); thresholds are judgement calls, not datasheet.
"""
import argparse
import sys

import mujoco
import numpy as np

import play_mujoco as P

R = P.R
NAMES = ("left_hip_yaw left_hip_roll left_hip_pitch left_knee left_ankle right_hip_yaw right_hip_roll right_hip_pitch "
         "right_knee right_ankle neck_pitch head_pitch head_yaw head_roll mouth").split()
LIMITS = dict(driven_speed=0.8 * R.RX_V0, burst_speed=R.RX_V0, stall_run=0.5, hold=0.3, penetration=0.002, margin=np.radians(3), jitter=0.01)
STEP = P.DT * P.DECIMATION


def part(m, g):
    return m.geom(g).name.removeprefix("box_").removeprefix("brk_").partition("~")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--getup", action="store_true")
    args = ap.parse_args()
    ckpt = args.ckpt or P.latest_ckpt("xl_duck_rx_getup" if args.getup else "xl_duck_rx_velocity")
    pol = P.Policy(ckpt)
    m = P.build_model(course=False, getup=args.getup)
    d = mujoco.MjData(m)
    filt = R.SelfCollisionFilter(NAMES)                       # as the controller runs it; also measures contacts
    pm = filt.m
    qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in NAMES])
    dadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in NAMES])
    act = np.array([m.actuator(n).id for n in NAMES])
    rng_lo, rng_hi = m.jnt_range[[m.joint(n).id for n in NAMES]].T
    box = R.joint_box_rx(getup=args.getup)                     # targets clamped as in training and in the controller
    box_lo, box_hi = np.array([box[n][0] for n in NAMES]), np.array([box[n][1] for n in NAMES])
    trunk, key = m.body("trunk").id, m.key("home").id
    s_lin, s_ang = m.sensor("imu_lin_vel").adr[0], m.sensor("imu_ang_vel").adr[0]
    floor = m.geom("floor").id
    body_geoms = {g for g in range(m.ngeom) if m.geom(g).name.startswith("col_")}

    lying = np.load(P.HERE / "src" / "xl_duck_rl" / "lying_poses_rx.npz")
    ly_names = list(lying["joint_names"])
    if args.getup:
        eps = [(f"shove {n}", dict(push=v, cmd=(0, 0, 0)), 6.0) for n, v in
               (("sideways", (0, 1.5)), ("back", (-1.5, 0)), ("forward", (1.5, 0)))]
        eps += [(f"lying #{k}", dict(lie=k, cmd=(0, 0, 0)), 6.0) for k in range(0, 600, 100)]
    else:
        eps = [("walk 0.2 m/s", dict(cmd=(0.2, 0, 0)), 8.0), ("turn 0.5 rad/s", dict(cmd=(0, 0, 0.5)), 8.0),
               ("walk+turn", dict(cmd=(0.15, 0, 0.5)), 8.0), ("stand", dict(cmd=(0, 0, 0)), 8.0),
               ("stand, shoved 0.8 m/s", dict(cmd=(0, 0, 0), push=(0, 0.8)), 8.0)]

    print(f"policy: {ckpt}")
    print(f"{'episode':22s} {'driven':>7s} {'backdr':>7s} {'stall':>6s} {'hold':>5s} {'pen mm':>7s} {'margin':>7s} "
          f"{'jitter':>7s} {'impact':>7s} {'filter':>6s} {'end':>9s}  worst joint / parts")
    worst = dict(driven_speed=0, burst_speed=0, stall_run=0, hold=0, penetration=0, margin=np.inf, jitter=0)
    pairs, margins, stood = {}, {}, True                                # over all episodes: part pair -> mm, joint -> deg
    for name, kw, secs in eps:
        mujoco.mj_resetDataKeyframe(m, d, key)
        q0 = d.qpos[qadr].copy()
        if "lie" in kw:
            k = kw["lie"]
            d.qpos[2], d.qpos[3:7] = lying["root_z"][k], lying["root_quat"][k]
            d.qpos[qadr] = [lying["joint_pos"][k][ly_names.index(n)] for n in NAMES]
        mujoco.mj_forward(m, d)
        cmd, last, prev_target, hits = np.array(kw["cmd"], float), np.zeros(15), None, 0
        safe = d.qpos[qadr].copy()                             # last target the filter passed
        n = int(secs / STEP)
        still = n - int(2.0 / STEP)
        driven, backdr, run, stall_run = np.zeros(15), np.zeros(15), np.zeros(15), np.zeros(15)
        hold_sq, jit_sq, n_still, pen, pen_pair, margin, impact = np.zeros(15), 0.0, 0, 0.0, "", np.inf, 0.0
        for i in range(n):
            if "push" in kw and i == int(1.0 / STEP):
                d.qvel[0:2] += kw["push"]
            g = d.xmat[trunk].reshape(3, 3).T @ np.array([0, 0, -1.0])
            obs = np.concatenate([d.sensordata[s_lin:s_lin + 3], d.sensordata[s_ang:s_ang + 3], g,
                                  d.qpos[qadr] - q0, d.qvel[dadr], last, cmd])
            last = pol(obs)
            target, hit = filt.filter(np.clip(q0 + P.ACTION_SCALE * last, box_lo, box_hi), safe)
            safe, hits = target, hits + hit
            for _ in range(P.DECIMATION):
                qd = d.qvel[dadr].copy()
                tau = R.RX_KP * (target - d.qpos[qadr]) - R.RX_KD * qd
                tau = np.clip(tau, R.RX_STALL * (-1 - qd / R.RX_V0), R.RX_STALL * (1 - qd / R.RX_V0))
                tau = np.clip(tau, -R.RX_STALL, R.RX_STALL)
                d.ctrl[act] = tau
                mujoco.mj_step(m, d)
                sp = np.abs(qd)
                driven = np.maximum(driven, np.where(tau * qd > 0, sp, 0))
                backdr = np.maximum(backdr, np.where(tau * qd <= 0, sp, 0))
                run = np.where(np.abs(tau) >= 0.95 * R.RX_STALL, run + P.DT, 0)
                stall_run = np.maximum(stall_run, run)
                if i >= still:
                    hold_sq += tau ** 2
                    n_still += 1
            if i >= still and prev_target is not None:
                jit_sq += np.mean((target - prev_target) ** 2)
            prev_target = target
            q = d.qpos[qadr]
            jm = np.minimum(q - rng_lo, rng_hi - q)
            margin = min(margin, jm.min())
            for j in np.where(jm < LIMITS["margin"])[0]:
                margins[NAMES[j]] = min(margins.get(NAMES[j], np.inf), jm[j])
            for depth, g1, g2 in filt.contacts(qpos=d.qpos):
                pp = " <-> ".join(sorted((part(pm, g1), part(pm, g2))))
                pairs[pp] = max(pairs.get(pp, 0), depth)
                if depth > pen:
                    pen, pen_pair = depth, pp
            f6 = np.zeros(6)
            for j, c in enumerate(d.contact[:d.ncon]):
                if {c.geom1, c.geom2} & body_geoms and floor in (c.geom1, c.geom2):
                    mujoco.mj_contactForce(m, d, j, f6)
                    impact = max(impact, f6[0])
        up_end = d.xmat[trunk][8]
        end = "standing" if up_end > 0.95 and d.xpos[trunk][2] > 0.8 * R.HOME_Z_RX else f"up {up_end:+.2f}"
        stood &= end == "standing"
        hold = np.sqrt(hold_sq / max(n_still, 1)) / R.RX_STALL
        jitter = np.sqrt(jit_sq / max(n - still - 1, 1))
        speed_key = "burst_speed" if args.getup or "push" in kw else "driven_speed"   # recovery burst or steady
        row = {speed_key: driven.max(), "stall_run": stall_run.max(), "penetration": pen, "margin": margin}
        if not cmd.any():                                  # standing still at the end: holding and chatter apply
            row.update(hold=hold.max(), jitter=jitter)
        for k, v in row.items():
            worst[k] = min(worst[k], v) if k == "margin" else max(worst[k], v)
        bad = [NAMES[int(np.argmax(driven))]] if driven.max() > LIMITS[speed_key] else []
        bad += [f"stall {NAMES[int(np.argmax(stall_run))]}"] if stall_run.max() > LIMITS["stall_run"] else []
        bad += [f"hold {NAMES[int(np.argmax(hold))]}"] if "hold" in row and hold.max() > LIMITS["hold"] else []
        bad += ["jitter"] if row.get("jitter", 0) > LIMITS["jitter"] else []
        bad += [pen_pair] if pen > LIMITS["penetration"] else []
        print(f"{name:22s} {driven.max():7.2f} {backdr.max():7.2f} {stall_run.max():6.2f} {hold.max():5.2f} "
              f"{pen * 1000:7.1f} {np.degrees(margin):6.1f}° {jitter:7.4f} {impact:6.0f}N {hits / n:6.1%} {end:>9s}  {', '.join(bad)}", flush=True)
    fails = [k for k, v in worst.items() if (v < LIMITS[k] if k == "margin" else v > LIMITS[k])]
    fails += [] if stood else ["not standing at the end of every episode"]
    print("units: rad/s, rad/s, s, x stall, mm, deg, rad/step, N (body on floor)")
    over = {k: v for k, v in pairs.items() if v > LIMITS["penetration"]}
    if over:
        print("self-collisions over the limit:", ", ".join(f"{k} {v * 1000:.0f} mm" for k, v in sorted(over.items(), key=lambda x: -x[1])))
    if margins:
        print("joints within 3 deg of / past their range:", ", ".join(f"{k} {np.degrees(v):+.1f}°" for k, v in sorted(margins.items(), key=lambda x: x[1])))
    print("PASS" if not fails else f"FAIL: {', '.join(fails)}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
