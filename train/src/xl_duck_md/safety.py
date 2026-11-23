"""Servo-safety check of xl_duck_md policies in plain MuJoCo (play.py's Robot, allcollisions model, RX-28 sysID motor):
safety_check.py's limits for the 14-joint MicroDuck-layout policies (that script drives the old 15-joint obs).

    cd train && .venv/bin/python -m xl_duck_md.safety                      # policies/md_walk.pt + md_stand.pt
    .venv/bin/python -m xl_duck_md.safety --walk policies/md_walk_small.pt

Walk: 0.2 / 0.4 m/s, turn ±0.5 / 1.0 rad/s, walk+turn, stand, stand shoved 0.8 m/s (8 s each). Stand: from sit, back,
front, side (6 s each). Per joint, worst over the episode: driven speed (tau*qd > 0; steady <= 80 % no-load, bursts =
shoved / getting up <= no-load), back-driven speed (reported), longest run at >= 95 % stall (<= 0.5 s), RMS torque over
the last 2 s when the command is zero (<= 30 % stall), target jitter over the same window (<= 0.01 rad/step), closest
approach to the joint range (the servo angle limit; targets are clipped to it, so 0 means pressing on it), torque the
range carries as a hard stop (<= 10 % stall: the MJCF range is a stop, the robot has only the servo there), and the
deepest robot-robot contact (<= 2 mm), plus the share of the episode spent >= 50 % stall (heat).
Servo model: play.Robot.servo (backlash, MICRODUCK_SERVO_FIT / SUPPLY_V / MOUTH when set). Stall shares are of the stall at
the supply (RX_STALL x STALL_X). ponytail: no command delay or temperature model; thresholds are safety_check.py's
judgement calls.
"""
import argparse
import sys

import mujoco
import numpy as np

from xl_duck_md import robot as R
from xl_duck_md.play import DECIMATION, DT, Policy, Robot

rx = R.rx
# no-load top speed: RX_V0 is the back-EMF term alone; the servo's viscous loss and friction bring it to 7.2 rad/s
# (fleet mean S / damping 7.64 before friction)
NOLOAD = (rx.RX_STALL - rx.RX_FRICTION) / (rx.RX_KD + rx.RX_VISCOUS)
LIM = dict(driven=0.8 * NOLOAD, burst=NOLOAD, stall_run=0.5, hold=0.3, pen=0.002, jitter=0.01, stop=0.1)
STEP = DT * DECIMATION
STALL = rx.RX_STALL * R.STALL_X   # the stall torque at MICRODUCK_SUPPLY_V


def run(rob, pol, start, cmd, secs, push=None):
    m, d = rob.m, rob.d
    rob.reset(start)
    robot_geoms = set(rob.colliding)
    n, still = int(secs / STEP), int(secs / STEP) - int(2.0 / STEP)
    k = len(rob.dadr)
    driven, backdr, runs, stall_run, hot = (np.zeros(k) for _ in range(5))
    hold_sq, jit_sq, n_hold, pen, pair, margin, prev = np.zeros(k), 0.0, 0, 0.0, "", np.full(k, np.inf), None
    fast, stop = np.zeros(k), np.zeros(k)
    jidx = {m.joint(n).id: i for i, n in enumerate(R.JOINT_ORDER)}
    for i in range(n):
        if push is not None and i == int(1.0 / STEP):
            d.qvel[0:2] += push
        rob.last = pol(rob.obs(cmd))
        target = np.clip(rob.home + rob.last, rob.goal_lo, rob.goal_hi)
        rob.mouth_tick()
        for _ in range(DECIMATION):          # play.Robot.step (its servo model: backlash, fitted gains, supply), torques kept
            qd = d.qvel[rob.dadr].copy()     # the motor side: the servo joint, not through the backlash
            rob.servo(target)
            tau = d.qfrc_applied[rob.dadr].copy()
            mujoco.mj_step(m, d)
            sp = np.abs(qd)
            driven = np.maximum(driven, np.where(tau * qd > 0, sp, 0))
            backdr = np.maximum(backdr, np.where(tau * qd <= 0, sp, 0))
            runs = np.where(np.abs(tau) >= 0.95 * STALL, runs + DT, 0)
            stall_run = np.maximum(stall_run, runs)
            hot += np.abs(tau) >= 0.5 * STALL
            fast += (tau * qd > 0) & (sp > LIM["driven"])
            if i >= still:
                hold_sq += tau ** 2
                n_hold += 1
        if i >= still and prev is not None:
            jit_sq += np.mean((target - prev) ** 2)
        prev = target
        q = d.qpos[rob.qadr]
        margin = np.minimum(margin, np.minimum(q - rob.goal_lo, rob.goal_hi - q))
        for e in range(d.nefc):                  # torque the MJCF range carries as a hard stop (the servo has none)
            if d.efc_type[e] == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT and d.efc_id[e] in jidx:
                stop[jidx[d.efc_id[e]]] = max(stop[jidx[d.efc_id[e]]], abs(d.efc_force[e]) / STALL)
        for c in d.contact[:d.ncon]:
            if c.geom1 in robot_geoms and c.geom2 in robot_geoms and -c.dist > pen:
                pen, pair = -c.dist, " / ".join(sorted(m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2)))
    return dict(driven=driven, backdr=backdr, stall_run=stall_run, hot=hot / (n * DECIMATION),
                hold=np.sqrt(hold_sq / max(n_hold, 1)) / STALL, jitter=np.sqrt(jit_sq / max(n - still - 1, 1)),
                margin=margin, pen=pen, pair=pair, fast=fast * DT, stop=stop, up=rob.standing())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walk", default="policies/md_walk.pt")
    ap.add_argument("--stand", default="policies/md_stand.pt")
    ap.add_argument("--v0", type=float, default=None, help="back-EMF speed rad/s of the motor model (default 8.25; 7.25 tops out at 6.4 rad/s)")
    args = ap.parse_args()
    if args.v0:
        rx.RX_V0 = args.v0      # the motor model only; the speed limits stay on the nominal servo
    rob = Robot("velstand")
    names = [n.replace("left_", "L ").replace("right_", "R ") for n in R.JOINT_ORDER]
    walk, stand = Policy(args.walk), Policy(args.stand)
    eps = [("walk 0.2 m/s", walk, "stand", (0.2, 0, 0), 8, None, False), ("walk 0.4 m/s", walk, "stand", (0.4, 0, 0), 8, None, False),
           ("turn +0.5", walk, "stand", (0, 0, 0.5), 8, None, False), ("turn -1.0", walk, "stand", (0, 0, -1.0), 8, None, False),
           ("walk+turn", walk, "stand", (0.2, 0, 0.5), 8, None, False), ("stand", walk, "stand", (0, 0, 0), 8, None, False),
           ("stand, shoved 0.8", walk, "stand", (0, 0, 0), 8, (0, 0.8), True)]
    eps += [(f"get up from {s}", stand, s, (0, 0, 0), 6, None, True) for s in ("sit", "back", "front", "side")]
    print(f"walk {args.walk}, stand {args.stand}, no-load top speed "
          f"{(rx.RX_STALL - rx.RX_FRICTION) / (rx.RX_STALL / rx.RX_V0 + rx.RX_VISCOUS):.2f} rad/s (limits on {NOLOAD:.2f})")
    print(f"{'episode':20s} {'driven':>13s} {'backdr':>6s} {'stall s':>16s} {'>50%':>5s} {'hold':>11s} {'jitter':>7s} "
          f"{'margin':>15s} {'stop':>5s} {'pen mm':>6s} {'end':>5s}  over the limit")
    fails = []
    for name, pol, start, cmd, secs, push, burst in eps:
        r = run(rob, pol, start, np.array(cmd, float), secs, push)
        zero = not any(cmd)
        sp_lim = LIM["burst" if burst else "driven"]
        j = {k: int(np.argmax(r[k])) for k in ("driven", "stall_run", "hot", "hold", "stop")} | {"margin": int(np.argmin(r["margin"]))}
        bad = [f"speed {names[j['driven']]} ({r['fast'].max():.2f} s above 80 %)"] if r["driven"].max() > sp_lim else []
        bad += [f"stall {names[j['stall_run']]}"] if r["stall_run"].max() > LIM["stall_run"] else []
        bad += [f"hold {names[j['hold']]}"] if zero and not burst and r["hold"].max() > LIM["hold"] else []
        bad += ["jitter"] if zero and not burst and r["jitter"] > LIM["jitter"] else []
        bad += [f"self-contact {r['pair']}"] if r["pen"] > LIM["pen"] else []
        bad += [f"stop {names[j['stop']]} {r['stop'].max():.0%} stall"] if r["stop"].max() > LIM["stop"] else []
        bad += ["not standing"] if not r["up"] else []
        fails += [f"{name}: {b}" for b in bad]
        print(f"{name:20s} {r['driven'].max():4.1f} {names[j['driven']]:>8s} {r['backdr'].max():6.1f} "
              f"{r['stall_run'].max():4.2f} {names[j['stall_run']]:>11s} {r['hot'].max():5.0%} "
              f"{r['hold'].max():4.2f} {names[j['hold']]:>6s} {r['jitter']:7.4f} "
              f"{np.degrees(r['margin'].min()):5.1f}° {names[j['margin']]:>8s} {r['stop'].max():5.0%} {r['pen'] * 1000:6.1f} "
              f"{'up' if r['up'] else 'DOWN':>5s}  {', '.join(bad)}", flush=True)
    print(f"units: rad/s, rad/s, s at >= 95 % stall, share of time >= 50 % stall, RMS x stall "
          f"(zero command, last 2 s), rad/step, deg to the servo limit, "
          f"x stall carried by the joint range as a hard stop (the servo has none: on the robot the servo carries it), mm")
    print("PASS" if not fails else "FAIL:\n  " + "\n  ".join(fails))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
