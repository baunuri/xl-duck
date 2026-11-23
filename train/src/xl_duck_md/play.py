"""Drive an xl_duck_md policy (XlDuckMD-Velocity / StandUp / VelStand) in plain MuJoCo, real time, keys or gamepad.

    cd train && .venv/bin/python -m xl_duck_md.play                         # newest walking checkpoint
    .venv/bin/python -m xl_duck_md.play --task stand --start back          # newest stand expert, from lying on its back
    .venv/bin/python -m xl_duck_md.play --ckpt logs/rsl_rl/velstand/<run>/model_N.pt --push 1.0
    .venv/bin/python -m xl_duck_md.play --task walk --check 8               # headless scores, exit 1 on failure

The robot is robot.py's (MicroDuck names / joint order, mouth removed) in the task's collision family: walk ->
walk, stand / velstand -> allcollisions. Actuators: the RX-28 sysID model (PD + DC-motor torque-speed
limit) applied as joint torques at 200 Hz; policy at 50 Hz. Observation = MicroDuck's 61-D actor obs: gyro (3),
gravity in the trunk frame (3), joint pos - home (14), joint vel (14), last action (14), twist command (3),
head-pose command (4, zero = home), body-pose command (6, zero). Action scale 1.0 about home.
ponytail: no command delay, IMU misalignment or encoder bias here (training has them); no self-collision filter.

Controls (viewer): Up/Down forward/back, Left/Right turn, , / . sideways, Space stop, Backspace reset to --start.
Gamepad on /dev/input/js0: left stick moves, right stick turns, B resets, d-pad shoves (--push m/s, robot frame).
The stand task ignores the twist command (trained on zero).
"""
import argparse
import glob
import os
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

from xl_duck_md import robot as R

sys.path.insert(0, os.getcwd())
from play_mujoco import Joystick, Policy  # noqa: E402  (rsl_rl actor loader, xpad reader)

DT, DECIMATION = 0.005, 4
EXPERIMENT = {"walk": "velocity", "stand": "microduck_stand", "velstand": "velstand"}
FAMILY = {"walk": "walk", "stand": "allcollisions", "velstand": "allcollisions", "skate": "skate"}  # stand: as trained (2026-11-05)
CMD_MAX = dict(vx=float(os.environ.get("MICRODUCK_VX_MAX", 0.4)), vy=0.3, wz=1.0)   # the velocity cfg's command ranges
START_RPY = {"stand": (0, 0, 0), "sit": (0, 0, 0), "back": (0, -np.pi / 2, 0), "front": (0, np.pi / 2, 0),
             "side": (np.pi / 2, 0, 0)}


def latest_ckpt(task):
    return max(glob.glob(f"logs/rsl_rl/{EXPERIMENT[task]}/*/model_*.pt"), key=os.path.getmtime)


def task_of(ckpt):
    return next((t for t, e in EXPERIMENT.items() if f"/{e}/" in ckpt.replace(os.sep, "/")), "walk")


class Robot:
    def __init__(self, task, head_cmd=False, kp=1.0, stall=1.0, speed=1.0, family=None):
        self.kp, self.stall, self.speed = kp, stall, speed   # servo derates: x RX_KP, x RX_STALL, x RX_V0
        self.head_cmd = head_cmd  # MICRODUCK_HEAD_CMD nets: head joints (5..8) read as the last command
        self.m = R.sim_model(family or FAMILY[task], DT)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in R.JOINT_ORDER])
        self.dadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in R.JOINT_ORDER])
        self.home = np.array([R.rx.HOME_JOINTS_RX[n] for n in R.JOINT_ORDER])
        self.gyro = m.sensor("imu_ang_vel").adr[0]
        self.colliding = [g for g in range(m.ngeom) if m.geom_bodyid[g] and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.goal_lo, self.goal_hi = np.array([R.GOAL_RANGE[n] for n in R.JOINT_ORDER]).T   # servo angle limits
        if os.environ.get("MICRODUCK_PLAY_SOFT") == "1":   # a rug under the feet: the soft end of tasks.mdp.SOFT_FLOOR
            for g in ("left_foot_collision", "right_foot_collision"):
                m.geom_solref[m.geom(g).id] = (0.05, 1.5); m.geom_solimp[m.geom(g).id][2] = 0.005
        # backlash hinges (MICRODUCK_BACKLASH=1): the servo and the policy read servo + hinge (pot on the output shaft)
        bl = [m.joint(f"passive_{n}_backlash").id if f"passive_{n}_backlash" in [m.joint(j).name for j in range(m.njnt)]
              else None for n in R.JOINT_ORDER]
        self.bl = [i for i, b in enumerate(bl) if b is not None]
        self.bl_q = np.array([m.jnt_qposadr[b] for b in bl if b is not None], int)
        self.bl_d = np.array([m.jnt_dofadr[b] for b in bl if b is not None], int)
        # the mouth servo (MICRODUCK_MOUTH=1): held closed; MICRODUCK_PLAY_MOUTH=move moves it as training does
        self.mouth = m.joint("passive_mouth") if R.MOUTH else None
        self.mouth_move = os.environ.get("MICRODUCK_PLAY_MOUTH") == "move"
        self.mouth_tgt, self.mouth_t = 0.0, 0.0

    def enc(self):
        """Joint positions / velocities as the encoders read them (through the backlash hinges, if any)."""
        q, qd = self.d.qpos[self.qadr].copy(), self.d.qvel[self.dadr].copy()
        q[self.bl] += self.d.qpos[self.bl_q]; qd[self.bl] += self.d.qvel[self.bl_d]
        return q, qd

    def reset(self, start):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        q = self.home.copy()
        if start == "sit":
            q = np.array([R.SIT_JOINTS[n] for n in R.JOINT_ORDER])
        d.qpos[self.qadr] = q
        mujoco.mju_euler2Quat(d.qpos[3:7], np.array(START_RPY[start]), "xyz")
        d.qpos[2] = 1.0
        mujoco.mj_forward(m, d)
        floor = m.geom("floor").id
        gap = min(mujoco.mj_geomDistance(m, d, g, floor, 2.0, None) for g in self.colliding)
        d.qpos[2] -= gap - 0.002                          # closest collision geom 2 mm above the floor
        mujoco.mj_forward(m, d)
        self.last = self.prev = np.zeros(14)
        self.tick = 0                                     # policy steps since reset: the skate swizzle clock
        self.__dict__.pop("_target", None); self.__dict__.pop("_delay", None); self.__dict__.pop("_qprev", None)

    def obs(self, cmd):
        d = self.d
        g = d.xmat[1].reshape(3, 3).T @ np.array([0, 0, -1.0])
        q, qd = self.enc()
        # joint speed as the firmware: encoder position change over the last policy step (duck.ino), 0 on the first
        # step after a reset (MICRODUCK_PLAY_QD=true: the true instantaneous speed, the old behaviour)
        if os.environ.get("MICRODUCK_PLAY_QD") != "true":
            qp = getattr(self, "_qprev", None)
            qd = np.zeros(14) if qp is None else (q - qp) / (DT * DECIMATION)
            self._qprev = q.copy()
        q = q - self.home
        if self.head_cmd:
            q[5:9] = self.last[5:9]; qd[5:9] = (self.last[5:9] - self.prev[5:9]) / (DT * DECIMATION)
        return np.concatenate([d.sensordata[self.gyro:self.gyro + 3], g, q, qd, self.last, cmd, np.zeros(10)])

    def step(self, pol, cmd):
        o = self.obs(cmd)
        if pol.mean.numel() == 63:                           # skate swizzle clock (obs 61-62, tasks.mdp.gait_clock)
            ph = 2 * np.pi * R.SKATE_SWIZZLE_HZ * self.tick * DT * DECIMATION
            o = np.concatenate([o, [np.sin(ph), np.cos(ph)]])
        self.tick += 1
        self.prev, self.last = self.last, pol(o)
        target = np.clip(self.home + self.last, self.goal_lo, self.goal_hi)   # as the firmware / ServoDcMotorActuator
        rx = R.rx
        # command delay: the previous target holds for the first 2 physics steps (10 ms; training's rx.DELAY 1-3, the
        # firmware's ~7.5 ms policy + bus write; fitting real walk logs picked 10 ms, replay_logs 2026-10-29)
        # (R.PLAY_DELAY physics steps, MICRODUCK_DELAY's midpoint when set)
        if not hasattr(self, "_delay"): self._delay = R.CmdDelay()
        self.mouth_tick()
        for k in range(DECIMATION):
            self.servo(self._delay(target), self.kp, self.stall, self.speed)
            mujoco.mj_step(self.m, self.d)

    def servo(self, target, kp=1.0, stall=1.0, speed=1.0):
        """The RX-28 model as qfrc_applied for one physics step: PD on the encoder reading (fitted per-joint gains and
        dead band with MICRODUCK_SERVO_FIT), DC-motor torque-speed clip (stall / no-load speed at MICRODUCK_SUPPLY_V),
        speed governor; kp / stall / speed: derates. The mouth servo, if modelled, holds mouth_tgt."""
        rx = R.rx
        q, qd = self.enc()
        lim, v0 = stall * rx.RX_STALL * R.STALL_X, speed * rx.RX_V0 * R.V0_X
        e = target - q
        e = np.where(np.abs(e) <= R.DEADBAND, 0.0, e)   # the servo dead band (MICRODUCK_SERVO_FIT)
        tau = kp * rx.RX_KP * R.KP_V * e - rx.RX_KD * R.KD_V * qd
        tau = np.clip(tau, lim * (-1 - qd / v0), lim * (1 - qd / v0))
        self.d.qfrc_applied[:] = 0
        self.d.qfrc_applied[self.dadr] = R.speed_governor(np.clip(tau, -lim, lim), qd, lim)
        if self.mouth is not None:
            mq, mv = self.d.qpos[self.mouth.qposadr[0]], self.d.qvel[self.mouth.dofadr[0]]
            ml = rx.RX_STALL * R.STALL_X * R.MOUTH_TQ
            self.d.qfrc_applied[self.mouth.dofadr[0]] = np.clip(rx.RX_KP * (self.mouth_tgt - mq) - rx.RX_KD * mv, -ml, ml)

    def mouth_tick(self):
        """Once per policy step: with MICRODUCK_PLAY_MOUTH=move a new mouth goal every 0.2-3 s, closed half the time (as
        mdp.mouth_motion)."""
        if self.mouth is not None and self.mouth_move:
            self.mouth_t -= DT * DECIMATION
            if self.mouth_t <= 0:
                self.mouth_t = np.random.uniform(0.2, 3.0)
                self.mouth_tgt = 0.0 if np.random.rand() < 0.5 else np.random.uniform(0, R.MOUTH_OPEN)

    def tilt_deg(self):
        return np.degrees(np.arccos(np.clip(self.d.xmat[1][8], -1, 1)))

    def standing(self):
        """Up on its feet: trunk within 20 deg of vertical and at least 80 % of stand height."""
        return self.tilt_deg() < 20 and self.d.xpos[1][2] > 0.8 * R.STAND_Z

    def fallen(self):
        """Down: trunk tilted past 45 deg or below 60 % of stand height (a crouch is not a fall)."""
        return self.tilt_deg() > 45 or self.d.xpos[1][2] < 0.6 * R.STAND_Z


def check(rob, pol, task, secs):
    n, ok = int(secs / (DT * DECIMATION)), True
    if task in ("walk", "velstand"):
        for name, c in (("walk 0.2 m/s", (0.2, 0, 0)), ("turn 0.5 rad/s", (0, 0, 0.5)), ("walk+turn", (0.15, 0, 0.5)),
                        ("stand", (0, 0, 0))):
            rob.reset("stand")
            p0, yaw, fell, zs, acts = rob.d.xpos[1][:2].copy(), 0.0, False, [], []
            for _ in range(n):
                rob.step(pol, np.array(c, float))
                acts.append(rob.last.copy())
                yaw += rob.d.sensordata[rob.gyro + 2] / n
                fell |= rob.fallen()
                zs.append(rob.d.xpos[1][2])
            v = np.linalg.norm(rob.d.xpos[1][:2] - p0) / secs
            ok &= not fell
            jit = np.degrees(np.abs(np.diff(np.array(acts[n // 4:]), axis=0)).mean())
            print(f"{name:>15}: {v:+.2f} m/s, yaw rate {yaw:+.2f} rad/s, trunk {np.mean(zs) / R.STAND_Z:.0%} of stand height, "
                  f"jitter {jit:.1f} deg/step, {'FELL' if fell else 'no fall'}", flush=True)
    if task in ("stand", "velstand"):
        for start in ("sit", "back", "front", "side"):
            rob.reset(start)
            t_up = None
            for i in range(n):
                rob.step(pol, np.zeros(3))
                if t_up is None and rob.standing():
                    t_up = (i + 1) * DT * DECIMATION
            end = rob.standing()
            ok &= end
            print(f"{'from ' + start:>15}: {'standing' if end else 'DOWN'} at {secs:.0f} s"
                  f"{f' (first up at {t_up:.2f} s)' if t_up else ''}, tilt {rob.tilt_deg():.0f} deg", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--task", choices=tuple(EXPERIMENT), help="default: from --ckpt's run dir, else walk")
    ap.add_argument("--start", choices=tuple(START_RPY), default=None, help="default: stand (walk) / back (stand)")
    ap.add_argument("--push", type=float, default=0.8, metavar="MPS")
    ap.add_argument("--joy", default="/dev/input/js0")
    ap.add_argument("--kp", type=float, default=1.0, help="servo kp derate (x RX_KP)")
    ap.add_argument("--stall", type=float, default=1.0, help="servo stall torque derate (x RX_STALL)")
    ap.add_argument("--speed", type=float, default=1.0, help="servo no-load speed derate (x RX_V0)")
    ap.add_argument("--check", type=float, default=0.0, metavar="SECS")
    args = ap.parse_args()
    task = args.task or (task_of(args.ckpt) if args.ckpt else "walk")
    ckpt = args.ckpt or latest_ckpt(task)
    pol = Policy(ckpt)
    rob = Robot(task, kp=args.kp, stall=args.stall, speed=args.speed)
    start = args.start or ("back" if task == "stand" else "stand")
    print(f"{task} policy: {ckpt}  ({FAMILY[task]} collision model)")
    if args.check:
        sys.exit(0 if check(rob, pol, task, args.check) else 1)

    rob.reset(start)
    cmd = np.zeros(3)
    joy = Joystick(args.joy) if os.path.exists(args.joy) else None
    pending = {"reset": False}

    def on_key(k):
        steps = {265: (0, 0.05), 264: (0, -0.05), 263: (2, 0.15), 262: (2, -0.15), 44: (1, 0.05), 46: (1, -0.05)}
        if k in steps:
            i, dv = steps[k]
            cmd[i] += dv
        elif k == 32:
            cmd[:] = 0
        elif k == 259:
            pending["reset"] = True
        cmd[:] = np.clip(cmd, [-CMD_MAX["vx"], -CMD_MAX["vy"], -CMD_MAX["wz"]], [CMD_MAX["vx"], CMD_MAX["vy"], CMD_MAX["wz"]])
        print(f"cmd vx {cmd[0]:+.2f} m/s  vy {cmd[1]:+.2f} m/s  wz {cmd[2]:+.2f} rad/s", flush=True)

    print("gamepad " + args.joy if joy else "keys: Up/Down fwd, Left/Right turn, ,/. side, Space stop, Backspace reset")
    dpad_was = None
    with mujoco.viewer.launch_passive(rob.m, rob.d, key_callback=on_key) as v:
        v.cam.type, v.cam.trackbodyid, v.cam.distance, v.cam.elevation = mujoco.mjtCamera.mjCAMERA_TRACKING, 1, 1.0, -15
        while v.is_running():
            t0 = time.time()
            if joy:
                joy.poll()
                a = joy.axes
                dz = lambda x: 0.0 if abs(x) < 0.1 else x  # noqa: E731
                cmd[:] = (-dz(a[1]) * CMD_MAX["vx"], -dz(a[0]) * CMD_MAX["vy"], -dz(a[3]) * CMD_MAX["wz"])
                if joy.btn_b:
                    joy.btn_b, pending["reset"] = False, True
                dp = joy.dpad()
                if dp is not None and dpad_was is None:
                    x = rob.d.xmat[1].reshape(3, 3)[:, 0]
                    fwd = np.array([x[0], x[1], 0.0]) / max(1e-6, np.hypot(x[0], x[1]))
                    rob.d.qvel[0:3] += args.push * (dp[0] * fwd + dp[1] * np.array([-fwd[1], fwd[0], 0.0]))
                dpad_was = dp
            if pending["reset"]:
                pending["reset"] = False
                rob.reset(start)
            rob.step(pol, np.zeros(3) if task == "stand" else cmd)
            v.sync()
            time.sleep(max(0.0, DT * DECIMATION - (time.time() - t0)))


if __name__ == "__main__":
    main()
