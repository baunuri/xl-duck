"""Drive a trained RX walking policy in plain MuJoCo (no mjlab), real time, with keys or a gamepad.

    cd train && .venv/bin/python play_mujoco.py                    # the newest RX checkpoint
    .venv/bin/python play_mujoco.py --ckpt logs/rsl_rl/xl_duck_rx_velocity/<run>/model_2999.pt
    .venv/bin/python play_mujoco.py --getup --flat                 # the newest get-up policy: shove it over
    .venv/bin/python play_mujoco.py --auto --ckpt policies/rx_walk_safe3.pt   # walk, get up when knocked down

Scene: the floor plus a small course like the rough training terrain (--flat: none): ahead 2 cm steps,
left an 8 deg ramp, right random bumps up to 2 cm.

Keys (in the viewer window): Up/Down forward/back, Left/Right turn, , / . sideways, Space stop,
Backspace reset. A gamepad on /dev/input/js0 (xpad layout) overrides: left stick moves, right stick
turns, B resets, d-pad shoves the robot (a velocity kick of --push m/s in the pressed direction, robot
frame, like training's push_robot event).

--getup: a get-up policy (XlDuckRx-GetUp) instead: the trunk/leg/head collision boxes it trained with, zero
command, no reset on a fall, and resets put the robot in a random settled lying pose (make_lying_poses.py, as
training's reset_lying). Shove it over with the d-pad (--push 1.5 does it).

--auto: both, switched on the IMU as the robot would: the walking policy (--ckpt) while upright, the get-up
policy (--getup-ckpt, default the newest) once the trunk tips past 45 deg from vertical, back to walking the
first step it is upright (< 18 deg); the 45 / 18 deg gap is the hysteresis. Each policy gets its own joint box; the switch zeroes the
last-action input. The scene has the get-up collision boxes; resets stand it at home.
--unlimited-getup: no joint box and no self-collision filter for the get-up policy, to run one trained before
them (rx_getup_falls): it gets up, but swings parts into each other (safety_check: up to 41 mm) and hits end stops.
Sim only.

Rebuilds the policy's observation the way a robot would, in a different engine from training
(like a1-dreamwaq tools/mujoco_deploy_loop.py): IMU velocimeter + gyro, gravity in the trunk frame,
joint angles/velocities relative to the home pose, the last action, the command. The actuators are
the training model (src/xl_duck_rl/robot.py): PD with a DC-motor torque-speed limit, applied as
motor torques. ponytail: no command delay or randomization here; base linear velocity is read
from the sim (the real robot needs an estimator for it).
"""
import argparse
import glob
import os
import struct
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from xl_duck_rl import robot as R  # noqa: E402  (actuator constants, single source)

SCENE = HERE.parent / "sim" / "scene_xl_duck_rx.xml"
DT, DECIMATION, ACTION_SCALE = 0.005, 4, 0.5      # env_cfg: 200 Hz physics, 50 Hz policy
CMD_MAX = dict(vx=(-0.2, 0.4), vy=0.15, wz=0.75)   # the training command ranges


def latest_ckpt(experiment="xl_duck_rx_velocity"):
    """The newest checkpoint file of any RX run (iteration numbers mislead: resumed runs count on from the
    run they resumed). With a side experiment training too, pass --ckpt."""
    return max(glob.glob(str(HERE / f"logs/rsl_rl/{experiment}/*/model_*.pt")), key=os.path.getmtime)


class Policy:
    """rsl_rl actor: empirical normalizer + ELU MLP, deterministic (mean action)."""

    def __init__(self, path):
        sd = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
        self.mean, self.std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
        layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
        mods = []
        for i, n in enumerate(layers):
            w = sd[f"mlp.{n}.weight"]
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.weight.data, lin.bias.data = w, sd[f"mlp.{n}.bias"]
            mods += [lin] + ([torch.nn.ELU()] if i < len(layers) - 1 else [])
        self.mlp = torch.nn.Sequential(*mods).eval()
        # MICRODUCK_CENET net (tasks/cenet.py): encoder over the last 5 normalized obs frames -> v_hat (+ latent mean)
        self.enc = None
        if "cenet.vel_head.weight" in sd:
            self.sd = sd
            def lin(k):
                m = torch.nn.Linear(1, 1)
                m.weight.data, m.bias.data = sd[k + ".weight"], sd[k + ".bias"]
                return m
            self.enc = torch.nn.Sequential(lin("cenet.encoder.0"), torch.nn.ELU(), lin("cenet.encoder.2"), torch.nn.ELU())
            self.heads = [lin(k) for k in ("cenet.vel_head", "cenet.fc_mu") if k + ".weight" in sd]
            self.hist_len = sd["cenet.encoder.0.weight"].shape[1] // self.mean.shape[1]
            self.v_hat = np.zeros(3, np.float32)

    @torch.no_grad()
    def __call__(self, obs):
        start = not np.any(obs[34:48])   # all-zero t-1 action = an episode start
        if self.mean.shape[1] == 75 and len(obs) == 61:   # MICRODUCK_PREV_ACTION net: append the t-2 action
            # = the t-1 action (obs 34-47) this wrapper saw on its previous call
            last = np.array(obs[34:48], dtype=np.float32)
            if start: self._h = np.zeros(14, np.float32)
            t2 = getattr(self, "_h", np.zeros(14, np.float32)); self._h = last
            obs = np.concatenate([np.asarray(obs, np.float32), t2])
        x = (torch.as_tensor(obs, dtype=torch.float32)[None] - self.mean) / (self.std + 1e-2)
        if self.enc is not None:   # history backfilled with the first frame after a reset, as mjlab's buffer
            if start or not hasattr(self, "_frames"): self._frames = [x] * self.hist_len
            self._frames = self._frames[1:] + [x]
            feat = torch.cat([h(self.enc(torch.cat(self._frames, 1))) for h in self.heads], 1)
            self.v_hat = feat[0, :3].numpy()
            if "feat_normalizer._mean" in self.sd:
                feat = (feat - self.sd["feat_normalizer._mean"]) / (self.sd["feat_normalizer._std"] + 1e-2)
            x = torch.cat([x, feat], 1)
        return self.mlp(x)[0].numpy()


def add_course(spec):
    """Uneven ground like the rough training terrain (env_cfg RX_ROUGH), around the start (robot faces +x):
    ahead 2 cm steps up and down on 25 cm treads, left an 8 deg ramp to a platform, right random bumps <= 2 cm."""
    w = spec.worldbody
    grey, tan = [0.55, 0.55, 0.6, 1], [0.75, 0.65, 0.5, 1]

    def box(name, c, half, rgba, euler=(0, 0, 0)):
        w.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=c, size=half, rgba=rgba,
                   quat=_quat_from_euler(euler), friction=[1.0, 0.02, 0.01])

    for i, (x0, h) in enumerate(((0.5, 0.02), (0.75, 0.04), (1.0, 0.02))):   # stairs: up 2, up 2, down 2, down 2
        box(f"step{i}", [x0 + 0.125, 0, h / 2], [0.125, 0.5, h / 2], grey)
    ang = np.radians(8.0)                                                     # ramp to a 5 cm platform
    run = 0.05 / np.tan(ang)
    box("ramp", [0.5 + run / 2, 0.9, 0.025 - 0.0025], [run / 2 / np.cos(ang), 0.3, 0.0025], tan, (0, -ang, 0))
    box("ramp_top", [0.5 + run + 0.25, 0.9, 0.025], [0.25, 0.3, 0.025], tan)
    rng = np.random.default_rng(0)                                            # bumps: 8 cm tiles, 0-2 cm
    for i in range(15):
        for j in range(15):
            h = rng.uniform(0.002, 0.02)
            box(f"bump{i}_{j}", [0.3 + 0.08 * i, -0.4 - 0.08 * j, h / 2], [0.04, 0.04, h / 2], tan)


def _quat_from_euler(e):
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.asarray(e, float), "xyz")
    return q


def build_model(course=True, getup=False):
    """The scene with the training actuator model: motor actuators we drive with our own PD."""
    spec = mujoco.MjSpec.from_file(str(SCENE))
    if course:
        add_course(spec)
    for a in list(spec.actuators):
        spec.delete(a)
    for g in list(spec.geoms):                     # clearance-check geoms: never collide, just slow
        if g.name.startswith(("box_", "brk_")):
            spec.delete(g)
    for j in spec.joints:
        if j.type == mujoco.mjtJoint.mjJNT_HINGE:
            j.armature, j.frictionloss, j.damping = R.RX_ARMATURE, R.RX_FRICTION, [R.RX_VISCOUS, 0, 0]   # as mjlab sets them
            spec.add_actuator(name=j.name, target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT, gear=[1, 0, 0, 0, 0, 0])
    if getup:
        R.add_body_boxes(spec)
    m = spec.compile()
    m.opt.timestep = DT
    return m


class Joystick:
    """Legacy /dev/input/js* reader (xpad layout), after a1-dreamwaq's: left stick moves, right turns."""

    def __init__(self, dev):
        self.fd = os.open(dev, os.O_RDONLY | os.O_NONBLOCK)
        self.axes, self.btn_b = np.zeros(8), False

    def poll(self):
        try:
            while True:
                _, val, kind, num = struct.unpack("IhBB", os.read(self.fd, 8))
                kind &= 0x7F
                if kind == 2 and num < 8:
                    self.axes[num] = val / 32767.0
                elif kind == 1 and num == 1 and val:
                    self.btn_b = True
        except BlockingIOError:
            pass

    def dpad(self):
        """Pressed d-pad direction, robot frame [forward, left] (xpad reports the hat as axes 6, 7), or None."""
        v = np.array([-self.axes[7], -self.axes[6]])
        return v / np.linalg.norm(v) if np.linalg.norm(v) > 0.5 else None

    def cmd(self):
        dz = lambda v: 0.0 if abs(v) < 0.1 else v  # noqa: E731
        fwd = -dz(self.axes[1])
        return np.array([fwd * (CMD_MAX["vx"][1] if fwd > 0 else -CMD_MAX["vx"][0]),
                         -dz(self.axes[0]) * CMD_MAX["vy"], -dz(self.axes[3]) * CMD_MAX["wz"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--joy", default="/dev/input/js0")
    ap.add_argument("--flat", action="store_true", help="plain floor, no obstacle course")
    ap.add_argument("--push", type=float, default=0.8, metavar="MPS",
                    help="d-pad shove: trunk velocity kick (training pushes add up to 0.3 m/s)")
    ap.add_argument("--check", type=float, default=0.0, metavar="SECS",
                    help="no viewer, three scored tests of SECS each: walk at 0.2 m/s (over the stairs unless --flat), "
                         "turn on the spot at 0.5 rad/s, stand still. Exit 1 on a fall")
    ap.add_argument("--getup", action="store_true", help="a get-up policy: see the module docstring")
    ap.add_argument("--auto", action="store_true", help="walking policy upright, get-up policy when down")
    ap.add_argument("--getup-ckpt", default=None, help="--auto: the get-up checkpoint (default: newest)")
    ap.add_argument("--unlimited-getup", action="store_true", help="sim only: get-up policy without box / filter")
    args = ap.parse_args()
    ckpt = args.ckpt or latest_ckpt("xl_duck_rx_getup" if args.getup else "xl_duck_rx_velocity")
    pol = Policy(ckpt)
    getup_ckpt = (args.getup_ckpt or latest_ckpt("xl_duck_rx_getup")) if args.auto else None
    pols = {False: pol, True: Policy(getup_ckpt) if args.auto else pol}   # keyed by "get-up policy active"

    m = build_model(course=not args.flat, getup=args.getup or args.auto)
    d = mujoco.MjData(m)
    meta_names = [j for j in ("left_hip_yaw left_hip_roll left_hip_pitch left_knee left_ankle right_hip_yaw right_hip_roll "
                              "right_hip_pitch right_knee right_ankle neck_pitch head_pitch head_yaw head_roll mouth").split()]
    jid = [m.joint(n).id for n in meta_names]
    qadr, dadr = np.array([m.jnt_qposadr[j] for j in jid]), np.array([m.jnt_dofadr[j] for j in jid])
    act = np.array([m.actuator(n).id for n in meta_names])
    kp, kd, stall, v0 = R.RX_KP, R.RX_KD, R.RX_STALL, R.RX_V0   # all RX-28; joint b / armature / friction are in the MJCF
    boxes = {}                                                 # self-collision-free targets, as training clamps them
    for g in (False, True):
        b = R.joint_box_rx(getup=g)
        boxes[g] = (np.array([b[n][0] for n in meta_names]), np.array([b[n][1] for n in meta_names]))
    mode = {"getup": args.getup}                               # --auto switches it
    filt = R.SelfCollisionFilter(meta_names)                   # as the robot's controller runs it
    safe = {"target": None}
    key = m.key("home").id
    trunk = m.body("trunk").id
    s_lin, s_ang = m.sensor("imu_lin_vel").adr[0], m.sensor("imu_ang_vel").adr[0]

    rng = np.random.default_rng()
    lying = np.load(HERE / "src" / "xl_duck_rl" / "lying_poses_rx.npz") if args.getup else None

    def reset():
        mujoco.mj_resetDataKeyframe(m, d, key)
        home = d.qpos[qadr].copy()
        if args.getup:                                      # as training's reset_lying: a settled lying pose
            k = rng.integers(len(lying["root_z"]))
            d.qpos[2] = lying["root_z"][k]
            mujoco.mju_mulQuat(d.qpos[3:7], _quat_from_euler((0, 0, rng.uniform(-np.pi, np.pi))),
                               lying["root_quat"][k].astype(float))
            names = list(lying["joint_names"])
            d.qpos[qadr] = [lying["joint_pos"][k][names.index(n)] for n in meta_names]
        mujoco.mj_forward(m, d)
        safe["target"] = None
        return home, np.zeros(15)

    q0, last = reset()
    cmd = np.zeros(3)
    joy = Joystick(args.joy) if os.path.exists(args.joy) else None
    pending = {"reset": False}

    def on_key(k):
        nonlocal cmd
        step = {265: (0, 0.05), 264: (0, -0.05), 263: (2, 0.15), 262: (2, -0.15), 44: (1, 0.05), 46: (1, -0.05)}
        if k in step and not args.getup:   # get-up policies trained on a zero command
            i, dv = step[k]
            cmd[i] += dv
        elif k == 32:
            cmd[:] = 0
        elif k == 259:
            pending["reset"] = True
        cmd[0] = np.clip(cmd[0], *CMD_MAX["vx"])
        cmd[1] = np.clip(cmd[1], -CMD_MAX["vy"], CMD_MAX["vy"])
        cmd[2] = np.clip(cmd[2], -CMD_MAX["wz"], CMD_MAX["wz"])
        print(f"cmd vx {cmd[0]:+.2f} m/s  vy {cmd[1]:+.2f} m/s  wz {cmd[2]:+.2f} rad/s", flush=True)

    def control(target):
        if not (mode["getup"] and args.unlimited_getup):
            target = np.clip(target, *boxes[mode["getup"]])
            target, _ = filt.filter(target, d.qpos[qadr].copy() if safe["target"] is None else safe["target"])
        safe["target"] = target
        for _ in range(DECIMATION):                         # PD + DC-motor limit at 200 Hz
            qd = d.qvel[dadr]
            tau = kp * (target - d.qpos[qadr]) - kd * qd
            tau = np.clip(tau, stall * (-1 - qd / v0), stall * (1 - qd / v0))
            d.ctrl[act] = np.clip(tau, -stall, stall)
            mujoco.mj_step(m, d)

    def observe(last, cmd):                                 # as in env_cfg / mjlab's velocity task
        g = d.xmat[trunk].reshape(3, 3).T @ np.array([0, 0, -1.0])
        return np.concatenate([d.sensordata[s_lin:s_lin + 3], d.sensordata[s_ang:s_ang + 3], g,
                               d.qpos[qadr] - q0, d.qvel[dadr], last, cmd])

    if args.check:
        fell = False
        legs = dadr[:10]                                   # the 10 leg joints lead meta_names
        for name, c in (("walk 0.2 m/s", (0.2, 0.0, 0.0)), ("turn 0.5 rad/s", (0.0, 0.0, 0.5)),
                        ("walk+turn", (0.15, 0.0, 0.5)), ("stand", (0.0, 0.0, 0.0))):
            q0, last = reset()
            cmd[:] = c
            p0, zmin, yaw_rate, legvel, n = d.xpos[trunk].copy(), 1.0, 0.0, 0.0, int(args.check / (DT * DECIMATION))
            for _ in range(n):
                last = pol(observe(last, cmd))
                control(q0 + ACTION_SCALE * last)
                zmin = min(zmin, d.xpos[trunk][2])
                yaw_rate += d.sensordata[s_ang + 2] / n                     # gyro z (trunk is ~level)
                legvel += np.sqrt(np.mean(d.qvel[legs] ** 2)) / n
            f = zmin < 0.08
            fell |= f
            moved = np.linalg.norm(d.xpos[trunk][:2] - p0[:2])
            print(f"{name:>15}: moved {moved:5.2f} m ({moved / args.check:+.2f} m/s), yaw rate {yaw_rate:+.2f} rad/s, "
                  f"leg joint speed {legvel:.2f} rad/s rms, {'FELL' if f else 'no fall'}", flush=True)
        sys.exit(1 if fell else 0)

    def switch():
        """--auto: walking <-> get-up on the IMU (gravity in the trunk frame), with hysteresis."""
        up = -(d.xmat[trunk].reshape(3, 3).T @ np.array([0, 0, -1.0]))[2]
        if mode["getup"] != (up < np.cos(np.radians(45)) if not mode["getup"] else up <= 0.95):
            mode["getup"] = not mode["getup"]
            print("down: get-up policy" if mode["getup"] else "up: walking policy", flush=True)
            return True
        return False

    print(f"policy: {ckpt}" + (f"\nget-up policy: {getup_ckpt}" if args.auto else "") +
          f"\n{'gamepad ' + args.joy if joy else 'keys: Up/Down fwd, Left/Right turn, ,/. side, Space stop, Backspace reset'}")
    dpad_was = None
    with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as v:
        v.cam.type, v.cam.trackbodyid, v.cam.distance, v.cam.elevation = mujoco.mjtCamera.mjCAMERA_TRACKING, trunk, 0.9, -15
        while v.is_running():
            t0 = time.time()
            if joy:
                joy.poll()
                cmd = joy.cmd()
                if joy.btn_b:
                    joy.btn_b, pending["reset"] = False, True
                dp = joy.dpad()
                if dp is not None and dpad_was is None:               # press edge: one kick per press
                    yaw = d.xmat[trunk].reshape(3, 3)[:, 0]
                    fwd = np.array([yaw[0], yaw[1], 0.0]) / max(1e-6, np.hypot(yaw[0], yaw[1]))
                    left = np.array([-fwd[1], fwd[0], 0.0])
                    d.qvel[0:3] += args.push * (dp[0] * fwd + dp[1] * left)
                    print(f"push {args.push:.2f} m/s {'forward' if dp[0] > 0.5 else 'back' if dp[0] < -0.5 else ''}"
                          f"{'left' if dp[1] > 0.5 else 'right' if dp[1] < -0.5 else ''}", flush=True)
                dpad_was = dp
            if pending["reset"] or (d.xpos[trunk][2] < 0.08 and not (args.getup or args.auto)):   # fell: start over
                pending["reset"] = False
                q0, last = reset()
                mode["getup"] = args.getup
            if args.auto and switch():
                last = np.zeros(15)
            last = pols[mode["getup"]](observe(last, np.zeros(3) if mode["getup"] else cmd))   # policy at 50 Hz
            control(q0 + ACTION_SCALE * last)
            v.sync()
            time.sleep(max(0.0, DT * DECIMATION - (time.time() - t0)))


if __name__ == "__main__":
    main()
