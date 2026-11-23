"""Real walks (firmware 'L' log lines) vs the same net in the sim: per-segment statistics, for fitting the sim's unknowns
(head mass, trunk COM, backlash, servo stiffness, control delay) to the robot.

    cd train && [MICRODUCK_BACKLASH=1] .venv/bin/python -m xl_duck_md.replay_logs ../logs/robot/*.log [--sim] [-q]
        [--knob head=1.3 com_x=0.005 kp=0.8 delay=1]

L line (26 fields): t L millis net gyro(3) gravity(3) cmd_vx cmd_wz, then (q - home, action) for l hip pitch / knee /
ankle, neck pitch, r hip pitch / knee / ankle. Fields 26-33 = l hip yaw, l hip roll, r hip yaw, r hip roll (q - home,
action), from 2026-11-06 firmware (34 fields; only the first 26 are used here). Segments: consecutive walk-net (net 0)
steps, >= 2 s; "fell" = the stand net took over right after. Each segment's net = policy.h of the last firmware commit before it (git), skipping segments
within SKEW_S before a later policy.h commit (flashed but not yet committed).
"""
import argparse, glob, os, re, subprocess
import numpy as np

PJ = ["left_hip_pitch", "left_knee", "left_ankle", "neck_pitch", "right_hip_pitch", "right_knee", "right_ankle"]
DT, MIN_S, SKEW_S = 0.02, 2.0, 180
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def parse(paths):
    rows = []
    for p in paths:
        for line in open(p, errors="replace"):
            f = line.split()
            if len(f) >= 26 and f[1] == "L":
                try: rows.append([float(f[0])] + [float(x) for x in f[2:26]])
                except ValueError: pass
    return np.array(sorted(rows))   # cols: 0 t, 1 millis, 2 net, 3-5 gyro, 6-8 grav, 9 vx, 10 wz, 11.. (q, a) pairs


def segments(d):
    out, start = [], 0
    for i in range(1, len(d) + 1):
        if i == len(d) or d[i, 2] != d[start, 2] or not 0 < d[i, 1] - d[i - 1, 1] < 45:
            s = d[start:i]
            if s[0, 2] == 0 and len(s) * DT >= MIN_S:
                fell = i < len(d) and d[i, 2] == 1 and 0 < d[i, 1] - d[i - 1, 1] < 45
                out.append((s, fell))
            start = i
    return out


def flashed_nets():
    """[(commit time, walk ckpt, head_cmd)] from policy.h's history."""
    log = subprocess.run(["git", "-C", REPO, "log", "--format=%h %ct", "--", "firmware/duck/policy.h"],
                         capture_output=True, text=True).stdout.split("\n")
    nets = []
    for l in filter(None, log):
        h, t = l.split()
        head = subprocess.run(["git", "-C", REPO, "show", f"{h}:firmware/duck/policy.h"], capture_output=True,
                              text=True).stdout.split("\n", 1)[0]
        m = re.search(r"walk=(\S+)", head)
        if m:
            ck, _, flag = m.group(1).partition(":")
            nets.append((int(t), ck, flag == "head_cmd"))
    return sorted(nets)


def net_at(nets, t):
    prev = [n for n in nets if n[0] <= t]
    if not prev or any(t < n[0] < t + SKEW_S for n in nets):
        return None
    return prev[-1]


def stats(gyro, grav, q, a, fell):
    """Trunk pitch (deg, + nose down), its swing, pitch-rate std, per-joint tracking error (action - q) mean / std,
    step frequency (left knee), fell. No steps (the sim fell before the first moving one): nan, fell kept."""
    if not len(q):
        nan = np.full(len(PJ), np.nan)
        return dict(pitch=np.nan, pitch_sd=np.nan, gyro_y_sd=np.nan, step_hz=np.nan, err=nan, err_sd=nan, fell=fell)
    pitch = np.degrees(np.arctan2(grav[:, 0], -grav[:, 2]))
    k = q[:, 1] - q[:, 1].mean()
    spec = np.abs(np.fft.rfft(k)); fr = np.fft.rfftfreq(len(k), DT); band = (fr > 0.8) & (fr < 5)
    e = a - q
    return dict(pitch=pitch.mean(), pitch_sd=pitch.std(), gyro_y_sd=gyro[:, 1].std(), step_hz=fr[band][spec[band].argmax()] if band.any() else np.nan,
                err=e.mean(0), err_sd=e.std(0), fell=fell)


def moving(cmds):
    return (np.abs(cmds[:, 0]) > 0.05) | (np.abs(cmds[:, 1]) > 0.1)


def real_stats(seg, fell):
    q, a, mv = seg[:, 11::2], seg[:, 12::2], moving(seg[:, 9:11])
    return stats(seg[mv, 3:6], seg[mv, 6:9], q[mv], a[mv], fell)


def sim_stats(ckpt, head_cmd, cmds, knobs, seed):
    """Same net in plain MuJoCo with the logged commands; knobs: head (mass x), com_x (trunk COM shift, m), kp (x),
    delay (physics substeps of 5 ms the previous target is held at each step)."""
    import mujoco
    from xl_duck_md import robot as R
    from xl_duck_md.play import Robot, Policy, DECIMATION
    rob = Robot("walk", head_cmd=head_cmd); m = rob.m
    for b in ("neck_pitch", "yaw_roll_motion", "jaw_soft", "jaw"):
        i = m.body(b).id; m.body_mass[i] *= knobs.get("head", 1); m.body_inertia[i] *= knobs.get("head", 1)
    m.body_ipos[m.body("trunk_base").id][0] += knobs.get("com_x", 0)
    mujoco.mj_setConst(m, rob.d)
    pol, rx, delay = Policy(os.path.join(REPO, "train", ckpt)), R.rx, int(knobs.get("delay", 0))
    kp, lim, v0 = rx.RX_KP * knobs.get("kp", 1), rx.RX_STALL * R.STALL_X, rx.RX_V0 * R.V0_X * knobs.get("speed", 1)
    rob.reset("stand"); rob.d.qvel[:2] += np.random.default_rng(seed).normal(0, .05, 2)
    J = [R.JOINT_ORDER.index(n) for n in PJ]
    gyro, grav, qs, acts, prev_t, fell = [], [], [], [], None, False
    for c in cmds:
        cmd = np.array([c[0], 0, c[1]])
        o = rob.obs(cmd)
        rob.prev, rob.last = rob.last, pol(o)
        tgt = np.clip(rob.home + rob.last, rob.goal_lo, rob.goal_hi); prev_t = tgt if prev_t is None else prev_t
        for s in range(DECIMATION):
            t = prev_t if s < delay else tgt
            q, qd = rob.enc()
            e = t - q; e = np.where(np.abs(e) <= R.DEADBAND, 0.0, e)   # MICRODUCK_SERVO_FIT: dead band, fitted gains
            tau = np.clip(kp * R.KP_V * e - rx.RX_KD * R.KD_V * qd, lim * (-1 - qd / v0), lim * (1 - qd / v0))
            rob.d.qfrc_applied[:] = 0; rob.d.qfrc_applied[rob.dadr] = R.speed_governor(np.clip(tau, -rx.RX_STALL * R.STALL_X, rx.RX_STALL * R.STALL_X), qd, lim)
            mujoco.mj_step(m, rob.d)
        prev_t = tgt
        gyro.append(o[0:3]); grav.append(o[3:6]); qs.append(o[6:20][J]); acts.append(rob.last[J])
        if rob.tilt_deg() > 45: fell = True; break
    mv = moving(np.asarray(cmds)[:len(qs)])
    return stats(np.array(gyro)[mv], np.array(grav)[mv], np.array(qs)[mv], np.array(acts)[mv], fell)


def fmt(s):
    return (f"pitch {s['pitch']:+5.1f} sd {s['pitch_sd']:4.1f} | gyro_y sd {s['gyro_y_sd']:.2f} | step {s['step_hz']:.1f} Hz | "
            f"err {' '.join(f'{x:+.2f}' for x in s['err'])} | fell {int(s['fell'])}")


KEYS = ("pitch", "pitch_sd", "gyro_y_sd", "step_hz", "knee_err", "fell")


def summary(ss):
    """Mean over segments; knee_err = mean |action - q| of both knees."""
    return {k: np.mean([x[k] if k != "knee_err" else np.abs(x["err"][[1, 5]]).mean() for x in ss]) for k in KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--sim", action="store_true", help="also run each segment's net in the sim")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--knob", nargs="*", default=[], help="head=1.3 com_x=0.005 kp=0.8 speed=0.8 delay=1")
    ap.add_argument("--ckpt", help="PATH[:head_cmd] (relative to train/) instead of the flashed net, for every segment")
    ap.add_argument("-q", action="store_true", help="summary only")
    a = ap.parse_args()
    knobs = {k: float(v) for k, v in (x.split("=") for x in a.knob)}
    nets = flashed_nets()
    segs = segments(parse(sum((glob.glob(p) for p in a.logs), [])))
    pr = (lambda *x, **k: None) if a.q else print
    pr(f"{len(segs)} walk segments >= {MIN_S} s; joints {' '.join(PJ)}; err = action - q (rad)")
    real, sim = [], []
    for seg, fell in segs:
        if moving(seg[:, 9:11]).sum() * DT < MIN_S:
            continue                                      # stats on the moving steps only
        if a.ckpt:
            ck, _, flag = a.ckpt.partition(":"); n = (0, ck, flag == "head_cmd")
        else:
            n = net_at(nets, seg[0, 0])
        name = os.path.basename(n[1]) if n else "?"
        pr(f"\n{seg[0,0]:.0f} {len(seg)*DT:5.1f} s  cmd vx {seg[:,9].mean():+.2f} wz {seg[:,10].mean():+.2f}  net {name}")
        r = real_stats(seg, fell); pr("  real ", fmt(r))
        if a.sim and n and os.path.exists(os.path.join(REPO, "train", n[1])):
            for sd in range(a.seeds):
                x = sim_stats(n[1], n[2], seg[:, 9:11], knobs, sd); pr("  sim  ", fmt(x), flush=True)
                real.append(r); sim.append(x)
    if sim:
        R_, S_ = summary(real), summary(sim)
        print(f"knobs {knobs} backlash {os.environ.get('MICRODUCK_BACKLASH', '0')} | " +
              " | ".join(f"{k} real {R_[k]:.2f} sim {S_[k]:.2f}" for k in KEYS), flush=True)


if __name__ == "__main__":
    main()
