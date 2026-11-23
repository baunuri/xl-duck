"""Turning sweep over a run's checkpoints (MicroDuck's rule: checkpoints differ a lot in yaw although the training
metrics don't; pick by sweep, not by latest). Plain MuJoCo, play.py's Robot, 8 s per command from standing.

    cd train && .venv/bin/python -m xl_duck_md.yaw_sweep logs/rsl_rl/velocity/<run> [--every 250] [--from 1000]

Per checkpoint: achieved yaw rate (rad/s) for wz -0.5 / 0 / +0.5 in place and walking (vx 0.15, 0.3), forward speed
when walking straight, falls. Score = mean |achieved - commanded| yaw over the 9 cases (lower is better).
Rows are appended to <run>/sweep.txt (already-swept checkpoints are skipped); prune_ckpts.py keeps the best by score.
"""
import argparse
import glob
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

CASES = [(vx, wz) for vx in (0.0, 0.15, 0.3) for wz in (-0.5, 0.0, 0.5)]
SECS = 8.0


def sweep(ckpt):
    sys.path.insert(0, os.getcwd())
    from play_mujoco import Policy
    from xl_duck_md.play import DECIMATION, DT, Robot
    pol, rob = Policy(ckpt), Robot("walk")
    n, out = int(SECS / (DT * DECIMATION)), {}
    for vx, wz in CASES:
        rob.reset("stand")
        p0, yaw, fell = rob.d.xpos[1][:2].copy(), 0.0, False
        for _ in range(n):
            rob.step(pol, np.array([vx, 0.0, wz]))
            yaw += rob.d.sensordata[rob.gyro + 2] / n
            fell |= rob.fallen()
        out[vx, wz] = (yaw, np.linalg.norm(rob.d.xpos[1][:2] - p0) / SECS, fell)
    return ckpt, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--from", dest="start", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    it = lambda f: int(re.search(r"model_(\d+)\.pt", f).group(1))  # noqa: E731
    log = os.path.join(a.run, "sweep.txt")
    done = {int(line.split()[0]) for line in open(log) if line.split()[0].isdigit()} if os.path.exists(log) else set()
    ckpts = sorted((f for f in glob.glob(f"{a.run}/model_*.pt")
                    if it(f) >= a.start and it(f) % a.every == 0 and it(f) not in done), key=it)
    with Pool(a.jobs) as p:
        res = p.map(sweep, ckpts)
    head = f"{'iter':>6} | in place  wz -.5   0  +.5 | vx .15  -.5   0  +.5 | vx .3  -.5   0  +.5 | fwd .15 .3 | falls | score"
    print(head)
    f = open(log, "a")
    if not done:
        print(head, file=f)
    for ckpt, o in res:
        row = " | ".join(" ".join(f"{o[vx, wz][0]:+.2f}" for wz in (-0.5, 0.0, 0.5)) for vx in (0.0, 0.15, 0.3))
        score = np.mean([abs(o[c][0] - c[1]) for c in CASES])
        falls = sum(o[c][2] for c in CASES)
        line = f"{it(ckpt):6d} | {row} | {o[0.15, 0.0][1]:.2f} {o[0.3, 0.0][1]:.2f} | {falls:5d} | {score:.3f}"
        print(line, flush=True)
        print(line, file=f, flush=True)


if __name__ == "__main__":
    main()
