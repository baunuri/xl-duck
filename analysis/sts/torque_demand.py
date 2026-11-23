"""Joint torque demand of the flashed walk / stand nets in plain MuJoCo (play.py's RX-28 model), and the same with
STS-like limits (stall x1.25 = 2.94 N*m, speed x0.66 = 4.75 rad/s measured top). Per joint: peak, p95, RMS |tau| and
% of time above 1.5 N*m (the STS3215's sustained limit in robonine's test), per scenario.
    cd train && MICRODUCK_BACKLASH=1 .venv/bin/python ../analysis/sts/torque_demand.py"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../train/src"))
from xl_duck_md import play, robot as R

WALK, STAND = "policies/md_walk_rough_28500.pt", "policies/md_stand_cap5_29248.pt"
SECS = 8
CFG = {"RX-28": dict(stall=1.0, speed=1.0), "STS": dict(stall=2.94 / 2.36, speed=4.75 / 7.2)}
J = R.JOINT_ORDER


def run(task, ckpt, start, cmd, cfg):
    rob, pol = play.Robot(task, **cfg), play.Policy(ckpt)
    rob.reset(start)
    taus, t_up, fell = [], None, False
    for i in range(int(SECS / (play.DT * play.DECIMATION))):
        rob.step(pol, np.array(cmd, float))
        taus.append(rob.d.qfrc_applied[rob.dadr].copy())
        if task == "walk":
            fell |= rob.fallen()
        elif t_up is None and rob.tilt_deg() < 20 and rob.d.xpos[1][2] > 0.8 * R.STAND_Z:
            t_up = i * play.DT * play.DECIMATION
    return np.abs(np.array(taus)), (("FELL" if fell else "ok") if task == "walk" else (f"up {t_up:.1f}s" if t_up is not None else "NOT UP"))


SCEN = [("walk", WALK, "stand", c, n) for n, c in (("stand", (0, 0, 0)), ("fwd .2", (.2, 0, 0)), ("fwd .4", (.4, 0, 0)),
                                                    ("back .2", (-.2, 0, 0)), ("turn .5", (0, 0, .5)), ("side .2", (0, .2, 0)))] + \
       [("stand", STAND, s, (0, 0, 0), "getup " + s) for s in ("back", "front", "side", "sit")]
for cname, cfg in CFG.items():
    print(f"\n===== {cname} limits (stall {2.36 * cfg['stall']:.2f} N*m, top speed {7.2 * cfg['speed']:.1f} rad/s)")
    allt = {}
    for task, ck, start, cmd, name in SCEN:
        a, res = run(task, ck, start, cmd, cfg)
        allt[name] = a
        top = np.argsort(-a.max(0))[:3]
        print(f"{name:13s} {res:8s} peak " + ", ".join(f"{J[k]} {a[:, k].max():.2f}" for k in top))
    print(f"\n{'joint':16s} {'walk peak':>9s} {'walk p95':>8s} {'walk rms':>8s} {'%>1.5':>6s} | {'getup peak':>10s} {'p95':>5s} {'%>1.5':>6s}")
    W = np.concatenate([v for k, v in allt.items() if not k.startswith("getup")])
    G = np.concatenate([v for k, v in allt.items() if k.startswith("getup")])
    for k, n in enumerate(J):
        print(f"{n:16s} {W[:, k].max():9.2f} {np.percentile(W[:, k], 95):8.2f} {np.sqrt((W[:, k] ** 2).mean()):8.2f} "
              f"{100 * (W[:, k] > 1.5).mean():5.1f}% | {G[:, k].max():10.2f} {np.percentile(G[:, k], 95):5.2f} {100 * (G[:, k] > 1.5).mean():5.1f}%")
