"""Turn-in-place test over WiFi: sends fixed yaw commands (/c?wz=, 10 Hz, as the phone does) and reads the robot's gyro
from each reply. The robot must be in Walk on the floor; hands off the phone (every /c request sets the command).

    python3 tools/turn_test.py            # 0.3, 0.5, 1.0, -0.5 rad/s, 8 s each, 3 s stops; prints mean yaw rate
"""
import json
import time
import urllib.request

URL = "http://192.168.4.1/c"


def send(wz):
    return json.load(urllib.request.urlopen(f"{URL}?vx=0&vy=0&wz={wz}&hp=0&hy=0", timeout=1))


def hold(wz, secs, out):
    t_end = time.time() + secs
    while time.time() < t_end:
        try:
            d = send(wz)
            out.append((time.time(), wz, d["w"][2], d["mode"]))
        except Exception:
            pass
        time.sleep(0.1)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=8)
    ap.add_argument("--cmds", default="0.3,0.5,1.0,-0.5")
    args = ap.parse_args()
    d = send(0)
    if d["mode"] != "walk":
        print(f"robot is in {d['mode']}: put it in Walk first"); return
    rows = []
    hold(0, 2, rows)
    for wz in map(float, args.cmds.split(",")):
        seg = []
        hold(wz, args.secs, seg)
        hold(0, 3, rows)
        steady = [r[2] for r in seg if r[0] > seg[0][0] + 2]   # skip the first 2 s (spin-up)
        modes = {r[3] for r in seg}
        mean = sum(steady) / max(len(steady), 1)
        thirds = [steady[k * len(steady) // 3:(k + 1) * len(steady) // 3] for k in range(3)]
        print(f"cmd {wz:+.1f} rad/s -> gyro yaw {mean:+.2f} rad/s (ratio {mean / wz:.2f}, n {len(steady)}, modes {sorted(modes)}); "
              f"by thirds " + " ".join(f"{sum(t) / max(len(t), 1):+.2f}" for t in thirds))
        rows += seg
    send(0)
    with open("logs/robot/turn_test.txt", "a") as f:
        for r in rows:
            f.write(f"{r[0]:.2f} {r[1]:+.2f} {r[2]:+.3f} {r[3]}\n")
    print("raw: logs/robot/turn_test.txt")


if __name__ == "__main__":
    main()
