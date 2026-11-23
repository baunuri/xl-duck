"""Installed-servo sysid over WiFi (firmware /sid, /sid/data; 2026-11-10). The ROBOT HANGS (trunk fixed, feet free; any
orientation: each file's meta has the IMU gravity in the robot frame before / after the test) in
Stance/hold. Per servo and slope: a chirp (0.5 Hz -> f), steps (+-a every 1 s) and a slow triangle sweep (gravity load),
each recorded on the robot at --hz (one servo at a time; the others hold), then downloaded as CSV:
analysis/sysid_rx28/installed/<date>/<id>_<k>_sl<slope>.csv (# meta json, then goal,pos,load in counts).

    python3 tools/sysid_run.py --hanging                       # all 14 joints; slope / dead band 16/2, 32/2, 32/0
    python3 tools/sysid_run.py --hanging --ids 11,41 --settings 32/2
Prints per test: samples, late samples, tracking RMS (deg) and the goal->position delay (ms, cross-correlation).
"""
import argparse
import datetime
import json
import os
import time
import urllib.request

import numpy as np

URL = "http://192.168.4.1"
UNIT = 0.2933
JOINTS = {43: "left_hip_yaw", 12: "left_hip_roll", 51: "left_hip_pitch", 11: "left_knee", 33: "left_ankle", 71: "neck_pitch", 63: "head_pitch", 62: "head_yaw", 21: "head_roll", 22: "right_hip_yaw", 61: "right_hip_roll", 41: "right_hip_pitch", 52: "right_knee", 53: "right_ankle", 32: "mouth"}  # from firmware/duck/policy.h (pol_id / joint order) + the mouth
TESTS = [("c", dict(a=4, f=6, T=8)), ("s", dict(a=6, T=8)), ("w", dict(a=15, T=8))]


def get(path, timeout=3):
    return urllib.request.urlopen(URL + path, timeout=timeout).read().decode()


def delay_ms(goal, pos, hz):
    g, p = goal - goal.mean(), pos - pos.mean()
    lags = np.arange(0, int(0.2 * hz))
    c = [np.dot(g[:len(g) - l], p[l:]) for l in lags]
    return 1000 * lags[int(np.argmax(c))] / hz


def imu():
    """Gravity in the robot frame (calibrated + leveled, as the nets see it; /c with zero commands: harmless in hold) and
    the raw accelerometer (/a). The trunk is fixed while hanging, so one reading per test fixes the gravity direction."""
    c = json.loads(get("/c?vx=0&vy=0&wz=0&hp=0&hy=0")); a = json.loads(get("/a"))
    return {"grav": c["g"], "gyro": c["w"], "acc_raw": a["a"], "mode": c["mode"]}


def run(sid, k, prm, slope, margin, hz, out):
    before = imu()
    q = f"/sid?id={sid}&k={k}&hz={hz}&sl={slope}&mg={margin}&" + "&".join(f"{a}={v}" for a, v in prm.items())
    st = json.loads(get(q))
    if st["state"] == -1:
        return print(f"  ID {sid} {k}: refused (robot not holding still, a net running, or unknown ID)")
    t_end = time.time() + prm["T"] + 8
    while time.time() < t_end:
        time.sleep(0.5)
        try:
            st = json.loads(get("/sid"))
        except Exception:
            continue   # the robot is busy in the test loop; the web task may answer late
        if st["state"] in (2, -1):
            break
    if st["state"] != 2:
        if st.get("cap", 0) >= 10 and st["cap"] < prm["T"] * hz:   # RAM short: retry at the rate that fits
            print(f"  ID {sid} {k}: {st['cap']} samples fit (heap {st.get('heap')}, block {st.get('block')}), retrying slower")
            return run(sid, k, prm, slope, margin, int(st["cap"] / prm["T"]), out)
        return print(f"  ID {sid} {k}: no result (state {st['state']}, cap {st.get('cap')}, heap {st.get('heap')}, block {st.get('block')})")
    csv = get("/sid/data", timeout=10)
    rows = [line.split(",") for line in csv.strip().splitlines()]
    data = np.array([[int(x) for x in r[:3]] for r in rows])
    imu_rows = [[int(x) for x in r[3:]] for r in rows if len(r) == 9]   # acc mg, gyro mrad/s at ~100 Hz
    path = os.path.join(out, f"{sid}_{k}_sl{slope}_mg{margin}.csv")
    after = imu()
    with open(path, "w") as f:
        f.write("# " + json.dumps({**st, "joint": JOINTS.get(sid), "imu_before": before, "imu_after": after}) + "\n" + csv)
    goal, pos = data[:, 0].astype(float), data[:, 1].astype(float)
    ok = pos >= 0
    rms = np.sqrt(np.mean((pos[ok] - goal[ok]) ** 2)) * UNIT
    print(f"  ID {sid:2d} {JOINTS.get(sid, ''):16s} {k} sl{slope:3d} mg{margin}: {len(data)} samples @{st['hz']} Hz, {st['late']} late, {(~ok).sum()} missed reads, "
          f"tracking RMS {rms:.2f} deg, delay {delay_ms(goal[ok], pos[ok], st['hz']):.0f} ms, load {data[ok, 2].min()}..{data[ok, 2].max()}")
    if imu_rows:
        im = np.array(imu_rows, float)
        print(f"      trunk motion (IMU, {len(im)} samples): gyro RMS {np.sqrt((im[:, 3:] ** 2).mean(0)).round(0)} mrad/s, "
              f"acc spread {im[:, :3].std(0).round(0)} mg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hanging", action="store_true", help="confirm the robot hangs with the feet free")
    ap.add_argument("--ids", default=",".join(str(i) for i in JOINTS if i != 32))
    ap.add_argument("--settings", default="16/2,32/2,32/0", help="slope/dead band pairs")
    ap.add_argument("--hz", type=int, default=400)
    args = ap.parse_args()
    if not args.hanging:
        return print("hang the robot (trunk fixed, feet free) in Stance, then pass --hanging")
    out = os.path.join(os.path.dirname(__file__), "..", "analysis", "sysid_rx28", "installed", datetime.date.today().isoformat())
    os.makedirs(out, exist_ok=True)
    for sid in map(int, args.ids.split(",")):
        for sm in args.settings.split(","):
            slope, margin = map(int, sm.split("/"))
            for k, prm in TESTS:
                run(sid, k, prm, slope, margin, args.hz, out)
    print("saved in", os.path.normpath(out))


if __name__ == "__main__":
    main()
