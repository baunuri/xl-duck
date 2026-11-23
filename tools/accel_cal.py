"""Accelerometer calibration for the duck's IMU over WiFi (firmware /a and /acal, 2026-11-10).

While this runs, turn the LIMP robot slowly through many orientations, pausing ~1 s in each (nose up / down, both sides,
upside down, in between). Still samples (|gyro| < 0.05 rad/s) are binned by direction and averaged, then an axis-aligned
ellipsoid is fitted so every reading is 1 g: a_cal = (raw - offset) * gain, per robot axis.

    python3 tools/accel_cal.py [--secs 90]            # record + fit, prints the result
    python3 tools/accel_cal.py --apply                # ... and send it to the robot (saved in NVS)
After applying, level again (Setup: "Level flat", robot limp, trunk resting on the hip yaw servos).
"""
import argparse
import json
import time
import urllib.request

import numpy as np

URL = "http://192.168.4.1"


def fit(a):
    """Axis-aligned ellipsoid A x^2 + B y^2 + C z^2 + D x + E y + F z = 1 -> offset, gain (|(a - o) * g| = 1)."""
    M = np.c_[a ** 2, a]
    p = np.linalg.lstsq(M, np.ones(len(a)), rcond=None)[0]
    q, l = p[:3], p[3:]
    o = -l / (2 * q)
    k = 1 + (q * o ** 2).sum()
    return o, np.sqrt(q / k)


def demo():  # self-check: a known offset / gain is recovered from noisy samples on the sphere
    rng = np.random.default_rng(0)
    u = rng.normal(size=(300, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    o0, g0 = np.array([0.03, -0.05, 0.02]), np.array([1.02, 0.97, 1.05])
    raw = u / g0 + o0 + rng.normal(scale=0.002, size=u.shape)
    o, g = fit(raw)
    assert np.allclose(o, o0, atol=0.005) and np.allclose(g, g0, atol=0.01), (o, g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=90)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    demo()
    cal = json.load(urllib.request.urlopen(URL + "/a", timeout=2))["cal"]
    print(f"current calibration on the robot: offset {cal[:3]}, gain {cal[3:]}")
    print(f"recording {args.secs:.0f} s: turn the limp robot slowly through many orientations, pausing in each...")
    bins, t_end, n = {}, time.time() + args.secs, 0
    while time.time() < t_end:
        try:
            d = json.load(urllib.request.urlopen(URL + "/a", timeout=1))
        except Exception:
            continue
        n += 1
        if d["w"] < 0.05:
            a = np.array(d["a"]); key = tuple(np.round(a / np.linalg.norm(a) * 5).astype(int))   # ~12 deg cells
            bins.setdefault(key, []).append(a)
        time.sleep(0.04)
    a = np.array([np.mean(v, 0) for v in bins.values()])
    print(f"{n} samples, {sum(map(len, bins.values()))} still, {len(a)} distinct orientations")
    span = a.max(0) - a.min(0)
    print("raw per-axis range (g): " + "  ".join(f"{c} {lo:+.2f}..{hi:+.2f}" for c, lo, hi in zip("xyz", a.min(0), a.max(0))))
    if len(a) < 12 or span.min() < 1.2:
        print("not enough coverage: each axis should see roughly -1..+1 g (turn it further, incl. upside down); not fitted")
        return
    o, g = fit(a)
    before = np.abs(np.linalg.norm(a, axis=1) - 1)
    after = np.abs(np.linalg.norm((a - o) * g, axis=1) - 1)
    print(f"offset (g) {np.round(o, 4)}, gain {np.round(g, 4)}")
    print(f"| |a| - 1 g |: before mean {before.mean():.4f} max {before.max():.4f}, after mean {after.mean():.4f} max {after.max():.4f}")
    lvl = np.degrees(np.arctan(np.abs(o[:2]).max()))   # near level only the x / y offsets tilt the reading
    print(f"tilt error near level from the x / y offsets ~ {lvl:.1f} deg (the z offset matters at large tilts)")
    if args.apply:
        v = ",".join(f"{x:.5f}" for x in [*o, *g])
        r = urllib.request.urlopen(f"{URL}/acal?v={v}", timeout=3).read().decode().strip()
        print("robot:", r)


if __name__ == "__main__":
    main()
