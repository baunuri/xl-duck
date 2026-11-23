"""Find the mouth's closed angle over WiFi (firmware /c?mor= raw step, /c?mcl= save; 2026-11-10).

Steps the mouth from +2 deg down in 0.5 deg steps until the jaws meet: the load rises (the servo pushes against them)
or the position stops following the goal. Closed = the first contact angle + 0.5 deg (meets, does not squeeze); saved
on the robot (NVS). The mouth's torque limit (400 / 1023) keeps the test from squeezing hard.

    python3 tools/mouth_cal.py            # find and save
    python3 tools/mouth_cal.py --dry      # find only
"""
import argparse
import json
import time
import urllib.request

URL = "http://192.168.4.1"
UNIT = 0.2933   # deg per count


def get(q=""):
    return json.load(urllib.request.urlopen(f"{URL}/c{q}", timeout=2))


def mouth(d):
    i = d["id"].index(32)
    return d["p"][i], abs(d["ld"][i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if not get().get("mok"):
        print("mouth servo not found by the robot"); return
    base_load, contact = None, None
    deg = 2.0
    while deg >= -15:
        get(f"?mor={deg}"); time.sleep(0.8)
        rs = [mouth(get()) for _ in range(5)]
        pos = sum(r[0] for r in rs) / len(rs); load = sum(r[1] for r in rs) / len(rs)
        goal = 512 + round(deg / UNIT); lag = pos - goal
        base_load = load if base_load is None else base_load
        print(f"goal {deg:+5.1f} deg ({goal}): pos {pos:6.1f} (lag {lag:+4.1f} counts), load {load:5.1f}")
        if load > base_load + 40 or lag > 4:
            contact = deg; break
        deg -= 0.5
    if contact is None:
        print("no contact down to -15 deg: not changed"); get("?mor=0"); return
    closed = contact + 0.5
    print(f"jaws meet at ~{contact:+.1f} deg -> closed = {closed:+.1f} deg")
    if args.dry:
        get(f"?mor={closed}")
    else:
        get(f"?mcl={closed}")
        time.sleep(1.0)
        p, l = mouth(get())
        print(f"saved; mouth at closed: pos {p}, load {l}")


if __name__ == "__main__":
    main()
