"""Move each RX-28 on the bus to center (512) slowly, one at a time in ID order, then hold. Low speed and a reduced torque
limit (both RAM, reset at power-up) so a blocked joint stalls gently. Any error / Ctrl-C turns torque off on all.
    python3 tools/rx_center.py [port] [--off] [--ids=22,41] [--release] [--together]
    (--off: torque off and exit; --ids: only these; --release: torque off each servo once centered;
    --together: all move at once, same speed / torque limit)"""
import sys, time
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rx_scan import txrx  # noqa: E402  (opens the port at 1 Mbaud)

SPEED = 40          # x 0.111 rpm ~ 27 deg/s
TORQUE_LIMIT = 400  # of 1023
CENTER = 512


def write(i, addr, *vals, n=2):
    par = bytes([addr]) + b"".join(v.to_bytes(n, "little") for v in vals)
    for _ in range(3):
        e, _, _ = txrx(i, 0x03, par)
        if e is not None:
            return e
    raise IOError(f"ID {i}: no reply to write @{addr}")


def read(i, addr, n):
    for _ in range(3):
        e, p, _ = txrx(i, 0x02, bytes([addr, n]), 0.03)
        if p and len(p) >= n:
            return e, p
    raise IOError(f"ID {i}: read @{addr} failed")


def torque_off(ids):
    for i in ids:
        try:
            write(i, 24, 0, n=1)
        except IOError as ex:
            print(ex)


only = [int(x) for a in sys.argv if a.startswith("--ids=") for x in a[6:].split(",")]
ids = [i for i in (only or range(253)) if txrx(i, 0x01)[0] is not None]
print("found", len(ids), ids)
if "--off" in sys.argv:
    torque_off(ids); print("torque off"); sys.exit()
if "--together" in sys.argv:
    try:
        for i in ids:  # goal = here first, so enabling torque doesn't jump
            _, p = read(i, 36, 2)
            write(i, 34, TORQUE_LIMIT); write(i, 32, SPEED); write(i, 30, p[0] | p[1] << 8); write(i, 24, 1, n=1)
        for i in ids:
            write(i, 30, CENTER)
        t0, todo, stall = time.time(), set(ids), {i: 0 for i in ids}
        while todo and time.time() - t0 < 15:
            time.sleep(0.1)
            for i in sorted(todo):
                _, p = read(i, 36, 6)
                pos, load = p[0] | p[1] << 8, (p[4] | p[5] << 8) & 0x3FF
                moving = read(i, 46, 1)[1][0]
                if abs(pos - CENTER) <= 3 and not moving:
                    todo.discard(i); print(f"ID {i:3d} at {pos}, {time.time() - t0:.1f} s"); continue
                stall[i] = stall[i] + 1 if load > 0.9 * TORQUE_LIMIT and not moving else 0
                if stall[i] > 10:
                    write(i, 24, 0, n=1); todo.discard(i); print(f"ID {i:3d} STALLED at {pos}, torque off")
        for i in todo:
            print(f"ID {i:3d} did not settle (pos {read(i, 36, 2)[1][0] | read(i, 36, 2)[1][1] << 8})")
        print("all holding at center; torque off with: python3 tools/rx_center.py --off")
    except BaseException:
        torque_off(ids); print("\naborted: torque off on all"); raise
    sys.exit()
try:
    for i in ids:
        _, p = read(i, 36, 2)
        pos = p[0] | p[1] << 8
        write(i, 34, TORQUE_LIMIT)
        write(i, 32, SPEED)
        write(i, 30, pos)          # goal = here, so enabling torque doesn't jump
        write(i, 24, 1, n=1)
        write(i, 30, CENTER)
        print(f"ID {i:3d}: {pos} -> {CENTER} ...", end="", flush=True)
        t0, stall = time.time(), 0
        while time.time() - t0 < 15:
            time.sleep(0.1)
            e, p = read(i, 36, 6)  # pos, speed, load
            pos, load = p[0] | p[1] << 8, (p[4] | p[5] << 8) & 0x3FF
            moving = read(i, 46, 1)[1][0]
            if e:
                print(f" error 0x{e:02x}", end="")
                break
            if abs(pos - CENTER) <= 3 and not moving:
                break
            stall = stall + 1 if load > 0.9 * TORQUE_LIMIT and not moving else 0
            if stall > 10:
                write(i, 24, 0, n=1)
                print(" STALLED, torque off", end="")
                break
        if "--release" in sys.argv:
            write(i, 24, 0, n=1)
        print(f" at {pos}, load {load}, {time.time() - t0:.1f} s")
        time.sleep(0.5)
    print("done" if "--release" in sys.argv else "all holding at center; torque off with: python3 tools/rx_center.py --off")
except BaseException:
    torque_off(ids); print("\naborted: torque off on all"); raise
