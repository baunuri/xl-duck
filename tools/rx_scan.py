"""Read-only Dynamixel 1.0 scan of the RX-28 bus over the HAT's "bus servo" USB-C port (SW1 = USB): PING every ID, READ
addr 0..49 of each responder. No WRITE packets.  usage: python3 tools/rx_scan.py [port] [baud]"""
import sys, time, serial

args = [a for a in sys.argv[1:] if not a.startswith("-")]
port = args[0] if args else "/dev/ttyACM0"
baud = int(args[1]) if len(args) > 1 else 1000000
s = serial.Serial(port, baud, timeout=0.02)


def reopen(tries=50):
    """the HAT's USB chip drops off when the servo supply dips; wait for it to come back"""
    global s
    try:
        s.close()
    except Exception:
        pass
    for _ in range(tries):
        time.sleep(0.2)
        try:
            s = serial.Serial(port, baud, timeout=0.02)
            print(" [port reopened]", end="", flush=True)
            return
        except (OSError, serial.SerialException):
            pass
    raise IOError(f"{port} did not come back")


def pkt(i, ins, par=b""):
    b = bytes([i, len(par) + 2, ins]) + par
    return b"\xff\xff" + b + bytes([~sum(b) & 0xFF])


def txrx(i, ins, par=b"", wait=0.02):
    p = pkt(i, ins, par)
    try:
        s.reset_input_buffer(); s.write(p); s.flush()
        t0, buf = time.time(), b""
        while time.time() - t0 < wait:
            buf += s.read(256)
    except (OSError, serial.SerialException):
        reopen()
        return None, None, b""
    if buf.startswith(p):
        buf = buf[len(p):]  # half-duplex echo
    k = buf.find(b"\xff\xff" + bytes([i]))
    while k >= 0 and k + 4 <= len(buf):
        n = buf[k + 3]
        st = buf[k:k + 4 + n]
        if len(st) == 4 + n and (~sum(st[2:-1]) & 0xFF) == st[-1]:
            return st[4], st[5:-1], buf
        k = buf.find(b"\xff\xff" + bytes([i]), k + 1)
    return None, None, buf


if __name__ == "__main__":
    print(f"{port} @ {baud}")
    e, _, raw = txrx(1, 0x01)
    print("raw for ping ID 1:", raw.hex(" ") or "(nothing)")
    found = 0
    for i in range(253):
        e, _, _ = txrx(i, 0x01)
        if e is None:
            continue
        found += 1
        e, p, _ = txrx(i, 0x02, bytes([0, 50]), 0.03)
        if not p or len(p) < 50:
            print(f"ID {i:3d} ping ok (err 0x{e:02x}), table read failed")
            continue
        w = lambda a: p[a] | p[a + 1] << 8  # noqa: E731
        print(f"ID {i:3d} model {w(0)} fw {p[2]} baudreg {p[4]} delay {p[5]} | cw {w(6)} ccw {w(8)} | "
              f"volt {p[42] / 10:.1f} V temp {p[43]} C | torque_en {p[24]} pos {w(36)} load {w(40)} | err 0x{e:02x}")
    print("found", found)
