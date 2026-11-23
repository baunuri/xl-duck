"""The robot's log lines over WiFi (firmware /log, 2026-11-11): no USB needed, the cover stays on.

Asks the robot to send its per-step log lines (the L lines, as on USB serial) to this PC over UDP port 5005, and
appends them to logs/robot/duck_wifi.log as "<unix time> <line>" (duck.log's format: replay_logs reads either).
Ctrl-C (or --secs) stops it and tells the robot to stop sending. This PC must be on the robot's xl-duck WiFi.

    python3 tools/wifi_log.py              # until Ctrl-C
    python3 tools/wifi_log.py --secs 60
"""
import argparse
import os
import socket
import time
import urllib.request

URL = "http://192.168.4.1/log"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "robot", "duck_wifi.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=0)
    args = ap.parse_args()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", 5005))
    sock.settimeout(1.0)
    print(urllib.request.urlopen(URL + "?on=1", timeout=3).read().decode().strip())
    n, t0 = 0, time.time()
    try:
        with open(OUT, "a", buffering=1) as f:
            while not args.secs or time.time() - t0 < args.secs:
                try:
                    data = sock.recv(2048)
                except socket.timeout:
                    continue
                for line in data.decode(errors="replace").splitlines():
                    f.write(f"{time.time():.3f} {line.rstrip()}\n")
                    n += 1
    except KeyboardInterrupt:
        pass
    finally:
        try:
            print(urllib.request.urlopen(URL + "?on=0", timeout=3).read().decode().strip())
        except OSError as e:
            print("could not tell the robot to stop:", e)
        print(f"{n} lines -> {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
