"""Keep the duck ESP32's serial port open (opening it resets the board, so open it once), append everything to a log,
and forward commands written to a FIFO.
    python3 tools/duck_log.py [log] [fifo] &      # defaults logs/robot/duck.log (kept, gitignored), /tmp/duck.cmd
    echo -n l > /tmp/duck.cmd                       # e.g. toggle the per-step policy log
"""
import os, sys, time, serial

log = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "robot", "duck.log")
PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C92045746-if00"  # the HAT ESP32 (ACM number changes)
fifo = sys.argv[2] if len(sys.argv) > 2 else "/tmp/duck.cmd"
if not os.path.exists(fifo):
    os.mkfifo(fifo)
cmd = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)  # RDWR: stays open with no writer
s = None
with open(log, "a", buffering=1) as f:
    while True:
        try:  # the USB link drops when the supply dips: reopen (that resets the board; logged)
            s = s or serial.Serial(PORT, 921600, timeout=0.02)
            line = s.readline()
        except (OSError, serial.SerialException) as e:
            if s: f.write(f"{time.time():.3f} LOGGER: {e}, reopening\n")  # once per drop, not every 0.5 s
            s = None; time.sleep(0.5); continue
        if line:
            f.write(f"{time.time():.3f} {line.decode(errors='replace').rstrip()}\n")
        try:
            c = os.read(cmd, 64)
            if c:
                s.write(c)
        except BlockingIOError:
            pass
