import serial, time, sys
PORT="/dev/cu.usbserial-10"
def pkt(i, inst, params=b""):
    body = bytes([i, len(params)+2, inst]) + params
    return b"\xff\xff" + body + bytes([(~sum(body)) & 0xff])
def parse(buf, i):
    # find status packet from id i (skip any local echo of our tx)
    k = 0
    while True:
        k = buf.find(b"\xff\xff" + bytes([i]), k)
        if k < 0 or k+4 > len(buf): return None
        ln = buf[k+3]
        if k+4+ln > len(buf): return None
        body = buf[k+2:k+4+ln-1]; chk = buf[k+3+ln]
        if (~sum(body)) & 0xff == chk and ln >= 2 and body[2] != 0x01 and len(body) == ln+1:
            return body[2], body[3:]  # error, params
        k += 1
def txrx(s, data, wait=0.05):
    s.reset_input_buffer(); s.write(data); s.flush(); time.sleep(wait)
    return s.read(256)
if __name__ == "__main__":
    ID = int(sys.argv[1]) if len(sys.argv) > 1 else 53
    for baud in [57600, 1000000, 115200, 9600, 19200, 200000, 250000, 400000, 500000, 38400]:
        try:
            with serial.Serial(PORT, baud, timeout=0.1) as s:
                for _ in range(2):
                    raw = txrx(s, pkt(ID, 0x01))
                    r = parse(raw, ID)
                    if r: break
                print(f"{baud:>8}: raw={raw.hex(' ') or '-'}  -> {'REPLY err=0x%02x' % r[0] if r else 'no reply'}")
                if r: break
        except Exception as e:
            print(baud, "error", e)
