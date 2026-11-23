import serial, time, sys
from dxl import pkt, parse, PORT
bauds=[int(b) for b in sys.argv[1:]] or [1000000]
for baud in bauds:
    found=[]; garbled=[]
    with serial.Serial(PORT, baud, timeout=0.02) as s:
        for i in range(254):
            ok=False; raws=b""
            for _ in range(2):
                s.reset_input_buffer(); s.write(pkt(i,1)); s.flush(); time.sleep(0.012 if baud>=500000 else 0.03)
                raw=s.read(64); raws+=raw
                if parse(raw,i): ok=True; break
            if ok: found.append(i)
            elif raws: garbled.append((i,raws.hex(' ')))
    print(f"{baud}: {len(found)} servos: {found}")
    for i,h in garbled: print(f"   ID {i}: bytes but no valid reply -> {h}")
