import serial, time
from dxl import pkt, parse, PORT
import sys; IDS=[int(a) for a in sys.argv[1:]] or [11,12,13,21,31,32,33,41,43,51,52,61,62,63,71]
ERR=["volt","angle","heat","range","chksum","overload","instr"]
s=serial.Serial(PORT,1000000,timeout=0.02)
def rd(i,a,n):
    for _ in range(3):
        s.reset_input_buffer(); s.write(pkt(i,2,bytes([a,n]))); s.flush()
        buf=b""; t=time.perf_counter()
        while time.perf_counter()-t<0.02:
            buf+=s.read(s.in_waiting or 1); r=parse(buf,i)
            if r and len(r[1])==n: return r
    return None
print(" ID model fw  V    T  pos(deg)   limits    torque marg slope punch tlim  alarmLED/shutdown status   load")
for i in IDS:
    r=rd(i,0,50)
    if not r: print(f"{i:3d}  NO FULL READ"); continue
    e,p=r; u=lambda k:p[k]|p[k+1]<<8
    ld=u(40); ld=-(ld&1023) if ld&1024 else ld
    st=",".join(n for b,n in enumerate(ERR) if e>>b&1) or "ok"
    print(f"{i:3d} {u(0):4d} {p[2]:3d} {p[42]/10:4.1f} {p[43]:3d} {u(36):4d}({(u(36)-512)*300/1023:+6.1f}) {u(6):4d}-{u(8):4d}  {p[24]:4d}   {p[26]},{p[27]}  {p[28]},{p[29]}  {u(48) if False else '':>0}{u(34):5d}      {p[17]:3d}/{p[18]:3d}       {st:8s} {ld:5d}  delay={p[5]} baud={p[4]} maxT={u(14)} Tlim={p[11]} V={p[12]/10}-{p[13]/10}")
