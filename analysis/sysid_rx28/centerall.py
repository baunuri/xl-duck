import serial,time
from dxl import pkt,parse,PORT
import sys; IDS=[int(a) for a in sys.argv[1:]] or [11,12,21,22,23,31,32,33,41,43,51,52,53,61,62,63,71]
s=serial.Serial(PORT,1000000,timeout=0.01)
def tx(i,inst,params):
    for _ in range(3):
        s.reset_input_buffer(); s.write(pkt(i,inst,bytes(params))); s.flush()
        buf=b""; t=time.perf_counter()
        while time.perf_counter()-t<0.015:
            buf+=s.read(s.in_waiting or 1); r=parse(buf,i)
            if r: return r
u16=lambda p,k:p[k]|p[k+1]<<8
for i in IDS:
    e,p=tx(i,2,[36,2]); cur=u16(p,0)
    tx(i,3,[30,cur&0xff,cur>>8,100,0]); tx(i,3,[24,1])
data=bytes([30,2])+b"".join(bytes([i,0x00,0x02]) for i in IDS)   # SYNC_WRITE goal 512 to all
s.write(pkt(0xFE,0x83,data)); s.flush()
t0=time.time(); minV=99
while time.time()-t0<12:
    st={}
    for i in IDS:
        r=tx(i,2,[36,8])
        if r: st[i]=(u16(r[1],0),r[1][6]/10,r[0]); minV=min(minV,r[1][6]/10)
    if all(abs(v[0]-512)<=3 for v in st.values()) and time.time()-t0>1: break
    time.sleep(0.2)
time.sleep(0.5)
print(f"done in {time.time()-t0:.1f}s, min V seen {minV}")
for i in IDS:
    e,p=tx(i,2,[36,8]); print(f"{i:3d} pos {u16(p,0):4d} ({(u16(p,0)-512)*300/1023:+.1f} deg) T={p[7]}C err=0x{e:02x}")
