import serial, time, numpy as np
from dxl import pkt, parse, PORT
ID=22; C=512; R=409; STEP=12
s=serial.Serial(PORT,1000000,timeout=0.01)
def tx(inst,params):
    for _ in range(3):
        s.reset_input_buffer(); s.write(pkt(ID,inst,params)); s.flush()
        buf=b""; t=time.perf_counter()
        while time.perf_counter()-t<0.01:
            buf+=s.read(s.in_waiting or 1); r=parse(buf,ID)
            if r: return r
    raise SystemExit("no reply")
u16=lambda p,i:p[i]|p[i+1]<<8
sg=lambda v:-(v&1023) if v&1024 else v
tx(3,bytes([32,50,0])); tx(3,bytes([24,1]))
goals=list(range(C,C+R+1,STEP))+list(range(C+R,C-R-1,-STEP))+list(range(C-R,C+1,STEP))
rows=[]
for k,g in enumerate(goals):
    direction=np.sign(g-goals[k-1]) if k else 0
    tx(3,bytes([30,g&0xff,g>>8])); time.sleep(0.3)
    ps=[];ls=[]; t=time.time()
    while time.time()-t<0.25:
        e,p=tx(2,bytes([36,6]))
        if e: raise SystemExit(f"servo error 0x{e:02x} at goal {g}")
        ps.append(u16(p,0)); ls.append(sg(u16(p,4)))
    rows.append((g,direction,np.mean(ps),np.mean(ls)))
    if k%30==0:
        e,p=tx(2,bytes([43,1])); print(f"goal {g} pos {np.mean(ps):.1f} load {np.mean(ls):.0f} T={p[0]}C",flush=True)
        if p[0]>65: raise SystemExit("too hot")
tx(3,bytes([30,0,2]))
np.save("gsweep22.npy",np.array(rows)); print("done",len(rows),"points")
