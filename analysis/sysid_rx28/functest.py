import serial, time, sys, numpy as np
from dxl import pkt, parse, PORT
IDS=[int(a) for a in sys.argv[1:]]
s=serial.Serial(PORT,1000000,timeout=0.01)
def tx(i,inst,params):
    for _ in range(3):
        s.reset_input_buffer(); s.write(pkt(i,inst,bytes(params))); s.flush()
        buf=b""; t=time.perf_counter()
        while time.perf_counter()-t<0.015:
            buf+=s.read(s.in_waiting or 1); r=parse(buf,i)
            if r: return r
    return None
u16=lambda p,k:p[k]|p[k+1]<<8
sg=lambda v:-(v&1023) if v&1024 else v
D=34  # 10 deg
def hold(i,goal,dur,log):
    tx(i,3,[30,goal&0xff,goal>>8]); t0=time.perf_counter()
    while time.perf_counter()-t0<dur:
        r=tx(i,2,[36,8])
        if not r: log.append(("noreply",)); continue
        e,p=r
        log.append((time.perf_counter()-t0,goal,u16(p,0),sg(u16(p,4)),p[6]/10,p[7],e))
        if e or p[6]<100: return False
    return True
print(" ID   base  slow(+/-10°) err   hold|load|  step 90% time  overshoot  minV  maxT  status")
for i in IDS:
    r=tx(i,2,[36,2])
    if not r: print(f"{i:3d} no reply"); continue
    p0=u16(r[1],0); base=int(np.clip(p0,80,943))
    tx(i,3,[30,p0&0xff,p0>>8,100,0]); tx(i,3,[24,1])      # torque on in place, speed 100
    log=[]; ok=hold(i,base,1.0,log)
    errs=[]; loads=[]
    for g in (base+D,base-D,base):
        if not ok: break
        L=[]; ok=hold(i,g,1.0,L); log+=L
        tail=[x for x in L if len(x)>1 and x[0]>0.6]
        errs.append(np.mean([x[1]-x[2] for x in tail])); loads.append(np.mean([abs(x[3]) for x in tail]))
    t90=ovs=None
    if ok:
        tx(i,3,[32,0,0])                                     # full speed step +10 deg
        L=[]; ok=hold(i,base+D,0.6,L); log+=L
        pts=[x for x in L if len(x)>1]
        reach=[x[0] for x in pts if x[2]>=base+0.9*D]; t90=reach[0]*1e3 if reach else None
        ovs=max(x[2] for x in pts)-(base+D)
        tx(i,3,[32,100,0]); ok=ok and hold(i,base,0.8,[])
    tx(i,3,[24,0])
    pts=[x for x in log if len(x)>1]
    minV=min(x[4] for x in pts); maxT=max(x[5] for x in pts); errbits=max(x[6] for x in pts)
    nr=sum(1 for x in log if len(x)==1)
    st="OK" if ok and errbits==0 and nr==0 else f"FAIL err=0x{errbits:02x} noreply={nr}"
    print(f"{i:3d} {p0:4d}->{base:3d}  " + " ".join(f"{e:+.1f}" for e in errs) + f"   {np.mean(loads) if loads else float('nan'):5.0f}      " +
          (f"{t90:5.0f} ms" if t90 else "  n/a  ") + f"     {ovs if ovs is not None else '-':>3}      {minV:4.1f}  {maxT:3d}  {st}", flush=True)
