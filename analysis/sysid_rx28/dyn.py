import serial, time, numpy as np, sys
from dxl import pkt, parse, PORT
ID=22; C=506; U=300/1023; LIM=341  # ±100 deg hard abort
d=lambda deg: deg/U
s=serial.Serial(PORT,1000000,timeout=0.01)
def txn(inst,params):
    s.reset_input_buffer(); s.write(pkt(ID,inst,params)); s.flush()
    buf=b""; t=time.perf_counter()
    while time.perf_counter()-t<0.01:
        buf+=s.read(s.in_waiting or 1); r=parse(buf,ID)
        if r: return r
def sync_goal(g):
    g=int(np.clip(round(g),C-d(95),C+d(95)))
    s.write(pkt(0xFE,0x83,bytes([30,2,ID,g&0xff,g>>8]))); s.flush(); return g
u16=lambda p,i:p[i]|p[i+1]<<8
sg=lambda v:-(v&1023) if v&1024 else v
def abort(msg):
    txn(3,bytes([32,40,0])); txn(3,bytes([30,C&0xff,C>>8])); print("ABORT:",msg); np.save(OUT,np.array(log)); sys.exit(1)
log=[]; T0=time.perf_counter(); OUT=sys.argv[1]
def run(fn,dur,tag):
    t0=time.perf_counter(); last=None
    while (t:=time.perf_counter()-t0)<dur:
        g=round(fn(t))
        if g!=last: g=sync_goal(g); last=g
        ts=time.perf_counter(); r=txn(2,bytes([36,6]))
        if not r: continue
        e,p=r
        if e: abort(f"servo error 0x{e:02x}")
        pos=u16(p,0)
        if abs(pos-C)>LIM: abort(f"position {pos} outside ±100 deg")
        log.append((ts-T0,last,pos,sg(u16(p,2)),sg(u16(p,4)),tag))
def check():
    e,p=txn(2,bytes([42,2])); print(f"  V={p[0]/10} T={p[1]}C",flush=True)
    if p[1]>72: abort("too hot")
mode=sys.argv[2]
e,p=txn(2,bytes([36,2])); cur=u16(p,0)
txn(3,bytes([30,cur&0xff,cur>>8,60,0])); txn(3,bytes([24,1]))   # torque on in place, slow
if mode=="gravity":
    run(lambda t:C,1.0,0); 
    goals=list(range(C,C+325,12))+list(range(C+325,C-326,-12))+list(range(C-325,C+1,12))
    for k,g in enumerate(goals):
        run(lambda t:g,0.55,k+1)
        if k%30==0: check()
else:
    txn(3,bytes([30,C&0xff,C>>8])); time.sleep(1.5)
    txn(3,bytes([32,0,0]))  # full speed
    tag=0; run(lambda t:C,0.5,tag)
    for amp in [2,5,10,20,40,60,80]:
        for sgn in (1,-1):
            tag+=1; run(lambda t:C+sgn*d(amp),1.0,tag); tag+=1; run(lambda t:C,1.0,tag)
        print("step",amp); check()
    for a,b in [(-60,60),(60,-60),(-30,70),(70,-30)]:   # steps across vertical / through horizontal-ish
        tag+=1; run(lambda t:C+d(a),1.0,tag); tag+=1; run(lambda t:C+d(b),1.2,tag)
    tag+=1; run(lambda t:C,1.0,tag); print("cross steps"); check()
    for amp,f0,f1,T in [(40,0.2,2.5,14),(15,0.5,5,12),(70,0.2,1.2,12)]:
        tag+=1; k=(f1-f0)/T; run(lambda t:C+d(amp)*np.sin(2*np.pi*(f0*t+0.5*k*t*t)),T,tag); print("chirp",amp); check()
    tag+=1; run(lambda t:C,1.0,tag)
    print("TRAIN_END_TAG",tag)
    rng=np.random.default_rng(1)
    for i in range(50):
        tag+=1; tgt=C+d(rng.uniform(-80,80)); run(lambda t:tgt,rng.uniform(0.15,0.7),tag)
    tag+=1; run(lambda t:C,1.0,tag); print("random done"); check()
    txn(3,bytes([32,60,0]))
np.save(OUT,np.array(log)); print("samples",len(log))
