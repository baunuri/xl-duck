import serial, time, numpy as np, sys
from dxl import pkt, parse, PORT
ID=53; C=512; U=300/1023  # deg per unit
s = serial.Serial(PORT, 1000000, timeout=0.01)
def txn(inst, params, reply=True):
    s.reset_input_buffer(); s.write(pkt(ID,inst,params)); s.flush()
    if not reply: return None
    buf=b""; t=time.perf_counter()
    while time.perf_counter()-t < 0.01:
        buf += s.read(s.in_waiting or 1)
        r = parse(buf, ID)
        if r: return r
    return None
def sync_goal(g):  # broadcast SYNC_WRITE goal pos, no status reply
    g=int(np.clip(round(g),0,1023))
    s.write(pkt(0xFE,0x83,bytes([30,2,ID,g&0xff,g>>8]))); s.flush()
log=[]; T0=time.perf_counter()
def run(goal_fn, dur, tag):
    t0=time.perf_counter(); last=None
    while (t:=time.perf_counter()-t0) < dur:
        g=int(np.clip(round(goal_fn(t)),0,1023))
        if g!=last: sync_goal(g); last=g
        ts=time.perf_counter()
        r=txn(2,bytes([36,6]))
        if not r: continue
        e,p=r
        if e: print("ERR 0x%02x"%e, tag); raise SystemExit(1)
        spd=(p[2]|p[3]<<8); spd=-(spd&1023) if spd&1024 else spd
        ld=(p[4]|p[5]<<8); ld=-(ld&1023) if ld&1024 else ld
        log.append((ts-T0,g,p[0]|p[1]<<8,spd,ld,tag))
def check():
    e,p=txn(2,bytes([42,2])); print(f"  V={p[0]/10} T={p[1]}C", flush=True)
    if p[1]>65: print("too hot, abort"); raise SystemExit(1)
txn(3,bytes([32,0,0]))    # moving speed 0 = max
txn(3,bytes([24,1]))      # torque on
d=lambda deg: deg/U
tag=0
run(lambda t:C,0.5,tag)
# A: steps of increasing size, both directions
for amp in [1,2,3,5,10,20,45,90,135]:
    for sgn in (1,-1):
        tag+=1; run(lambda t:C+sgn*d(amp),0.8,tag); tag+=1; run(lambda t:C,0.8,tag)
    print("step",amp,"deg done"); check()
# B: chirps
for amp,f0,f1,T in [(30,0.2,4,15),(10,0.5,8,15),(60,0.2,2,12)]:
    tag+=1; k=(f1-f0)/T
    run(lambda t:C+d(amp)*np.sin(2*np.pi*(f0*t+0.5*k*t*t)),T,tag); print("chirp",amp,f0,f1); check()
# C: random targets (validation set)
rng=np.random.default_rng(0)
for i in range(60):
    tag+=1; tgt=C+d(rng.uniform(-130,130)); run(lambda t:tgt,rng.uniform(0.1,0.6),tag)
print("random done"); check()
run(lambda t:C,1.0,tag+1)
np.save("sysid_log.npy",np.array(log))
print("samples",len(log),"rate %.0f Hz"%(len(log)/(log[-1][0]-log[0][0])))
