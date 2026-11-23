import serial, time, numpy as np, sys
from dxl import pkt, parse, PORT
C=512; U=300/1023; d=lambda deg: deg/U
s=serial.Serial(PORT,1000000,timeout=0.01)
def txn(i,inst,params):
    for _ in range(2):
        s.reset_input_buffer(); s.write(pkt(i,inst,bytes(params))); s.flush()
        buf=b""; t=time.perf_counter()
        while time.perf_counter()-t<0.01:
            buf+=s.read(s.in_waiting or 1); r=parse(buf,i)
            if r: return r
u16=lambda p,k:p[k]|p[k+1]<<8
sg=lambda v:-(v&1023) if v&1024 else v
class Abort(Exception): pass
def record(ID):
    log=[]; T0=time.perf_counter()
    def sync_goal(g):
        g=int(np.clip(round(g),C-d(130),C+d(130)))
        s.write(pkt(0xFE,0x83,bytes([30,2,ID,g&0xff,g>>8]))); s.flush(); return g
    def run(fn,dur,tag):
        t0=time.perf_counter(); last=None
        while (t:=time.perf_counter()-t0)<dur:
            g=round(fn(t))
            if g!=last: last=sync_goal(g)
            ts=time.perf_counter(); r=txn(ID,2,[36,8])
            if not r: continue
            e,p=r
            if e: raise Abort(f"servo error 0x{e:02x}")
            if p[7]>72: raise Abort(f"temp {p[7]}C")
            log.append((ts-T0,last,u16(p,0),sg(u16(p,2)),sg(u16(p,4)),tag,p[6]/10,p[7]))
    e,p=txn(ID,2,[36,2]); cur=u16(p,0)
    txn(ID,3,[30,cur&0xff,cur>>8,100,0]); txn(ID,3,[24,1]); txn(ID,3,[30,C&0xff,C>>8]); time.sleep(1.5)
    txn(ID,3,[32,0,0])
    tag=0; run(lambda t:C,0.3,tag)
    for amp in [3,10,20,45,90]:
        for sgn in (1,-1):
            tag+=1; run(lambda t:C+sgn*d(amp),0.6,tag); tag+=1; run(lambda t:C,0.6,tag)
    for amp,f0,f1,T in [(30,0.3,4,8),(10,0.5,8,6)]:
        tag+=1; k=(f1-f0)/T; run(lambda t:C+d(amp)*np.sin(2*np.pi*(f0*t+0.5*k*t*t)),T,tag)
    tag+=1; run(lambda t:C,0.5,tag); train_end=tag
    rng=np.random.default_rng(ID)
    for i in range(25):
        tag+=1; tgt=C+d(rng.uniform(-120,120)); run(lambda t:tgt,rng.uniform(0.15,0.6),tag)
    tag+=1; run(lambda t:C,0.5,tag)
    txn(ID,3,[32,100,0])
    return np.array(log),train_end
for ID in [int(a) for a in sys.argv[1:]]:
    t=time.time()
    try:
        L,te=record(ID); np.save(f"bare/bare_{ID}.npy",L); np.save(f"bare/bare_{ID}_trainend.npy",np.array([te]))
        print(f"{ID}: {len(L)} samples in {time.time()-t:.0f}s, {len(L)/(L[-1,0]-L[0,0]):.0f} Hz, V {L[:,6].min()}-{L[:,6].max()}, T {L[:,7].min():.0f}->{L[:,7].max():.0f}C",flush=True)
    except Abort as ex:
        print(f"{ID}: ABORTED {ex}",flush=True); txn(ID,3,[32,100,0]); txn(ID,3,[30,C&0xff,C>>8])
