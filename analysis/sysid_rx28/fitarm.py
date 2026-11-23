import numpy as np, sys
from scipy.optimize import least_squares
U=np.deg2rad(300/1023); A=0.561; J_GEOM=1.015e-2; C0=506
L=np.load(sys.argv[1]).astype(float); TRAIN_END=int(sys.argv[2])
t,g,p,tag=L[:,0],(L[:,1]-C0)*U,(L[:,2]-C0)*U,L[:,5]
dt=1e-3; T=np.arange(t[0],t[-1],dt)
def sim(x,delay):
    S,w,vmax,J,fc,b,phi=x
    Gd=g[np.clip(np.searchsorted(t,T-delay,side='right')-1,0,None)]
    q=p[0]; qd=0.0; out=np.empty(len(T)); kv=S/vmax
    for i in range(len(T)):
        u=(Gd[i]-q)/w; u=1.0 if u>1 else (-1.0 if u<-1 else u)
        tau=S*u-kv*qd-b*qd-fc*np.tanh(qd/0.05)-A*np.sin(q+phi)
        qd+=dt*tau/J; q+=dt*qd; out[i]=q
    return np.interp(t,T,out)
train=tag<=TRAIN_END; val=~train
rms=lambda q,m: np.rad2deg(np.sqrt(np.mean((q[m]-p[m])**2)))
x0=np.array([2.8,np.deg2rad(10.6),7.5,J_GEOM+3.3e-3,0.05,0.02,0.0])
lb=[1,1e-2,2,5e-3,0,0,-0.6]; ub=[6,0.5,20,5e-2,1,0.5,0.6]
best=None
for delay in [0.002,0.004,0.006,0.008]:
    sol=least_squares(lambda x:(sim(x,delay)-p)[train][::3],x0,bounds=(lb,ub),
        x_scale=[0.3,0.02,1,2e-3,0.02,0.01,0.05],diff_step=1e-3,max_nfev=150)
    r=rms(sim(sol.x,delay),train); print(f"delay {delay*1e3:.0f} ms train RMS {r:.3f} deg",flush=True)
    if best is None or r<best[0]: best=(r,delay,sol.x); x0=sol.x
r,delay,x=best; S,w,vmax,J,fc,b,phi=x; q=sim(x,delay)
print(f"\nS={S:.2f} Nm  w={np.rad2deg(w):.2f} deg  kp={S/w:.2f} Nm/rad  vmax={vmax:.2f} rad/s  kd_bemf={S/vmax:.3f}")
print(f"J_total={J:.3e}  -> armature = J - J_geom = {J-J_GEOM:.3e} kg m^2")
print(f"fc={fc:.3f} Nm  b={b:.4f} Nm s/rad  phi={np.rad2deg(phi):+.1f} deg  delay={delay*1e3:.0f} ms")
print(f"effective no-load speed (with b): {S/(S/vmax+b):.2f} rad/s, DCMotor damping={S/vmax+b:.3f}")
print(f"RMS train {rms(q,train):.2f} deg, validation {rms(q,val):.2f} deg")
np.save(sys.argv[1].replace('.npy','_fit.npy'),np.r_[x,delay]); np.save(sys.argv[1].replace('.npy','_sim.npy'),q)
