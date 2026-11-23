import numpy as np, sys
from scipy.optimize import least_squares
U=np.deg2rad(300/1023); A=0.561; J_GEOM=1.015e-2; C0=506
L=np.load("dyn152.npy").astype(float); TRAIN_END=41
t,g,p,tag=L[:,0],(L[:,1]-C0)*U,(L[:,2]-C0)*U,L[:,5]
dt=1e-3; T=np.arange(t[0],t[-1],dt)
def sim(x,delay,bl=0.0):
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
x_free=np.load("dyn152_fit.npy")[:7]
for d in [0.0,0.001]:
    q=sim(x_free,d); print(f"free fit, delay {d*1e3:.0f} ms: train {rms(q,train):.2f} val {rms(q,val):.2f}",flush=True)
# pinned: S, kp from gravity sweep
S0=2.68; w0=S0/14.5
def full(z): vmax,J,fc,b,phi=z; return np.array([S0,w0,vmax,J,fc,b,phi])
z0=[x_free[2],x_free[3],x_free[4],x_free[5],x_free[6]]
best=None
for d in [0.0,0.002,0.004]:
    sol=least_squares(lambda z:(sim(full(z),d)-p)[train][::3],z0,bounds=([2,5e-3,0,0,-0.3],[20,5e-2,1,0.5,0.3]),
                      x_scale=[1,2e-3,0.02,0.01,0.05],diff_step=1e-3,max_nfev=100)
    q=sim(full(sol.x),d); print(f"pinned S/kp, delay {d*1e3:.0f} ms: train {rms(q,train):.2f} val {rms(q,val):.2f}  vmax={sol.x[0]:.2f} J={sol.x[1]:.3e} fc={sol.x[2]:.3f} b={sol.x[3]:.4f} phi={np.rad2deg(sol.x[4]):+.1f}",flush=True)
    if best is None or rms(q,train)<best[0]: best=(rms(q,train),d,sol.x,q)
np.save("dyn152_pinned.npy",np.r_[full(best[2]),best[1]]); np.save("dyn152_pinned_sim.npy",best[3])
# where is the validation error? per-segment worst
q=best[3]; err=np.rad2deg(q-p)
for k in np.unique(tag[val])[:0]: pass
print("val error percentiles (deg):",np.percentile(np.abs(err[val]),[50,90,99]).round(2))
