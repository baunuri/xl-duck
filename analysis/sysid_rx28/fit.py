import numpy as np
from scipy.optimize import least_squares
U=np.deg2rad(300/1023); S=3.1  # stall torque anchor, N*m at 13.4V
L=np.load("sysid_log.npy").astype(float)
t,g,p,tag=L[:,0],(L[:,1]-512)*U,(L[:,2]-512)*U,L[:,5]
# quick model-free look: peak speed from big steps
v=np.gradient(p,t); print("peak |dq/dt| (smoothed): %.2f rad/s"%np.percentile(np.abs(np.convolve(v,np.ones(5)/5,'same')),99.8))
dt=5e-4; T=np.arange(t[0],t[-1],dt)
gidx=np.searchsorted(t,T,side='right')-1
def sim(x):
    w,vmax,J,fc,b,delay=x
    Gd=g[np.clip(np.searchsorted(t,T-delay,side='right')-1,0,None)]
    q=p[0]; qd=0.0; out=np.empty(len(T))
    for i in range(len(T)):
        u=min(1.0,max(-1.0,(Gd[i]-q)/w))
        tau=S*(u-qd/vmax)-fc*np.tanh(qd/0.05)-b*qd
        qd+=dt*tau/J; q+=dt*qd; out[i]=q
    return np.interp(t,T,out)
train=tag<=48+3; val=~train
def res(x): r=sim(x)-p; return r[train][::3]
x0=[np.deg2rad(9),7.0,3e-3,0.05,0.01,0.004]
lb=[1e-3,1,1e-4,0,0,0]; ub=[1,30,5e-2,1,1,0.03]
sol=least_squares(res,x0,bounds=(lb,ub),x_scale=[0.05,1,1e-3,0.05,0.01,0.002],diff_step=1e-3,verbose=0)
x=sol.x; q=sim(x)
rm=lambda m: np.rad2deg(np.sqrt(np.mean((q[m]-p[m])**2)))
w,vmax,J,fc,b,d=x
print(f"slope width w={np.rad2deg(w):.2f} deg  vmax={vmax:.2f} rad/s  J={J:.2e} kg m^2  fc={fc:.3f} Nm  b={b:.4f} Nm s/rad  delay={d*1e3:.1f} ms")
print(f"kp={S/w:.1f} Nm/rad  kd={S/vmax:.3f} Nm s/rad")
print(f"RMS pos error: train {rm(train):.2f} deg, validation(random) {rm(val):.2f} deg")
np.save("fit.npy",x); np.save("simq.npy",q)
