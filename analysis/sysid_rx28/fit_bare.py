import numpy as np, sys
from scipy.optimize import least_squares
from multiprocessing import Pool
U=np.deg2rad(300/1023); ARM=2.97e-3; DELAY=0.002
def fit_one(ID):
    L=np.load(f"bare/bare_{ID}.npy"); te=int(np.load(f"bare/bare_{ID}_trainend.npy")[0])
    t,g,p,tag=L[:,0],(L[:,1]-512)*U,(L[:,2]-512)*U,L[:,5]
    dt=5e-4; T=np.arange(t[0],t[-1],dt)
    Gd=g[np.clip(np.searchsorted(t,T-DELAY,side='right')-1,0,None)]
    def sim(x):  # normalized by S: x = w, vmax, J/S, fc/S, b/S
        w,vmax,jn,fn,bn=x; q=p[0]; qd=0.0; out=np.empty(len(T)); kv=1/vmax+bn
        for i in range(len(T)):
            u=(Gd[i]-q)/w; u=1.0 if u>1 else (-1.0 if u<-1 else u)
            qd+=dt*(u-kv*qd-fn*np.tanh(qd/0.05))/jn; q+=dt*qd; out[i]=q
        return np.interp(t,T,out)
    train=tag<=te; val=~train
    sol=least_squares(lambda x:(sim(x)-p)[train][::2],[0.17,8,1.2e-3,0.02,0.005],
        bounds=([0.02,2,1e-4,0,0],[0.6,30,1e-2,0.3,0.2]),x_scale=[0.02,1,2e-4,0.01,0.002],diff_step=1e-3,max_nfev=200)
    q=sim(sol.x); rms=lambda m:np.rad2deg(np.sqrt(np.mean((q[m]-p[m])**2)))
    w,vmax,jn,fn,bn=sol.x; S=ARM/jn
    return dict(ID=ID,S=S,kp=S/w,band=np.rad2deg(w),damping=S*(1/vmax+bn),vel=1/(1/vmax+bn),
                fc=S*fn,jn=jn,train=rms(train),val=rms(val),T=L[:,7].max(),V=L[:,6].mean())
if __name__=="__main__":
    ids=[int(a) for a in sys.argv[1:]]
    with Pool(8) as pool: R=pool.map(fit_one,ids)
    print(" ID  stall_N·m  kp_N·m/rad  band_deg  damping  vel_rad/s  fc_N·m   J/S(ms²)  RMS tr/val deg  Vavg  Tmax")
    for r in R:
        print(f"{r['ID']:3d}   {r['S']:5.2f}     {r['kp']:5.1f}      {r['band']:5.1f}    {r['damping']:.3f}    {r['vel']:5.2f}    {r['fc']:.3f}   {r['jn']*1e3:.3f}     {r['train']:.2f}/{r['val']:.2f}     {r['V']:.1f}  {r['T']:.0f}")
    import json; json.dump(R,open("bare/fits.json","w"),indent=1,default=float)
    keys=['S','kp','damping','vel','fc']
    A=np.array([[r[k] for k in keys] for r in R])
    print("mean ",np.round(A.mean(0),3)," std%",np.round(100*A.std(0)/A.mean(0),1))
