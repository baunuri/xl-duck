import numpy as np
U=np.deg2rad(300/1023); A=0.569
G,D,P,L=np.load("gsweep22.npy").T
m=np.abs(G-512)<=341
g,dirn,pos,load=G[m],D[m],P[m],L[m]
th=(pos-512)*U; e=(g-pos)*U
X=np.c_[np.sin(th),np.cos(th),dirn,np.ones_like(th)]
def fit(y):
    k,*_=np.linalg.lstsq(X,y,rcond=None); r=y-X@k
    return np.hypot(k[0],k[1]),np.arctan2(k[1],k[0]),k[2],k[3],np.sqrt(np.mean(r**2))
a,phi,c,d,rms=fit(-load)
print(f"{m.sum()} points within ±100 deg")
print(f"LOAD: amp {a:.0f}/1023 phase {np.rad2deg(phi):+.1f}deg dir {c:.0f} offset {d:.0f} rms {rms:.0f}  -> S={A*1023/a:.2f} Nm")
a2,phi2,c2,d2,rms2=fit(e)
print(f"ERR : amp {np.rad2deg(a2):.2f}deg phase {np.rad2deg(phi2):+.1f}deg dir {np.rad2deg(c2):.2f}deg offset {np.rad2deg(d2):+.2f}deg rms {np.rad2deg(rms2):.2f}deg -> kp_static={A/a2:.1f} Nm/rad")
print(f"friction (half hysteresis): {abs(c)/a*A:.3f} Nm (load), {abs(c2)/a2*A:.3f} Nm (pos err)")
# compliance curve, load vs error, by counts
ec=np.round((g-pos)).astype(int)
for k in sorted(set(np.abs(ec))):
    sel=np.abs(ec)==k
    print(f"  |err|={k:2d} counts: n={sel.sum():2d}  mean |load|={np.abs(load[sel]).mean():5.0f}")
