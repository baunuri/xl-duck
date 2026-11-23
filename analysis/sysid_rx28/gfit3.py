import numpy as np, sys
U=np.deg2rad(300/1023); A=0.561; C0=506
L=np.load(sys.argv[1]); rows=[]; prev=C0
for k in np.unique(L[:,5]):
    seg=L[L[:,5]==k]; seg=seg[seg[:,0]>=seg[-1,0]-0.25]
    g=seg[0,1]; rows.append((g,np.sign(g-prev),seg[:,2].mean(),seg[:,4].mean())); prev=g
g,dirn,pos,load=np.array(rows[1:]).T
th=(pos-C0)*U; e=(g-pos)*U
X=np.c_[np.sin(th),np.cos(th),dirn,np.ones_like(th)]
def fit(y):
    k,*_=np.linalg.lstsq(X,y,rcond=None); r=y-X@k
    return np.hypot(k[0],k[1]),np.arctan2(k[1],k[0]),k[2],k[3],np.sqrt(np.mean(r**2))
a,phi,c,d,rms=fit(-load); a2,phi2,c2,d2,rms2=fit(e)
print(f"{len(g)} points, max |angle| {np.rad2deg(np.abs(th).max()):.1f} deg")
print(f"LOAD: amp {a:.0f} phase {np.rad2deg(phi):+.1f} rms {rms:.0f} -> S = {A*1023/a:.2f} Nm")
print(f"ERR : amp {np.rad2deg(a2):.2f}deg phase {np.rad2deg(phi2):+.1f} rms {np.rad2deg(rms2):.2f}deg -> kp_static = {A/a2:.1f} Nm/rad, band = ±{np.rad2deg(A*1023/a/(A/a2)):.1f} deg")
print(f"friction: {abs(c)/a*A:.3f} Nm (load), {abs(c2)/a2*A:.3f} Nm (pos)")
