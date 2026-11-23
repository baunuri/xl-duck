"""Play duck.ino's animations (body + head keys, BODY_GAIN, clamp, low-pass as the firmware) on a walk net in plain MuJoCo,
standing. Reports per animation: falls, min/max trunk height change, roll / pitch range. Usage (from train/): .venv/bin/python ../analysis/animchk.py <ckpt>"""
import re, sys, numpy as np
sys.path.insert(0, "src")
from xl_duck_md import play
src = open("../firmware/duck/duck.ino").read()
G = float(re.search(r"BODY_GAIN = ([\d.]+)f", src).group(1))
anims = {}
for name, arr in re.findall(r'\{"([\w ]+)", \d+, (A_\w+)\}', src):
    body = re.search(arr + r"\[\] = \{(.*?)\};", src, re.S).group(1)
    keys = [[float(v.rstrip("f")) for v in k.split(",")] for k in re.findall(r"\{([^{}]*)\}", body)]
    anims[name] = [k + [0] * (8 - len(k)) for k in keys]
pol = play.Policy(sys.argv[1]); rob = play.Robot("walk"); m, base = rob.m, rob.obs
feet = [m.site(n).id for n in ("left_foot", "right_foot")]
def sample(K, t):
    i = 1
    while i < len(K) - 1 and t > K[i][0]: i += 1
    p, q = np.array(K[i - 1]), np.array(K[i]); u = np.clip((t - p[0]) / (q[0] - p[0]), 0, 1); u = u * u * (3 - 2 * u)
    return p + (q - p) * u
for name, K in anims.items():
    hf, bf = np.zeros(3), np.zeros(3)
    def obs(c):
        o = base(c); o[52] = hf[0] * 1.10; o[53] = hf[1] * 1.40; o[54] = np.clip((hf[1] * 0.3 + hf[2]) * 0.31, -0.31, 0.31)
        o[57], o[58], o[59] = bf; return o
    rob.obs = obs; rob.reset("stand"); zs, rs, ps, fell = [], [], [], False
    for i in range(int((K[-1][0] + 1.5) * 50)):
        t = i / 50; a = sample(K, t) if t < K[-1][0] else np.zeros(8)
        bt = np.array([np.clip(a[5] * G * 1e-3, -0.0344, 0.0137), *np.radians(np.clip(a[6:8] * G, -12, 12))])
        hf += (a[1:4] - hf) * 0.3; bf += (bt - bf) * 0.2
        rob.step(pol, np.zeros(3)); d = rob.d; mat = d.xmat[1].reshape(3, 3)
        zs.append(d.xpos[1][2] - d.site_xpos[feet][:, 2].mean()); rs.append(np.degrees(np.arctan2(mat[2, 1], mat[2, 2]))); ps.append(np.degrees(-np.arcsin(mat[2, 0])))
        fell |= rob.fallen()
    z = (np.array(zs) - zs[0]) * 1000
    print(f"{name:>12}: z {z.min():+6.1f}..{z.max():+5.1f} mm  roll {min(rs):+5.1f}..{max(rs):+5.1f}  pitch {min(ps):+5.1f}..{max(ps):+5.1f}{'  FELL' if fell else ''}")
