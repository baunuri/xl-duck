"""Self-collision sweep and motion ranges.

    .venv/bin/python sim/check_collisions.py [--scene sim/scene_xl_duck_rx.xml]

Servos are zeroed at the CAD pose (straight legs). Each joint is swept from that pose through
its servo's travel (RX-28: 300 deg = +/-150; X-series: +/-180), 1 deg steps, and the first
contact either way is reported: that's the joint's collision-free motion range. Then the leg
joint pairs that move together are swept on a grid.

Geometry: servo bounding boxes (box_*, conservative: horns included), bracket plates (brk_*) and
the feet. Parts already touching in the CAD pose are bolted together (a bracket on a horn) and
are not counted as collisions; they're listed once.
"""
import argparse
from itertools import product
from pathlib import Path

import mujoco
import numpy as np

STEP_DEG, GRID_DEG = 1.0, 10.0
RX_STALL = 2.24  # actuator forcerange that marks an RX-28 joint (sim/build_mjcf.py STALL)
COUPLED = [("hip_roll", "hip_pitch"), ("hip_pitch", "knee"), ("knee", "ankle"), ("hip_yaw", "hip_pitch")]

ap = argparse.ArgumentParser()
ap.add_argument("--scene", default=str(Path(__file__).resolve().parent / "scene.xml"))
args = ap.parse_args()
m = mujoco.MjModel.from_xml_path(args.scene)
d = mujoco.MjData(m)
zero = m.qpos0.copy()  # CAD pose: all joints 0

geoms = [g for g in range(m.ngeom)
         if m.geom(g).name.startswith(("box_", "brk_")) or m.geom(g).name.endswith("_foot")]
pairs = [(a, b) for i, a in enumerate(geoms) for b in geoms[i + 1:] if m.geom_bodyid[a] != m.geom_bodyid[b]]


def name(g):
    full = m.geom(g).name
    base, _, part = full.removeprefix("box_").removeprefix("brk_").partition("~")
    if full.startswith("box_") and part not in ("", "0"):  # servo: ~0 body, ~1.. horn/idler discs + hubs
        return f"{base} (horn)"
    return base


def ancestors(b):
    out = [b]
    while b > 0:
        b = m.body_parentid[b]
        out.append(b)
    return out


def subtree(body):
    return {b for b in range(m.nbody) if body in ancestors(b)}


d.qpos[:] = zero
mujoco.mj_kinematics(m, d)
bolted = {(a, b) for a, b in pairs if mujoco.mj_geomDistance(m, d, a, b, 0.05, None) <= 5e-4}
pairs = [p for p in pairs if p not in bolted]


def worst(q, moving):
    """Most-penetrating pair (signed distance m, a, b) between moving and non-moving bodies."""
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    best = (np.inf, None, None)
    for a, b in pairs:
        if (m.geom_bodyid[a] in moving) != (m.geom_bodyid[b] in moving):
            dist = mujoco.mj_geomDistance(m, d, a, b, 0.05, None)
            if dist < best[0]:
                best = (dist, a, b)
    return best


def travel_deg(jid):
    act = next(a for a in range(m.nu) if m.actuator_trnid[a][0] == jid)
    return 150.0 if abs(m.actuator_forcerange[act][1] - RX_STALL) < 1e-6 else 180.0


def sweep(j):
    jid = m.joint(j).id
    adr, trav = m.jnt_qposadr[jid], travel_deg(jid)
    moving = subtree(m.jnt_bodyid[jid])
    out = []
    for sign in (-1, 1):
        free, hit = sign * trav, None
        for a in np.arange(STEP_DEG, trav + 1e-9, STEP_DEG):
            q = zero.copy()
            q[adr] = np.radians(sign * a)
            dist, ga, gb = worst(q, moving)
            if dist < 0:
                free, hit = sign * (a - STEP_DEG), f"{name(ga)} <-> {name(gb)}"
                break
        out.append((free, hit))
    return trav, out


def main():
    home = None
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        home = d.qpos.copy()
    print("bolted contacts in the CAD pose (not counted):")
    for k in sorted({f"{name(a)} <-> {name(b)}" for a, b in bolted}):
        print(f"  {k}")

    print(f"\n{'joint':17s} {'servo travel':>13s} {'collision-free':>15s} {'home':>6s}  limited by (- side ; + side)")
    for j in [m.joint(i).name for i in range(1, m.njnt)]:
        if j.startswith("right_"):
            continue  # mirror of left
        trav, ((flo, hlo), (fhi, hhi)) = sweep(j)
        h = f"{np.degrees(home[m.jnt_qposadr[m.joint(j).id]]):+5.0f}" if home is not None else "  -"
        lim = " ; ".join([hlo or "travel", hhi or "travel"])
        print(f"{j:17s} {-trav:+5.0f}..{trav:+4.0f} {flo:+6.0f}..{fhi:+5.0f}  {h}   {lim}")

    print(f"\ncoupled sweeps (left leg, {GRID_DEG:.0f} deg grid over the servo travel):")
    for ja, jb in COUPLED:
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"left_{ja}") < 0:
            continue
        ids = [m.joint(f"left_{x}").id for x in (ja, jb)]
        moving = subtree(m.jnt_bodyid[ids[0]])
        grids = [np.radians(np.arange(-travel_deg(i), travel_deg(i) + 1e-9, GRID_DEG)) for i in ids]
        bad, hits = 0, {}
        for qa, qb in product(*grids):
            q = zero.copy()
            q[m.jnt_qposadr[ids[0]]], q[m.jnt_qposadr[ids[1]]] = qa, qb
            dist, ga, gb = worst(q, moving)
            if dist < 0:
                bad += 1
                k = f"{name(ga)} <-> {name(gb)}"
                hits[k] = hits.get(k, 0) + 1
        n = len(grids[0]) * len(grids[1])
        top = ", ".join(f"{k} ({v})" for k, v in sorted(hits.items(), key=lambda kv: -kv[1])[:3])
        print(f"  {ja:10s} x {jb:10s}: {bad / n:5.0%} of {n} collide   {top}")


if __name__ == "__main__":
    main()
