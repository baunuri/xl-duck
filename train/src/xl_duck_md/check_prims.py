"""How faithful the collision primitives are, and how the sim robot rests on the floor.

deviation(): per clearance part, the max distance (mm) of its hull points (robot._part_points: vertices + edge samples)
outside the union of its primitives, and of
points sampled on the primitives' surfaces outside the union of its convex hull pieces. Point-to-geom distances via
mj_geomDistance against a one-body scratch model (a tiny sphere moved to each point).
settle(family, start): drop the robot (play.Robot) on its back / side / front or standing, servos holding home at
kp x0.5 for 1.5 s, then list what touches the floor and what touches itself.

fit(): the slab search behind collision_prims.SLABS / ALLOW_OUT_MM (slow, 30-40 min).
inside_hulls(): which parts lie inside the hull parts (robot.INSIDE_HULLS).
getup(): the flashed stand net getting up at derated servos (the acceptance gate for collision geometry changes).

  python -m xl_duck_md.check_prims [--deviation] [--settle] [--fit] [--inside] [--getup]"""
import argparse

import mujoco
import numpy as np

from xl_duck_md import robot as R
from xl_duck_md.collision_prims import (ALLOW_OUT_MM, HULL_PARTS, MIRRORED, PRIMITIVES, _rot, fit_slabs,
                                        primitives_for)

_R = 1e-5   # probe sphere radius, m
_STEP = 0.002   # surface sample spacing, m


def _pieces(m: mujoco.MjModel) -> dict[str, list[np.ndarray]]:
    """Body-frame vertices of each convex piece of every clearance part (as robot._part_points, kept apart)."""
    out: dict[str, list] = {}
    for g in range(m.ngeom):
        n = m.geom(g).name
        if n.startswith(("box_", "brk_")) and (n.startswith("brk_") or n.endswith("~0")) \
                and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            out.setdefault(R._part(n), []).append(R._mesh_verts(m, g))
    return out


def _grid(a: float, b: float) -> np.ndarray:
    """Points on [-a, a] x [-b, b], about _STEP apart, edges included."""
    u = np.linspace(-a, a, max(2, int(np.ceil(2 * a / _STEP)) + 1))
    v = np.linspace(-b, b, max(2, int(np.ceil(2 * b / _STEP)) + 1))
    return np.stack(np.meshgrid(u, v), -1).reshape(-1, 2)


def _surface(prim) -> np.ndarray:
    """Points on a box / cylinder surface, body frame."""
    kind, size, pos, quat = prim
    if kind == "box":
        pts = []
        for ax in range(3):
            o = [i for i in range(3) if i != ax]
            uv = _grid(size[o[0]], size[o[1]])
            for s in (-1, 1):
                p = np.zeros((len(uv), 3)); p[:, o] = uv; p[:, ax] = s * size[ax]; pts.append(p)
        p = np.vstack(pts)
    else:
        r, h = size
        th = np.linspace(0, 2 * np.pi, max(8, int(2 * np.pi * r / _STEP)), endpoint=False)
        z = np.linspace(-h, h, max(2, int(np.ceil(2 * h / _STEP)) + 1))
        side = np.array([(r * np.cos(t), r * np.sin(t), zz) for t in th for zz in z])
        rad = np.linspace(0, r, max(2, int(np.ceil(r / _STEP)) + 1))
        disc = np.array([(q * np.cos(t), q * np.sin(t)) for q in rad for t in th])
        caps = [np.column_stack([disc, np.full(len(disc), s * h)]) for s in (-1, 1)]
        p = np.vstack([side] + caps)
    return p @ _rot(quat).T + np.array(pos)


def _max_out(points: np.ndarray, geoms: list) -> float:
    """Max over points of the distance (m) outside the union of geoms: primitives (Prim tuples) or convex pieces
    (vertex arrays), all in one scratch body at the origin."""
    spec = mujoco.MjSpec()
    for i, g in enumerate(geoms):
        if isinstance(g, np.ndarray):
            spec.add_mesh(name=f"piece{i}", uservert=g.flatten())
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"piece{i}")
        else:
            kind, size, pos, quat = g
            spec.worldbody.add_geom(type=getattr(mujoco.mjtGeom, f"mjGEOM_{kind.upper()}"),
                                    size=list(size) + [0] * (3 - len(size)), pos=pos, quat=quat)
    spec.worldbody.add_body(mocap=True).add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[_R, 0, 0])
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    probe = m.ngeom - 1
    worst = 0.0
    for p in points:
        d.geom_xpos[probe] = p                            # mj_geomDistance reads the geom pose only
        worst = max(worst, min(mujoco.mj_geomDistance(m, d, probe, g, 0.1, None) for g in range(probe)) + _R)
    return worst


def _parts():
    """(part, is_housing, points, convex pieces, mirror points) of every clearance part but the feet (the sole
    collides); mirror points: a MIRRORED right part's left part's points, else None."""
    spec = mujoco.MjSpec.from_string(R._xml())
    pieces = _pieces(spec.compile())
    pts = {part: (housing, p) for (_, part, housing), p in R._part_points(spec).items() if part not in R.rx.FOOT_GEOMS}
    return [(part, housing, p, pieces[part], pts[MIRRORED[part]][1] if part in MIRRORED else None)
            for part, (housing, p) in sorted(pts.items())]


def _measure(prims, pts, pieces) -> tuple[float, float]:
    return 1000 * _max_out(pts, prims), 1000 * _max_out(np.vstack([_surface(p) for p in prims]), pieces)


def _box_corners(prim) -> np.ndarray:
    _, size, pos, quat = prim
    return np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * size @ _rot(quat).T + pos


def _quick(boxes, pts, eq) -> tuple[float, float]:
    """Fast estimate of (hull out, prims out), m: points to boxes exactly; box corners against the facet planes of the
    part's convex hull (a lower bound for a non-convex part, an underestimate past an edge; _measure has the truth)."""
    d = np.full(len(pts), np.inf)
    for _, size, pos, quat in boxes:
        loc = np.abs((pts - pos) @ _rot(quat)) - size
        d = np.minimum(d, np.linalg.norm(np.maximum(loc, 0), axis=1))
    corners = np.vstack([_box_corners(b) for b in boxes])
    return d.max(), (corners @ eq[:, :3].T + eq[:, 3]).max(axis=1).max()


def fit(top: int = 4) -> dict[str, tuple[int, tuple[float, ...], bool, float, float]]:
    """For every part but the housings, HULL_PARTS and MIRRORED right parts: fit_slabs over 1-4 slabs, every cut axis, cut positions on a 0.05 grid, slab
    boxes in their own or the part's axes; the fewest boxes that meet the limits (hull out <= 3 mm, prims out <= 4 mm),
    else the least prims out at hull out <= 3 mm. The fast estimate's top candidates and the equal cuts get the true
    measure. part -> (axis, cuts, aligned, hull, prims) mm. Hand-entry parts are tried too."""
    from itertools import combinations
    from scipy.spatial import ConvexHull
    grid = [round(float(x), 2) for x in np.arange(0.05, 0.96, 0.05)]
    out = {}
    for part, housing, pts, pieces, _ in _parts():
        if housing or part in HULL_PARTS or part in MIRRORED:
            continue
        eq = ConvexHull(np.vstack(pieces)).equations
        cands = [(2, (), False)] + [(ax, cuts, al) for n in (1, 2, 3) for ax in range(3)
                                    for cuts in combinations(grid, n) for al in (False, True)]
        quick = [(len(c), _quick(fit_slabs(pts, ax, c, al), pts, eq), ax, c, al) for ax, c, al in cands]
        best = None
        for n in (0, 1, 2, 3):                            # fewest boxes first
            q = sorted((t for t in quick if t[0] == n and t[1][0] <= 0.003), key=lambda t: t[1][1])[:top]
            equal = tuple(round(i / (n + 1), 2) for i in range(1, n + 1))   # the estimate misjudges non-convex parts
            for ax, c, al in {t[2:] for t in q} | {(ax, equal, al) for ax in range(3) for al in (False, True)}:
                h, p = _measure(fit_slabs(pts, ax, c, al), pts, pieces)
                if h <= 3 and (best is None or p < best[4]):
                    best = (ax, c, al, h, p)
            if best and best[4] <= 4:
                break
        if best is None:
            raise ValueError(f"{part}: no slab fit keeps hull out <= 3 mm")
        out[part] = best
    return out


def deviation() -> dict[str, tuple[float, float]]:
    """part -> (hull out, prims out), mm: the max distance of the part's mesh points (robot._part_points: vertices +
    2 mm edge samples) outside the union of its primitives, and of points on the primitives' surfaces outside the
    union of its convex pieces. Concavities a piece's convex hull fills need not be covered. Housings: their box_*~0
    mesh against the two crossed boxes (the horn cylinder is the horn mesh, exact). HULL_PARTS collide as their hull:
    (0, 0)."""
    return {part: (0.0, 0.0) if part in HULL_PARTS else _measure(primitives_for(part, pts, housing, mirror_verts=mv),
                                                                 pts, pieces)
            for part, housing, pts, pieces, mv in _parts()}


def inside_hulls() -> dict[str, float]:
    """For the parts not in robot.GROUNDCONTACT_PARTS (the hull parts and the floor-contact parts stay): the max
    distance (mm) of their mesh points outside the union of the HULL_PARTS (head shell, jaw, body shell halves), CAD
    pose and home pose (the worse). <= 1 mm: inside, they cannot meet the floor or another body before a hull does
    (robot.INSIDE_HULLS)."""
    spec = mujoco.MjSpec.from_string(R._xml())
    m = spec.compile()
    d = mujoco.MjData(m)
    pts = R._part_points(spec)
    home = m.qpos0.copy()
    for n, q in R.rx.HOME_JOINTS_RX.items():
        if n != "mouth":
            home[m.jnt_qposadr[m.joint(n).id]] = q
    out: dict[str, float] = {}
    for qpos in (m.qpos0, home):
        d.qpos[:] = qpos
        mujoco.mj_kinematics(m, d)
        world = {part: p @ d.xmat[m.body(body).id].reshape(3, 3).T + d.xpos[m.body(body).id]
                 for (body, part, _), p in pts.items()}
        hulls = [world[h] for h in HULL_PARTS]             # single convex pieces each
        for part, p in world.items():
            if part not in R.GROUNDCONTACT_PARTS and part not in R.rx.FOOT_GEOMS:
                out[part] = max(out.get(part, 0.0), 1000 * _max_out(p, hulls))
    return out


def settle(family: str, start: str) -> dict:
    """Drop the robot of a collision family (walk | groundcontact | allcollisions) at a play.py start pose, servos
    holding home at kp x0.5 for 1.5 s. contacts: geoms touching the floor; self_contacts: robot-robot geom pairs in
    contact (the spec's excluded body pairs never make contacts); trunk_z_mm; grav: gravity in the trunk frame."""
    from xl_duck_md import play
    rob = play.Robot("stand", family=family)
    m, d = rob.m, rob.d
    rob.reset(start)
    for _ in range(int(1.5 / play.DT)):
        q, qd = rob.enc()
        d.qfrc_applied[:] = 0
        d.qfrc_applied[rob.dadr] = np.clip(R.rx.RX_KP * 0.5 * (rob.home - q) - R.rx.RX_KD * qd,
                                           -R.rx.RX_STALL, R.rx.RX_STALL)
        mujoco.mj_step(m, d)
    floor = m.geom("floor").id
    name = lambda g: m.geom(g).name or f"geom{g}@{m.body(m.geom_bodyid[g]).name}"
    contacts, selfc = set(), set()
    for c in d.contact[:d.ncon]:
        if floor in (c.geom1, c.geom2):
            contacts.add(name(c.geom2 if c.geom1 == floor else c.geom1))
        else:
            selfc.add(tuple(sorted((name(c.geom1), name(c.geom2)))))
    grav = d.xmat[1].reshape(3, 3).T @ np.array([0, 0, -1.0])
    return dict(contacts=sorted(contacts), self_contacts=sorted(selfc), trunk_z_mm=1000 * d.xpos[1][2],
                grav=tuple(float(x) for x in grav))



GETUP_CKPT = "policies/md_stand_derate65_24498.pt"   # the flashed stand net
DERATES = ((1.0, 1.0, 1.0), (0.5, 0.65, 1.0), (0.45, 0.5, 0.75))   # servo (kp, stall, no-load speed) multipliers
GATE_DERATES = DERATES + ((0.4, 0.4, 0.7),)   # --gate: spec D6-2 adds the low-battery corner


def getup(start: str, seed: int, kp: float, stall: float, v0: float, rob=None, pol=None, secs: float = 6.0,
          stats: dict | None = None):
    """The stand net from a start pose (all-collisions model, as trained; servos derated: kp, stall torque and no-load speed x), trunk
    velocity jittered by the seed; seconds until first standing (play.Robot.standing), None if not within secs and
    still up at the end. Backlash as the environment sets it (MICRODUCK_BACKLASH, read at import of robot).
    stats, if given, gets the episode's peak trunk angular rate |qvel[3:6]| (rad/s, sampled per policy step) and the neck joints' (5-8) max raw
    target past goal_lo / goal_hi (rad, <= 0 when inside)."""
    from xl_duck_md import play
    rob = rob or play.Robot("stand")
    pol = pol or play.Policy(GETUP_CKPT)
    m, d, rx = rob.m, rob.d, R.rx
    rob.reset(start)
    d.qvel[:3] += np.random.default_rng(seed).normal(0, .05, 3)
    first, peak, neck = None, 0.0, -np.inf
    lim = stall * rx.RX_STALL
    for i in range(int(secs / (play.DT * play.DECIMATION))):
        o = rob.obs(np.zeros(3))
        rob.prev, rob.last = rob.last, pol(o)
        raw = rob.home + rob.last
        neck = max(neck, np.max(np.maximum(raw - rob.goal_hi, rob.goal_lo - raw)[5:9]))
        tgt = np.clip(raw, rob.goal_lo, rob.goal_hi)
        if i == 0: dl = R.CmdDelay(None if R.DELAY_RANGE else 0)   # no delay unless MICRODUCK_DELAY (as before)
        rob.mouth_tick()
        for _ in range(play.DECIMATION):
            rob.servo(dl(tgt), kp, stall, v0)   # play.py's servo model (fitted gains / dead band / supply when set)
            mujoco.mj_step(m, d)
        peak = max(peak, float(np.linalg.norm(d.qvel[3:6])))   # per 20 ms policy step, as the 4 rad/s gate was set
        if first is None and rob.standing():
            first = (i + 1) * play.DT * play.DECIMATION
    if stats is not None:
        stats.update(peak=peak, neck=float(neck))
    return first if rob.standing() else None


def getup_table(seeds: int = 3, ckpt: str = GETUP_CKPT, derates=DERATES, starts=("back", "side", "front"),
                stats: list | None = None) -> list[tuple[tuple[float, float, float], dict[str, list]]]:
    """getup for every derate pair, start and seed: [(derate, {start: [time or None]})]; stats, if given, gets one
    getup stats dict per run."""
    from xl_duck_md import play
    rob, pol = play.Robot("stand"), play.Policy(ckpt)

    def run(*a):
        st = {}
        t = getup(*a, rob, pol, stats=st)
        if stats is not None:
            stats.append(st)
        return t
    return [(der, {st: [run(st, s, *der) for s in range(seeds)] for st in starts}) for der in derates]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--deviation", action="store_true")
    ap.add_argument("--settle", action="store_true")
    ap.add_argument("--fit", action="store_true", help="search fit_slabs' k per part (collision_prims.SLABS)")
    ap.add_argument("--inside", action="store_true", help="parts inside the hull parts (INSIDE_HULLS)")
    ap.add_argument("--getup", action="store_true", help="stand net get-up, 3 seeds, back / side / front, derated "
                                                         "servos (set MICRODUCK_BACKLASH=1)")
    ap.add_argument("--ckpt", default=GETUP_CKPT, help="--getup: stand checkpoint (default: the flashed net)")
    ap.add_argument("--gate", action="store_true", help="--getup: spec D6-2 gate, + derate (0.4,0.4,0.7) and sit "
                                                        "start, peak trunk rate and neck overshoot")
    a = ap.parse_args()
    if a.getup:
        print(f"{a.ckpt}, backlash {R.BACKLASH}: standing after 6 s (mean time to first up)")
        stats = []
        table = getup_table(ckpt=a.ckpt, **(dict(derates=GATE_DERATES, starts=("back", "side", "front", "sit"),
                                                 stats=stats) if a.gate else {}))
        for j, ((kp, st, v0), res) in enumerate(table):
            cells = [f"{k} {sum(t is not None for t in ts)}/{len(ts)}" + (
                f" ({np.mean([t for t in ts if t]):.1f} s)" if any(ts) else "") for k, ts in res.items()]
            if a.gate:
                ts, n = [t for v in res.values() for t in v], sum(map(len, res.values()))
                up = [t for t in ts if t]
                sj = stats[j * n:(j + 1) * n]
                cells.append(f"all {len(up)}/{n}" + (f" ({np.mean(up):.2f} s, max {max(up):.2f})" if up else "")
                             + f", peak {max(x['peak'] for x in sj):.2f} rad/s, neck {max(x['neck'] for x in sj):+.3f}")
            print(f"  kp x{kp:<4} stall x{st:<4} speed x{v0:<4} | " + " | ".join(cells), flush=True)
        if a.gate:
            print(f"  peak trunk rate {max(s['peak'] for s in stats):.2f} rad/s, "
                  f"neck past goal range {max(s['neck'] for s in stats):+.3f} rad")
    if a.inside:
        for part, out in sorted(inside_hulls().items(), key=lambda t: t[1]):
            print(f"{part:28s} {out:7.2f} mm outside{'  INSIDE' if out <= 1 else ''}")
    if a.fit:
        dev = deviation()
        for part, (ax, cuts, al, h, p) in fit().items():
            print(f"{part:28s} axis {ax} cuts {cuts!s:18s} {'aligned' if al else 'own':7s} {h:6.2f} {p:6.2f}{'  OVER' if h > 3 or p > 4 else ''}"
                  + (f"  (hand entry: {dev[part][0]:.2f} {dev[part][1]:.2f})" if part in PRIMITIVES else ""))
    if a.deviation or not (a.settle or a.fit or a.inside or a.getup):
        print(f"{'part':28s} {'hull out':>9s} {'prims out':>9s}  (mm; limits 3 / max(4, allowance))")
        for part, (h, p) in deviation().items():
            lim = max(4.0, ALLOW_OUT_MM.get(part, 0.0))
            print(f"{part:28s} {h:9.2f} {p:9.2f}{'  OVER' if h > 3 or p > lim else ''}{'  hull' if part in HULL_PARTS else ''}"
                  + (f"  allowance {ALLOW_OUT_MM[part]}" if part in ALLOW_OUT_MM else ""))
    if a.settle or not (a.deviation or a.fit or a.inside or a.getup):
        for fam in ("groundcontact", "allcollisions"):
            for start in ("back", "side", "front", "stand"):
                s = settle(fam, start)
                g = " ".join(f"{x:+.2f}" for x in s["grav"])
                print(f"{fam:13s} {start:5s} trunk z {s['trunk_z_mm']:5.1f} mm, grav {g} | floor: {', '.join(s['contacts'])}"
                      + (f" | self: {s['self_contacts']}" if s["self_contacts"] else ""))
