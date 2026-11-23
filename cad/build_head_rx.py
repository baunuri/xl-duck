"""xl-duck RX, all-RX head, step 1: servo positions only (no brackets yet), laid out like MicroDuck's.

Neck: a column of two RX-28s butt to butt (far ends together): the neck-pitch servo stands horn end
down (its horn + idler held by the torso's neck mount), the head-pitch servo on top of it horn end
up; both cases are the neck link.

Head (positions set by hand in FreeCAD, 2026-10-22, MicroDuck-like), one flat layer:
  yaw servo   upside down: horn down on the head-pitch U (fixed), its body turns with the head (long
              end to the right). 6806 bearing (30 x 42 x 7) under the horn: inner ring on a sleeve of the U
              (round its yaw-horn pad), outer ring in a ring of the yoke; the U's plate under it all.
  roll servo  on the yoke right behind the yaw servo (they turn together), long end to the right, horn
              forward: the head frame takes the roll there (in the gap to the yaw servo's back) and at
              a 688 bearing (16 x 8 x 5) at the front on the same axis, both near the head's middle.
  mouth       on the head side (roll link), left of the yaw servo, long end forward: output along y =
              the jaw hinge near mid-head, horn out at the left cheek. The jaw's other side runs in a
              688 bearing (16 x 8 x 5).
  head shell  (roll link) on the head frame, which hangs on the roll horn and the roll bearing; built in
              cad/build_head_shell_rx.py (exec'd here), its outside kept as envelope_head (see-through).
Idler discs only where a bracket holds the idler side (IDLER); elsewhere the case back sits closer.

Run after build_layout_rx.py (cad/build_all.sh). Writes the servos + joints to robot_layout_rx.json
and cad/xl_duck_rx_layout.FCStd, plus the bearings and the head shell's outer envelope (FCStd only).
"""
import json
import math
import time
import os
import sys
from pathlib import Path

import FreeCAD as App
import MeshPart
import Part

REPO = Path(__file__).resolve().parent.parent if "__file__" in dir() else Path.home() / "code" / "xl-duck"
sys.path.insert(0, str(REPO / "cad"))
import rx_parts as rp  # noqa: E402
from rx_servos import BOX, SHAPES, check_shapes, frame, servo_type_entry, write_mesh  # noqa: E402

V = App.Vector

# --- knobs (mm) -----------------------------------------------------------------------------------
NECK_X_FORWARD, NECK_Z = 26.0, 236.0   # neck-pitch axis: ahead of the hip-yaw axes, height (torso + body shell are cut for it)
COUPLE_GAP = 2.0        # neck column: between the two servos' far ends (the coupler plates span it)
BEARINGS = {"6806": dict(od=42.0, id=30.0, t=7.0),   # yaw
            "688": dict(od=16.0, id=8.0, t=5.0)}    # idle sides: roll (front), jaw (right)
CLEAR = 0.3
# yaw stack over the head-pitch axis: the head-pitch U's plate clears the column top's swing, the 6806
# sits on it (inner ring on the U's sleeve, outer ring in the yoke's ring), the yaw horn on top of it
U_GAP, U_T = 1.0, 4.0   # U plate over the column top's swing circle (its chamfered near-end corners); its thickness
YAW_HORN_SCREW = 12.0   # pitch U -> yaw horn: M2 countersunk, overall length; its tip stops 0.3 short of the horn disc's back
U_CHAMFER = (3.0, 2.0)  # head-pitch U: inner corners (arm -> plate underside), outer top edges
U_ARM_R, U_PAD_T = 16.0, 4.0   # head-pitch U: rounded arm ends round the horn / idler, their thickness
U_HUB = ((5.3, 1.8), 4.3)      # its hub bores: horn side the model's 10 mm boss (1.5 proud of the disc) then the 8 mm hub;
                               # idler side the 8 mm hub only
# head layout (x forward, z up): horn points, horn / long-end directions. Yaw: from the head-pitch axis
# (x, y; its height comes from the stack); roll + mouth: from the yaw horn (set by hand in FreeCAD)
HEAD = dict(yaw=((0.0, 0.0, None), (0, 0, -1), (0, -1, 0)),       # horn down on the head-pitch U
            roll=((-25.0, 0.0, 23.5), (1, 0, 0), (0, -1, 0)),     # horn forward (behind the yaw servo); its axis = the roll axis
            mouth=((0.0, 58.5, 32.6), (0, 1, 0), (1, 0, 0)))      # horn out left; its axis = the jaw hinge: over the yaw
            # axis (MicroDuck), 9.1 above the roll axis (their 3.2 scaled is 4.6, but the yaw bearing's holder ring
            # swings up under the mouth servo at roll 25) and 2 mm further out than set by hand (yaw servo's corner)
ROLL_BEARING_X0 = 24.2  # roll idle bearing's back face ahead of the head-pitch axis
JAW_BEARING_Y = -56.5   # jaw idle bearing's inner face (right side, mirroring the mouth horn + hub on the left)

rb = BOX["RX28"].BoundBox
RX_NEAR, RX_FAR, Z_IDLER, RX_HW = -rb.YMin, rb.YMax, rb.ZMin, max(-rb.XMin, rb.XMax)
HALF = -Z_IDLER / 2                    # horn disc face -> case middle
CASE_BACK = -38.5                      # case back face (local z): the idler disc + hub stand 2 + 3 beyond it
# idler disc + hub fitted? Only where a bracket holds the idler side; elsewhere the case back sits closer
IDLER = {"neck_pitch": True, "head_pitch": True, "head_yaw": False, "head_roll": False, "mouth": False}

T0 = time.time()


def tick(what):
    print(f"[{time.time() - T0:6.1f} s] {what}", flush=True)


L = json.loads((REPO / "cad" / "robot_layout_rx.json").read_text())
J, SERVOS = {}, {}


def place(key, horn_pt, horn_dir, long_dir, joint_axis, parent):
    SERVOS[key] = ("RX28", App.Placement(V(*horn_pt), frame(horn_dir, long_dir)))
    J[key] = dict(pos=[float(v) for v in horn_pt], axis=[float(v) for v in joint_axis], parent=parent)


nx, nz = L["joints"]["left_hip_yaw"]["pos"][0] + NECK_X_FORWARD, NECK_Z
hp_z = nz + 2 * RX_FAR + COUPLE_GAP
yaw_x = nx


r_near = max(math.hypot(x, y) for x, y in check_shapes("RX28")["prism"]["poly"] if y < 0)   # the column top's (chamfered)
                                                             # near-end corners about the head-pitch axis
u_z0 = hp_z + r_near + U_GAP                                 # head-pitch U plate underside
ybear_z0 = u_z0 + U_T + CLEAR                                # yaw bearing underside
yaw_horn_z = ybear_z0 + BEARINGS["6806"]["t"]                # yaw horn face (= bearing top)


def pl(k):
    return SERVOS[k][1]


def head_place(key, part, joint_axis, parent):
    (dx, y, dz), horn_dir, long_dir = HEAD[part]
    z = yaw_horn_z if dz is None else yaw_horn_z + dz
    place(key, (nx + dx, y, z), horn_dir, long_dir, joint_axis, parent)


place("neck_pitch", (nx, HALF, nz), (0, 1, 0), (0, 0, 1), (0, 1, 0), "trunk")                 # horn +y, long end up
place("head_pitch", (nx, HALF, hp_z), (0, 1, 0), (0, 0, -1), (0, 1, 0), "neck_pitch")         # horn +y, long end down
head_place("head_yaw", "yaw", (0, 0, 1), "head_pitch")
head_place("head_roll", "roll", (1, 0, 0), "head_yaw")
head_place("mouth", "mouth", (0, 1, 0), "head_roll")
YH, roll_z = J["head_yaw"]["pos"][2], J["head_roll"]["pos"][2]
roll_horn_x, rbear_x0 = J["head_roll"]["pos"][0], nx + ROLL_BEARING_X0
mouth_x, mouth_z = J["mouth"]["pos"][0], J["mouth"]["pos"][2]
# servo bodies: the yaw servo's case turns with the head (its horn is the fixed side)
LINK = {"neck_pitch": "neck_pitch", "head_pitch": "neck_pitch", "head_yaw": "head_yaw", "head_roll": "head_yaw", "mouth": "head_roll"}


def ring(kind, c, axis):
    b, n = BEARINGS[kind], V(*axis)
    return Part.makeCylinder(b["od"] / 2, b["t"], c, n).cut(Part.makeCylinder(b["id"] / 2, b["t"], c, n))


bearings = {"yaw": ring("6806", V(yaw_x, 0, ybear_z0), (0, 0, 1)),
            "roll": ring("688", V(rbear_x0, 0, roll_z), (1, 0, 0)),
            "jaw": ring("688", V(mouth_x, JAW_BEARING_Y, mouth_z), (0, -1, 0))}

# head shell envelope: MicroDuck's head shell, scaled. Its outline measured from their assembly (x from
# their head-yaw axis; half-width, top height above the flat bottom), mm: tapered, rounded rear; the top
# rises toward the flat front face; each cross-section is a dome (straight sides to DOME_START of the
# height, then a superellipse over the top)
MD_OUTLINE = [(-53.8, 22.9, 33.0), (-48.7, 29.7, 40.3), (-43.6, 33.1, 44.8), (-38.5, 35.4, 47.4), (-33.4, 37.1, 49.3), (-23.2, 39.0, 51.3), (-12.9, 41.0, 52.6), (-2.7, 42.5, 53.6),
              (17.7, 43.5, 55.2), (43.3, 43.8, 57.6), (63.7, 43.8, 59.0), (66.3, 43.8, 59.3)]   # (measured, smoothed)
# The rear: the loft runs back to MicroDuck's -53.8 section, flat-capped, and the cap's rim is filleted
# (REAR_FILLET, ours). Their last point (13 x 22 at -56.4) dropped too fast to loft (S-kink on top), and lofting
# right round the back rippled; a fillet is tangent-continuous by construction.
REAR_X, N_SECTIONS = MD_OUTLINE[0][0], 15   # sections evenly spaced in x: uneven spacing made the loft ripple
REAR_FILLET = 12.0      # needs the sections' bottom corners rounder than it (R_BOT 14): at 3 the fillet fails


def _pchip(xs, ys, x):
    """Monotone cubic (Fritsch-Carlson) through (xs, ys): no overshoot between the measured points."""
    d = [(ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k]) for k in range(len(xs) - 1)]
    m = [d[0]] + [0.0 if d[k - 1] * d[k] <= 0 else 2 / (1 / d[k - 1] + 1 / d[k]) for k in range(1, len(d))] + [d[-1]]
    k = max(0, min(len(xs) - 2, next((q for q in range(len(xs) - 1) if x <= xs[q + 1]), len(xs) - 2)))
    hk = xs[k + 1] - xs[k]; t = (x - xs[k]) / hk
    return ((2 * t ** 3 - 3 * t ** 2 + 1) * ys[k] + (t ** 3 - 2 * t ** 2 + t) * hk * m[k]
            + (-2 * t ** 3 + 3 * t ** 2) * ys[k + 1] + (t ** 3 - t ** 2) * hk * m[k + 1])


def md_profile(x):
    """MicroDuck half-width, height at x (their mm, from the yaw axis)."""
    xs = [q[0] for q in MD_OUTLINE]
    return _pchip(xs, [q[1] for q in MD_OUTLINE], x), _pchip(xs, [q[2] for q in MD_OUTLINE], x)


MD_SECTIONS = [(x, *md_profile(x)) for x in
               (REAR_X + (MD_OUTLINE[-1][0] - REAR_X) * k / (N_SECTIONS - 1) for k in range(N_SECTIONS))]
SHELL_SCALE = 1.53      # MicroDuck head -> ours (their robot is 264 tall, ours ~410)
SHELL_DX = 0.0          # envelope shift along x (+ = forward) from MicroDuck's place relative to the yaw axis
SHELL_BOTTOM = 17.4 * SHELL_SCALE   # flat bottom below the roll axis: MicroDuck's 17.4 (3 under its yaw horn)
DOME_START, DOME_P = 0.55, 2.6


def section(x, w, h, z0, r_bot, n=12):
    """Closed wire round one cross-section (at x), from exact pieces (a single periodic spline through
    the corners looped and broke the loft's booleans): flat bottom, r_bot corner arcs, straight sides up
    to DOME_START of the height, then a superellipse dome as two mirrored splines, each from the side
    (tangent up) to the crown (tangent across). One spline over the whole dome bulged ~1 mm beside one
    side's seam (a jagged edge down the loft); the halves sit within 0.001 of the curve. Every section
    has the same 7 edges, so they loft cleanly."""
    P = lambda y, z: V(x, y, z)                                       # noqa: E731
    zs = z0 + DOME_START * h
    H = h - DOME_START * h
    c45 = r_bot * (1 - math.sqrt(0.5))

    def half(sgn):                       # points at even polar angles: the cos^(2/p) spacing bunched at the seam
        pts = []
        for k in range(n + 1):
            t = math.pi / 2 * k / n
            r = (abs(math.cos(t) / w) ** DOME_P + abs(math.sin(t) / H) ** DOME_P) ** (-1 / DOME_P)
            pts.append(P(sgn * r * math.cos(t), zs + r * math.sin(t)))
        bs = Part.BSplineCurve()
        bs.interpolate(Points=pts, InitialTangent=V(0, 0, 1), FinalTangent=V(0, -sgn, 0))
        return bs.toShape()

    edges = [Part.LineSegment(P(-w + r_bot, z0), P(w - r_bot, z0)).toShape(),
             Part.Arc(P(w - r_bot, z0), P(w - c45, z0 + c45), P(w, z0 + r_bot)).toShape(),
             Part.LineSegment(P(w, z0 + r_bot), P(w, zs)).toShape(),
             half(1), half(-1),
             Part.LineSegment(P(-w, zs), P(-w, z0 + r_bot)).toShape(),
             Part.Arc(P(-w, z0 + r_bot), P(-w + c45, z0 + c45), P(-w + r_bot, z0)).toShape()]
    return Part.Wire(edges)


HS_Z0 = roll_z - SHELL_BOTTOM
R_BOT = 14.0


def loaf(t=0.0, rear=True):
    """The head envelope, or with t > 0 the same shape inset by t all round (the shell's inside), t < 0 outset:
    sections shrunk by t (top and bottom by t each), the end sections moved in by t, corner and rear-fillet
    radii reduced by t. (makeOffsetShape fails on this loft.) rear=False: no rear fillet, for parts that only
    use the front half (the fillet fails or goes invalid at some t)."""
    secs = [(yaw_x + SHELL_DX + SHELL_SCALE * x, SHELL_SCALE * w - t, SHELL_SCALE * h - 2 * t) for x, w, h in MD_SECTIONS]
    secs[0] = (secs[0][0] + t,) + secs[0][1:]
    secs[-1] = (secs[-1][0] - t,) + secs[-1][1:]
    sh = Part.makeLoft([section(x, w, h, HS_Z0 + t, r_bot=R_BOT - t) for x, w, h in secs], True, False)
    if not rear:
        return sh
    cap = min((f for f in sh.Faces if f.Surface.__class__.__name__ == "Plane"), key=lambda f: f.CenterOfMass.x)   # the rear cap
    return sh.makeFillet(REAR_FILLET - t, cap.Edges)


tick("envelope")
envelope = loaf()
_bb = envelope.BoundBox
HS_X, HS_Z, HS_HW = (_bb.XMin, _bb.XMax), (_bb.ZMin, _bb.ZMax), _bb.YMax


tick("layout done")
# --- checks ---------------------------------------------------------------------------------------
def servo_shape(k):
    """The RX-28 model, without its idler disc + hub where IDLER[k] is off."""
    if IDLER[k]:
        return SHAPES["RX28"].copy()
    kids = SHAPES["RX28"].childShapes()
    while len(kids) == 1:
        kids = kids[0].childShapes()
    return Part.makeCompound([c for c in kids if c.BoundBox.ZMax > CASE_BACK + 0.1] + [rp.idler_boss(-37.5)])   # (+ the boss)


def shape(k):
    s = servo_shape(k)
    s.transformShape(SERVOS[k][1].toMatrix())
    return s


S = {k: shape(k) for k in SERVOS}


def sbox(k, grow=0.0):  # servo as its box (case + discs, no hubs): quick and a little conservative; grown `grow` all round
    bb_ = BOX["RX28"].BoundBox
    z0 = bb_.ZMin if IDLER[k] else min(CASE_BACK, -37.5 - rp.IDLER_BOSS_H)   # no idler: the box ends past its output boss
    g = grow
    b_ = Part.makeBox(bb_.XLength + 2 * g, bb_.YLength + 2 * g, -z0 + 2 * g, V(bb_.XMin - g, bb_.YMin - g, z0 - g))
    b_.Placement = pl(k)
    return b_


SB = {k: sbox(k) for k in SERVOS}
REPORT = [f"neck-pitch axis x {nx:.1f} z {nz:.1f}; head-pitch axis z {hp_z:.1f}; yaw axis x {yaw_x:.1f}, horn z {YH:.1f}; "
          f"roll axis z {roll_z:.1f}, roll horn x {roll_horn_x:.1f}; roll bearing x {rbear_x0:.1f}; "
          f"mouth (jaw hinge) x {mouth_x:.1f} z {mouth_z:.1f}",
          f"head shell envelope: x {HS_X[0]:.1f}..{HS_X[1]:.1f} ({HS_X[1] - HS_X[0]:.0f} long), z {HS_Z[0]:.1f}..{HS_Z[1]:.1f} "
          f"({HS_Z[1] - HS_Z[0]:.0f} tall), {2 * HS_HW:.0f} wide"]
keys = list(SB)
for i, a in enumerate(keys):
    for b in keys[i + 1:]:
        if {a, b} & {"head_yaw", "head_roll", "mouth"}:
            REPORT.append(f"  {a} <-> {b}: {SB[a].distToShape(SB[b])[0]:.1f} mm")
for n, br in bearings.items():
    REPORT.append(f"  {n} bearing <-> " + ", ".join(f"{k} {br.distToShape(SB[k])[0]:.1f}" for k in ("head_yaw", "head_roll", "mouth")))
def turned(sh, c, axis, deg):
    t = sh.copy()
    t.rotate(c, V(*axis), deg)
    return t


R_AX = V(0, 0, roll_z)
ROLLS = (-25, 0, 25)
# the shell turns with the roll; the yaw link (yaw servo, roll servo) only rolls relative to it, the
# head-pitch link (yaw bearing) yaws and rolls
sweeps = {"mouth (rest)": [SB["mouth"]],
          "yaw + roll servos, roll +/-25": [turned(SB[k], R_AX, (1, 0, 0), a) for a in ROLLS for k in ("head_yaw", "head_roll")],
          "yaw bearing, roll +/-25": [turned(bearings["yaw"], R_AX, (1, 0, 0), a) for a in ROLLS],
          "jaw bearing (rest)": [bearings["jaw"]]}
for k in ("head_yaw", "head_roll"):
    gap = min(turned(SB[k], R_AX, (1, 0, 0), a).distToShape(bearings["jaw"])[0] for a in ROLLS)
    REPORT.append(f"  jaw bearing <-> {k} over roll +/-25: min gap {gap:.1f} mm")
for k in ("head_yaw", "head_roll"):
    gap = min(turned(SB[k], R_AX, (1, 0, 0), a).distToShape(SB["mouth"])[0] for a in ROLLS)
    REPORT.append(f"  mouth <-> {k} over roll +/-25: min gap {gap:.1f} mm")
for n, shapes in sweeps.items():
    out = max((sh.cut(envelope) for sh in shapes), key=lambda c: c.Volume)
    b = out.BoundBox
    REPORT.append(f"  {n}: {out.Volume / 1000:.2f} cm3 outside the envelope (worst pose)"
                  + (f", x {b.XMin:.0f}..{b.XMax:.0f} y {b.YMin:.0f}..{b.YMax:.0f} z {b.ZMin:.0f}..{b.ZMax:.0f}" if out.Volume > 1 else ""))

tick("layout checks done")
# --- brackets ----------------------------------------------------------------------------------------
FACE = rp.face_info(SHAPES["RX28"])
POLY = check_shapes("RX28")["prism"]["poly"]
rp.HUB_BORE = 5.3       # the RX-28 model has a 10 mm boss 1.5 mm proud of the horn disc (rp's 4.2 bore hits it)
PARTS, GROOVE, SCREWS = [], [], []    # GROOVE: face-plate screws, put in from the side groove (short L-key)


def hplate(axis, w0, w1, pts, r=3.0):
    """Plate normal to a world axis from w0 to w1, outline = hull of 2D points in the other two
    axes (x,z for "y"; y,z for "x"; x,y for "z"), convex corners rounded r."""
    def p3(u, v, w):
        return {"x": V(w, u, v), "y": V(u, w, v), "z": V(u, v, w)}[axis]
    hull = rp._hull([(round(u, 4), round(v, 4)) for u, v in pts])
    face = Part.Face(Part.makePolygon([p3(u, v, w0) for u, v in hull] + [p3(*hull[0], w0)]))
    face = face.makeOffset2D(-r, join=0).makeOffset2D(r, join=0)
    n = {"x": V(1, 0, 0), "y": V(0, 1, 0), "z": V(0, 0, 1)}[axis]
    return face.extrude(n * (w1 - w0))


def stadium(axis, w0, w1, cu, cv, r, top):
    """Plate normal to a world axis (w0..w1): a circle r at (cu, cv) and straight sides tangent to it up to
    `top` (v) - exact, no faceted hull (whose corner rounding left tiny faces). u, v as in hplate."""
    def p3(u, v, w):
        return {"x": V(w, u, v), "y": V(u, w, v), "z": V(u, v, w)}[axis]
    n = {"x": V(1, 0, 0), "y": V(0, 1, 0), "z": V(0, 0, 1)}[axis]
    disc = Part.Face(Part.Wire(Part.makeCircle(r, p3(cu, cv, w0), n)))
    rect = Part.Face(Part.makePolygon([p3(cu - r, cv, w0), p3(cu + r, cv, w0), p3(cu + r, top, w0), p3(cu - r, top, w0), p3(cu - r, cv, w0)]))
    return disc.fuse(rect).removeSplitter().extrude(n * (w1 - w0))


def circle(cu, cv, r, n=32):
    return [(cu + r * math.cos(2 * math.pi * k / n), cv + r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def keepout(k):
    return rp.servo_keepout(pl(k), FACE, POLY, Z_IDLER)


# 1. neck coupler (neck link): a plate on each face of the column, across the two servos' far ends
#    (rim to raised-centre level), the two plates mirror images. M2.5 self-tappers from the side groove / far-end
#    recess into the plate (idler face, 29.5 row: the heads sit next to the side connectors).
p = rp.Part3D("neck_coupler", "neck_pitch")
(hr, hc), (ic, ir) = FACE["horn"], FACE["idler"]
ends = [(sx * 15.0, 29.5) for sx in (-1, 1)] + [(sx * 8.5, 35.8) for sx in (-1, 1)]
holes = []
for side, (za, zb) in (("horn", (hr, hc)), ("idler", (ic, ir))):
    pts = []
    for k in ("neck_pitch", "head_pitch"):
        for x, y in ends:
            c = pl(k).multVec(V(x, y, 0))
            pts += circle(c.x, c.z, rp.HOLE_PAD, 16)
            holes.append(Part.makeCylinder(rp.M25_PILOT, 20, V(c.x, -10 if side == "horn" else -30, c.z) + V(0, HALF if side == "horn" else 0, 0), V(0, 1, 0)))
            GROOVE.append((f"coupler -> {k} {side} ({x:+.1f}, {y:.1f})", c, side))
    y0, y1 = sorted((HALF + za, HALF + zb))
    p.add(hplate("y", y0, y1, pts, r=2.0))
p.cut(Part.makeCompound(holes)).cut(keepout("neck_pitch")).cut(keepout("head_pitch"))
PARTS.append(p.finish(fillet=0))

# 2. head-pitch U (head-pitch link): pads on the head-pitch servo's horn + idler, arms up to a plate
#    over the column top's swing; on the plate a boss = the yaw bearing's inner-ring seat and the
#    yaw-horn pad (horn screws from below, before the U goes onto the head-pitch servo)
p = rp.Part3D("pitch_u", "head_pitch")
ppl, ypl = pl("head_pitch"), pl("head_yaw")
UX = U_ARM_R                                                  # plate half-length (x)
holes = []
pads = []
for side in ("horn", "idler"):
    (rb_, db_), ri_ = U_HUB
    pad, h = rp.horn_pad(ppl, side, Z_IDLER, t=U_PAD_T, bore=ri_)
    if side == "horn":                                                # the 10 mm boss next to the disc
        h = h.fuse(rp._placed(Part.makeCylinder(rb_, db_, V(0, 0, 0)), ppl))
    holes.append(h)
    pads.append((pad.BoundBox.YMin, pad.BoundBox.YMax))
(a0, a1), (b0, b1) = sorted(pads)                             # arms' y: outer a0 / b1, inner a1 / b0
# one solid, two views intersected: side (x-z) the arm round + straight up to the plate top; front (y-z) the U,
# chamfered in its inner corners and along its outer top edges
ci, co = U_CHAMFER
zt, zl = u_z0 + U_T, hp_z - U_ARM_R - 1.0
front = [(a0, zl), (a0, zt - co), (a0 + co, zt), (b1 - co, zt), (b1, zt - co), (b1, zl),
         (b0, zl), (b0, u_z0 - ci), (b0 - ci, u_z0), (a1 + ci, u_z0), (a1, u_z0 - ci), (a1, zl)]
front = Part.Face(Part.makePolygon([V(nx - UX - 1.0, y, z) for y, z in front + front[:1]])).extrude(V(2 * UX + 2.0, 0, 0))
p.add(stadium("y", a0, b1, nx, hp_z, U_ARM_R, zt).common(front).removeSplitter())
boss_r = BEARINGS["6806"]["id"] / 2
p.add(Part.makeCylinder(boss_r, yaw_horn_z - u_z0 - U_T + 0.5, V(yaw_x, 0, u_z0 + U_T - 0.5)))
t_ = yaw_horn_z - u_z0                                        # horn face -> the U's underside
csk_d = t_ - (YAW_HORN_SCREW - (rp.DISC_T - 0.3))               # head sunk this far
assert csk_d >= 0, f"yaw horn screws: {YAW_HORN_SCREW} mm too short for the {t_:.1f} mm stack"
_, h = rp.horn_pad(ypl, "horn", Z_IDLER, r=boss_r, t=t_, head_depth=csk_d, csk=True)
holes.append(h)
p.cut(Part.makeCompound(holes))
PARTS.append(p.finish(fillet=0))
for k in range(rp.HORN_HOLES):
    a = math.radians(rp.HORN_HOLE_START + 360.0 * k / rp.HORN_HOLES)
    SCREWS.append((f"pitch U -> yaw horn {k}", V(yaw_x + 8 * math.cos(a), 8 * math.sin(a), u_z0), V(0, 0, 1)))

tick("brackets built")
# 3. yoke (head-yaw link): turns with the yaw servo's case and carries the roll servo
#    a) tray: a slab under the yaw servo and the roll servo, forward to the front arm, with front-rear
#       ribs under it and a thinner cover out over the bearing holder where it pokes past the slab (+y;
#       full height there would hit the mouth servo at roll 25). The yaw servo: 4 countersunk M2.5 from
#       under the tray (its outer hole rows, -4.5 and 29.5) up through its horn-face plate, nuts in its
#       side grooves; b) ring under the tray = the yaw bearing's outer-ring seat, chamfered into the tray;
#       c) a plate on each face of the roll servo (rectangles, 3 holes along the bottom edge each, screws
#       from the groove), chamfered into the tray; f) front arm on the roll axis with an 8 mm pin through
#       the roll idle bearing (688).
(hr, hc), (ic, ir) = FACE["horn"], FACE["idler"]
p = rp.Part3D("yoke", "head_yaw")
ypl, rpl_ = pl("head_yaw"), pl("head_roll")
rbb, ybb = SB["head_roll"].BoundBox, SB["head_yaw"].BoundBox
arm_x0 = ybb.XMax + CLEAR                                   # front arm: from the yaw servo's front ...
arm_x1 = yaw_x + BEARINGS["6806"]["od"] / 2 + 2.5           # ... to flush with the bearing holder ring's front
assert arm_x1 <= rbear_x0 - CLEAR, "front arm runs into the roll bearing"
holes = []
CH = 2.0                                                      # chamfers into the tray
COVER_T = 2.0                                                 # the tray's cover over the bearing holder, past the slab
tray_top = ypl.multVec(V(0, 0, hr)).z - CLEAR                 # the tray's top: CLEAR under the yaw servo's horn-face rim
                                                              # (into the case keepout it left slivers)
tray_bot = ybear_z0 + BEARINGS["6806"]["t"] + CLEAR             # just over the yaw bearing (and the U's boss)
b6 = BEARINGS["6806"]
ring_r = b6["od"] / 2 + 2.5
# a) slab under both servos + the front arm's root (rounded outline in plan), cover over the holder ring
x_rear = rbb.XMin - (CH + 1.0)                               # tray's rear edge: under the roll servo's back-plate chamfer
corners = [(x, y) for x in (x_rear, ybb.XMax) for y in (ybb.YMin, ybb.YMax + 1.5)] + [(arm_x1, -8.0), (arm_x1, 8.0)]
# (+y: past the yaw servo's short end, so the pocket for its raised centre stays inside; front: flush with the arm
# and the bearing holder's front)
p.add(hplate("z", tray_bot, tray_top, corners, r=6.0))
tray_fp = hplate("z", tray_bot - 20, tray_top + 20, corners, r=6.0)   # the tray's outline: add-ons stay inside it (no overhangs)
p.add(Part.makeCylinder(ring_r, COVER_T + 0.3, V(yaw_x, 0, tray_bot - 0.3)))
# yaw servo: countersunk from under the tray, through its horn-face plate, nut in the groove
for x, y in [(sx * 15.0, y) for sx in (-1, 1) for y in (-4.5, 29.5)]:
    c = ypl.multVec(V(x, y, 0))
    holes.append(Part.makeCylinder(rp.M25_CLEAR, tray_top - tray_bot + 2, V(c.x, c.y, tray_bot - 1)))
    holes.append(Part.makeCone(2.6, rp.M25_CLEAR, 2.6 - rp.M25_CLEAR, V(c.x, c.y, tray_bot), V(0, 0, 1)))
    holes.append(Part.makeCylinder(2.6, 1.0, V(c.x, c.y, tray_bot - 1.0)))
    SCREWS.append((f"yoke -> head_yaw ({x:+.0f}, {y:.1f}), countersunk from below, nut in the groove", V(c.x, c.y, tray_bot), V(0, 0, 1)))
# ribs under the tray, front-rear: out to the tray's edge with 45-deg chamfered ends (no overhang), clear
# of the bearing (inside the ring)
RIB_W, RIB_H = 2.4, 4.0
for ry in (-36.0, -20.0, 9.0):
    span = tray_fp.common(Part.makeLine(V(-500, ry, tray_bot), V(500, ry, tray_bot)))
    rx0, rx1 = span.BoundBox.XMin, span.BoundBox.XMax
    tri = Part.Face(Part.makePolygon([V(x, ry - RIB_W / 2, z) for x, z in (
        (rx0, tray_bot + 0.3), (rx1, tray_bot + 0.3), (rx1, tray_bot), (rx1 - RIB_H, tray_bot - RIB_H),
        (rx0 + RIB_H, tray_bot - RIB_H), (rx0, tray_bot), (rx0, tray_bot + 0.3))])).extrude(V(0, RIB_W, 0))
    p.add(tri.common(tray_fp).cut(Part.makeCylinder(b6["od"] / 2, 50, V(yaw_x, 0, tray_bot - 25))))
# b) yaw bearing outer-ring seat, chamfered into the tray
p.add(Part.makeCylinder(ring_r, tray_bot - ybear_z0 + 0.5, V(yaw_x, 0, ybear_z0)).cut(
    Part.makeCylinder(b6["od"] / 2, 50, V(yaw_x, 0, ybear_z0 - 1))))
foot = hplate("z", tray_bot - 20, tray_bot + 1, corners, r=6.0).fuse(Part.makeCylinder(ring_r, 21, V(yaw_x, 0, tray_bot - 20)))
p.add(Part.makeCone(ring_r - 0.3, ring_r + CH + 0.3, CH + 0.6, V(yaw_x, 0, tray_bot - CH - 0.3), V(0, 0, 1)).cut(
    Part.makeCylinder(b6["od"] / 2, 50, V(yaw_x, 0, ybear_z0 - 1))).common(foot))     # only under the plate (no overhang)
# c) roll servo: a rectangular plate on each face (rim to raised-centre level), 3 holes along its bottom
#    edge (local x = world z), down into the tray; a chamfer along each plate's outer foot
r_rows = (-4.5, 12.5, 29.5)
lx0, lx1 = tray_top - roll_z - 0.3, -15.0 + rp.HOLE_PAD         # local x: into the tray .. over the hole row
ly0, ly1 = min(r_rows) - rp.HOLE_PAD, max(r_rows) + rp.HOLE_PAD
for side, (za, zb), z_out, sgn in (("idler", (ic, ir - CLEAR), ic, -1), ("horn", (hr + CLEAR, hc), hc, 1)):   # CLEAR off the rim
    C = 4.5                                                     # top corners: past the case's raised-centre outline (no slivers)
    outline = [(lx0, ly0), (lx0, ly1), (lx1 - C, ly1), (lx1, ly1 - C), (lx1, ly0 + C), (lx1 - C, ly0)]
    p.add(rp._placed(Part.Face(Part.makePolygon([V(x, y, za) for x, y in outline + outline[:1]])).extrude(V(0, 0, zb - za)), rpl_))
    for y in r_rows:
        holes.append(rp._placed(Part.makeCylinder(rp.M25_PILOT, 12, V(-15.0, y, (za + zb) / 2 - 6)), rpl_))
        GROOVE.append((f"yoke -> head_roll {side} face (-15, {y:.1f})", rpl_.multVec(V(-15.0, y, 0)), side))
    xf = tray_top - roll_z                                     # foot of the plate (tray top), local x
    tri = Part.Face(Part.makePolygon([V(xf - 0.3, ly0, z_out - sgn * 0.3), V(xf - 0.3, ly0, z_out + sgn * CH),
                                      V(xf + CH, ly0, z_out - sgn * 0.3), V(xf - 0.3, ly0, z_out - sgn * 0.3)]))
    p.add(rp._placed(tri.extrude(V(0, ly1 - ly0, 0)), rpl_))
# f) front arm on the roll axis + pin through the 688's bore
b8 = BEARINGS["688"]
p.add(hplate("x", arm_x0, arm_x1, circle(0, roll_z, 8.0) + [(-8.0, tray_bot), (8.0, tray_bot)]))   # down to the tray's underside
for sy in (-1, 1):                                                # chamfer along the arm's foot, inside the tray's outline
    tri = Part.Face(Part.makePolygon([V(arm_x0, sy * y, z) for y, z in (
        (8.0 - 0.3, tray_top - 0.3), (8.0 + CH + 0.3, tray_top - 0.3), (8.0 - 0.3, tray_top + CH + 0.3), (8.0 - 0.3, tray_top - 0.3))]))
    p.add(tri.extrude(V(arm_x1 - arm_x0, 0, 0)).common(tray_fp))
p.add(Part.makeCylinder(b8["id"] / 2 - 0.05, rbear_x0 + b8["t"] - (arm_x1 - 1.0), V(arm_x1 - 1.0, 0, roll_z), V(1, 0, 0)))   # through the 688, flush with its front
p.cut(Part.makeCompound(holes)).cut(keepout("head_yaw")).cut(keepout("head_roll"))
PARTS.append(p.finish(fillet=0))

# 4. head frame (head-roll link): pad on the roll horn (in the gap behind the yaw servo) and an arm up to
#    a bridge over the yaw servo (clear of the yoke's corners at roll +/-25); front arm round the roll
#    idle bearing's outer ring; the mouth servo on two short ridges down from the bridge, one on each
#    face (the hole row nearest the bridge); a support on the right
#    with an 8 mm pin through the jaw's idle bearing. The shell bolts to the bridge (step 5).
#    The three arms (rear on the roll horn, front round the roll bearing, the jaw pin support) are parts of
#    their own, butting up against the plate's underside: 2 M2.5 self-tappers each, down from the plate's top
#    into the arm's top end; the arms thickened for them.
p = rp.Part3D("head_frame", "head_roll")
mpl = pl("mouth")
mbb = SB["mouth"].BoundBox
BR_T, ROLL_MAX = 4.0, math.radians(25.0)
yaw_side = [SB["head_yaw"], PARTS[-1].solid]                  # yaw link in front of the roll horn: yaw servo + yoke
corners = [(yy, zz - roll_z) for sh in yaw_side for yy in (sh.BoundBox.YMin, sh.BoundBox.YMax)
           for zz in (sh.BoundBox.ZMin, sh.BoundBox.ZMax)]
z_sweep = max(yy * math.sin(t) + zz * math.cos(t) for yy, zz in corners for t in (-ROLL_MAX, ROLL_MAX))
br_z0 = roll_z + z_sweep + 1.5                                # bridge underside
holes = []
ARM_THREAD, ARM_RING = 6.0, 5.5         # arm screws: thread length (into the arm's top); the plate's material ring round each
FRAME_ARMS, ARM_CUTS, ARM_SCREW_PTS = [], [], []


def arm_screws(part, pts):
    """2 M2.5 self-tappers down from the plate's top into the arm's top end at pts (x, y): the pilots
    (returned, for the arm), the plate's clearance holes (ARM_CUTS: cut after the deck is on)."""
    hs = []
    for x, y in pts:
        ARM_SCREW_PTS.append((x, y))
        hs.append(Part.makeCylinder(rp.M25_PILOT, ARM_THREAD + 0.5, V(x, y, br_z0 - ARM_THREAD)))
        ARM_CUTS.append(Part.makeCylinder(rp.M25_CLEAR, BR_T + 2.0, V(x, y, br_z0 - 1.0)))
        SCREWS.append((f"head frame -> {part.name} ({x:.0f}, {y:.0f}), down from the top", V(x, y, br_z0 + BR_T), V(0, 0, -1)))
    return hs


# a) rear arm: pad on the roll horn, up to the plate
ROLL_ARM_T = 6.4                                              # the arm on the roll horn: 0.6 off the yaw servo's back (rolling
                                                              # doesn't change that gap); thick enough for its 2 screws on top
pad, h = rp.horn_pad(rpl_, "horn", Z_IDLER, t=ROLL_ARM_T)
px0, px1 = pad.BoundBox.XMin, pad.BoundBox.XMax
top_in = br_z0                                                # the arms butt against the plate's underside
arm_r = rp.Part3D("head_arm_rear", "head_roll")
arm_r.add(stadium("x", px0, px1, 0.0, roll_z, rp.PAD_R, top_in))
_xm = (px0 + px1) / 2
arm_r_holes = [h] + arm_screws(arm_r, [(_xm, -(rp.PAD_R - 3.5)), (_xm, rp.PAD_R - 3.5)])
for k in range(rp.HORN_HOLES):
    a_ = math.radians(rp.HORN_HOLE_START + 360.0 * k / rp.HORN_HOLES)
    SCREWS.append((f"head frame -> roll horn {k}", V(px1, 8 * math.sin(a_), roll_z + 8 * math.cos(a_)), V(-1, 0, 0)))
# b) front arm round the roll idle bearing's outer ring
b8 = BEARINGS["688"]
fx0, fx1 = rbear_x0, rbear_x0 + b8["t"]
arm_f = rp.Part3D("head_arm_front", "head_roll")
_rf = b8["od"] / 2 + 2.5
arm_f.add(stadium("x", fx0, fx1 + 3.0, 0.0, roll_z, _rf, top_in))       # 8 thick: 2 more than the bearing needs (the screws)
_xm = (fx0 + fx1 + 3.0) / 2
arm_f_holes = [Part.makeCylinder(b8["od"] / 2, b8["t"] + 0.01, V(fx0 - 0.005, 0, roll_z), V(1, 0, 0)),     # bearing seat
               Part.makeCylinder(b8["od"] / 2 - 1.5, 5, V(fx0, 0, roll_z), V(1, 0, 0))]                    # lip in front of it
arm_f_holes += arm_screws(arm_f, [(_xm, -(_rf - 3.5)), (_xm, _rf - 3.5)])
# c) mouth servo: a ridge down from the bridge on each face (horn face out, back face in, both within the
#    case's own thickness: rim to raised centre, CLEAR off the rim), screwed through the hole row nearest the
#    bridge (local x = +15 = world up; 3 holes per face, screws from the top groove). The ridges stop just
#    over the raised centre (its outline + clearance reaches local x 12.5).
m_rows = (-4.5, 12.5, 29.5)
m_x0, m_x1 = 12.6, br_z0 + 0.5 - mouth_z                         # local x: over the raised centre .. into the bridge
m_y0, m_y1 = min(m_rows) - rp.HOLE_PAD, max(m_rows) + rp.HOLE_PAD
ridge_in = {}                                                       # each ridge's face toward the servo's middle (world y)
for side, (za, zb), z_in in (("horn", (hr + CLEAR, hc), hr + CLEAR), ("idler", (ic, ir - CLEAR), ir - CLEAR)):
    p.add(rp.local_box(mpl, m_x0, m_x1, m_y0, m_y1, za, zb))
    for y in m_rows:
        holes.append(rp._placed(Part.makeCylinder(rp.M25_PILOT, 12, V(15.0, y, (za + zb) / 2 - 6)), mpl))
        GROOVE.append((f"head frame -> mouth {side} face (+15, {y:.1f})", mpl.multVec(V(15.0, y, 0)), side))
    ridge_in[side] = mpl.multVec(V(0, 0, z_in)).y
my_out = mpl.multVec(V(0, 0, hc)).y                           # the outer ridge's outer face (raised-centre level)
# d) bridge: from the rear arm over the yaw servo to the front arm, out over the mouth servo's plate
bx0, bx1 = px0, fx1 + 1.0
p.add(rp.box(bx0, bx1, -30.0, 30.0, br_z0, br_z0 + BR_T, r=4.0))
p.add(rp.box(mbb.XMin, mbb.XMax, 20.0, my_out, br_z0, br_z0 + BR_T))
# e) jaw pin support (right) + pin through the jaw's idle bearing
jy0 = JAW_BEARING_Y + CLEAR                                   # support's outer face (bearing's inner face + clearance)
JS_T = 7.0                                                    # (thick enough for its screws)
arm_j = rp.Part3D("jaw_support", "head_roll")
arm_j.add(stadium("y", jy0, jy0 + JS_T, mouth_x, mouth_z, 8.0, top_in))
arm_j.add(Part.makeCylinder(b8["id"] / 2 - 0.05, b8["t"] + CLEAR + 1.0, V(mouth_x, jy0 + 0.5, mouth_z), V(0, -1, 0)))
arm_j_holes = arm_screws(arm_j, [(mouth_x - 5.0, jy0 + JS_T / 2), (mouth_x + 5.0, jy0 + JS_T / 2)])
p.add(rp.box(mouth_x - 10, mouth_x + 10, jy0, -20.0, br_z0, br_z0 + BR_T))
# f) chamfers where the mouth ridges meet the bridge's underside, clipped to the bridge's outline (no overhangs)
bfp = rp.box(bx0, bx1, -30.0, 30.0, br_z0 - 30, br_z0 + BR_T, r=4.0).fuse(
    rp.box(mbb.XMin, mbb.XMax, 20.0, my_out, br_z0 - 30, br_z0 + BR_T)).fuse(
    rp.box(mouth_x - 10, mouth_x + 10, jy0, -20.0, br_z0 - 30, br_z0 + BR_T))


def foot_chamfer(axis, w, sgn, u0, u1):
    """45-deg chamfer under the bridge along a plate's face (plane `axis` = w, material on the -sgn side),
    from u0 to u1 along the face; clipped to the bridge's outline."""
    pts = [(w - sgn * 0.3, br_z0 + 0.3), (w + sgn * CH, br_z0 + 0.3), (w - sgn * 0.3, br_z0 - CH - 0.3)]
    if axis == "x":                                     # face normal x, chamfer runs along y
        f = Part.Face(Part.makePolygon([V(x, u0, z) for x, z in pts + pts[:1]]))
        return f.extrude(V(0, u1 - u0, 0)).common(bfp)
    f = Part.Face(Part.makePolygon([V(u0, y, z) for y, z in pts + pts[:1]]))      # face normal y, along x
    return f.extrude(V(u1 - u0, 0, 0)).common(bfp)


mx0, mx1 = mpl.multVec(V(0, m_y0, 0)).x, mpl.multVec(V(0, m_y1, 0)).x
for side, sgn in (("horn", -1), ("idler", 1)):                                 # mouth ridges' inner faces, over the servo
    p.add(foot_chamfer("y", ridge_in[side], sgn, min(mx0, mx1), max(mx0, mx1)))
p.cut(Part.makeCompound(holes)).cut(keepout("mouth"))
PARTS.append(p.finish(fillet=0))
ARM_CUTS = ARM_CUTS[0].fuse(ARM_CUTS[1:])                     # the screws' clearance holes: cut after the deck is fused on (shell script)
for a_, hs_ in ((arm_r, arm_r_holes), (arm_f, arm_f_holes), (arm_j, arm_j_holes)):
    a_.cut(Part.makeCompound(hs_)).cut(keepout("mouth"))
    PARTS.append(a_.finish(fillet=0))
    FRAME_ARMS.append(a_)
REPORT.append(f"  head frame bridge underside z {br_z0:.1f} (yaw link sweeps to {roll_z + z_sweep:.1f} at roll 25)")

tick("head frame built")
exec(compile((REPO / "cad" / "build_head_shell_rx.py").read_text(), "build_head_shell_rx.py", "exec"))   # shell, jaw, lip, eye
tick("shell built")
# --- bracket checks ------------------------------------------------------------------------------------
if os.environ.get("FAST") == "1":
    REPORT.append("checks skipped (FAST=1): interference, pitch/roll/jaw sweeps")
else:
    exec(compile((REPO / "cad" / "check_head_rx.py").read_text(), "check_head_rx.py", "exec"))
# --- FCStd + layout JSON ---------------------------------------------------------------------------
doc = App.openDocument(str(REPO / "cad" / "xl_duck_rx_layout.FCStd"))
keep = ("bracket_left", "bracket_right", "bracket_torso")
for o in list(doc.Objects):
    if (o.Name.startswith(("XL430_", "_2XL430_", "bone_neck", "bone_head", "bone_mouth", "envelope_", "bearing_"))
            or o.Name in {f"RX28_{k}" for k in SERVOS} or (o.Name.startswith("bracket_") and not o.Name.startswith(keep))):
        doc.removeObject(o.Name)
for key, (typ, plc) in SERVOS.items():
    o = doc.addObject("Part::Feature", f"{typ}_{key}")
    o.Shape, o.Placement = servo_shape(key), plc
for q in PARTS:
    doc.addObject("Part::Feature", f"bracket_{q.name}").Shape = q.solid
doc.addObject("Part::Feature", "envelope_head").Shape = envelope   # the shell's outside (see-through)
for n, br in bearings.items():
    doc.addObject("Part::Feature", f"bearing_{n}").Shape = br
allj = {**L["joints"], **J}
for name, j in J.items():
    if j["parent"] in allj:
        a, b = V(*allj[j["parent"]]["pos"]), V(*j["pos"])
        if (b - a).Length > 1e-3:
            doc.addObject("Part::Feature", f"bone_{name}").Shape = Part.makeCylinder(2.5, (b - a).Length, a, b - a)
doc.recompute()
doc.save()

L["joints"].update(J)
L["servos"] = {k: v for k, v in L["servos"].items() if v["type"] == "RX28"}
L["servo_types"] = {"RX28": servo_type_entry("RX28")}
write_mesh("RX28")
for k, (t, p) in SERVOS.items():
    L["servos"][k] = dict(type=t, link=LINK[k], pos=list(p.Base), idler=IDLER[k], quat_wxyz=[p.Rotation.Q[3], *p.Rotation.Q[:3]])
heads = ("neck_u", "pitch_yaw", "yaw_cradle", "head_frame", "head_jaw", "head_shell", "head_lip", "head_eye", "head_face",
         "jaw_hub_left", "jaw_hub_right")
L["brackets"] = [b for b in L["brackets"] if b["name"] not in heads]
L.pop("head_screws", None)
mesh_dir = REPO / "cad" / "vendor" / "meshes"
L["brackets"] = [b for b in L["brackets"] if b["name"] not in {q.name for q in PARTS}]
for q in PARTS:
    bb = q.solid.BoundBox
    L["brackets"].append(dict(name=q.name, link=q.link, mesh=f"cad/vendor/meshes/rx_{q.name}.stl", volume_mm3=q.solid.Volume,
                              material=MATERIAL.get(q.name, "bracket"), check_meshes=[f"cad/vendor/meshes/rx_{q.name}~{i}.stl" for i in range(len(q.pieces))],
                              center=[bb.Center.x, bb.Center.y, bb.Center.z], size=[bb.XLength, bb.YLength, bb.ZLength]))
    MeshPart.meshFromShape(Shape=q.solid, LinearDeflection=0.15, AngularDeflection=0.25).write(str(mesh_dir / f"rx_{q.name}.stl"))
    for i, piece in enumerate(q.pieces):
        MeshPart.meshFromShape(Shape=piece, LinearDeflection=0.3, AngularDeflection=0.5).write(str(mesh_dir / f"rx_{q.name}~{i}.stl"))
    MeshPart.meshFromShape(Shape=q.solid, LinearDeflection=0.05, AngularDeflection=0.2).write(str(REPO / "cad" / "print" / f"{q.name}.stl"))
(REPO / "cad" / "robot_layout_rx.json").write_text(json.dumps(L, indent=1))
REPORT.append("head exported: robot_layout_rx.json + FCStd updated")
print("\n".join(REPORT), flush=True)
os._exit(0)
