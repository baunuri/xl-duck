"""xl-duck RX: inline-skate sole, a drop-in for the TPU foot pad (cad/print/foot_pad.stl). Two wheels per foot.

    FreeCAD freecadcmd cad/build_skate_rx.py

Same outline, top face and 4x M2.5 screw pattern as the pad (constants copied from build_layout_rx.py, which
is not imported: running it rebuilds the whole layout). Symmetric about y like the pad: one part fits either foot.

Inline-skate frame (v3): a narrow frame (wheels + 4 mm walls, FRAME_HW each side) hangs under a full-width slab
that carries the plate screws; a flared transition joins them (the shape is the intersection of a y-z profile, a
side profile and a plan outline = foot outline + the frame running past toe and heel to the axle bosses, edges
rounded). The wheels stick out past the toe and heel like a real skate's. The full-width part sits high: the foot
rolls ROLL deg on the wheel line before anything else touches.

Wheel (48 mm): a printed rigid hub (PLA/PETG; rim, web with 6 windows, core) that a 688 bearing (8 x 16 x 5)
presses into against a shoulder; an off-the-shelf NBR O-ring (ORING_CS cross-section, ID printed by the build) stretched
into a groove round the rim is the tire. Hub prints without supports shoulder-side down (+y): web, core and rim flush on the
bed, the groove's flanks at 45 deg, the bearing bore opening upward. Axle: two printed top-hat sleeves (into the bore from each side, flange on the inner ring
only) on an M3 x 16 socket screw (head in a counterbore in one wall) + M3 nut (hex pocket in the other wall).
Wheels + sleeves go into the slots from below (or the top, before the sole is on the plate), then the screw.

Frame here: ground at z 0, foot centre at x = y = 0, x forward. The sim's foot site is the old pad bottom,
i.e. this frame shifted down by SKATE_H - FOOT_PAD_T (cad/skate_rx.json has everything in the site frame).

Writes cad/print/skate_sole.stl, skate_hub.stl, skate_tire.stl (the O-ring, for the
web viewer: not printed), skate_sleeve.stl, cad/skate_rx.json and
cad/xl_duck_rx_skate.FCStd (the sole + wheels under the left foot, shin and ankle servo from the layout FCStd).
"""
import json
import math
import sys
from pathlib import Path

import FreeCAD as App
import MeshPart
import Part

REPO = Path(__file__).resolve().parent.parent if "__file__" in dir() else Path.cwd()   # FreeCAD console: run from the repo root
sys.path.insert(0, str(REPO / "cad"))
import rx_parts as rp  # noqa: E402

V = App.Vector

# --- pad interface (copied from build_layout_rx.py) ---------------------------------------------
FOOT_L, FOOT_R, FOOT_PAD_T = 76.0, (18.0, 10.0), 12.0
FOOT_W = 50.5                       # RX_DEPTH + 2 * CHEEK_T (robot_layout_rx.json feet size)
FOOT_SCREWS = [(FOOT_L / 2 - 12.0, 14.0), (-(FOOT_L / 2 - 7.0), 10.0)]
FOOT_SCREW_DEPTH = 8.0

# --- skate knobs (mm) ---------------------------------------------------------------------------
BEARING = dict(od=16.0, id=8.0, t=5.0, mass=3.5)   # 688
WHEEL_R, WHEEL_W = 24.0, 8.0       # 48 mm wheel, 8 wide
ORING_CS = 3.5                      # O-ring cross-section (common kit sizes 1.9 2.4 3.1 3.5 5.7: set to what you have)
ORING_STRETCH = 0.03                # nominal stretch onto the groove (1-6 % is fine; the build prints the ID range)
ORING_CS_ON = ORING_CS / math.sqrt(1 + ORING_STRETCH)   # cross-section once stretched (volume kept)
GROOVE_R = WHEEL_R - ORING_CS_ON    # groove bottom radius: the stretched O-ring's outside is the 48 mm wheel
GROOVE_D, GROOVE_B = 0.6 * ORING_CS, 0.5 * ORING_CS   # groove depth (40 % of the ring stands proud), bottom width
HUB_R = GROOVE_R + GROOVE_D         # flange (rim outer) radius
RIM_HW = WHEEL_W / 2                # rim half width (4): the hub is the wheel's full width
RIM_IN, WEB_T, CORE_R = GROOVE_R - 2.5, 3.0, 10.5   # rim inner radius, web thickness (on the bed face), core radius
HUB_SQUEEZE = 0.05                  # hub bore radius under the bearing OD (press fit; FDM holes print small: tune)
SHOULDER_IN = 7.0                   # hub shoulder (bearing stop) inner radius: on the outer ring, clear of the shields
CORE_HW = BEARING["t"] / 2 + 1.0    # hub core half width: bearing centred, 1 mm shoulder on one side
WHEEL_X = (36.0, -36.0)             # wheel centres (front, rear): 72 mm wheelbase, wheels stick out past toe/heel
TOP_GAP = 1.0                       # wheel top -> foot plate underside (the slots are open at the top)
SIDE_GAP = 1.0                      # hub face -> slot wall, each side (the wheel wobbles on the 688: rim must not rub)
SLOT_HW, SLOT_R = WHEEL_W / 2 + SIDE_GAP, WHEEL_R + 0.8   # wheel slot half width (sleeve flanges fill it), half length
WALL = 4.0                          # frame side walls
FRAME_HW = SLOT_HW + WALL           # frame half width
FRAME_BOT = WHEEL_R - 6.0           # frame bottom (6 mm of wall below the axle)
FRAME_END = 7.0                     # the frame (axle bosses) ends this far beyond the axles (past the toe / heel)
Z_END = WHEEL_R + 7.0               # frame end: vertical up to here, then back to the plate edge at the top
Z_WALL = WHEEL_R + 3.0              # straight frame walls up to here, then the flare out to the slab
SKATE_H = 2 * WHEEL_R + TOP_GAP     # sole height (pad: 12)
Z_SLAB = SKATE_H - FOOT_SCREW_DEPTH - 3.0   # full-width slab underside: as high as the screws allow (roll clearance)
SLEEVE_FLANGE_R = 4.8               # sleeve flange: on the inner ring only
M3_CLEAR, M3_HEAD_R, M3_NUT_AF = 1.65, 3.0, 5.7
BOLT_L, HEAD_SEAT = 16.0, SLOT_HW + 1.5   # M3 x 16 SHCS from y -HEAD_SEAT; nut pocket from y +HEAD_SEAT
PLA, TPU, NBR = 1.24, 1.21, 1.3      # g/cm^3


def outline(t, z0=0.0):
    """Foot outline (rounded rectangle, toe r 18 / heel r 10), extruded t from z0 (build_layout_rx.sole_shape)."""
    b = Part.makeBox(FOOT_L, FOOT_W, t, V(-FOOT_L / 2, -FOOT_W / 2, z0))
    vert = [e for e in b.Edges if abs(e.Vertexes[0].Z - e.Vertexes[1].Z) > 1e-6]
    b = b.makeFillet(FOOT_R[0], [e for e in vert if e.Vertexes[0].X > 0])
    return b.makeFillet(FOOT_R[1], [e for e in b.Edges if abs(e.Vertexes[0].Z - e.Vertexes[1].Z) > 1e-6
                                    and e.Curve.TypeId == "Part::GeomLine" and e.Vertexes[0].X < -FOOT_L / 2 + 1e-3])


def y_cyl(r, x, z, y0, y1):
    return Part.makeCylinder(r, y1 - y0, V(x, y0, z), V(0, 1, 0))


# --- frame + slab ------------------------------------------------------------------------------
W2, XE, XF = FOOT_W / 2 + 1, FOOT_L / 2 + 1, WHEEL_X[0] + FRAME_END
yz = [(-FRAME_HW, FRAME_BOT), (FRAME_HW, FRAME_BOT), (FRAME_HW, Z_WALL), (W2, Z_SLAB), (W2, SKATE_H),
      (-W2, SKATE_H), (-W2, Z_SLAB), (-FRAME_HW, Z_WALL)]


def prism(pts, axis):
    """Closed polygon in the y-z (axis 'x') or x-z (axis 'y') plane, extruded through the part."""
    vs = [V(-50, a, b) if axis == "x" else V(a, -50, b) for a, b in pts]
    return Part.Face(Part.makePolygon(vs + vs[:1])).extrude(V(100, 0, 0) if axis == "x" else V(0, 100, 0))


def at_z(z):
    return lambda e: all(abs(v.Z - z) < 0.05 for v in e.Vertexes)


def rounded(body, groups):
    """Fillet groups of edges, biggest radius first (OCC: one group at a time, smaller radius if a group fails);
    never the top face's edges."""
    for name, pick, radii in groups:
        for r in radii:
            f = rp.soft(body, r, [e for e in body.Edges if pick(e) and min(v.Z for v in e.Vertexes) < SKATE_H - 0.1])
            if f is not body:
                body = f
                print(f"rounded {name} r {r}")
                break
        else:
            print(f"NOT rounded: {name}")
    return body


# under the foot: outline x y-z profile x side profile (frame bottom to x +-XA, then up to the slab at the toe/heel).
XA = XE - 13.0
xz = [(-XA, FRAME_BOT), (XA, FRAME_BOT), (XE, Z_SLAB), (XE, SKATE_H), (-XE, SKATE_H), (-XE, Z_SLAB)]
body = rounded(outline(SKATE_H + 1, -1).common(prism(yz, "x")).common(prism(xz, "y")).removeSplitter(),
               (("frame-flare", at_z(Z_WALL), (6.0, 5.0, 4.0, 3.0)), ("frame bottom", at_z(FRAME_BOT), (3.0, 2.5, 2.0)),
                ("the rest", lambda e: True, (2.0, 1.5, 1.0))))
# frame ends past the toe and heel (the axle bosses): frame-width ribs, vertical end up to Z_END, then back to the
# plate edge; fused on (the seams with the slab's toe / heel faces stay sharp, concave)
xz_end = [(XA - 6, FRAME_BOT), (XF, FRAME_BOT), (XF, Z_END), (XE, SKATE_H), (XA - 6, SKATE_H)]
rib = Part.makeBox(XF - XA + 7, 2 * FRAME_HW, SKATE_H - FRAME_BOT, V(XA - 7, -FRAME_HW, FRAME_BOT)).common(prism(xz_end, "y"))
rib = rounded(rib, (("rib bottom", at_z(FRAME_BOT), (3.0, 2.5, 2.0)),
                    ("rib end", lambda e: min(v.X for v in e.Vertexes) > XA - 5.9, (2.0, 1.5, 1.0))))
body = body.fuse([rib, rib.mirror(V(0, 0, 0), V(1, 0, 0))]).removeSplitter()
assert body.isValid() and len(body.Solids) == 1, "body"
cut = []
for x in WHEEL_X:
    cut += [Part.makeBox(2 * SLOT_R, 2 * SLOT_HW, SKATE_H + 10, V(x - SLOT_R, -SLOT_HW, -5)),   # wheel slot
            y_cyl(M3_CLEAR, x, WHEEL_R, -20, 20), y_cyl(M3_HEAD_R, x, WHEEL_R, -20, -HEAD_SEAT)]   # + head counterbore
    hexagon = Part.makePolygon([V(x + M3_NUT_AF / math.sqrt(3) * math.cos(a), 0, WHEEL_R + M3_NUT_AF / math.sqrt(3) * math.sin(a))
                                for a in (math.pi / 3 * k for k in range(7))])
    cut.append(Part.Face(hexagon).extrude(V(0, 20, 0)).translated(V(0, HEAD_SEAT, 0)))   # nut pocket
for x, y in FOOT_SCREWS:
    for sy in (-1, 1):
        cut.append(Part.makeCylinder(rp.M25_PILOT, FOOT_SCREW_DEPTH + 0.1, V(x, sy * y, SKATE_H - FOOT_SCREW_DEPTH)))
sole = body
for c in cut:
    v0 = sole.Volume
    sole = sole.cut(c)
    assert sole.Volume < v0 - 1, "a cut did nothing (OCC)"
sole = sole.removeSplitter()
assert sole.isValid() and len(sole.Solids) == 1, "sole"

# --- wheel parts --------------------------------------------------------------------------------
R0, R1 = BEARING["od"] / 2, BEARING["id"] / 2
oring_c = GROOVE_R + ORING_CS_ON / 2                 # O-ring section centre radius (stretched)
tire = Part.makeTorus(oring_c, ORING_CS_ON / 2, V(0, 0, 0), V(0, 1, 0))   # the O-ring
hub = y_cyl(HUB_R, 0, 0, -RIM_HW, RIM_HW).cut(y_cyl(RIM_IN, 0, 0, -5, 5))                          # rim
hub = hub.fuse(y_cyl(RIM_IN + 0.5, 0, 0, RIM_HW - WEB_T, RIM_HW)).fuse(y_cyl(CORE_R, 0, 0, -CORE_HW, RIM_HW))   # web, core: on the shoulder face
for k in range(6):                                                                                 # web windows
    a, rw = math.pi / 3 * k, (CORE_R + RIM_IN) / 2
    hub = hub.cut(y_cyl((RIM_IN - CORE_R) / 2 - 1.0, rw * math.cos(a), rw * math.sin(a), -5, 5))
# O-ring groove: flat bottom, 45 deg flanks (no supports printed on its face; the ring bottoms out: GROOVE_B > 0.41 CS)
gh = GROOVE_B / 2 + GROOVE_D + 1                    # flank half width 1 mm past the flange
assert gh - 1 <= RIM_HW - 0.8, "groove too wide for the rim: < 0.8 mm flanges"
groove = Part.Face(Part.makePolygon([V(GROOVE_R, -GROOVE_B / 2, 0), V(GROOVE_R, GROOVE_B / 2, 0), V(HUB_R + 1, gh, 0),
                                     V(HUB_R + 1, -gh, 0), V(GROOVE_R, -GROOVE_B / 2, 0)])).revolve(V(0, 0, 0), V(0, 1, 0), 360)
hub = hub.cut(groove)
hub = hub.cut(y_cyl(R0 - HUB_SQUEEZE, 0, 0, -5, BEARING["t"] / 2)).cut(y_cyl(SHOULDER_IN, 0, 0, -5, 5))
hub = hub.cut(Part.makeCone(R0 + 0.4, R0 - HUB_SQUEEZE, 0.4, V(0, -RIM_HW, 0), V(0, 1, 0))).removeSplitter()   # bore lead-in
assert hub.isValid() and len(hub.Solids) == 1 and tire.isValid(), "wheel parts"
bearing = y_cyl(R0, 0, 0, -2.5, 2.5).cut(y_cyl(R1, 0, 0, -3, 3))
sleeve_l = SLOT_HW - 0.05                            # top hat: flange SIDE_GAP + 1.5 mm + 2.45 into the bore (two meet mid-bearing)
sleeve = y_cyl(R1 - 0.03, 0, 0, 0, sleeve_l).fuse(y_cyl(SLEEVE_FLANGE_R, 0, 0, 0, SLOT_HW - BEARING["t"] / 2)).cut(
    y_cyl(M3_CLEAR, 0, 0, -1, 10)).removeSplitter()

# --- checks: wheel clear of the fairing, the plate, the pilots ------------------------------------
wheel_env = [y_cyl(WHEEL_R + 0.3, x, WHEEL_R, -WHEEL_W / 2 - 0.3, WHEEL_W / 2 + 0.3) for x in WHEEL_X]
for w in wheel_env:   # (OCC's common() misreports here: cut-and-compare instead)
    assert sole.Volume - sole.cut(w).Volume < 1e-2, "wheel hits the fairing"
assert SKATE_H - 2 * WHEEL_R >= TOP_GAP - 1e-9
sole_pts = MeshPart.meshFromShape(Shape=sole, LinearDeflection=0.05, AngularDeflection=0.1).Points
tire_pts = [p.Vector + V(WHEEL_X[0], 0, WHEEL_R) for p in MeshPart.meshFromShape(Shape=tire, LinearDeflection=0.02, AngularDeflection=0.05).Points]


def bisect(touching, hi=80.0):
    """Smallest angle (deg) in [0, hi] where touching(rad) turns True (None if it never does)."""
    if not touching(math.radians(hi)):
        return None
    lo = 0.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if touching(math.radians(mid)) else (mid, hi)
    return hi


def roll_touch(ph):
    """Foot rolled ph (+y side down) about the wheel line: does the sole reach as low as the tire?"""
    c, s = math.cos(ph), math.sin(ph)
    return min(p.z * c - p.y * s for p in sole_pts) <= min(p.z * c - p.y * s for p in tire_pts)


roll_deg = bisect(roll_touch)
c_, s_ = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
roll_pt = min(sole_pts, key=lambda p: p.z * c_ - p.y * s_)


def stop_angle(x_w, toe):
    """Pitch (deg) at which the sole touches the ground while rolling on the wheel at x_w (the other lifts)."""
    sg = 1 if toe else -1
    pts = [p for p in sole_pts if sg * (p.x - x_w) > 0]

    def z(p, th):
        return WHEEL_R + (p.z - WHEEL_R) * math.cos(th) - sg * (p.x - x_w) * math.sin(th)

    th = bisect(lambda th: min(z(p, th) for p in pts) <= 0)
    if th is None:
        return None, None
    p = min(pts, key=lambda p: z(p, math.radians(th)))
    return th, (p.x, p.y, p.z)


toe_deg, toe_pt = stop_angle(WHEEL_X[0], True)
heel_deg, heel_pt = stop_angle(WHEEL_X[1], False)

# --- mass ---------------------------------------------------------------------------------------
PAD_VOL = 38055.1                                    # robot_layout_rx.json feet volume_mm3


def printed(shape, rho, walls=1.2, infill=0.25):
    """Rough printed mass (g): 3 perimeters/top/bottom solid, the rest at `infill`."""
    shell = min(shape.Area * walls, shape.Volume)
    return rho * (shell + infill * (shape.Volume - shell)) / 1000


m_hub, m_tire = printed(hub, PLA, infill=0.4), NBR * tire.Volume / 1000   # tire: the O-ring
m_rot = m_hub + m_tire + 0.6 * BEARING["mass"]       # rotating per wheel: hub, tire, outer ring + balls
hw = 2 * (BEARING["mass"] + m_hub + m_tire + 2 * PLA * sleeve.Volume / 1000 + 1.5 + 0.3)   # per foot (M3x16 + nut)
m_sole_solid, m_pad_solid = PLA * sole.Volume / 1000, TPU * PAD_VOL / 1000
m_sole, m_pad = printed(sole, PLA), TPU * PAD_VOL / 1000 * 0.4   # pad: TPU, assumed ~40 % effective fill
dz = SKATE_H - FOOT_PAD_T                            # this frame -> foot site frame: z - dz

id_lo, id_hi = 2 * GROOVE_R / 1.06, 2 * GROOVE_R / 1.01
print(f"O-RING: {ORING_CS} mm cross-section, ID {id_lo:.1f}-{id_hi:.1f} mm (groove {2 * GROOVE_R:.1f} mm, 1-6 % stretch)")
print(f"wheel OD {2 * WHEEL_R:.1f} x {WHEEL_W:.1f}, sole H {SKATE_H:.1f} (pad {FOOT_PAD_T}), ground {dz:+.1f} below the pad's")
print(f"roll clearance {roll_deg:.1f} deg (touches at y {roll_pt.y:.1f} z {roll_pt.z:.1f}); pitch stops toe {toe_deg} at {toe_pt}, heel {heel_deg} at {heel_pt}")
print(f"sole vol {sole.Volume:.0f} mm3 (solid {m_sole_solid:.1f} g, printed ~{m_sole:.1f} g), hub ~{m_hub:.1f} g, "
      f"tire {m_tire:.1f} g, sleeve {sleeve.Volume:.0f} mm3, wheels+axles {hw:.1f} g/foot (rotating {m_rot:.1f} g/wheel); "
      f"pad solid {m_pad_solid:.1f} g")

m = 1e-3


def box(name, x0, x1, y0, y1, z0, z1):   # (build frame mm) -> site frame m
    return {"name": name, "center": [(x0 + x1) / 2 * m, (y0 + y1) / 2 * m, ((z0 + z1) / 2 - dz) * m],
            "half_size": [(x1 - x0) / 2 * m, (y1 - y0) / 2 * m, (z1 - z0) / 2 * m]}


fy = 16.0                                            # flare box: inscribed in the y-z profile at y +-fy
fz = Z_WALL + (fy - FRAME_HW) * (Z_SLAB - Z_WALL) / (FOOT_W / 2 - FRAME_HW)
fx = XA + (fz - FRAME_BOT) / (Z_SLAB - FRAME_BOT) * (XE - XA)   # side profile's x at fz
boxes = [box("slab", -FOOT_L / 2, FOOT_L / 2, -FOOT_W / 2 + 1, FOOT_W / 2 - 1, Z_SLAB + 1, SKATE_H),
         box("flare", -fx + 2, fx - 2, -fy, fy, fz, Z_SLAB + 1),
         box("frame", -XF, XF, -FRAME_HW, FRAME_HW, FRAME_BOT, Z_WALL)]
box_roll = min(math.degrees(math.atan2(b["center"][2] - b["half_size"][2] + dz * m, b["center"][1] + b["half_size"][1]))
               for b in boxes)                       # boxes' lowest outer corners seen from the wheel line
foot = {
    "wheels": [{"name": n, "center": [x * m, 0.0, (WHEEL_R - dz) * m]} for n, x in zip(("front", "rear"), WHEEL_X)],
    "collision_boxes": boxes,
    "pitch_touch": {k: ({"touch_pitch_deg": round(d, 1), "point": [pt[0] * m, pt[1] * m, (pt[2] - dz) * m]} if d else
                        {"touch_pitch_deg": None, "_note": "nothing but the wheel touches up to 80 deg"})
                    for k, d, pt in (("toe", toe_deg, toe_pt), ("heel", heel_deg, heel_pt))},
}
out = {
    "_doc": "Inline-skate sole (cad/build_skate_rx.py), drop-in for the TPU pad. Positions in metres in the foot site "
            "frame (left_foot / right_foot sites: old pad bottom under the foot centre, x forward, z up). Symmetric in y: "
            "both feet identical. Wheels: cylinders with axes along y. The wheel bottoms are ground_offset below the "
            "site (the robot stands that much taller). roll_clearance_deg: foot rolled about the wheel line until the "
            "sole touches (CAD; collision_boxes_roll_deg: the same for the boxes, ignoring the tread round). "
            "pitch_touch: foot pitched toe-/heel-down while rolling on that end's wheel.",
    "wheel_radius": WHEEL_R * m, "wheel_width": WHEEL_W * m, "tire_width_contact": ORING_CS * m,
    "ground_offset": dz * m, "ground_z": -dz * m, "sole_height": SKATE_H * m, "pad_height": FOOT_PAD_T * m,
    "wheelbase": (WHEEL_X[0] - WHEEL_X[1]) * m, "frame_width": 2 * FRAME_HW * m,
    "roll_clearance_deg": round(roll_deg, 1), "collision_boxes_roll_deg": round(box_roll, 1),
    "left_foot": foot, "right_foot": foot,
    "mass_kg": {"sole_printed_est": round(m_sole / 1000, 4), "sole_solid": round(m_sole_solid / 1000, 4),
                "wheels_axles": round(hw / 1000, 4), "wheel_rotating_each": round(m_rot / 1000, 4), "pad_est": round(m_pad / 1000, 4), "pad_solid": round(m_pad_solid / 1000, 4),
                "added_per_foot_est": round((m_sole + hw - m_pad) / 1000, 4),
                "_note": "printed estimates: sole 3 walls + 25 % infill PLA; pad TPU at ~40 % effective fill (actual print "
                         "settings unknown: weigh the old pad and correct). Hub PLA 40 % infill, tire an NBR O-ring. Bearing 3.5 g, "
                         "M3x16 + nut 1.8 g. wheel_rotating_each: hub + O-ring + 60 % of the bearing."},
}

def rnd(o):
    return round(o, 6) if isinstance(o, float) else {k: rnd(v) for k, v in o.items()} if isinstance(o, dict) else \
        [rnd(v) for v in o] if isinstance(o, list) else o


(REPO / "cad" / "skate_rx.json").write_text(json.dumps(rnd(out), indent=1))

# --- outputs --------------------------------------------------------------------------------------
for name, shape in (("skate_sole", sole), ("skate_hub", hub), ("skate_tire", tire), ("skate_sleeve", sleeve)):
    MeshPart.meshFromShape(Shape=shape, LinearDeflection=0.03, AngularDeflection=0.15).write(str(REPO / "cad" / "print" / f"{name}.stl"))

doc = App.newDocument("xl_duck_rx_skate")


def add(name, shape, color):
    o = doc.addObject("Part::Feature", name)
    o.Shape = shape
    o.addProperty("App::PropertyColor", "Color")    # cad/export_web.py uses it
    o.Color = color
    return o


add("foot_skate_sole", sole, (0.8, 0.12, 0.1))
for x, n in zip(WHEEL_X, ("front", "rear")):
    add(f"skate_tire_{n}", tire.translated(V(x, 0, WHEEL_R)), (0.12, 0.12, 0.12))
    add(f"skate_hub_{n}", hub.translated(V(x, 0, WHEEL_R)), (0.9, 0.9, 0.85))
    add(f"skate_bearing_{n}", bearing.translated(V(x, 0, WHEEL_R)), (0.75, 0.75, 0.8))
    for sy in (-1, 1):
        s = sleeve.copy()
        s.rotate(V(0, 0, 0), V(0, 0, 1), 0 if sy < 0 else 180)
        add(f"skate_sleeve_{n}_{'lr'[sy > 0]}", s.translated(V(x, sy * -SLOT_HW, WHEEL_R)), (0.93, 0.93, 0.9))
    add(f"skate_bolt_{n}", y_cyl(1.5, x, WHEEL_R, -HEAD_SEAT, BOLT_L - HEAD_SEAT).fuse(
        y_cyl(2.75, x, WHEEL_R, -HEAD_SEAT - 3, -HEAD_SEAT)).fuse(y_cyl(3.1, x, WHEEL_R, HEAD_SEAT, HEAD_SEAT + 2.4)), (0.3, 0.3, 0.32))
# context: the left foot, shin and ankle/knee servos from the layout, moved onto the sole
lay = App.openDocument(str(REPO / "cad" / "xl_duck_rx_layout.FCStd"))
cx, cy = -48.742394624577535, 61.22438566645357      # left foot centre (robot_layout_rx.json)
for n, col in (("bracket_left_foot", (0.95, 0.55, 0.15)), ("bracket_left_shin", (0.95, 0.55, 0.15)),
               ("RX28_left_ankle", (0.24, 0.24, 0.27)), ("RX28_left_knee", (0.24, 0.24, 0.27))):
    o = lay.getObject(n)
    if o:
        add(n, o.Shape.translated(V(-cx, -cy, dz)), col)
App.closeDocument(lay.Name)
doc.recompute()
doc.saveAs(str(REPO / "cad" / "xl_duck_rx_skate.FCStd"))
print("wrote cad/xl_duck_rx_skate.FCStd, cad/skate_rx.json, cad/print/skate_*.stl")
