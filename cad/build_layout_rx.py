"""xl-duck, RX-28 version: legs (10x RX-28, 5 per leg) + feet. The neck + head are added by
cad/build_head_rx.py, the torso by build_torso_rx.py (cad/build_all.sh runs them in order).

Run headless (recommended; the GUI can't hang):  freecadcmd cad/build_layout_rx.py
  (or via the MCP's execute_code_headless), then open/reload cad/xl_duck_rx_layout.FCStd in the GUI.
Or inside the FreeCAD GUI console:  exec(open("cad/build_layout_rx.py").read())   # from the repo root
Writes cad/robot_layout_rx.json (+ servo meshes) for sim/build_mjcf.py --layout cad/robot_layout_rx.json --name xl_duck_rx

Square, straight-leg zero pose; every servo placed explicitly. x forward, y left, z up, mm.
Servo local frame (all types): output axis = local Z through the origin, horn face at z=0,
horn toward +Z, body toward -Z, long end toward +Y.

Leg (left; right is mirrored): 5 joints like MicroDuck (no ankle roll), top down:
  hip yaw         RX under the trunk at y = YAW_Y, horn down, body back
  hip roll        RX hanging below the yaw horn (through a plate), centred under the yaw axis,
                  horn forward, body down
  hip pitch       RX beside the roll servo (BRACKET_GAP from it), lying flat, body back: its body
                  is the thigh. Yaw, roll and pitch axes all cross at one point.
  knee            RX standing up, front face flush against the back end of the hip-pitch servo,
                  top KNEE_DROP below the hip axis
  ankle pitch     RX standing up, SHIN below the knee (vertical shin)
  foot            bolted to the ankle horn; ankle axis just high enough for the ankle servo's
                  short end to swing clear of the foot. Extends FOOT_FWD ahead of the ankle.
"""
import json
import math
from pathlib import Path

import FreeCAD as App
import Part

REPO = Path(__file__).resolve().parent.parent if "__file__" in dir() else Path.cwd()   # FreeCAD console: run from the repo root
V = App.Vector

# --- knobs (mm) ---------------------------------------------------------------------------
YAW_Y = 25.0            # hip-yaw (and hip-roll) axes at +/- y
SHIN_EXTRA = 5.0        # extra shin length beyond the minimum: room for the shin brace over the ankle servo top
BRACKET_GAP = 13.0      # roll servo side face -> hip-pitch horn face: bracket plate + room for hip roll (-28..+27)
MOUNT_GAP = 4.0         # horn face -> servo mounted on it through a plate
SWEEP_GAP = 2.0         # clearance kept for parts that swing past each other
KNEE_DROP = 2.0         # knee servo top below the hip axis
HIP_ROLL_RANGE_DEG = 22.0
FOOT_T, FOOT_L, FOOT_FWD = 15.0, 76.0, 8.0  # FOOT_FWD: foot centre ahead of the ankle axis (FOOT_W below)
FOOT_R = (18.0, 10.0)   # corner radii of the foot outline: front (toe, rounder: no stubbing), rear
FOOT_SCREWS = [(FOOT_L / 2 - 12.0, 14.0), (-(FOOT_L / 2 - 7.0), 10.0)]  # M2.5 down through the plate into the pad
                        # (x from the foot centre, +-y): pad detachable; front clear of the cheeks, rear of the ankle servo
FOOT_SCREW_DEPTH = 8.0  # pilot depth into the pad (M2.5 x 10 with the 3 mm plate)
FOOT_CSK_R = 2.5        # countersink top radius (M2.5 flat head 4.7 mm + slack)
FOOT_PAD_T = 12.0       # TPU sole pad (separate print) under the rigid foot plate, thickness at the middle
PAD_EDGE_R = 6.0        # rounding of the TPU pad's bottom edges
SOLE_CROWN = 4.0        # sole bottom is a cylinder along x: rises this much at the sides (rolled-in contact)
CHEEK_FILLET = 8.0      # fillet where the foot cheeks meet the foot plate (side view)
CHEEK_T, CHEEK_HW = 5.0, 20.0  # foot cheeks up to the ankle horn/idler: thickness, half width at the base
PLATE = 3.0             # bracket plate thickness
HORN_PAD = 12.0         # bracket half-size around a horn (horn r 10 + 2)
ROLL_SIDE_PAD = 10.0    # half-height of the roll U side plate (just the horn): limits hip roll
YAW_PLATE_HW = 14.0     # half-width (y) of the plate under the yaw horn: limits hip roll
EDGE_R = 1.2            # bracket edge rounding
SHELL_T, SHELL_STANDOFF, SHELL_MARGIN, SHELL_R = 2.5, 3.0, 5.0, 12.0  # thigh shell
ANKLE_INWARD = 15.0     # ankle servo + foot slid inward along the ankle axis (shin bracket jogs in);
                        # foot closer under the hip-roll axis -> less hip-roll load

# --- servo shapes, all in the common local frame (cad/rx_servos.py) -----------------------------
import sys  # noqa: E402
sys.path.insert(0, str(REPO / "cad"))
from rx_servos import BOX, RX_HORN, SHAPES, check_shapes, frame, servo_type_entry, write_mesh  # noqa: E402,F401

# RX-28s fitted without their idler horn (nothing mounts on that face): the torso deck sits on the hip yaws';
# the thigh's servos (hip pitch, knee) drive the roll U and the shin from their horn side only
NO_IDLER = {f"{s}_{j}" for s in ("left", "right") for j in ("hip_yaw", "hip_pitch", "knee")}


def strip_idler(shape):
    """RX-28 model without the idler disc + hub (local z below the idler-side raised centre)."""
    bb = shape.BoundBox
    keep = Part.makeBox(bb.XLength + 2, bb.YLength + 2, bb.ZMax - (-37.5) + 1, V(bb.XMin - 1, bb.YMin - 1, -37.5))
    return Part.makeCompound([shape.common(keep), rp.idler_boss(-37.5)])   # (the idler boss stays: 1.5 proud, fixed to the case)


rb = BOX["RX28"].BoundBox
RX_HW = max(-rb.XMin, rb.XMax)   # half width (the case is slightly asymmetric)
RX_NEAR, RX_FAR, RX_DEPTH = -rb.YMin, rb.YMax, -rb.ZMin
FOOT_W = RX_DEPTH + 2 * CHEEK_T   # foot sides flush with the ankle cheeks
RX_SWEEP = math.hypot(RX_NEAR, RX_HW)  # radius swept by the short end of a servo about its own axis


J, SERVOS = {}, {}  # joint -> {pos, axis, parent};  key -> (type, Placement)


def joint(name, pos, axis, parent):
    J[name] = dict(pos_mm=[float(v) for v in pos], axis=[float(v) for v in axis], parent=parent)


def servo(key, typ, horn_pt, horn_dir, long_dir):
    SERVOS[key] = (typ, App.Placement(V(*horn_pt), frame(horn_dir, long_dir)))


def box_of(key):
    typ, pl = SERVOS[key]
    b = BOX[typ].copy()
    b.Placement = pl
    return b


# --- legs ---------------------------------------------------------------------------------------
a_z = FOOT_T + RX_SWEEP + SWEEP_GAP          # ankle axis: servo's short end swings clear of the foot
# shortest shin where the knee servo's short end swings clear of the shin plate on top of the ankle servo
SHIN = RX_FAR + RX_SWEEP + SWEEP_GAP + SHIN_EXTRA  # knee servo swings clear of the ankle servo top
knee_z = a_z + SHIN
hip_z = knee_z + RX_FAR + KNEE_DROP          # knee servo top KNEE_DROP below the hip axes
# roll servo hangs below the yaw horn; the yaw servo must also clear the top of the (lying)
# hip-pitch servo, which swings under it when the hip yaws
yaw_horn_z = hip_z + max(RX_NEAR + MOUNT_GAP, RX_HW + SWEEP_GAP)
YAW_X = 0.0
FEET = {}
for side, s in (("left", 1), ("right", -1)):
    yy = s * YAW_Y
    inboard = (0, -s, 0)
    servo(f"{side}_hip_yaw", "RX28", (YAW_X, yy, yaw_horn_z), (0, 0, -1), (-1, 0, 0))
    joint(f"{side}_hip_yaw", (YAW_X, yy, yaw_horn_z), (0, 0, -1), "trunk")
    servo(f"{side}_hip_roll", "RX28", (YAW_X + RX_DEPTH / 2, yy, hip_z), (1, 0, 0), (0, 0, -1))
    joint(f"{side}_hip_roll", (YAW_X, yy, hip_z), (1, 0, 0), f"{side}_hip_yaw")
    roll_outer = abs(box_of(f"{side}_hip_roll").BoundBox.YMax if s > 0 else box_of(f"{side}_hip_roll").BoundBox.YMin)
    horn_y = s * (roll_outer + BRACKET_GAP)
    col_y = horn_y + s * RX_DEPTH / 2           # leg column centre
    servo(f"{side}_hip_pitch", "RX28", (YAW_X, horn_y, hip_z), inboard, (-1, 0, 0))
    joint(f"{side}_hip_pitch", (YAW_X, col_y, hip_z), inboard, f"{side}_hip_roll")
    knee_x = YAW_X - RX_FAR - RX_HW               # knee servo front face flush with the thigh servo's back end
    servo(f"{side}_knee", "RX28", (knee_x, horn_y, knee_z), inboard, (0, 0, 1))
    joint(f"{side}_knee", (knee_x, col_y, knee_z), inboard, f"{side}_hip_pitch")
    ankle_y = col_y - s * ANKLE_INWARD
    servo(f"{side}_ankle", "RX28", (knee_x, horn_y - s * ANKLE_INWARD, a_z), inboard, (0, 0, 1))
    joint(f"{side}_ankle", (knee_x, ankle_y, a_z), inboard, f"{side}_knee")
    FEET[side] = dict(center=[knee_x + FOOT_FWD, ankle_y, 0.0], size=[FOOT_L, FOOT_W, FOOT_T])

hip_top = max(box_of(f"{s}_hip_yaw").BoundBox.ZMax for s in ("left", "right"))

# --- printed parts (brackets + shells) ------------------------------------------------------------
# Built from cad/rx_parts.py: horn/idler pads (hub bore + 8x M2 on 16 mm, counterbored), 2 mm face
# plates flush with the horn disc (bolted to the case's 8 face holes, cut out round the disc), ribs
# and gussets. Each part rides on one link and keeps its convex pieces for clearance checks.
import rx_parts as rp  # noqa: E402

PARTS = []
POLY = None  # RX-28 case outline (local x, y), from the clearance prism
Z_IDLER = BOX["RX28"].BoundBox.ZMin
RIB_T, RIB_H, GUSSET = 2.4, 4.0, 7.0
SLIDE_GAP = 0.5         # between printed parts that slide past each other in a plane
SIDE_PAD_R = 11.5       # hip-pitch pad on the roll U: 16 mm screw circle + counterbores + 1.2 mm wall
LEG_PAD_R = 16.0        # rounded ends round the horns (roll U arms, shin, foot cheeks): material round the horn screws
ARM_T = 5.0             # roll U pads + arms
ROLL_U_FILLET = 5.0     # roll U inside corners (arms / side plate), top view
ROLL_U_OUTER_R = 6.0    # roll U outer corners, top view
ROLL_WEB_T = 5.0        # roll U side plate (carries the hip-pitch servo)
SADDLE_CORNER_R = 8.0   # vertical corner rounding of the yaw saddle
SADDLE_HORN_GRIP = 4.0  # yaw saddle material under the yaw-horn screw heads: M2x6 horn screws keep 2 mm for the horn
SADDLE_DOWN = 15.5      # yaw saddle reaches this far down the roll servo (local y from the axis): stops short of
                        # the side connectors (y 16..31 in the side grooves, both sides) so cables plug in
THIGH_TRI = 22.0        # thigh corner plates: triangle leg length along the servos
THIGH_R = 4.0           # corner rounding of the thigh plates
SHIN_PAD_T = 6.5        # shin pad on the knee's inner horn (and strap thickness)
SHIN_BEEF = 3.0         # shin plate on the ankle runs this far past the horn disc plane (cut clear of the foot cheek)
EAR_FLOOR, EAR_IN = 33.0, (-8.75, -30.75)  # RX-28 far end: recess floor (local y) between two ears, ears' inner faces (local z)
ANKLE_CUT_DEG = 80.0    # ankle travel the shin plate is cut clear for (more = less plate left)
SHIN_CORNER_R = 4.0     # fillet where the shin strap meets the brace block
BRACE_T = 2.5           # shin brace over the ankle servo top to its outer-face holes
SHIN_W = 13.0           # shin strap half width
SHIN_JOG = 9.0          # height of the shin's inward jog above the ankle servo top
SHIN_ROUND = 6.0        # rounding of the shin profile's bends
SHIN_PLATE_DOWN = 8.0   # shin plate on the ankle face reaches down to this local y (from the axis)
COWL_T, COWL_FACE_T = 1.6, 2.0   # thigh cowl: rim wall, outer face (2: room for the countersunk heads)
COWL_EDGE_R, COWL_SOFT_R = 6.0, (0.75, 0.5, 0.4, 0.3)  # rounding: the face's edge (into the rim); every other edge, the largest
                                      # OCC takes (0.3 with the face's R6)
COWL_EDGE_IN_R = 3.0    # the face edge's inside: not R - face (an even wall) or it closes on the outer thigh plate (0.5 mm
                        # left at R3); the corner wall >= 1.3 mm (R7 would leave 0.9)
COWL_CLEAR, COWL_R = 1.0, 10.0   # its clearance round the thigh (and to what the knee swings past); side-view corner radius (outside)
KNEE_FREE = (-110.0, 75.0)
COWL_OPEN = ((-77.9, -3.0), (15.4, -11.4))   # cowl rim left off below this line (x, z from the hip-pitch axis): open under/behind       # knee travel the thigh's own parts allow (shin <-> knee servo / inner thigh plate at
                                 # -115 / +80, 5 deg steps): the cowl's rim keeps clear over it


def pl(key):
    return SERVOS[key][1]


def new_part(name, link):
    p = rp.Part3D(name, link)
    PARTS.append(p)
    return p


def add_pad(p, key, side):
    piece, holes = rp.horn_pad(pl(key), side, Z_IDLER)
    p.add(piece)
    return holes


def add_face(p, key, side, keep, extra=()):
    piece, holes = rp.face_plate(pl(key), side, FACE, keep, extra)
    p.add(piece)
    return holes


def cheek_pts(a_ax):
    """Foot cheek outline (x-z): pad circle round the ankle axis + base on the foot plate."""
    return [(a_ax[0] + LEG_PAD_R * math.cos(a), a_ax[2] + LEG_PAD_R * math.sin(a))
            for a in (j * math.pi / 16 for j in range(32))] + [(a_ax[0] + dx, FOOT_PAD_T) for dx in (-CHEEK_HW, CHEEK_HW)]


def holes_at(*ys):
    """Case screw holes in the given rows (local y)."""
    return [(x, y) for x, y in rp.CASE_HOLES if any(abs(y - r) < 0.1 for r in ys)]


def build_parts():
    global POLY, FACE
    POLY = check_shapes("RX28")["prism"]["poly"]
    FACE = rp.face_info(SHAPES["RX28"])
    near_corners = [(-17.5, -RX_NEAR), (17.5, -RX_NEAR)]   # case ends (local), where plates meet other parts
    far_corners = [(-17.5, RX_FAR), (17.5, RX_FAR)]
    W = ROLL_SIDE_PAD
    for side, s in (("left", 1), ("right", -1)):
        yy = s * YAW_Y
        yaw, roll, pitch, knee, ankle = (f"{side}_{j}" for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"))
        rb, pb, kb, ab = (box_of(k).BoundBox for k in (roll, pitch, knee, ankle))
        p_horn = pb.YMin if s > 0 else pb.YMax           # pitch & knee horn discs (inboard)
        p_out = pb.YMax if s > 0 else pb.YMin            # their idler discs (outboard)
        a_horn = ab.YMin if s > 0 else ab.YMax           # ankle horn disc (inboard)
        a_out = ab.YMax if s > 0 else ab.YMin
        kx = J[knee]["pos_mm"][0]
        ax_k = J[knee]["pos_mm"]

        # 1. yaw saddle: one solid clamp round the top of the hip-roll servo, the yaw-horn pad in its
        #    top, symmetric about the servo's mid plane. The servo slides up into it along its long axis:
        #    the pocket is the case cross-section carried along local y, so the clamp keeps a rail in each
        #    side groove (between the face plates). M2.5 self-tappers through the case's face plates
        #    (heads on the plates) into straight pilots through the rails, both sides.
        p = new_part(f"{side}_yaw_saddle", yaw)
        rpl = pl(roll)
        top = -(yaw_horn_z - hip_z)                      # local y of the yaw horn face (above the servo)
        # stop inside the plate slots' outer edge (PLATE_HW + 0.3), else a 0.2 mm skin wraps round the rails' ends
        env = rp.local_box(rpl, -rp.PLATE_HW, rp.PLATE_HW, top, SADDLE_DOWN, Z_IDLER + SLIDE_GAP, -SLIDE_GAP)
        # round the vertical corners: the clamp swings round the yaw axis, next to the other leg's
        env = env.makeFillet(SADDLE_CORNER_R, [e for e in env.Edges
                                               if abs(e.Vertexes[0].Z - e.Vertexes[1].Z) > 1e-6])
        p.add(rp.soft(env, 1.5))
        p.cut(rp.slide_channel(rpl, -RX_NEAR - 0.3, SADDLE_DOWN + 1, Z_IDLER - 1, 1))
        # no lips: only the rails in the grooves reach down the case
        (i0, _), (_, h1) = rp.PLATE_Z[1], rp.PLATE_Z[0]           # plates' outer faces (idler, horn side)
        for z0, z1 in ((Z_IDLER - 1, i0), (h1, 1)):
            for sx in (-1, 1):
                p.cut(rp.local_box(rpl, sx * rp.BODY_HW, sx * (rp.CASE_HW + 5), -RX_NEAR - 0.3, SADDLE_DOWN + 1, z0, z1))
        holes = None
        for x, y in holes_at(-4.5, 12.5):
            h = rp._placed(Part.makeCylinder(rp.M25_PILOT, -2 * SLIDE_GAP - Z_IDLER, V(x, y, Z_IDLER + SLIDE_GAP)), rpl)
            holes = h if holes is None else holes.fuse(h)
        # yaw-horn screws: from below, through the top of the clamp into the horn (heads in pockets
        # on the underside; fit the saddle to the yaw horn before the roll servo goes in)
        t = yaw_horn_z - (rb.ZMax + 0.3)
        _, yh = rp.horn_pad(pl(yaw), "horn", Z_IDLER, t=t, head_depth=t - SADDLE_HORN_GRIP)
        p.cut(holes.fuse(yh)).finish()

        # 2. roll U: two views intersected, no add-ons. Top (x-y): a U, 5 mm arms on the roll horn +
        #    idler, 5 mm side plate carrying the hip-pitch pad, filleted inside. Side (y-z): tapers
        #    from the pads (r 13 round the roll axis) to the side plate.
        #    Assembly (the hip-pitch horn screws face into the U, unreachable once the roll servo is in):
        #    1. screw the U to the hip-pitch horn, 2. take the roll servo's horn + idler discs off and
        #    screw them to the pads, 3. spring the arms over the spline/shaft, drive the discs' centre
        #    screws through the pads' hub bores.
        p = new_part(f"{side}_roll_u", roll)
        hp = J[pitch]["pos_mm"]
        xo0, xo1 = rb.XMin - ARM_T, rb.XMax + ARM_T
        u_ax, u_web = s * yy, s * p_horn                     # roll axis, side plate's outer face (u = s*y)
        H = max(W, SIDE_PAD_R) + 0.5                         # side plate half height
        top = Part.Face(Part.makePolygon([V(x, s * u, 0) for x, u in
                        ((xo0, u_ax - 20), (xo1, u_ax - 20), (xo1, u_web), (xo0, u_web), (xo0, u_ax - 20))]))
        top = top.makeOffset2D(-ROLL_U_OUTER_R, join=0).makeOffset2D(ROLL_U_OUTER_R, join=0)   # outer corners
        top = top.cut(Part.Face(Part.makePolygon([V(x, s * u, 0) for x, u in
                      ((rb.XMin, u_ax - 30), (rb.XMax, u_ax - 30), (rb.XMax, u_web - ROLL_WEB_T),
                       (rb.XMin, u_web - ROLL_WEB_T), (rb.XMin, u_ax - 30))])))
        top = top.Faces[0].makeOffset2D(ROLL_U_FILLET, join=0).makeOffset2D(-ROLL_U_FILLET, join=0)   # inside corners
        top.translate(V(0, 0, hip_z - 30))
        side_pts = [(u_ax + LEG_PAD_R * math.cos(a), hip_z + LEG_PAD_R * math.sin(a)) for a in (j * math.pi / 16 for j in range(32))] + \
                   [(u_web, hip_z - H), (u_web, hip_z + H)]
        hull = rp._hull(side_pts)
        side_f = Part.Face(Part.makePolygon([V(xo0 - 5, s * u, z) for u, z in hull + hull[:1]]))
        body = top.extrude(V(0, 0, 60)).common(side_f.extrude(V(xo1 - xo0 + 10, 0, 0)))
        p.add(rp.soft(body.removeSplitter(), 1.0))
        # clearance checks use convex hulls: arms and side plate separately (one hull swallows the servo)
        slab = lambda x0, x1, y0, y1: Part.makeBox(x1 - x0, y1 - y0, 400, V(x0, y0, -200))
        yw = sorted((p_horn - s * ROLL_WEB_T, p_horn))
        y_far = sorted((yy - s * 40, p_horn - s * ROLL_WEB_T))
        p.pieces = [p.solid.common(slab(-200, rb.XMin, *y_far)), p.solid.common(slab(rb.XMax, 200, *y_far)),
                    p.solid.common(slab(-200, 200, *yw))]
        holes = None
        for f in ("horn", "idler"):
            _, h = rp.horn_pad(pl(roll), f, Z_IDLER, t=ARM_T)
            holes = h if holes is None else holes.fuse(h)
        _, h = rp.horn_pad(pl(pitch), "horn", Z_IDLER, r=SIDE_PAD_R, t=ROLL_WEB_T)
        p.cut(holes.fuse(h)).finish(fillet=0)

        # 3. thigh: the hip-pitch servo (lying) and knee servo (standing) make an L. One plate over
        #    each face of the L (rounded hull of both corner triangles), rim to raised-centre flush,
        #    cut out round the raised centres and discs. Inboard and outboard plates are mirror
        #    images: the same printed part flipped over.
        def hole_xz(key, xy):
            v = pl(key).multVec(V(xy[0], xy[1], -10.0))
            return v.x, v.z

        hip_ax, knee_ax = J[pitch]["pos_mm"], ax_k
        verts = [(pb.XMin, pb.ZMin), (pb.XMin + THIGH_TRI, pb.ZMin), (kb.XMax, pb.ZMin - THIGH_TRI),
                 (kb.XMax, kb.ZMax), (kb.XMin, kb.ZMax), (pb.XMin, pb.ZMax)]
        pick = {pitch: lambda x, z: x < pb.XMin + 28, knee: lambda x, z: z > knee_ax[2] - 1}
        used = [(k, xy) for k in (pitch, knee) for xy in rp.CASE_HOLES if pick[k](*hole_xz(k, xy))]
        pts = verts + [(x + rp.HOLE_PAD * math.cos(a), z + rp.HOLE_PAD * math.sin(a))
                       for k, xy in used for x, z in [hole_xz(k, xy)] for a in (j * math.pi / 8 for j in range(16))]
        hr, hc = FACE["horn"]
        ic, ir = FACE["idler"]
        for face_side, y0, t in (("in", p_horn - s * hr, -s * (hc - hr)),                  # rim .. centre
                                 ("out", p_out - s * (ir - Z_IDLER), s * (ir - ic))):
            p = new_part(f"{side}_thigh_{face_side}", pitch)
            plate, outline = rp.rounded_plate_xz(pts, y0, t, 0.0, THIGH_R)
            plate = rp.soft(plate, 0.8)
            p.add(plate)
            p.cut(rp.servo_keepout(pl(pitch), FACE, POLY, Z_IDLER)).cut(rp.servo_keepout(pl(knee), FACE, POLY, Z_IDLER))
            # every case hole under the plate. They only pierce the case's face plates (blind into
            # the side groove), so each thigh plate is screwed on by itself: M2.5 countersunk screws from
            # outside (flush with the plate), through the face plate, into a nut in the groove
            holes = None
            z_o, d_o = (hc, -1) if face_side == "in" else (ic, 1)    # plate's outer face (local z), inward along z
            for k in (pitch, knee):
                for xy in rp.CASE_HOLES:
                    x, z = hole_xz(k, xy)
                    if outline.isInside(V(x, y0, z), 0.01, True):
                        h = Part.makeCylinder(rp.M25_CLEAR, hc - ic + 2, V(xy[0], xy[1], ic - 1))
                        csk = Part.makeCone(rp.M25_HEAD_R, rp.M25_CLEAR, rp.M25_HEAD_R - rp.M25_CLEAR,
                                            V(xy[0], xy[1], z_o + 0.01 * -d_o), V(0, 0, d_o))   # 90 deg, at the outer face
                        h = rp._placed(h.fuse(csk).fuse(Part.makeCylinder(rp.M25_HEAD_R, 1.0, V(xy[0], xy[1], z_o), V(0, 0, -d_o))), pl(k))
                        holes = h if holes is None else holes.fuse(h)
            p.cut(holes).finish(fillet=0)   # outline already rounded (3D fillets crash OCC here)

        # 4. shin: two views intersected. Side view (x-z): rounded hull of the knee pad circle and the
        #    ankle face plate, a smooth tapering bone. Front view (y-z): a 6.5 mm strap with a smooth
        #    jog inward above the ankle servo, from the knee's inner horn to the ankle's inner face
        #    (rim to SHIN_BEEF past the disc plane, cut clear of the foot cheek's sweep). A brace (full
        #    shin width) covers the ankle servo's top out to its outer face; the wedge under the jog is
        #    filled. M2.5 self-tappers from the servo's outer face through the case into the plate.
        Z = ab.ZMax                                              # top of the ankle servo
        apl = pl(ankle)
        a_ax = J[ankle]["pos_mm"]
        u_kh, u_ah = s * p_horn, s * a_horn                      # knee / ankle horn disc faces (u = s*y)
        u_rim = u_ah + (-hr)                                     # ankle case rim (inner face)
        u_in = u_ah - SHIN_BEEF                                  # past the disc plane (foot cheek cut out)
        z_bot = a_ax[2] + SHIN_PLATE_DOWN
        z_top = ax_k[2] + LEG_PAD_R + 5
        T, Jh = SHIN_PAD_T, SHIN_JOG
        u_out = u_ah - EAR_IN[1] - 0.3                           # inner face of the case's outer end ear
        z_fl = a_ax[2] + EAR_FLOOR + 0.3                         # floor of the recess between the end ears
        zb = Z + 0.3                                             # brace: on the servo top, out to that ear
        # strap + jog: rounded; it runs 1 mm into the block below so the joint stays square
        strap = [(u_kh, z_top), (u_kh, zb + BRACE_T - 1), (u_in, zb + BRACE_T - 1),
                 (u_in, Z + 0.5 + 6.0), (u_kh - T, Z + 0.5 + Jh + 6.0), (u_kh - T, z_top)]
        # block (recess fill + brace) and the plate on the ankle's inner face: square
        block = [(u_in, zb + BRACE_T), (u_out, zb + BRACE_T), (u_out, z_fl), (u_rim, z_fl),
                 (u_rim, z_bot - 5), (u_in, z_bot - 5)]

        def yz_face(pts):
            return Part.Face(Part.makePolygon([V(kx - 30, s * u, z) for u, z in pts + pts[:1]]))

        front = yz_face(strap).makeOffset2D(SHIN_ROUND, join=0).makeOffset2D(-SHIN_ROUND, join=0)
        front = front.makeOffset2D(-1.0, join=0).makeOffset2D(1.0, join=0)
        side_pts = [(kx + sx * rp.CASE_HW, z) for sx in (-1, 1) for z in (z_bot, Z)] + \
                   [(kx + LEG_PAD_R * math.cos(a), ax_k[2] + LEG_PAD_R * math.sin(a)) for a in (j * math.pi / 16 for j in range(32))]
        y_lo = min(s * u for u, _ in strap + block) - 10
        bone, _ = rp.rounded_plate_xz(side_pts, y_lo, 60.0, 0.0, 4.0)
        p = new_part(f"{side}_shin", knee)
        # round the one concave corner left: strap's outer face onto the block top
        rc, zc = SHIN_CORNER_R, zb + BRACE_T
        corner = yz_face([(u_kh, zc), (u_kh + rc, zc), (u_kh + rc, zc + rc), (u_kh, zc + rc)]).cut(
            Part.Face(Part.Wire(Part.makeCircle(rc, V(kx - 30, s * (u_kh + rc), zc + rc), V(1, 0, 0)))))
        body = front.extrude(V(60, 0, 0)).fuse(yz_face(block).extrude(V(60, 0, 0))).fuse(corner.extrude(V(60, 0, 0)))
        p.add(rp.soft(body.common(bone).removeSplitter(), 1.0))
        # the keepout treats the case as a solid prism: open up the recess between the end ears
        # (the inner ear keeps its slot in the block)
        p.cut(rp.servo_keepout(apl, FACE, POLY, Z_IDLER).cut(
            rp.local_box(apl, -30, 30, EAR_FLOOR + 0.3, RX_FAR + 10, EAR_IN[1] + 0.3, EAR_IN[0] - 0.3)))
        # foot cheek's sweep (+/-ANKLE_CUT_DEG about the ankle axis, 1 mm clearance) out of the thick plate
        cheek_f = rp.rounded_plate_xz(cheek_pts(a_ax), 0.0, 1.0, 1.0, 4.0)[1]   # grown 1 mm
        cheek_f.translate(V(0, a_horn - s * (SHIN_BEEF + 1.0), 0))
        cheek_s = cheek_f.extrude(V(0, s * (SHIN_BEEF + 1.0 + SLIDE_GAP), 0))
        n = int(ANKLE_CUT_DEG // 10)
        for k in range(-n, n + 1):   # 10 deg steps: chord error at r 34 is 0.13 mm, inside the 1 mm growth
            c = cheek_s.copy()
            c.rotate(V(a_ax[0], 0, a_ax[2]), V(0, 1, 0), 10.0 * k)
            p.cut(c)
        _, holes = rp.horn_pad(pl(knee), "horn", Z_IDLER, t=SHIN_PAD_T)
        for xy in holes_at(29.5, 35.8):          # M2.5 self-tappers from the outer face through the case
            z0 = ir - 1.0 if xy[1] > 35 else hr  # top pair: through the ears and the recess fill too
            holes = holes.fuse(rp._placed(Part.makeCylinder(rp.M25_PILOT, SHIN_BEEF + 1 - z0, V(xy[0], xy[1], z0)), apl))
        for xy in holes_at(12.5):                # lower pair: M2.5 countersunk from the shin's inner face, nut in the groove
            # the inner face along the hole (the foot cheek's sweep cuts the plate back there): local z of the far end
            ax = rp._placed(Part.makeLine(V(xy[0], xy[1], hr + 0.1), V(xy[0], xy[1], SHIN_BEEF + 2.0)), apl)
            hit = p.solid.common(ax)
            zf = max((apl.inverse().multVec(v.Point).z for v in hit.Vertexes), default=SHIN_BEEF)
            k = rp.M25_HEAD_R - rp.M25_CLEAR
            h = Part.makeCylinder(rp.M25_CLEAR, zf + 1 - hr, V(xy[0], xy[1], hr))
            h = h.fuse(Part.makeCone(rp.M25_CLEAR, rp.M25_HEAD_R, k + 0.01, V(xy[0], xy[1], zf - k)))   # 90 deg, flush
            holes = holes.fuse(rp._placed(h.fuse(Part.makeCylinder(rp.M25_HEAD_R, 1.0, V(xy[0], xy[1], zf))), apl))
        p.cut(holes).finish(fillet=0)
        # clearance checks use convex hulls: one hull over strap + brace would swallow the thigh plate
        slab = lambda z0, z1: Part.makeBox(400, 400, z1 - z0, V(-200, -200, z0))
        p.pieces = [p.solid.common(slab(*zz)) for zz in ((zb + BRACE_T + 8, 500), (zb + BRACE_T, zb + BRACE_T + 8),
                                                          (zb, zb + BRACE_T), (-100, zb))]

        # 5. foot: one part. Rigid plate (sole outline) on top of the TPU pad (FEET, separate print),
        #    two rounded 5 mm cheeks up to pads on the ankle horn + idler
        p = new_part(f"{side}_foot", ankle)
        f = FEET[side]
        p.add(sole_shape(FOOT_T - FOOT_PAD_T, FOOT_PAD_T, f["center"]))
        holes = None
        cheek = cheek_pts(a_ax)
        foot_x = (f["center"][0] - FOOT_L / 2, f["center"][0] + FOOT_L / 2)
        footprint = sole_shape(60.0, FOOT_PAD_T, f["center"])            # cheeks stay inside the outline
        for fside, y_face, out in (("horn", a_horn, -s), ("idler", a_out, s)):
            _, cf = rp.rounded_plate_xz(cheek, y_face, out * CHEEK_T, 0.0, 4.0)
            strip = Part.Face(Part.makePolygon([V(x, y_face, z) for x, z in ((foot_x[0], FOOT_PAD_T), (foot_x[1], FOOT_PAD_T),
                              (foot_x[1], FOOT_T), (foot_x[0], FOOT_T), (foot_x[0], FOOT_PAD_T))]))
            prof = cf.fuse(strip).removeSplitter().Faces[0]
            prof = prof.makeOffset2D(CHEEK_FILLET, join=0).makeOffset2D(-CHEEK_FILLET, join=0)  # cheek/plate fillet
            plate = prof.extrude(V(0, out * CHEEK_T, 0)).common(footprint)
            # keep only what stands on the plate (0.5 mm into it): no faces shared with the plate,
            # which made OCC's fuse drop the plate
            plate = plate.common(Part.makeBox(400, 400, 200, V(-200, -200, FOOT_T - 0.5)))
            p.add(plate.removeSplitter())
            _, h = rp.horn_pad(apl, fside, Z_IDLER, t=CHEEK_T)
            holes = h if holes is None else holes.fuse(h)
        for x, y in foot_screws():   # clearance + 90 deg countersink (flat heads flush with the plate)
            xy = (f["center"][0] + x, f["center"][1] + y)
            holes = holes.fuse(Part.makeCylinder(rp.M25_CLEAR, FOOT_T, V(*xy, 0.0)))
            holes = holes.fuse(Part.makeCone(FOOT_CSK_R, rp.M25_CLEAR, FOOT_CSK_R - rp.M25_CLEAR, V(*xy, FOOT_T), V(0, 0, -1)))
        # flat underside on the pad: no rounding round the bottom face (nor the countersink rims)
        p.cut(holes).finish(fillet=0.8, skip=lambda e: all(abs(v.Z - FOOT_PAD_T) < 1e-3 for v in e.Vertexes)
                            or (e.Curve.TypeId == "Part::GeomCircle" and abs(e.Curve.Radius - FOOT_CSK_R) < 0.01))

        # 6. thigh cowl (cosmetic, MicroDuck's Part 48): a lid over the thigh's outer side, rounded hull of the L
        #    (both servos + thigh plates) in side view, its face on the two idler bosses, its rim back to the inner
        #    plate's inner face (open inboard: the roll U and the shin's strap run there). Held by an M2.5 into each
        #    idler boss's centre hole (fixed to the case), countersunk flush. The rim is cut clear of what turns with
        #    the knee (shin brace, ankle servo, foot) over the knee travel the thigh already allows (KNEE_FREE)
        tin, tout = (next(q for q in PARTS if q.name == f"{side}_thigh_{n}").solid for n in ("in", "out"))
        y_rim = min(abs(tin.BoundBox.YMin), abs(tin.BoundBox.YMax))                 # inner plate's inner face (|y|)
        y_face = abs(pl(pitch).multVec(V(0, 0, ic - rp.IDLER_BOSS_H)).y)              # idler bosses' tips (|y|)
        hull_pts = [(b.XMin if i & 1 else b.XMax, b.ZMin if i & 2 else b.ZMax) for b in (pb, kb) for i in range(4)]
        sb = pb.united(kb)
        over = max(max(sb.XMin - t_.XMin, t_.XMax - sb.XMax, sb.ZMin - t_.ZMin, t_.ZMax - sb.ZMax)
                   for t_ in (tin.BoundBox, tout.BoundBox))                           # (the plates' overhang: hull of the servos only)
        hull_ = rp._hull(hull_pts)

        def cowl_f(m, rr, y0, y1):   # hull grown by m, convex corners rounded rr (in, then out: same centres in and out)
            f_ = Part.Face(Part.makePolygon([V(x, s * y0, z) for x, z in hull_ + hull_[:1]]))
            return f_.makeOffset2D(m, join=0).makeOffset2D(-rr, join=0).makeOffset2D(rr, join=0).extrude(V(0, s * (y1 - y0), 0))
        p = new_part(f"{side}_thigh_cowl", pitch)
        m_in = COWL_CLEAR + max(over, 0.0)
        outer = cowl_f(m_in + COWL_T, COWL_R, y_rim, y_face + COWL_FACE_T)
        y_o = s * (y_face + COWL_FACE_T)
        outer = rp.soft(outer, COWL_EDGE_R, [e for e in outer.Edges if all(abs(v.Y - y_o) < 1e-3 for v in e.Vertexes)])   # face -> rim
        inner = cowl_f(m_in, COWL_R - COWL_T, y_rim - 1.0, y_face)
        inner = rp.soft(inner, COWL_EDGE_IN_R, [e for e in inner.Edges if all(abs(v.Y - s * y_face) < 1e-3 for v in e.Vertexes)])
        shell = outer.cut(inner).removeSplitter()                                      # (inside rounded too: an even wall)
        p.add(shell)
        kx_, kz_ = ax_k[0], ax_k[2]
        axis_line = Part.makeLine(V(kx_, -300, kz_), V(kx_, 300, kz_))
        r0, a0, a1 = 1e9, 1e9, -1e9
        for sh in [q.solid for q in PARTS if q.link == knee] + [box_of(ankle)]:     # (what's outboard of the rim's edge)
            near = sh.common(Part.makeBox(400, 300, 400, V(-200, y_rim - COWL_CLEAR if s > 0 else -(y_rim - COWL_CLEAR) - 300, -100)))
            if near.isNull() or near.Volume < 1e-3:
                continue
            pts_ = [v.Point for v in near.Vertexes] + [q for e in near.Edges if e.Length > 1e-3 for q in e.discretize(12)]
            ang = sorted(math.degrees(math.atan2(q.z - kz_, q.x - kx_)) % 360 for q in pts_)
            gaps = [(ang[(i + 1) % len(ang)] - ang[i]) % 360 for i in range(len(ang))]
            i = max(range(len(ang)), key=lambda j: gaps[j])                          # the part spans the rest
            b0 = ang[(i + 1) % len(ang)]
            r0 = min(r0, near.distToShape(axis_line)[0] - COWL_CLEAR)
            a0, a1 = min(a0, b0 + KNEE_FREE[0] - 2.0), max(a1, b0 + 360 - gaps[i] + KNEE_FREE[1] + 2.0)   # (about -y: angle + q)
        # one cut-out for all of them (one step in the rim: two steps' rounding fails), r >= r0 about the knee axis
        pt = lambda r, a: V(kx_ + r * math.cos(math.radians(a)), s * (y_rim - 1.0), kz_ + r * math.sin(math.radians(a)))
        arc = lambda r: Part.Arc(pt(r, a0), pt(r, (a0 + a1) / 2), pt(r, a1)).toShape()
        f_ = Part.Face(Part.Wire([arc(r0), Part.makeLine(pt(r0, a1), pt(200.0, a1)), arc(200.0), Part.makeLine(pt(200.0, a0), pt(r0, a0))]))
        # rim left off below COWL_OPEN too (back and bottom: just the face there), the cut-out with it to the face
        cutter = f_.extrude(V(0, s * (y_face - y_rim + 1.0), 0))
        (ux, uz), (wx, wz) = [(J[pitch]["pos_mm"][0] + dx, J[pitch]["pos_mm"][2] + dz) for dx, dz in COWL_OPEN]
        dx_, dz_ = wx - ux, wz - uz
        q_ = [(ux - dx_, uz - dz_), (wx + dx_, wz + dz_), (wx + dx_, wz - 300.0), (ux - dx_, uz - 300.0)]
        cutter = cutter.fuse(Part.Face(Part.makePolygon([V(x, s * (y_rim - 1.0), z) for x, z in q_ + q_[:1]])).extrude(
            V(0, s * (y_face - y_rim + 1.0), 0))).removeSplitter()
        sol = p.solid.cut(cutter).removeSplitter()
        # round all the edges (the rim's, the cut-out's), then cut again: OCC's fillet here comes back "valid" with
        # the cut-out partly filled in
        for r_ in COWL_SOFT_R:           # every edge at once (one at a time, or by groups, OCC refuses); the largest it takes
            rd = rp.soft(sol, r_)
            if rd is not sol:
                break
        print(f"{side} thigh cowl: knee cut-out r >= {r0:.1f}, {a0:.0f}..{a1:.0f} deg; edges rounded {f'R{r_}' if rd is not sol else 'no'}")
        sol = rd
        p.solid = sol.cut(cutter).removeSplitter()
        for key in (pitch, knee):                                                    # M2.5 into each idler boss
            c = J[key]["pos_mm"]
            y0 = s * (y_face + COWL_FACE_T)
            k = rp.M25_HEAD_R - rp.M25_CLEAR
            p.cut(Part.makeCylinder(rp.M25_CLEAR, COWL_FACE_T + 1, V(c[0], y0 + s * 0.5, c[2]), V(0, -s, 0)).fuse(
                  Part.makeCone(rp.M25_HEAD_R, rp.M25_CLEAR, k, V(c[0], y0 + s * 0.01, c[2]), V(0, -s, 0))))
        p.pieces = []   # looks + mass only: a convex hull of a lid would swallow the thigh in the sim's checks


def foot_screws():
    return [(x, sy * y) for x, y in FOOT_SCREWS for sy in (-1, 1)]


# feet: TPU pad (the colliding sole), rounded outline and bottom edge
def sole_shape(t, z0=0.0, c=(0.0, 0.0, 0.0), crown=0.0):
    """Rounded-rectangle slab; with crown, the bottom is a cylinder along x rising `crown` at the sides."""
    b = Part.makeBox(FOOT_L, FOOT_W, t, V(c[0] - FOOT_L / 2, c[1] - FOOT_W / 2, z0))
    vert = [e for e in b.Edges if abs(e.Vertexes[0].Z - e.Vertexes[1].Z) > 1e-6]
    front = [e for e in vert if e.Vertexes[0].X > c[0]]
    b = b.makeFillet(FOOT_R[0], front)
    b = b.makeFillet(FOOT_R[1], [e for e in b.Edges if abs(e.Vertexes[0].Z - e.Vertexes[1].Z) > 1e-6
                                 and e.Curve.TypeId == "Part::GeomLine" and e.Vertexes[0].X < c[0] - FOOT_L / 2 + 1e-3])
    if crown:
        r = ((FOOT_W / 2) ** 2 + crown ** 2) / (2 * crown)
        b = b.common(Part.makeCylinder(r, FOOT_L + 2, V(c[0] - FOOT_L / 2 - 1, c[1], z0 + r), V(1, 0, 0)))
    return b


foot_shape = sole_shape(FOOT_PAD_T, crown=SOLE_CROWN)
for _r in (PAD_EDGE_R, PAD_EDGE_R * 0.7, PAD_EDGE_R * 0.5):   # round the pad's bottom edges, as big as OCC allows
    _e = [e for e in foot_shape.Edges if max(v.Z for v in e.Vertexes) < FOOT_PAD_T - 0.1]
    _f = rp.soft(foot_shape, _r, _e)
    if _f is not foot_shape:
        foot_shape = _f
        print(f"foot pad bottom edges rounded r {_r:.1f} mm")
        break
for x, y in foot_screws():
    foot_shape = foot_shape.cut(Part.makeCylinder(rp.M25_PILOT, FOOT_SCREW_DEPTH + 0.1, V(x, y, FOOT_PAD_T - FOOT_SCREW_DEPTH)))
for f in FEET.values():
    f.update(size=[FOOT_L, FOOT_W, FOOT_PAD_T], mesh="cad/vendor/meshes/foot_rx.stl", volume_mm3=foot_shape.Volume)

# --- build the FreeCAD document --------------------------------------------------------------------
build_parts()


def build_doc():
    global doc, objs
    doc = App.listDocuments().get("xl_duck_rx") or App.newDocument("xl_duck_rx")
    for o in list(doc.Objects):
        doc.removeObject(o.Name)
    objs = {}
    for key, (typ, pl) in SERVOS.items():
        o = doc.addObject("Part::Feature", f"{typ}_{key.replace('+', '__')}")
        o.Shape = SHAPES[typ].copy() if key not in NO_IDLER else strip_idler(SHAPES[typ])
        o.Placement = pl
        objs[key] = o
        if App.GuiUp:
            o.ViewObject.ShapeColor = {"RX28": (0.55, 0.55, 0.58), "XL430": (0.15, 0.15, 0.15)}.get(typ, (0.2, 0.35, 0.8))
    for side, f in FEET.items():
        o = doc.addObject("Part::Feature", f"foot_{side}")
        o.Shape = foot_shape.copy()
        o.Placement = App.Placement(V(*f["center"]), App.Rotation())
    for part in PARTS:
        o = doc.addObject("Part::Feature", f"bracket_{part.name}")
        o.Shape = part.solid
        if App.GuiUp:
            o.ViewObject.ShapeColor = (0.95, 0.55, 0.15)
    for name, j in J.items():  # joint-to-joint bones
        if j["parent"] in J:
            a, b = V(*J[j["parent"]]["pos_mm"]), V(*j["pos_mm"])
            if (b - a).Length > 1e-3:
                o = doc.addObject("Part::Feature", f"bone_{name}")
                o.Shape = Part.makeCylinder(2.5, (b - a).Length, a, b - a)
                if App.GuiUp:
                    o.ViewObject.ShapeColor = (0.9, 0.5, 0.1)
    doc.recompute()


build_doc()

# --- checks ------------------------------------------------------------------------------------------
keys = list(SERVOS)
hits = []
for i in range(len(keys)):
    for k in range(i + 1, len(keys)):
        v = box_of(keys[i]).common(box_of(keys[k])).Volume
        if v > 1:
            gap = objs[keys[i]].Shape.distToShape(objs[keys[k]].Shape)[0]
            hits.append((keys[i], keys[k], round(v), round(gap, 2)))
col = J["left_hip_pitch"]["pos_mm"][1]
thigh = math.dist(J["left_hip_pitch"]["pos_mm"], J["left_knee"]["pos_mm"])
print(f"ankle z={a_z:.1f}, knee z={knee_z:.1f} (shin {SHIN:.1f}), hip axes z={hip_z:.1f} (thigh {thigh:.1f}), "
      f"yaw horn z={yaw_horn_z:.1f}, hip-yaw tops z={hip_top:.1f}")
print(f"leg column y=+/-{col:.1f}, feet at y=+/-{FEET['left']['center'][1]:.1f} (stance "
      f"{2 * FEET['left']['center'][1]:.0f} mm), feet {FOOT_L:.0f} x {FOOT_W:.0f} mm")
# thigh (hip-pitch + knee servos) must clear the hip-roll servo while the leg rolls
for side in ("left", "right"):
    p_r, d_r = V(*J[f"{side}_hip_roll"]["pos_mm"]), V(*J[f"{side}_hip_roll"]["axis"])
    worst = 1e9
    for k in range(-4, 5):
        for key in (f"{side}_hip_pitch", f"{side}_knee"):
            b = box_of(key)
            b.rotate(p_r, d_r, HIP_ROLL_RANGE_DEG * k / 4)
            worst = min(worst, b.distToShape(box_of(f"{side}_hip_roll"))[0])
    print(f"{side} thigh <-> hip-roll servo over +/-{HIP_ROLL_RANGE_DEG:.0f} deg roll: min gap {worst:.1f} mm")
print("box overlaps (key, key, mm^3, real gap mm):", hits or "none")
bb = App.BoundBox()
for o in doc.Objects:
    bb.add(o.Shape.BoundBox)
print(f"overall {bb.XLength:.0f} x {bb.YLength:.0f} x {bb.ZLength:.0f} mm")

# --- export for sim/build_mjcf.py ----------------------------------------------------------------
SERVO_ON_CHILD = {"left_hip_pitch", "right_hip_pitch"}  # hip-pitch body = thigh


def servo_link(key):
    if key in SERVO_ON_CHILD:
        return key
    return J[key]["parent"] if J[key]["parent"] in J else "trunk"


export = {
    "joints": {k: dict(pos=v["pos_mm"], axis=v["axis"], parent=v["parent"]) for k, v in J.items()},
    "servo_types": {t: servo_type_entry(t) for t in {t for t, _ in SERVOS.values()}},
    "servos": {k: dict(type=t, link=servo_link(k), pos=list(p.Base), idler=k not in NO_IDLER,
                       quat_wxyz=[p.Rotation.Q[3], *p.Rotation.Q[:3]]) for k, (t, p) in SERVOS.items()},
    "feet": FEET,
    "brackets": [dict(name=p.name, link=p.link, mesh=f"cad/vendor/meshes/rx_{p.name}.stl",
                      volume_mm3=p.solid.Volume, **({} if p.name.endswith(("yaw_saddle", "foot", "roll_u")) else
                                                     {"material": "white" if p.name.endswith("cowl") else "black"}),
                      check_meshes=[f"cad/vendor/meshes/rx_{p.name}~{i}.stl" for i in range(len(p.pieces))],
                      center=[p.solid.BoundBox.Center.x, p.solid.BoundBox.Center.y, p.solid.BoundBox.Center.z],
                      size=[p.solid.BoundBox.XLength, p.solid.BoundBox.YLength, p.solid.BoundBox.ZLength])
                 for p in PARTS],
    # backpack (sim/build_mjcf.py BACKPACK format): 4S for the RX-28s
    "backpack": {
        "battery": [220.0, [0.0406, 0.0406, 0.0512], 0.0],   # 4S1P 18650 pack
        "compute": [45.0, [0.018, 0.065, 0.032], 0.040],  # Pi Zero 2W, bus adapters, 12 V buck, IMU
    },
}
(REPO / "cad" / "robot_layout_rx.json").write_text(json.dumps(export, indent=1))
mesh_dir = REPO / "cad" / "vendor" / "meshes"
mesh_dir.mkdir(exist_ok=True)
import MeshPart  # noqa: E402  (FreeCAD module)
MeshPart.meshFromShape(Shape=foot_shape, LinearDeflection=0.3, AngularDeflection=0.3).write(
    str(mesh_dir / "foot_rx.stl"))
for p in PARTS:  # printed-part meshes (looks) + convex pieces (checks), in CAD (world) coordinates
    MeshPart.meshFromShape(Shape=p.solid, LinearDeflection=0.15, AngularDeflection=0.25).write(
        str(mesh_dir / f"rx_{p.name}.stl"))
    for i, piece in enumerate(p.pieces):
        MeshPart.meshFromShape(Shape=piece, LinearDeflection=0.3, AngularDeflection=0.5).write(
            str(mesh_dir / f"rx_{p.name}~{i}.stl"))
(REPO / "cad" / "print").mkdir(exist_ok=True)
for old in (REPO / "cad" / "print").glob("*.stl"):  # drop STLs of parts that no longer exist
    old.unlink()
for p in PARTS:  # print-ready STLs
    MeshPart.meshFromShape(Shape=p.solid, LinearDeflection=0.05, AngularDeflection=0.2).write(
        str(REPO / "cad" / "print" / f"{p.name}.stl"))
MeshPart.meshFromShape(Shape=foot_shape, LinearDeflection=0.05, AngularDeflection=0.2).write(   # TPU sole pad: print 2
    str(REPO / "cad" / "print" / "foot_pad.stl"))                                              # (symmetric: either foot)
# rubber sole cutting template: the pad outline inset SOLE_INSET (the sole within ~18 deg of flat, short of the
# edge rounds; the crown's unrolled width adds only ~0.2 mm). Lay it on the sheet and trace. Triangle points to the toe.
SOLE_INSET = 4.5
_bot = [f for f in sole_shape(1.6).Faces if f.normalAt(0, 0).z < -0.99][0]
_tpl = _bot.makeOffset2D(-SOLE_INSET).extrude(V(0, 0, 1.6))
_tx = _tpl.BoundBox.XMax - 12.0
_tpl = _tpl.cut(Part.Face(Part.makePolygon([V(_tx + 6, 0, -1), V(_tx - 4, 5, -1), V(_tx - 4, -5, -1), V(_tx + 6, 0, -1)])).extrude(V(0, 0, 4)))
print(f"sole template {_tpl.BoundBox.XLength:.1f} x {_tpl.BoundBox.YLength:.1f} mm (pad {FOOT_L:.0f} x {FOOT_W:.1f})")
MeshPart.meshFromShape(Shape=_tpl, LinearDeflection=0.05, AngularDeflection=0.2).write(
    str(REPO / "cad" / "print" / "foot_sole_template.stl"))
# gluing nest: the pad drops in sole-down onto the rubber, which sits located in a recess SOLE_SQUEEZE shallower
# than the sheet (the clamp compresses it); the pad's edge rounds clear the nest by NEST_GAP. Clamp on the pad top.
SOLE_T, SOLE_SQUEEZE, NEST_GAP, NEST_WALL, NEST_FLOOR, NEST_TOP = 1.0, 0.2, 0.3, 5.0, 3.0, 6.0
_out = _bot.makeOffset2D(NEST_GAP)
_cav = foot_shape.makeOffsetShape(NEST_GAP, 0.01)          # pad seated with its sole at z 0
_rub = foot_shape.translated(V(0, 0, SOLE_SQUEEZE - SOLE_T))   # recess floor follows the crown, a sheet (- squeeze) down
_rub = _rub.common(_bot.makeOffset2D(-SOLE_INSET + NEST_GAP).extrude(V(0, 0, 50)).translated(V(0, 0, -10)))
_hi = _out.extrude(V(0, 0, 50)).translated(V(0, 0, 3.0))                    # straight walls above the rounds
_nest = _bot.makeOffset2D(NEST_GAP + NEST_WALL).extrude(V(0, 0, NEST_TOP + NEST_FLOOR + 1)).translated(V(0, 0, -NEST_FLOOR - 1))
_nest = _nest.cut(_cav.fuse([_rub, _hi]))
_nest.translate(V(0, 0, -_nest.BoundBox.ZMin))
print(f"sole nest {_nest.BoundBox.XLength:.1f} x {_nest.BoundBox.YLength:.1f} x {_nest.BoundBox.ZLength:.1f} mm, "
      f"valid {_nest.isValid()}, solids {len(_nest.Solids)}")
MeshPart.meshFromShape(Shape=_nest, LinearDeflection=0.05, AngularDeflection=0.2).write(
    str(REPO / "cad" / "print" / "foot_sole_nest.stl"))
for t in {t for t, _ in SERVOS.values()}:
    write_mesh(t)
for o in doc.Objects:  # headless saves have no view data: make sure everything opens visible
    o.Visibility = True
doc.saveAs(str(REPO / "cad" / "xl_duck_rx_layout.FCStd"))
print("exported cad/robot_layout_rx.json")
