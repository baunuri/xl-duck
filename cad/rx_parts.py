"""Printable bracket building blocks for RX-28 servos (FDM, PLA/PETG), used by build_layout_rx.py.

All servo-relative parts are built in the servo's local frame (output axis = local Z, horn disc
face at z=0, idler disc face at z = Z_IDLER, long end toward +Y) and moved to the world with the
servo's placement. Every part also records its convex pieces (no holes) for clearance checks:
a U-shape's convex hull would swallow the servo it wraps.

Design rules: walls >= 2.4 mm (pads 3, face plates 2 = flush with the horn disc), ribs >= 2 mm,
M2 clearance 2.2 mm, tight hub bore (+0.2 mm), counterbores for M2 socket heads on pads.
"""
import math

import FreeCAD as App
import Part

V = App.Vector

# RX-28 (from cad/extract_rx28.py + the case model)
DISC_R, DISC_T, HUB_R, HUB_T = 11.0, 2.0, 4.0, 3.0
CASE_HOLES = [(sx * 15.0, y) for sx in (-1, 1) for y in (-4.5, 12.5, 29.5)] + [(-8.5, 35.8), (8.5, 35.8)]
HORN_PCD, HORN_HOLES, HORN_HOLE_START = 16.0, 4, 0.0    # 4 of the horn's 8x M2 on 16 mm, first at 0 deg
IDLER_PCD = 16.9        # the idler horn's holes sit on a bigger circle (measured over 2 screws: 18.8 vs 17.9 on the horn)

PAD_R, PAD_T = 13.0, 3.0              # horn/idler pad
HOLE_PAD = 3.6                        # plate material round a case screw hole
CASE_HW = 18.0                        # case half width (local x), flanges included
M2_CLEAR, M2_HEAD_R, M2_HEAD_DEPTH = 1.1, 2.1, 1.5   # horn screws (M2, threaded horn)
M2_CSK_R = 2.0                        # M2 countersunk head (3.8 mm, 90 deg) + slack
# case screws: M2.5 self-tapping (case holes are 2.5 mm), threading into the print
M25_PILOT, M25_CLEAR, M25_HEAD_R, M25_HEAD_DEPTH = 1.1, 1.4, 2.5, 2.5
HUB_BORE = HUB_R + 0.2
# the case is two face plates (x +/-17.8, local y -12.2..38.6) on a narrower body (x +/-12.8, y -12.2..33):
# a 5 mm groove down each long side, a recess at the far end (sliced from the model)
PLATE_HW, BODY_HW, PLATE_Z = 17.8, 12.8, ((-8.75, -4.75), (-34.75, -30.75))
IDLER_BOSS_R, IDLER_BOSS_H = 3.0, 1.5   # without an idler horn: the idler boss (fixed to the case) stands this proud of the idler-side
                                       # raised centre (measured; the vendor model has it flush)
CONNECTOR_X, CONNECTOR_Y, CONNECTOR_Z = 16.9, (15.7, 31.3), (-30.75, -22.75)   # side connectors (groove, idler half)
DISC_CLEAR = DISC_R + 0.75            # face-plate cut-out round the (rotating) disc


class Part3D:
    """A printed part: solid for looks/mass, convex pieces for clearance checks."""

    def __init__(self, name, link):
        self.name, self.link = name, link
        self.solid, self.pieces = None, []

    def add(self, shape, cut=None):
        """Add a convex piece (and its holes to subtract from the final solid)."""
        self.pieces.append(shape)
        body = shape.cut(cut) if cut is not None else shape
        if self.solid is None:
            self.solid = body
        else:   # OCC's fuse can silently drop an operand (coplanar faces): catch it here
            fused = self.solid.fuse(body)
            if fused.Volume < max(self.solid.Volume, body.Volume) - 0.5:
                raise RuntimeError(f"{self.name}: fuse lost material ({self.solid.Volume:.0f} + {body.Volume:.0f}"
                                   f" -> {fused.Volume:.0f} mm^3)")
            self.solid = fused
        return self

    def cut(self, shape):
        self.solid = self.solid.cut(shape)
        return self

    def finish(self, fillet=0.6, skip=None):
        """Clean up; optional all-edge fillet (minus edges `skip(edge)` picks). NB: OCC's fillet can segfault
        (not catchable) on complex solids: only use it on parts where it's known to work, round 2D profiles otherwise."""
        self.solid = self.solid.removeSplitter()
        if fillet:   # all edges except the screw holes'
            holes = _hole_edges(self.solid)
            self.solid = soft(self.solid, fillet, [e for e in self.solid.Edges
                                                   if e.hashCode() not in holes and not (skip and skip(e))])
        return self


def _hole_edges(shape):
    return {e.hashCode() for f in shape.Faces
            if f.Surface.TypeId == "Part::GeomCylinder" and f.Surface.Radius < 5 for e in f.Edges}


def soft(shape, r, edges=None):
    """Fillet (all) edges if OCC manages it, else return the shape unchanged. Use on simple pieces
    before the booleans: fillets on finished parts mostly fail (or crash, thigh plates)."""
    try:
        f = shape.makeFillet(r, edges if edges is not None else shape.Edges)
        return f if f.isValid() and abs(f.Volume - shape.Volume) < 0.1 * shape.Volume else shape
    except Exception:  # noqa: BLE001
        return shape


def _placed(shape, pl):
    s = shape.copy()
    s.transformShape(pl.toMatrix())
    return s


def pcd(side):
    """Screw circle diameter of the horn ("horn") or idler ("idler") disc."""
    return HORN_PCD if side == "horn" else IDLER_PCD


def _horn_holes(z0, z1, top, head_depth=M2_HEAD_DEPTH, csk=False, d=HORN_PCD):
    """M2 clearance holes on the horn circle (diameter d), counterbored `head_depth` from the `top` side (z); `csk`: a
    countersink (90 deg) under the counterbore."""
    out = None
    for k in range(HORN_HOLES):
        a = math.radians(HORN_HOLE_START + 360.0 * k / HORN_HOLES)
        x, y = d / 2 * math.cos(a), d / 2 * math.sin(a)
        h = Part.makeCylinder(M2_CLEAR, z1 - z0, V(x, y, z0))
        zc = z1 - head_depth if top == z1 else z0
        if csk:
            sgn = -1 if top == z1 else 1                                   # into the part
            zb = top + sgn * head_depth                                    # the countersink's top
            h = h.fuse(Part.makeCylinder(M2_CSK_R, head_depth + 0.01, V(x, y, min(zb, top) - 0.005)))
            h = h.fuse(Part.makeCone(M2_CSK_R, M2_CLEAR, M2_CSK_R - M2_CLEAR, V(x, y, zb), V(0, 0, sgn)))
        else:
            h = h.fuse(Part.makeCylinder(M2_HEAD_R, head_depth, V(x, y, zc)))
        out = h if out is None else out.fuse(h)
    return out


def horn_pad(servo_pl, side, z_idler, r=PAD_R, t=PAD_T, head_depth=M2_HEAD_DEPTH, bore=None, csk=False):
    """(convex piece, holes) of a pad on the horn ("horn") or idler ("idler") disc, in world. Screw heads sit
    `head_depth` into the pad's outer face; hub bore radius `bore` (default HUB_BORE)."""
    z0, z1 = (0.0, t) if side == "horn" else (z_idler - t, z_idler)
    pad = Part.makeCylinder(r, t, V(0, 0, z0))
    holes = Part.makeCylinder(HUB_BORE if bore is None else bore, t, V(0, 0, z0)).fuse(_horn_holes(z0, z1, z1 if side == "horn" else z0, head_depth, csk, pcd(side)))
    return _placed(pad, servo_pl), _placed(holes, servo_pl)


def face_plate(servo_pl, side, info, keep, extra=()):
    """(convex piece, holes) of a body plate on the horn/idler face of the case: it sits on the
    screw-hole rim and is flush with the raised centre, with a cut-out traced from the raised
    centre (+0.3 mm). Outline = rounded hull of the case holes it uses (`keep`: list of (x, y) from
    CASE_HOLES) plus `extra` local (x, y) points where it joins the rest of the bracket."""
    z0, z1 = info[side]
    pts = [(x + HOLE_PAD * math.cos(a), y + HOLE_PAD * math.sin(a))
           for x, y in keep for a in (k * math.pi / 8 for k in range(16))] + list(extra)
    hull = _hull(pts)
    face = Part.Face(Part.makePolygon([V(x, y, z0) for x, y in hull] + [V(hull[0][0], hull[0][1], z0)]))
    plate = face.extrude(V(0, 0, z1 - z0))
    isl = Part.Face(Part.makePolygon([V(x, y, z0) for x, y in info["island"]] +
                                     [V(info["island"][0][0], info["island"][0][1], z0)]))
    holes = isl.makeOffset2D(0.3, join=2).extrude(V(0, 0, z1 - z0))
    for x, y in keep:
        holes = holes.fuse(Part.makeCylinder(M2_CLEAR, z1 - z0, V(x, y, z0)))
    return _placed(plate, servo_pl), _placed(holes, servo_pl)


def boss(servo_pl, xy, z0, z1, r=3.5):
    """(convex piece, screw hole) of a round standoff along the servo axis at local (x, y), z0..z1."""
    (z0, z1), (x, y) = sorted((z0, z1)), xy
    return (_placed(Part.makeCylinder(r, z1 - z0, V(x, y, z0)), servo_pl),
            _placed(Part.makeCylinder(M2_CLEAR, z1 - z0, V(x, y, z0)), servo_pl))


def box(x0, x1, y0, y1, z0, z1, r=0.0):
    """World box, optional rounded vertical edges."""
    (x0, x1), (y0, y1), (z0, z1) = sorted((x0, x1)), sorted((y0, y1)), sorted((z0, z1))
    b = Part.makeBox(x1 - x0, y1 - y0, z1 - z0, V(x0, y0, z0))
    if r > 0:
        try:
            b = b.makeFillet(min(r, 0.49 * min(x1 - x0, y1 - y0)),
                             [e for e in b.Edges if abs(e.Vertexes[0].Z - e.Vertexes[1].Z) > 1e-6])
        except Exception:  # noqa: BLE001
            pass
    return b


def gusset(p_corner, d_a, d_b, la, lb, thick_dir, t):
    """Triangular gusset: right angle at p_corner, legs la along d_a and lb along d_b, extruded t
    along thick_dir (centred)."""
    c, a, b, n = V(*p_corner), V(*d_a).normalize(), V(*d_b).normalize(), V(*thick_dir).normalize()
    c = c - n * (t / 2)
    tri = Part.Face(Part.makePolygon([c, c + a * la, c + b * lb, c]))
    return tri.extrude(n * t)


def rounded_plate_xz(pts_xz, y0, t, margin, r):
    """Rounded convex plate in an x-z plane round the given points: hull, grown by margin, round corners."""
    pts = _hull(pts_xz)
    face = Part.Face(Part.makePolygon([V(x, y0, z) for x, z in pts] + [V(pts[0][0], y0, pts[0][1])]))
    face = face.makeOffset2D(margin + r, join=0).makeOffset2D(-r, join=0)
    return face.extrude(V(0, t, 0)), face


def _hull(pts):
    pts = sorted(set(pts))
    lower, upper = [], []
    for seq, out in ((pts, lower), (list(reversed(pts)), upper)):
        for p in seq:
            while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) - \
                    (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]) <= 0:
                out.pop()
            out.append(p)
    return lower[:-1] + upper[:-1]


def local_box(servo_pl, x0, x1, y0, y1, z0, z1):
    """Box given in a servo's local frame, placed in the world."""
    (x0, x1), (y0, y1), (z0, z1) = sorted((x0, x1)), sorted((y0, y1)), sorted((z0, z1))
    return _placed(Part.makeBox(x1 - x0, y1 - y0, z1 - z0, V(x0, y0, z0)), servo_pl)


def _prism(poly, z0, z1, grow=0.0):
    f = Part.Face(Part.makePolygon([V(x, y, z0) for x, y in poly] + [V(poly[0][0], poly[0][1], z0)]))
    if grow:
        f = f.makeOffset2D(grow, join=2)
    return f.extrude(V(0, 0, z1 - z0))


def servo_keepout(servo_pl, info, poly, z_idler, clear=0.3, disc_clear=0.75, hub_clear=0.5):
    """Space a printed part must leave for a servo (world): case body (octagon, rim to rim), the
    raised centres, the rotating horn/idler discs and hubs, each grown by a clearance. Subtracting
    it from a generous block gives a part that hugs the case, chamfers included."""
    (hr, hc), (ic, ir) = info["horn"], info["idler"]   # horn rim/centre, idler centre/rim (local z)
    k = _prism(poly, ir - clear, hr + clear, clear)
    isl = clear + 0.5   # the raised centre flares toward its base (outline is traced from its top face)
    k = k.fuse(_prism(info["island"], hr, hc + clear, isl)).fuse(_prism(info["island"], ic - clear, ir, isl))
    k = k.fuse(Part.makeCylinder(DISC_R + disc_clear, -hc + clear, V(0, 0, hc)))
    k = k.fuse(Part.makeCylinder(DISC_R + disc_clear, ic - z_idler + clear, V(0, 0, z_idler - clear)))
    k = k.fuse(Part.makeCylinder(HUB_R + hub_clear, HUB_T + clear, V(0, 0, 0)))
    k = k.fuse(Part.makeCylinder(HUB_R + hub_clear, HUB_T + clear, V(0, 0, z_idler - HUB_T - clear)))
    return _placed(k, servo_pl)


def face_info(rx_shape):
    """Rim / raised-centre levels of the RX-28 case faces and the raised-centre outline (local), from
    the model: horn side rim -4.75, centre -2.0; idler side rim -34.75, centre -37.5."""
    kids = rx_shape.childShapes()
    while len(kids) == 1:
        kids = kids[0].childShapes()
    case = max(kids, key=lambda k: k.Volume)
    tops = [f for f in case.Faces if f.Surface.TypeId == "Part::GeomPlane"
            and f.normalAt(0, 0).z > 0.999 and -3 < f.BoundBox.ZMin < -1]
    centre = max(tops, key=lambda f: f.Area)
    island = [(v.x, v.y) for v in centre.OuterWire.discretize(Deflection=0.2)]
    return {"horn": (-4.75, -2.0), "idler": (-37.5, -34.75), "island": island}


RAIL_CLEAR = 0.6  # rail (in the side groove) to the plates' inner faces: vertical slot, printed tight at 0.3


def slide_channel(servo_pl, y0, y1, z0, z1, clear=0.3, rail_clear=RAIL_CLEAR):
    """Space a part must leave for a servo slid in along its long axis (local y, from y1 toward y0
    = its near end): the case cross-section (body, face plates, raised centres, discs) carried
    from y0 to y1, local z0..z1. What's left of a block grips the side grooves between the plates,
    `rail_clear` short of the plates' inner faces."""
    ch = local_box(servo_pl, -(BODY_HW + clear), BODY_HW + clear, y0, y1, z0, z1)   # body, raised centres, discs
    (h0, h1), (i0, i1) = PLATE_Z                     # horn-side plate (inner face h0), idler-side (inner i1)
    for za, zb in ((h0 - rail_clear, h1 + clear), (i0 - clear, i1 + rail_clear)):
        ch = ch.fuse(local_box(servo_pl, -(PLATE_HW + clear), PLATE_HW + clear, y0, y1, za, zb))
    return ch


def idler_boss(ic, grow=0.0):
    """The idler boss (fixed to the case, a threaded centre hole) of an RX-28 fitted without its idler horn (local frame): IDLER_BOSS_H proud
    of the raised centre at local z ic, grown by `grow`."""
    return Part.makeCylinder(IDLER_BOSS_R + grow, IDLER_BOSS_H + 2 * grow, V(0, 0, ic - IDLER_BOSS_H - grow))


def case_keepout(servo_pl, info, poly, z_idler, clear=0.3, idler=True, connectors=True):
    """Space a part must leave for an RX-28 that it reaches INTO (grooves, far-end recess): the
    real case, not its outline. Face plates (octagon outline) at their own levels, the narrower
    body between them, the raised centres, the horn disc + hub, the idler disc + hub (if fitted)
    and the side connectors, each grown by `clear`. Compare servo_keepout(), which treats the
    whole outline as solid (right for brackets that stay outside the case)."""
    (hr, hc), (ic, ir) = info["horn"], info["idler"]
    (pi0, pi1), (po0, po1) = PLATE_Z[0], PLATE_Z[1]        # horn-side plate, idler-side plate (local z)
    k = _prism(poly, pi0 - clear, pi1 + clear, clear).fuse(_prism(poly, po0 - clear, po1 + clear, clear))
    k = k.fuse(local_box(App.Placement(), -(BODY_HW + clear), BODY_HW + clear, -12.17 - clear, 33.0 + clear,
                         po1 - clear, pi0 + clear))       # body between the plates
    isl = clear + 0.5
    k = k.fuse(_prism(info["island"], hr, hc + clear, isl)).fuse(_prism(info["island"], ic - clear, ir, isl))
    k = k.fuse(Part.makeCylinder(DISC_R + 0.75, -hc + clear, V(0, 0, hc)))
    k = k.fuse(Part.makeCylinder(HUB_R + 0.5, HUB_T + clear, V(0, 0, 0)))
    if idler:
        k = k.fuse(Part.makeCylinder(DISC_R + 0.75, ic - z_idler + clear, V(0, 0, z_idler - clear)))
        k = k.fuse(Part.makeCylinder(HUB_R + 0.5, HUB_T + clear, V(0, 0, z_idler - HUB_T - clear)))
    else:
        k = k.fuse(idler_boss(ic, clear))
    if connectors:   # side connector housings in the grooves (idler half), both sides
        for sx in (-1, 1):
            x0, x1 = sorted((sx * BODY_HW, sx * (CONNECTOR_X + clear)))
            k = k.fuse(local_box(App.Placement(), x0, x1, CONNECTOR_Y[0] - clear, CONNECTOR_Y[1] + clear,
                                 CONNECTOR_Z[0] - clear, CONNECTOR_Z[1] + clear))
    return _placed(k, servo_pl)


def through_bolt(servo_pl, xy, z0, z1):
    """M2.5 self-tapping screw along the servo axis at local (x, y), head at z1: counterbore +
    clearance from z1 to halfway (inside the case), pilot from there to z0."""
    (x, y), zm = xy, (z0 + z1) / 2
    h = Part.makeCylinder(M25_PILOT, abs(z1 - z0), V(x, y, min(z0, z1)))
    h = h.fuse(Part.makeCylinder(M25_CLEAR, abs(z1 - zm), V(x, y, min(zm, z1))))
    zc = z1 - M25_HEAD_DEPTH if z1 > z0 else z1
    return _placed(h.fuse(Part.makeCylinder(M25_HEAD_R, M25_HEAD_DEPTH, V(x, y, zc))), servo_pl)
