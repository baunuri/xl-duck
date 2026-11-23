"""Torso of the RX-28 duck: spine, deck, two neck arms, the deck brace, the battery and IMU envelopes, the fastener list.

Run after build_layout_rx.py and build_head_rx.py (cad/build_all.sh runs the chain, then the sim). It reads the servo
placements from cad/robot_layout_rx.json and adds the torso parts + electronics to that file, to
cad/xl_duck_rx_layout.FCStd and to cad/print/. Checks: cad/check_torso_rx.py; structure:
analysis/fem_torso.py. Design notes, loads, BOM and assembly: docs/torso.md.

  spine       rails in the horn half of all four side grooves of the two hip-yaw servos (the side
              connectors sit in the idler half and sweep it as the servos slide in from the
              front), centre web (RS-485 channel to the back, the deck brace on its front face), a block in
              each servo's far-end recess, the back wall.
  deck        plate on both yaw servos' top faces (fitted without idler horns) with windows over
              their raised centres.
  neck arms   two separate arms, one on the neck RX-28's horn disc, one on its idler disc (4 M2 each,
              the first at 12 o'clock), each down to a foot on the deck: 3 M2.5 screws up from under
              the deck (in front of the yaw servos) into captive nuts slid into channels in the foot.
  brace       under the deck's front overhang (the neck's seat): a plate on the web's front face (2 screws) and
              the yaw servos' front faces, a flange under the deck clamped by the neck arms' screws, ribs between.
  carrier     board carrier on the deck: 4 posts up to the HAT's holes (the rear two on tabs past the deck's back
              edge), the IMU flat on 2 bosses under the HAT; held by 4 of the yaw servos' top screws, lengthened through it.
  cradle      battery sleeve on the back wall: front plate, floor, side walls, open at the back (the pack
              slides in from behind, under the HAT's overhang); a velcro strap through slots at the front
              of the side walls, round the pack's back. 4 bolts through the plate and the wall into nuts
              in the far-end blocks (heads outside the side walls), 2 self-tappers into the web.
  battery     4S1P 18650 pack, cells standing in 2 x 2, in the cradle.
  body        outer envelope of the body shell to come (envelope_body, FCStd only): a rounded box over the whole
              trunk, the hip-yaw servos, the neck arms and the boards, closed over the pack's back (its
              bottom hangs out under it: swap it with a half off), bottom level with the yaw servos' bottoms; an opening in the top
              for the neck link over its tilt (NECK_TILT), between the arms.

World frame: x forward, y left, z up, mm. Fasteners: M2.5 self-tapping screws for plastics. The
RX-28's 2.5 mm case holes only pierce its 4 mm face plates (blind into the side grooves), so
every yaw-servo screw passes a face plate into a spine rail or block: from below (horn side),
or from the deck top through the deck, the idler face plate and the open connector band.
"""
import json
import math
import sys
from pathlib import Path

import FreeCAD as App
import Part

REPO = Path(__file__).resolve().parent.parent if "__file__" in dir() else Path.home() / "code" / "xl-duck"
sys.path.insert(0, str(REPO / "cad"))
import rx_parts as rp  # noqa: E402

V = App.Vector

# --- parameters (mm) ------------------------------------------------------------------------------
WALL = 2.4               # minimum printed wall (6 perimeters at 0.4 mm)
CLEAR = 0.3              # fit clearance to servos / boards
DECK_T = 3.0             # deck thickness (on the yaw servos' idler rims); pan heads sit on top, no counterbores
BACK_T = 3.0             # back wall
# no outer rails: they sat right under the outer side connectors (plug + finger access); the servo
# is held by the inner rail, the far-end block and the deck instead
OUTER_RAILS = False
RAIL_OUT = 1.5           # deck / back wall overhang past the case sides (and outer rails' reach, if fitted): the deck
                         # just reaches the neck arms' outboard screw bosses; the body shell's width follows it
WEB_CH = (7.0, 4.5)      # RS-485 cable channel through the centre web: width (y), height (z)
RAIL_Z_CLEAR = 0.5       # extra room in z for the inner rails in the yaw servos' grooves (the fit was too tight)
ENGAGE = 6.0             # screw thread engagement in a printed part (>= 2.4 x d)
# battery: 4S1P 18650 Li-ion pack, cells standing in 2 x 2 (e.g. Molicel P28A, 18.4 x 65.2 mm, 46 g), in two cell
# holders, nickel strips soldered over them, the balance lead out of the top
CELL_L = 65.2                        # 18650 length (the pockets: 18.7 for 18.4 cells)
# cell holders: two identical end plates (2 x 2 pockets), one on each end of the pack: they hold the cells while
# the strips are soldered on and stay in the pack. Floor windows bare each cell's terminal; strips over the floor
HOLDER = dict(hole=18.7, web=0.8, wall=1.2, floor=1.6, depth=7.0, window=11.0, strip=1.0)  # strip: nickel + solder
H_PITCH = HOLDER["hole"] + HOLDER["web"]
H_SIDE = H_PITCH + HOLDER["hole"] + 2 * HOLDER["wall"]
BATT = (H_SIDE, H_SIDE, CELL_L + 2 * (HOLDER["floor"] + HOLDER["strip"]))   # x, y, z: the pack with its holders
CRADLE_T, CRADLE_FLOOR = 3.0, 2.4     # cradle: front plate (between the back wall and the pack), floor
CRADLE_WALL, CRADLE_TOP = 2.4, 8.0     # side walls; they stop this far under the pack's top (grip)
STRAP = dict(w=20.0, slot=3.0)         # velcro strap: width, slot depth (x)
CRADLE_BOLTS = [(26.0, 179.5), (26.0, 187.0)]   # (|y|, z): through the plate + wall into nuts in the far-end blocks
# (low: the body shell's rear screw blocks on the cradle walls are above their drivers' path, which runs back along -x)
CRADLE_WEB = [181.0, 199.0]            # z of the self-tappers into the web (y 0; clear of the RS-485 channel)
BATT_GAP, BATT_DROP = CRADLE_T + 0.3, 25.0   # pack: gap to the back wall; its bottom below the yaw servos' bottom faces
# Waveshare Bus Servo Driver HAT (A) (SKU 27577): 57.0 x 65.0 PCB (1.6), 4x 3 mm holes on 49 x 58;
# 40-pin socket on the underside at hx 49.3..55.9. Envelopes from Waveshare's 2D drawing and STEP
# (HAT frame: hx, hy from the PCB corner, height above / below the PCB).
HAT = dict(w=57.0, l=65.0, t=1.6, holes=[(4.0, 3.5), (4.0, 61.5), (53.0, 3.5), (53.0, 61.5)])
HAT_TOP = [  # (hx0, hx1, hy0, hy1, height)
    (-0.6, 13.4, 18.9, 28.3, 11.0),  # DC jack (unused)
    (-0.6, 9.9, 30.3, 41.0, 14.4),   # 2x screw terminals (unused)
    (0.4, 5.3, 41.6, 54.1, 5.9),     # RS-485 4-pin wafer (top entry)
    (6.9, 19.2, 54.7, 64.7, 5.9),    # 2x TTL 3-pin wafers (top entry)
    (8.0, 32.0, 40.0, 54.0, 12.0),   # 2x power inductors
    (31.0, 52.0, 43.0, 64.0, 3.5),   # ESP32-WROOM
    (28.0, 48.0, -1.0, 7.0, 3.5),    # 2x USB-C (toward -hy)
]
HAT_BOTTOM = [(11.2, 20.8, 10.6, 14.7, 2.0),    # power lead solder joints (XT60 pads)
              (49.3, 55.9, 6.8, 58.1, 5.1)]     # 40-pin socket
# HAT (no Pi: its own ESP32 drives the bus): flat over the deck behind the neck servo, components up, on 4 posts of the
# board carrier. Its big ports (DC jack, terminals, bus wafers: its hx = 0 edge) face rearward, so its 40-pin socket
# (hx 49-56, unused) is at the front. It runs back over the battery, its rear holes just behind the deck's back edge.
# The IMU sits under its front, where the Pi was.
HAT_FRONT = 7.0                         # HAT's front edge: 1 mm behind the neck servo's back face
HAT_LIFT = 15.8                         # HAT PCB bottom over the deck (the height it had on a Pi: room for the IMU under it)
CARRIER_T = 2.5
CARRIER_HW = 34.0                       # carrier half width (HAT holes at +-29)
CARRIER_SCREWS = [(4.5, 10.0), (-35.8, 16.5)]   # (x, |y|) of the yaw top screws that go through the carrier too
# body shell envelope: over the hip-yaw servos, the deck, the neck arms and the boards; the pack's bottom hangs below
BODY_R, BODY_R_TOP, BODY_R_BOT = 26.0, 24.0, 3.0   # rounding: vertical edges (> the top edges: a corner tighter than the
# top round left zero-length edges where the flat top meets it); top edges (soft, as MicroDuck's); bottom
# edges (small: the inside wall runs straight down to the open bottom, so the halves slide in past the yaw servos)
BATT_BACK_CLEAR = 3.0     # the seam band on the body's back wall -> the pack's back face (the strap round it)
BODY_LUG_X = (-30.0, 0.0)   # deck side-edge lugs each body half screws to (sideways through its wall)
BODY_LUG_H = 10.0           # lug height over the deck
BODY_REAR_X = -66.0         # boss on each cradle side wall, under the half's tapered wall (rear screw; ahead of the rear corner round)
BODY_BOLTS = [(None, 225.0)]   # (x, z) of the long screw that joins the halves along y at the rear top (x None: against
                           # the rear wall's inside, over the battery); 1 more at the front, under the deck
BODY_FRONT_BOSS = dict(x0=30.0, hw=12.0, h=8.0, y=7.0)   # boss on the deck's front edge between the neck arms (under
                           # the neck's forward sweep): each half screws into it through its front wall, at +-y
BOLT_BOSS_R = 4.5         # each half's boss round the screw (wall -> centre line)
LONG_SCREW = dict(length=24.0, engage=8.0, pilot_r=0.95)   # the halves' screws: 24 mm long, 2.4 mm thread; this much
                          # into the left boss past the centre line; head deep in the right boss (a tunnel to it)
BODY_CLEAR, BODY_T = 2.0, 2.0       # clearance inside; wall
SEAM_BAND, SEAM_BAND_W = 3.0, 4.0   # rear/top seam: the wall thickened inward by this, this far each side of the seam
SEAM_GROOVE = (1.4, 3.6, 2.5)       # its groove (both halves): from / to (in from the outside), depth into each half
SEAM_KEY_CLEAR = 0.2                # the loose key in the grooves (printed flat; the halves print seam down, so neither
SEAM_FOOT = (0.4, 0.5)              # can carry a tongue); groove mouth widened this much per side, this deep (elephant's foot)
BODY_EXTRA_HW = 0.0       # extra half width past the clearance
BODY_BOTTOM_UP = 10.0     # bottom over the yaw servos' raised bottom centres (their lower ends show below)
BODY_OVER_BOARDS = 5.0    # top surface over the boards' tallest part (the HAT's terminal block); the neck arms come up through it
NECK_SLOT_CLEAR = 1.5     # the neck opening: round the neck link (neck servo + head-pitch servo) over its tilt
NECK_TILT = (-60.0, 60.0)  # neck pitch the opening allows, deg (- = back: the top of the neck toward -x)
# GY-521 (MPU-6050): 21.2 x 16.4 mm, 2x 3.1 mm holes 15.5 apart along the long edge opposite the 8-pin header
# (clones vary: measure yours). Flat on the carrier under the HAT, long edges along x, the holes' edge inboard,
# the header on the outboard edge: a right-angle header (or wires straight in), pins out along +y; holes (x, y from centre)
IMU = dict(l=21.2, w=16.4, t=1.6, holes=[(-15.5 / 2, -(16.4 / 2 - 2.5)), (15.5 / 2, -(16.4 / 2 - 2.5))], top=2.5, standoff=3.0,
           plug=10.5)   # top: the right-angle header's body; plug: its pins + soldered wires out past the edge (a Dupont
                        # housing, ~16, would hit the deck's body lug)
IMU_XY = (-11.0, 16.0)  # board centre: behind the HAT's 40-pin socket, clear of its posts; bosses clear of the plug window
BRACE_T, BRACE_PT, BRACE_RIB = 3.0, 2.8, 2.4   # deck brace: flange under the deck, plate on the web (2.8: clear of the
                                               # x 18 arm screws' drivers), ribs
BRACE_RIBS_Y = (9.0, 32.0)    # |y| of the ribs: clear of the web screws' (y 0) and the arm screws' (y 25, 39) drivers
BRACE_SCREW_Z = (-5.0, 5.0)   # the 2 screws into the web front (the old IMU carrier's holes), z from the servos' mid height
# neck arms: pads big round the horn screws (where the stress concentrates), the output boss only in a recess
NECK_PAD_T, NECK_PAD_R = 6.0, 16.0
NECK_BOSS = [(5.3, 1.5 + 0.3),         # recesses (r, depth) in both pads: the output boss (r 5, 1.5 proud)
             (4.5, 3.0 + 0.3)]          # and the hub (r 4.25, 3 proud) (measured on the model)
NECK_THRU_R = 4.5                       # through the rest of the pad: 9 mm
ARM_FOOT_T = 5.5                        # foot: 1.5 under the captive nut, its pocket (2.3), 1.7 over it
ARM_NUT_Z = 1.5                         # nut pocket's bottom above the foot's underside
# (x, |y|, nut channel direction) on each foot: two under the arm's plate (channels out the foot's ends, along x),
# one outboard (channel out its outer edge); heads under the deck (in front of the yaw servos)
ARM_SCREWS = [(18.0, 25.0, (-1, 0)), (34.0, 25.0, (1, 0)), (26.0, 39.0, (0, 1))]
ARM_CHAMFER = 8.0                       # 45 deg chamfer: the plate's outer face onto the foot
EAR_FLOOR, EAR_IN = 33.0, (-8.75, -30.75)   # RX-28 far-end recess (measured: build_layout_rx.py)
CONNECTOR_Y = (15.7, 31.3)                  # RX-28 side connectors (local y), both sides,
CONNECTOR_Z = (-30.75, -22.75)              # idler half of the groove
MASS_G = dict(battery=220.0, hat=30.0, imu=3.0, wiring=30.0)

L = json.loads((REPO / "cad" / "robot_layout_rx.json").read_text())


def placement(key):
    s = L["servos"][key]
    w, x, y, z = s["quat_wxyz"]
    return App.Placement(V(*s["pos"]), App.Rotation(x, y, z, w))


def box(x0, x1, y0, y1, z0, z1):
    (x0, x1), (y0, y1), (z0, z1) = sorted((x0, x1)), sorted((y0, y1)), sorted((z0, z1))
    return Part.makeBox(x1 - x0, y1 - y0, z1 - z0, V(x0, y0, z0))


def rbox(x0, x1, y0, y1, z0, z1, r):
    """Box with rounded vertical edges."""
    b = box(x0, x1, y0, y1, z0, z1)
    return b.makeFillet(r, [e for e in b.Edges if abs(e.Vertexes[0].Z - e.Vertexes[1].Z) > 1e-6])


def rbox_yz(x0, x1, y0, y1, z0, z1, r):
    """Box with its corners rounded in the y-z plane (a window or plate standing across x): an exact
    rounded rectangle (lines + arcs), no 2D-offset approximation (it left 0.15 mm stub edges)."""
    (y0, y1), (z0, z1) = sorted((y0, y1)), sorted((z0, z1))
    r = min(r, (y1 - y0) / 2 - 0.01, (z1 - z0) / 2 - 0.01)
    P = lambda y, z: V(x0, y, z)  # noqa: E731
    c = [(y1 - r, z0 + r, -90), (y1 - r, z1 - r, 0), (y0 + r, z1 - r, 90), (y0 + r, z0 + r, 180)]
    edges = []
    for i, (cy, cz, a0) in enumerate(c):
        a = math.radians(a0)
        am = math.radians(a0 + 45)
        a1 = math.radians(a0 + 90)
        arc = Part.Arc(P(cy + r * math.cos(a), cz + r * math.sin(a)), P(cy + r * math.cos(am), cz + r * math.sin(am)),
                       P(cy + r * math.cos(a1), cz + r * math.sin(a1)))
        edges.append(arc.toShape())
        ny, nz, b0 = c[(i + 1) % 4]
        b = math.radians(b0)
        edges.append(Part.makeLine(P(cy + r * math.cos(a1), cz + r * math.sin(a1)), P(ny + r * math.cos(b), nz + r * math.sin(b))))
    return Part.Face(Part.Wire(edges)).extrude(V(x1 - x0, 0, 0))


def rplate_xy(x0, x1, y0, y1, z0, z1, r_front, r_back):
    """Flat plate with exact rounded corners in plan (lines + arcs): r_front at the +x corners,
    r_back at the -x corners."""
    (x0, x1), (y0, y1), (z0, z1) = sorted((x0, x1)), sorted((y0, y1)), sorted((z0, z1))
    P = lambda x, y: V(x, y, z0)  # noqa: E731
    c = [(x1 - r_front, y0 + r_front, r_front, -90), (x1 - r_front, y1 - r_front, r_front, 0),
         (x0 + r_back, y1 - r_back, r_back, 90), (x0 + r_back, y0 + r_back, r_back, 180)]
    edges = []
    for i, (cx, cy, r, a0) in enumerate(c):
        a, am, a1 = (math.radians(a0 + k) for k in (0, 45, 90))
        edges.append(Part.Arc(P(cx + r * math.cos(a), cy + r * math.sin(a)), P(cx + r * math.cos(am), cy + r * math.sin(am)),
                              P(cx + r * math.cos(a1), cy + r * math.sin(a1))).toShape())
        nx, ny, nr, b0 = c[(i + 1) % 4]
        b = math.radians(b0)
        edges.append(Part.makeLine(P(cx + r * math.cos(a1), cy + r * math.sin(a1)), P(nx + nr * math.cos(b), ny + nr * math.sin(b))))
    return Part.Face(Part.Wire(edges)).extrude(V(0, 0, z1 - z0))


def union(shapes):
    u = (shapes[0].multiFuse(shapes[1:]) if len(shapes) > 1 else shapes[0]).removeSplitter()
    biggest = max(s.Volume for s in shapes)
    assert u.Volume >= biggest - 0.5, f"fuse lost material ({u.Volume:.0f} < {biggest:.0f})"
    return u


def pilot(c, d, length):
    return Part.makeCylinder(rp.M25_PILOT, length, c, d)


CSK_R = 2.6              # 90 deg countersink for M2.5 flat heads (head 4.7-5.0 mm)
NUT_AF, NUT_T = 5.0, 2.0                 # M2.5 hex nut: across flats, thickness (pockets +0.3)


def hex_nut_pocket(c, d, af=NUT_AF + 0.3, depth=NUT_T + 0.5):
    """Hex pocket for a captive nut: from c along d (the nut goes in from c's side), flats across af."""
    r = af / math.sqrt(3)
    u = V(0, 1, 0) if abs(d.y) < 0.9 else V(1, 0, 0)        # (same orientation as check_torso_rx's nut)
    w = d.cross(u).normalize()
    u = w.cross(d).normalize()
    hexa = Part.Face(Part.makePolygon([c + u * (r * math.cos(t)) + w * (r * math.sin(t)) for t in (k * math.pi / 3 for k in range(7))]))
    return hexa.extrude(d * depth)


def screw_clear(c, d, length, counterbore=False, countersink=False):
    """Clearance hole from c along d, optionally with a head counterbore or a 90 deg countersink at c."""
    h = Part.makeCylinder(rp.M25_CLEAR, length, c, d)
    if counterbore:
        h = h.fuse(Part.makeCylinder(rp.M25_HEAD_R, rp.M25_HEAD_DEPTH, c, d))
    if countersink:
        h = h.fuse(Part.makeCone(CSK_R, rp.M25_CLEAR, CSK_R - rp.M25_CLEAR, c, d))
        h = h.fuse(Part.makeCylinder(CSK_R, 1.0, c - d * 1.0, d))       # clean edge above the surface
    return h


rx = Part.Shape()
rx.importBrep(str(REPO / "cad" / "vendor" / "RX28_local.brep"))
FACE = rp.face_info(rx)
POLY = L["servo_types"]["RX28"]["check"]["prism"]["poly"]
Z_IDLER = L["servo_types"]["RX28"]["bbox"][0][2]
RX_NEAR, RX_FAR = -L["servo_types"]["RX28"]["bbox"][0][1], L["servo_types"]["RX28"]["bbox"][1][1]
hr, hc = FACE["horn"]
ic, ir = FACE["idler"]
YAW = {s: placement(f"{s}_hip_yaw") for s in ("left", "right")}
IDLER = {s: L["servos"][f"{s}_hip_yaw"].get("idler", True) for s in YAW}   # yaw servos fitted with idler horns?
NECK = placement("neck_pitch")
NJ = L["joints"]["neck_pitch"]["pos"]


def to_world(pl, x, y, z):
    return pl.multVec(V(x, y, z))


def side_sign(pl, inner):
    """Local x sign of the servo's inner (toward the centre line) or outer side."""
    s = 1 if abs(to_world(pl, 1, 0, 0).y) < abs(pl.Base.y) else -1
    return s if inner else -s


_c = [to_world(pl, x, y, z) for pl in YAW.values() for x in (-18, 18) for y in (-RX_NEAR, RX_FAR) for z in (hr, ir)]
X_NEAR, X_FAR = max(p.x for p in _c), min(p.x for p in _c)          # servo near ends (front) / far ends (back)
Z_BOT, Z_TOP = min(p.z for p in _c), max(p.z for p in _c)            # horn-side rims / idler-side rims
Y_OUT = max(abs(p.y) for p in _c)                                    # outer case sides
Y_IN = min(abs(pl.Base.y) for pl in YAW.values()) - rp.PLATE_HW      # inner face-plate edges (half gap)
Y_RAIL = Y_OUT + RAIL_OUT                                            # outer rails' outer faces
WEB_HW = Y_IN - CLEAR - 0.2               # centre web half width (0.2 inside the keepout: no sliver faces)
EPS = 0.1                                 # keep printed faces off the keepout surfaces (coincident faces -> slivers)
DECK_Z = Z_TOP + DECK_T
X_WALL = X_FAR - CLEAR                    # back wall front face
X_BACK = X_WALL - BACK_T                  # back wall back face
BATT_X1 = X_BACK - BATT_GAP                         # battery: wall side
BATT_X0 = BATT_X1 - BATT[0]
BATT_Z0 = Z_BOT - BATT_DROP                         # battery bottom
WALL_Z0 = Z_BOT + 1.0                               # back wall bottom
DECK_X1 = NJ[0] + 14.0                             # deck front edge: under the neck mount's flange
DECK_R_FRONT = 16.0                                # deck front corners (inside the body shell's round front corners)


# HAT flat, components up: hx along +x from its rear edge (the big ports, hx = 0), hy along -y (centred), hz up from
# the PCB top
HAT_REAR = HAT_FRONT - HAT["w"]
HAT_TOP_Z = DECK_Z + HAT_LIFT + HAT["t"]


def hat_xyz(hx, hy, hz=0.0):
    """HAT frame (hx, hy from its PCB corner, hz up from the PCB top) -> world (flat over the deck)."""
    return V(HAT_REAR + hx, HAT["l"] / 2 - hy, HAT_TOP_Z + hz)


def hat_box(hx0, hx1, hy0, hy1, hz0, hz1):
    a, b = hat_xyz(hx0, hy0, hz0), hat_xyz(hx1, hy1, hz1)
    return box(a.x, b.x, a.y, b.y, a.z, b.z)


def in_connector(y, x):
    return CONNECTOR_Y[0] - 2 < y < CONNECTOR_Y[1] + 2 and abs(x) > 12


# ==================================================================================================
# spine
# ==================================================================================================
def build_spine():
    body, cuts = [], []
    for pl in YAW.values():
        si, so = side_sign(pl, True), side_sign(pl, False)
        zr = (CONNECTOR_Z[1] + CLEAR + EPS + RAIL_Z_CLEAR, rp.PLATE_Z[0][0] - CLEAR - EPS - RAIL_Z_CLEAR)   # horn half of the groove
        # inner rail (into the centre web) and outer rail (proud of the case side)
        x0, x1 = sorted((si * (rp.BODY_HW + CLEAR + EPS), si * (abs(pl.Base.y) + 1.0)))
        body.append(rp.local_box(pl, x0, x1, -RX_NEAR, RX_FAR + CLEAR, *zr))
        if OUTER_RAILS:
            x0, x1 = sorted((so * (rp.BODY_HW + CLEAR + EPS), so * (rp.PLATE_HW + RAIL_OUT)))
            body.append(rp.local_box(pl, x0, x1, -RX_NEAR, RX_FAR + CLEAR + BACK_T - 0.5, *zr))
        # lightening: between the screw bosses (local y -4.5, 12.5) the rails drop to a 3 mm strip
        # on the horn-side face plate
        # (outer rails keep full height behind the 12.5 boss: they carry the swing leg into the back
        # wall; FEM LC2 peaked there when they were lightened too)
        for y0, y1, sides in ((0.5, 7.5, (si, so) if OUTER_RAILS else (si,)),):
            for sx in sides:
                x0, x1 = sorted((sx * (rp.BODY_HW + CLEAR + EPS - 0.5), sx * (rp.PLATE_HW + RAIL_OUT + 0.5)))
                cuts.append(rp.local_box(pl, x0, x1, y0, y1, zr[0] - 0.5, zr[1] - 3.0))
        # far-end recess between the ears; inboard it runs on into the centre web (no slit between them)
        bx0, bx1 = sorted((so * 17.5, si * (abs(pl.Base.y) - WEB_HW + 0.5)))
        body.append(rp.local_box(pl, bx0, bx1, EAR_FLOOR + CLEAR + EPS, RX_FAR + CLEAR + 0.5,
                                 EAR_IN[1] + CLEAR + EPS, EAR_IN[0] - CLEAR - EPS))
        # inner connector: plug room toward the centre, open to the top of the web so the plug goes
        # in from above once the servo is in (through a deck window, which the cable leaves by)
        c0, c1 = sorted((si * 12.0, si * (abs(pl.Base.y) + 1.0)))
        cuts.append(rp.local_box(pl, c0, c1, CONNECTOR_Y[0] - 1.0, CONNECTOR_Y[1] + 1.0,
                                 ir - 10.0, CONNECTOR_Z[1] + 1.0))
        # and no wall under that pocket beside the connector (web side + rail, down to the bottom), nor rail from there
        # back to the far-end block (nothing screws into it there)
        sy = 1 if pl.Base.y > 0 else -1
        z_floor = to_world(pl, 0, 0, CONNECTOR_Z[1] + 1.0).z
        x_blk = -(EAR_FLOOR + CLEAR + EPS)                         # the far-end block's front face
        y_rail = sy * (abs(pl.Base.y) - rp.BODY_HW + 1.0)
        rail_top = max(to_world(pl, 0, 0, z).z for z in zr)
        cuts.append(box(-(CONNECTOR_Y[1] + 1.0), -(CONNECTOR_Y[0] - 1.0), sy * (WEB_HW - WALL), y_rail, Z_BOT - 1.0,
                        z_floor + 0.5))                            # (into the empty pocket: no near-coincident step)
        cuts.append(box(x_blk, -(CONNECTOR_Y[1] + 1.0) + 0.5, sy * WEB_HW, y_rail, Z_BOT - 1.0, rail_top + 0.5))   # rail only
    # centre web between the inner face plates, rim to rim
    body.append(box(X_NEAR + CLEAR + EPS, X_WALL + 0.5, -WEB_HW, WEB_HW, Z_BOT, Z_TOP))
    # back wall (carries the outer rails, if fitted)
    body.append(box(X_WALL + 0.5, X_BACK, -Y_RAIL, Y_RAIL, WALL_Z0, Z_TOP))
    # lightening: the web is a spacer: hollow it from below, behind its screw bosses at the front (IMU)
    zc = to_world(YAW["left"], 0, 0, sum(CONNECTOR_Z) / 2).z
    # (ends where the inner connector pockets end: no near-coincident step)
    # (stops at the connector band: under the inner connector pockets the web is a solid centre bar, the spine's only
    # link between its front and its back wall once the walls beside the pockets are gone)
    cuts.append(box(X_NEAR - ENGAGE - 2.0, -(CONNECTOR_Y[0] - 1.0) + 2.0, -(WEB_HW - WALL), WEB_HW - WALL, Z_BOT - 1, zc - WEB_CH[1] / 2 - WALL))
    spine = union(body)
    for s, pl in YAW.items():   # the real case: the rails and blocks reach into its grooves and recess
        spine = spine.cut(rp.case_keepout(pl, FACE, POLY, Z_IDLER, idler=IDLER[s]))
    return spine.cut(union(cuts))


# ==================================================================================================
# deck
# ==================================================================================================
def build_deck():
    body, cuts = [], []
    body.append(rplate_xy(DECK_X1, X_BACK, -Y_RAIL, Y_RAIL, Z_TOP, DECK_Z, DECK_R_FRONT, 8.0))
    for s, pl in YAW.items():   # windows over the raised centres (and the idler discs, if fitted)
        isl = Part.Face(Part.makePolygon([V(x, y, ir + 1) for x, y in FACE["island"] + FACE["island"][:1]]))
        cuts.append(rp._placed(isl.makeOffset2D(0.8, join=2).extrude(V(0, 0, -DECK_T - 2)), pl))
        if IDLER[s]:
            cuts.append(rp._placed(Part.makeCylinder(rp.DISC_R + 0.75, 20, V(0, 0, Z_IDLER - 15)), pl))
    # window over the gap between the yaw servos at their inner connectors (plug access from above)
    cuts.append(rbox(-(CONNECTOR_Y[1] + 1.0), -(CONNECTOR_Y[0] - 1.0), -Y_IN, Y_IN, Z_TOP - 1, DECK_Z + 1, 2.0))
    return union(body).cut(union(cuts))


# ==================================================================================================
# neck arms (one per side, each bolts on the deck)
# ==================================================================================================
def build_neck_arm(horn_z, sgn):
    """Arm on the neck RX-28's horn (horn_z 0, sgn +1) or idler (Z_IDLER, -1) disc: a round pad (4 of the
    horn's 8x M2 on 16 mm, the first at 12 o'clock, counterbored outside; the boss and hub in recesses), a
    plate down to a foot on the deck (3 captive nuts, each in a channel open to the foot's edge), a big
    chamfer from the plate's outer face onto the foot. Returns (solid, its side's y sign)."""
    pad_y = to_world(NECK, 0, 0, horn_z + sgn * CLEAR).y
    out = 1 if to_world(NECK, 0, 0, horn_z + sgn * (CLEAR + 1)).y > pad_y else -1
    z0 = DECK_Z + ARM_FOOT_T
    body, cuts = [], []
    pts = [(NJ[0] + NECK_PAD_R * math.cos(a), NJ[2] + NECK_PAD_R * math.sin(a)) for a in (k * math.pi / 16 for k in range(32))] + \
          [(NJ[0] - 14.0, z0 - 0.5), (NJ[0] + 13.0, z0 - 0.5)]
    plate, _ = rp.rounded_plate_xz(pts, pad_y, out * NECK_PAD_T, 0.0, 4.0)
    body.append(plate)
    # foot: the plate's footprint + the outboard screw's boss (nothing inboard, under the servo)
    y_o = pad_y + out * NECK_PAD_T                                # the plate's outer face
    x0, x1 = NJ[0] - 14.0, NJ[0] + 13.0
    fp = [(x + 5.5 * math.cos(a), out * y + 5.5 * math.sin(a)) for x, y, _ in ARM_SCREWS if y > 30
          for a in (k * math.pi / 8 for k in range(16))] + [(x0, pad_y), (x1, pad_y), (x0, y_o), (x1, y_o)]
    hull = rp._hull(fp)
    foot = Part.Face(Part.makePolygon([V(x, y, DECK_Z) for x, y in hull + hull[:1]]))
    foot = foot.makeOffset2D(2.0, join=0).makeOffset2D(-2.0, join=0)
    body.append(foot.extrude(V(0, 0, ARM_FOOT_T)))
    # chamfer from the plate's outer face onto the foot, clipped to the foot's outline (no overhang)
    c = ARM_CHAMFER
    tri = Part.Face(Part.makePolygon([V(x0 - 5, y_o - out * 0.3, z0 - 0.3), V(x0 - 5, y_o + out * c, z0 - 0.3),
                                      V(x0 - 5, y_o - out * 0.3, z0 + c), V(x0 - 5, y_o - out * 0.3, z0 - 0.3)]))
    body.append(tri.extrude(V(x1 - x0 + 10, 0, 0)).common(foot.extrude(V(0, 0, 40))).common(box(x0, x1, -80, 80, 0, 400)))
    # pad holes: the boss recess, a small hole through, 8x M2 counterbored on the outer face
    z_out = horn_z + sgn * (CLEAR + NECK_PAD_T)                   # pad's outer face, local z
    h = union([Part.makeCylinder(br, bd + 0.01, V(0, 0, horn_z - 0.01 if sgn > 0 else horn_z - bd)) for br, bd in NECK_BOSS])
    h = h.fuse(Part.makeCylinder(NECK_THRU_R, 30, V(0, 0, horn_z - 15)))
    r = rp.pcd("horn" if sgn > 0 else "idler") / 2
    top = max(range(8), key=lambda k: to_world(NECK, r * math.cos(math.radians(45 * k)), r * math.sin(math.radians(45 * k)), horn_z).z)
    for k in range(top, top + 8, 2):                             # 4 of the 8: the top one (12 o'clock) and every other
        a = math.radians(45 * k)
        x, y = r * math.cos(a), r * math.sin(a)
        h = h.fuse(Part.makeCylinder(rp.M2_CLEAR, 30, V(x, y, horn_z - 15)))
        cb0 = z_out - sgn * rp.M2_HEAD_DEPTH
        h = h.fuse(Part.makeCylinder(rp.M2_HEAD_R, 15, V(x, y, min(cb0, cb0 + sgn * 15))))
    cuts.append(rp._placed(h, NECK))
    for x, y, (dx, dy) in ARM_SCREWS:    # captive nuts: pocket + channel out to the foot's edge; screw hole
        c = V(x, out * y, DECK_Z + ARM_NUT_Z)
        cuts.append(hex_nut_pocket(c, V(0, 0, 1)))
        hw = (NUT_AF + 0.3) / 2 if dy else (NUT_AF + 0.3) / math.sqrt(3)   # the pocket's half width across the channel
        cuts.append(box(x - hw if dy else x, x + hw if dy else x + dx * 20.0, out * (y - hw) if dx else out * y,
                        out * (y + hw) if dx else out * (y + 20.0), c.z, c.z + NUT_T + 0.5))
        cuts.append(Part.makeCylinder(rp.M25_CLEAR, ARM_NUT_Z + NUT_T + 0.5 + 1.5, V(x, out * y, DECK_Z - 0.01)))
    return union(body).cut(union(cuts)), out


# ==================================================================================================
# deck brace: the deck's front overhang (x > the yaw servos' fronts) carries the neck and flexed on its own (the
# head bobbed). A plate on the web's front face and the yaw servos' fronts, a flange under the overhang (clamped
# by the neck arms' screws, through it and the deck into their nuts), ribs from the plate's bottom to the flange's
# front. Slides in under the deck from the front after the yaw servos (nothing proud of the web blocks them).
# ==================================================================================================
BRACE_X0 = X_NEAR + CLEAR + EPS                      # plate's back face (on the web / servo fronts)
BRACE_ZC = (Z_BOT + Z_TOP) / 2
BRACE_X1 = DECK_X1 - 2.0                             # flange front (behind the body's front seam screw boss)
BRACE_HW = max(BRACE_RIBS_Y) + BRACE_RIB / 2         # half width: plate and flange end at the outer ribs' outer faces


def build_brace():
    xp = BRACE_X0 + BRACE_PT
    zf = Z_TOP - BRACE_T                              # flange underside
    z0 = BRACE_ZC + min(BRACE_SCREW_Z) - 4.0           # plate bottom: round the lower screw
    body = [box(BRACE_X0, xp, -BRACE_HW, BRACE_HW, z0, Z_TOP), box(BRACE_X0, BRACE_X1, -BRACE_HW, BRACE_HW, zf, Z_TOP)]
    # ribs: their diagonal runs from the plate's bottom front edge to the flange's bottom front edge, so the part
    # has one flat face across them all: it prints on that (the plate and the flange rise from the bed at ~45 deg)
    prof = [(xp - 0.5, z0), (xp, z0), (BRACE_X1, zf), (BRACE_X1, zf + 0.5), (xp - 0.5, zf + 0.5)]
    for y in BRACE_RIBS_Y:
        for sy in (-1, 1):
            f = Part.Face(Part.makePolygon([V(x, sy * y - BRACE_RIB / 2, z) for x, z in prof + prof[:1]]))
            body.append(f.extrude(V(0, BRACE_RIB, 0)))
    return union(body)


# ==================================================================================================
# board carrier (on the deck, under the HAT and the IMU)
# ==================================================================================================
def hat_holes():
    return [(hat_xyz(hx, hy).x, hat_xyz(hx, hy).y) for hx, hy in HAT["holes"]]


def build_carrier():
    z0, z1 = DECK_Z, DECK_Z + CARRIER_T
    x_front = max(max(x for x, _ in hat_holes()) + 4.0, max(x for x, _ in CARRIER_SCREWS) + 5.0)
    body = [rplate_xy(x_front, X_BACK, -CARRIER_HW, CARRIER_HW, z0, z1, 6.0, 4.0)]
    cuts = [rbox(-(CONNECTOR_Y[1] + 1.0), -(CONNECTOR_Y[0] - 1.0), -Y_IN, Y_IN, z0 - 1, z1 + 1, 2.0)]   # over the deck's window
    for s, pl in YAW.items():                                     # recess over the yaw servos' idler-side output bosses
        if not IDLER[s]:
            cuts.append(rp._placed(rp.idler_boss(ic, 0.5), pl))
    hat_bot = HAT_TOP_Z - HAT["t"]
    for x, y in hat_holes():                                      # HAT posts (the rear two on tabs past the deck's back edge)
        rear = x < X_BACK
        if rear:
            body.append(box(x - 4.0, X_BACK + 6.0, y - math.copysign(4.0, y), math.copysign(CARRIER_HW, y), z0, z1))   # (over the plate's corner: no slivers)
        body.append(Part.makeCylinder(3.2 if rear else 2.75, hat_bot - z1 + 0.5, V(x, y, z1 - 0.5)))   # (front: by its 40-pin socket)
        cuts.append(pilot(V(x, y, hat_bot + 0.01), V(0, 0, -1), ENGAGE + 1.0))
    for dx, dy in IMU["holes"]:                                   # IMU bosses
        body.append(Part.makeCylinder(2.6, IMU["standoff"] + 0.5, V(IMU_XY[0] + dx, IMU_XY[1] + dy, z1 - 0.5)))
    return union(body).cut(union(cuts))


# ==================================================================================================
# cell holders (part of the pack)
# ==================================================================================================
def build_cell_holder(top):
    """2 x 2 pockets for the cells' ends, a floor with a window per cell; `top`: the pack's top one (mirrored)."""
    h = HOLDER["floor"] + HOLDER["depth"]
    xc = (BATT_X0 + BATT_X1) / 2
    z0 = BATT_Z0 + BATT[2] - HOLDER["strip"] - h if top else BATT_Z0 + HOLDER["strip"]
    r = HOLDER["hole"] / 2 + HOLDER["wall"]                       # corners concentric with the pockets
    plate = rbox(xc - H_SIDE / 2, xc + H_SIDE / 2, -H_SIDE / 2, H_SIDE / 2, z0, z0 + h, r)
    cuts = []
    for dx in (-H_PITCH / 2, H_PITCH / 2):
        for dy in (-H_PITCH / 2, H_PITCH / 2):
            p = V(xc + dx, dy, 0)
            cuts.append(Part.makeCylinder(HOLDER["hole"] / 2, HOLDER["depth"] + 1.0,
                                          p + V(0, 0, z0 - 1.0 if top else z0 + HOLDER["floor"])))
            cuts.append(Part.makeCylinder(HOLDER["window"] / 2, h + 2.0, p + V(0, 0, z0 - 1.0)))
    return plate.cut(union(cuts))


# ==================================================================================================
# battery cradle (on the back wall)
# ==================================================================================================
def build_cradle():
    x_p = X_BACK - CRADLE_T                                       # front plate's back face
    hy = BATT[1] / 2 + CLEAR                                      # side walls' inner faces
    x_r = BATT_X0 - CLEAR                                         # rear end (open)
    z_f = BATT_Z0 - CRADLE_FLOOR
    bw = max(y for y, _ in CRADLE_BOLTS) + 4.5                    # plate half width (bolt bosses)
    body = [rbox_yz(x_p, X_BACK, -bw, bw, z_f, Z_TOP, 3.0),
            box(x_p + 0.5, x_r, -(hy + CRADLE_WALL), hy + CRADLE_WALL, z_f, BATT_Z0)]
    for sy in (-1, 1):
        body.append(box(x_p + 0.5, x_r, sy * hy, sy * (hy + CRADLE_WALL), z_f, BATT_Z0 + BATT[2] - CRADLE_TOP))
    zc = BATT_Z0 + BATT[2] / 2
    cuts = [box(x_p - 2.0, x_p - 2.0 - STRAP["slot"], -(hy + CRADLE_WALL + 1), hy + CRADLE_WALL + 1,
                zc - STRAP["w"] / 2 - 1.0, zc + STRAP["w"] / 2 + 1.0)]                 # strap slots, both side walls
    # lightening: a window in the floor (the side walls stay solid: they carry the body shell's rear screw blocks)
    cuts.append(rbox(x_p - 6.0, x_r + 6.0, -(hy - 6.0), hy - 6.0, z_f - 1, BATT_Z0 + 1, 3.0))
    return union(body).cut(union(cuts))


# ==================================================================================================
# fasteners
# ==================================================================================================
def screws():
    """Holes per part, and the screw list: (name, head point, direction, length, joins)."""
    holes = {"torso_spine": [], "torso_deck": [], "torso_neck_arm_left": [], "torso_neck_arm_right": [], "torso_deck_brace": [],
             "torso_carrier": [], "torso_cradle": []}
    bom = []
    for s, pl in YAW.items():
        for x, y in rp.CASE_HOLES:
            if in_connector(y, x):
                continue                     # the connector sits right behind this hole
            if not OUTER_RAILS and abs(x) > 12 and x * side_sign(pl, True) < 0:
                continue                     # outer side holes: nothing to thread into
            ear = y > 35
            what = "ear" if ear else "side"
            # top face plate: from the deck top, through the deck (clearance) and the face plate,
            # across the open connector band (side holes) into the rail / block (pilot)
            head = to_world(pl, x, y, ir - DECK_T)
            d = to_world(pl, x, y, ir).sub(head).normalize()
            z_in = rp.PLATE_Z[1][1] + CLEAR if ear else CONNECTOR_Z[1] + CLEAR + RAIL_Z_CLEAR   # where the printed part starts
            via_carrier = any(abs(head.x - cx) < 0.6 and abs(abs(head.y) - cy) < 0.6 for cx, cy in CARRIER_SCREWS)
            holes["torso_deck"].append(screw_clear(head, d, DECK_T + 0.5, countersink=not via_carrier))
            holes["torso_spine"].append(pilot(to_world(pl, x, y, z_in - 0.5), d, ENGAGE + 1.0))
            ln = DECK_T + (z_in - ir) + ENGAGE
            joins = "deck + yaw servo -> spine"
            if via_carrier:                                         # through the board carrier too
                holes["torso_carrier"].append(screw_clear(head - d * CARRIER_T, d, CARRIER_T + 1.0, countersink=True))
                head, ln, joins = head - d * CARRIER_T, ln + CARRIER_T, "carrier + deck + yaw servo -> spine"
            bom.append((f"{s} yaw top {what} ({x:+.1f},{y:+.1f})", head, d, ln, joins))
            # bottom face plate: from below, face plate -> rail / block (pilot)
            head = to_world(pl, x, y, hr)
            d = to_world(pl, x, y, hr - 1).sub(head).normalize()
            gap = 0.0 if ear else RAIL_Z_CLEAR                       # (the rails stop RAIL_Z_CLEAR short of the face plate)
            holes["torso_spine"].append(pilot(to_world(pl, x, y, rp.PLATE_Z[0][0] - 0.5 - gap), d, ENGAGE + 1.0))
            bom.append((f"{s} yaw bottom {what} ({x:+.1f},{y:+.1f})", head, d, 4.0 + gap + ENGAGE, "yaw servo -> spine"))
    down = V(0, 0, -1)
    for x in (X_NEAR - 6.0, -4.0):                               # deck -> web
        head = V(x, 0, DECK_Z)
        holes["torso_deck"].append(screw_clear(head, down, DECK_T + 0.5, countersink=True))
        holes["torso_spine"].append(pilot(V(x, 0, Z_TOP + 0.5), down, ENGAGE + 1.0))
        bom.append((f"deck -> web x={x:.0f}", head, down, DECK_T + ENGAGE, "deck -> spine"))
    for (x, y), (hx, hy) in zip(hat_holes(), HAT["holes"]):        # HAT -> carrier posts (one only a rest: its
        if any(a - 2.5 < hx < b + 2.5 and c - 2.5 < hy < d + 2.5 for a, b, c, d, _ in HAT_TOP):   # driver path is
            continue                                                                                # on the ESP32)
        head = V(x, y, HAT_TOP_Z)
        bom.append((f"HAT -> carrier post ({x:+.0f}, {y:+.0f})", head, down, HAT["t"] + ENGAGE, "hat -> carrier"))
    z_b = DECK_Z + CARRIER_T + IMU["standoff"]                      # IMU board's underside (boss tips)
    for dx, dy in IMU["holes"]:                                    # GY-521 -> carrier bosses
        x, y = IMU_XY[0] + dx, IMU_XY[1] + dy
        ln = 8.0                                                   # M2.5 x 8: through the boss and the carrier, into the deck
        holes["torso_carrier"].append(pilot(V(x, y, z_b + 0.01), down, ln - IMU["t"] + 0.5))
        holes["torso_deck"].append(pilot(V(x, y, DECK_Z + 0.01), down, ln - IMU["t"] + 0.5 - IMU["standoff"] - CARRIER_T))
        bom.append((f"GY-521 -> carrier ({x:+.0f}, {y:+.0f})", V(x, y, z_b + IMU["t"]), down, ln, "imu -> carrier"))
    fwd = V(1, 0, 0)
    x_p = X_BACK - CRADLE_T
    x_nut = X_WALL + 1.5                                           # captive nuts' wall-side face, in the far-end blocks
    x_front = X_FAR + (RX_FAR - EAR_FLOOR) + 1.0                   # 1 mm past the block's front face (the servo's recess floor)
    for y, z in [(sy * y, z) for y, z in CRADLE_BOLTS for sy in (-1, 1)]:
        # cradle -> far-end block: bolt through the plate and the wall into a nut in a hex channel that runs to the
        # block's front face (nut in before the servo slides in; the servo closes it)
        head = V(x_p, y, z)
        holes["torso_cradle"].append(screw_clear(head - fwd * 0.5, fwd, CRADLE_T + 1.0))
        holes["torso_spine"].append(screw_clear(V(X_BACK - 0.5, y, z), fwd, x_nut - X_BACK + 1.0))
        holes["torso_spine"].append(hex_nut_pocket(V(x_nut - 0.3, y, z), fwd, depth=x_front - (x_nut - 0.3)))
        bom.append((f"cradle -> block, nut y={y:+.0f} z={z:.0f}", head, fwd, (x_nut - x_p) + NUT_T + 1.0, "cradle -> spine, nut"))
    for z in CRADLE_WEB:                                           # cradle -> web (self-tapping, countersunk: the pack covers them)
        head = V(x_p, 0, z)
        holes["torso_cradle"].append(screw_clear(head - fwd * 0.01, fwd, CRADLE_T + 0.5, countersink=True))
        holes["torso_spine"].append(pilot(V(X_BACK - 0.5, 0, z), fwd, ENGAGE + 1.5))
        bom.append((f"cradle -> web z={z:.0f}", head, fwd, CRADLE_T + ENGAGE, "cradle -> spine"))
    up = V(0, 0, 1)
    for side, sy in (("left", 1), ("right", -1)):                  # neck arm feet: up from under the deck into captive nuts
        for x, y, _ in ARM_SCREWS:
            fl = BRACE_T if y < BRACE_HW else 0.0                   # through the brace's flange too (the inner ones)
            head = V(x, sy * y, Z_TOP - fl)                         # pan head under the flange / the deck
            holes["torso_deck"].append(screw_clear(head - up * 0.5, up, fl + DECK_T + 1.0))
            if fl:
                holes["torso_deck_brace"].append(screw_clear(head - up * 0.5, up, fl + 1.0))
            ln = fl + DECK_T + ARM_NUT_Z + 0.3 + NUT_T + 1.0        # through (flange,) deck and the nut (0.3 slack under it), 1 mm out
            bom.append((f"neck arm {side} -> deck, nut x={x:.0f}", head, up, ln, "neck arm -> deck, nut"))
    # (no deck -> back wall screws: the 3 mm wall can't hold a thread; the 4 far-end ear screws pin the deck there)
    back = V(-1, 0, 0)
    for z in (BRACE_ZC + dz for dz in BRACE_SCREW_Z):              # brace -> web front
        head = V(BRACE_X0 + BRACE_PT, 0, z)
        holes["torso_deck_brace"].append(screw_clear(head + V(0.5, 0, 0), back, BRACE_PT + 1.0))
        holes["torso_spine"].append(pilot(V(BRACE_X0 + 0.5, 0, z), back, ENGAGE + 1.0))
        bom.append((f"deck brace -> web z={z:.0f}", head, back, BRACE_PT + ENGAGE, "brace -> spine"))
    return holes, bom


# ==================================================================================================
# electronics envelopes (clearance checks, visuals, masses; not printed)
# ==================================================================================================
def electronics():
    e = {}
    hz = HOLDER["strip"] + HOLDER["floor"] + HOLDER["depth"]     # (the cells between the holders)
    e["battery"] = box(BATT_X0, BATT_X1, -BATT[1] / 2, BATT[1] / 2, BATT_Z0 + hz, BATT_Z0 + BATT[2] - hz)
    h = [hat_box(0, HAT["w"], 0, HAT["l"], -HAT["t"], 0)]
    for hx0, hx1, hy0, hy1, ht in HAT_TOP:
        h.append(hat_box(hx0, hx1, hy0, hy1, 0, ht))
    for hx0, hx1, hy0, hy1, ht in HAT_BOTTOM:
        h.append(hat_box(hx0, hx1, hy0, hy1, -HAT["t"] - ht, -HAT["t"]))
    e["hat"] = union(h)
    (xc, yc), z0 = IMU_XY, DECK_Z + CARRIER_T + IMU["standoff"]
    zt = z0 + IMU["t"] + IMU["top"]
    e["imu"] = box(xc - IMU["l"] / 2, xc + IMU["l"] / 2, yc - IMU["w"] / 2, yc + IMU["w"] / 2, z0, z0 + IMU["t"]).fuse(
        box(xc - IMU["l"] / 2, xc + IMU["l"] / 2, yc - IMU["w"] / 2 + 5.2, yc + IMU["w"] / 2, z0, zt)).fuse(   # parts (off the holes' strip)
        box(xc - 10.2, xc + 10.2, yc + IMU["w"] / 2, yc + IMU["w"] / 2 + IMU["plug"], z0 + IMU["t"], zt))   # header + plug
    return e


spine = build_spine()
deck = build_deck()
arms = {f"torso_neck_arm_{'left' if o > 0 else 'right'}": a for a, o in (build_neck_arm(0.0, 1), build_neck_arm(Z_IDLER, -1))}
brace = build_brace()
carrier = build_carrier()
cradle = build_cradle()
holders = {f"torso_cell_holder_{n}": build_cell_holder(n == "top") for n in ("bottom", "top")}
holes, BOM = screws()
PARTS = {"torso_spine": spine, "torso_deck": deck, **arms, "torso_deck_brace": brace, "torso_carrier": carrier,
         "torso_cradle": cradle, **holders}
for n in PARTS:
    PARTS[n] = (PARTS[n].cut(union(holes[n])) if holes.get(n) else PARTS[n]).removeSplitter()
ELEC = electronics()


def body_rounded(plan, z0, z1, t=0.0):
    """The body's rounded prism on the plan polygon, inset by t (the inside: t = wall, open through the bottom)."""
    f = Part.Face(Part.makePolygon([V(x, y, z0) for x, y in plan + plan[:1]]))
    if t:
        f = f.makeOffset2D(-t, join=2)
        f.translate(V(0, 0, -1.0 - 0.0))
    b = f.extrude(V(0, 0, (z1 - t) - (z0 - (1.0 if t else 0.0))))
    b = b.makeFillet(BODY_R - t, [e for e in b.Edges if e.BoundBox.ZLength > 1])                     # vertical edges
    if not t:
        b = b.makeFillet(BODY_R_BOT, [e for e in b.Edges if e.BoundBox.ZMax < z0 + 0.01])             # bottom edges
    zt = z1 - t
    return b.makeFillet(BODY_R_TOP - t, [e for e in b.Edges if e.BoundBox.ZMin > zt - BODY_R - 0.01 and e.BoundBox.ZMax > zt - 0.01])


def body_envelope():
    """Rounded box round the trunk: the hip-yaw servos (bottom level with their raised bottom centres), the deck, the
    neck arms, the boards; back closed over the pack; the rear tapers in (plan). Returns (outer solid, plan, z0,
    z1, openings): openings = the neck link's sweep over NECK_TILT (both its servos, grown by NECK_SLOT_CLEAR: the
    neck stands up through the top, between the arms), slots for the arms' plates."""
    c = BODY_CLEAR + BODY_T
    inside = [PARTS["torso_deck"], *arms.values(), ELEC["hat"]] + [box(X_FAR, X_NEAR, -Y_OUT, Y_OUT, Z_BOT, Z_TOP)]
    bb = inside[0].BoundBox
    for sh in inside[1:]:
        bb.add(sh.BoundBox)
    x0, x1 = BATT_X0 - BATT_BACK_CLEAR - SEAM_BAND - BODY_T, bb.XMax + c + 2.0   # back closed over the pack; (+2: the neck arms' round pads under the
    # big top-front edge). Bottom BODY_BOTTOM_UP over the yaw servos' raised bottom centres
    z1 = ELEC["hat"].BoundBox.ZMax + BODY_OVER_BOARDS
    hw, z0 = max(-bb.YMin, bb.YMax) + c + BODY_EXTRA_HW, min(to_world(pl, 0, 0, hc).z for pl in YAW.values()) + BODY_BOTTOM_UP
    # plan: straight sides, then tapering in to the back along the line from the back wall's outer corner to the
    # cradle's rear outer corner, set out by c
    (ax, ay), (bx, by) = (X_BACK, Y_RAIL), (BATT_X0 - CLEAR, BATT[1] / 2 + CLEAR + CRADLE_WALL)
    L_ = math.hypot(ax - bx, ay - by)
    nx, ny = -(ay - by) / L_, (ax - bx) / L_                       # outward normal (+y, -x)
    ax, ay, bx, by = ax + c * nx, ay + c * ny, bx + c * nx, by + c * ny
    slope = (ay - by) / (ax - bx)
    xt = ax + (hw - ay) / slope                                   # where the taper meets the straight side
    yr = by + (x0 - bx) * slope                                   # half width at the back
    plan = [(x1, hw), (xt, hw), (x0, yr), (x0, -yr), (xt, -hw), (x1, -hw)]
    b = body_rounded(plan, z0, z1)
    # the neck link's sweep: its servos only turn about y, so per servo the side profile (x-z) swept over NECK_TILT,
    # as one convex hull (a union of rotated boxes left zero-length edges), extruded across y; grown by k
    k = NECK_SLOT_CLEAR
    openings = []
    for key in ("neck_pitch", "head_pitch"):
        pl = placement(key)
        pts = [to_world(pl, x, y, z) for x in (-18.0 - k, 18.0 + k) for y in (-12.17 - k, 38.77 + k) for z in (Z_IDLER - k, k)]
        prof = []
        for a10 in range(int(NECK_TILT[0] * 10), int(NECK_TILT[1] * 10) + 1, 25):
            ca, sa = math.cos(math.radians(a10 / 10)), math.sin(math.radians(a10 / 10))
            for q in pts:                                          # (rotation about +y through the neck axis)
                dx, dz = q.x - NJ[0], q.z - NJ[2]
                prof.append((NJ[0] + dx * ca + dz * sa, NJ[2] - dx * sa + dz * ca))
        hull = rp._hull(prof)
        y0, y1 = min(q.y for q in pts), max(q.y for q in pts)
        f = Part.Face(Part.makePolygon([V(x, y0, z) for x, z in hull + hull[:1]]))
        openings.append(f.extrude(V(0, y1 - y0, 0)))
    for horn_z, sgn in ((0.0, 1), (Z_IDLER, -1)):                # the neck arms' plates come up through the top:
        y_in = to_world(NECK, 0, 0, horn_z + sgn * CLEAR).y        # a slot their thickness (pad + plate), above the foot
        y_out = to_world(NECK, 0, 0, horn_z + sgn * (CLEAR + NECK_PAD_T)).y
        ya, yb = sorted((abs(y_in), abs(y_out)))
        yb += BODY_CLEAR
        if abs(yb - (hw - BODY_R_TOP)) < 0.5:                       # off the flat top's edge (a sliver there)
            yb = hw - BODY_R_TOP + 0.5
        sy = 1 if y_in > 0 else -1
        openings.append(box(NJ[0] - NECK_PAD_R - BODY_CLEAR, NJ[0] + NECK_PAD_R + BODY_CLEAR, sy * (ya - BODY_CLEAR), sy * yb,
                            DECK_Z + ARM_FOOT_T + ARM_CHAMFER + 1.0, z1 + 1))
    return b, plan, z0, z1, union(openings)


_outer, _plan, _bz0, _bz1, _openings = body_envelope()
BODY_ENV = _outer.cut(_openings)
_shell = _outer.cut(body_rounded(_plan, _bz0, _bz1, BODY_T)).cut(_openings)
for side, sy in (("left", 1), ("right", -1)):                     # split on the centre line: the halves slide in from the sides
    half = _shell.common(box(-500, 500, 0, sy * 500, -500, 500)).removeSplitter()
    PARTS[f"torso_body_{side}"] = half


def body_fasteners():
    """Each half screws to 2 lugs on the deck's side edge and a boss on the cradle's side wall; and to each
    other by screws along y (rear top, front under the deck: no screw across the seam, so the halves print seam
    down). M2.5 pan heads from outside. Returns (pieces to add, holes, screws) per part."""
    (x1, hw), (xt, _), (x0, yr) = _plan[0], _plan[1], _plan[2]
    add = {n: [] for n in PARTS}
    holes = {n: [] for n in PARTS}
    bom = []
    y_in = hw - BODY_T                                            # side walls' inner faces
    z_s = DECK_Z + BODY_LUG_H / 2
    for side, sy in (("left", 1), ("right", -1)):
        for x in BODY_LUG_X:                                      # deck lugs, screws along -+y
            add["torso_deck"].append(rbox(x - 5.0, x + 5.0, sy * (y_in - CLEAR - ENGAGE - 2.0), sy * (y_in - CLEAR), DECK_Z - 0.5,
                                           DECK_Z + BODY_LUG_H, 0.8))     # (deep enough for the thread)
            d = V(0, -sy, 0)
            head = V(x, sy * hw, z_s)
            holes[f"torso_body_{side}"].append(screw_clear(head - d * 0.5, d, BODY_T + 1.0))
            holes["torso_deck"].append(pilot(V(x, sy * (y_in - CLEAR + 0.01), z_s), d, ENGAGE + 1.0))
            bom.append((f"body {side} -> deck lug x={x:+.0f}", head, d, BODY_T + CLEAR + ENGAGE, "body -> deck"))
        # rear: a boss on the cradle's side wall, along the tapered wall's normal
        tx, ty = x0 - xt, sy * (yr - hw)
        tl = math.hypot(tx, ty)
        n = V(ty / tl, -tx / tl, 0)                               # normal to the tapered wall,
        if n.y * sy < 0:
            n = n * -1                                            # outward
        y_cw = sy * (BATT[1] / 2 + CLEAR + CRADLE_WALL)          # cradle side wall's outer face
        y_wall = sy * hw + (BODY_REAR_X - xt) * (ty / tx)          # the tapered wall's outer face at BODY_REAR_X
        z_top = BATT_Z0 + BATT[2] - CRADLE_TOP                     # cradle side wall's top
        zr = z_top - 5.0
        head = V(BODY_REAR_X, y_wall, zr)
        # screw block: from the side wall out to the shell's inside (clipped to it, clearance kept), up to the wall's
        # top; the underside slopes back to the wall at 45 deg (a gusset; prints without support)
        reach = abs(y_wall) - abs(y_cw) + 2.0
        z_clear = max(z for _, z in CRADLE_BOLTS) + 2.5 + 0.5           # the cradle bolts' drivers pass under it
        z_lo = zr - 5.0                                                     # flat under the screw, sloping down to the wall
        prof = [(0.0, z_clear), (0.0, z_top), (reach, z_top), (reach, z_lo), (max(z_lo - z_clear, 0.0), z_lo)]   # (out from the wall, z)
        f = Part.Face(Part.makePolygon([V(BODY_REAR_X - 5.0, y_cw + sy * (u - 0.5), z) for u, z in prof + prof[:1]]))
        blk = f.extrude(V(10.0, 0, 0)).common(body_rounded(_plan, _bz0, _bz1, BODY_T + CLEAR))
        add["torso_cradle"].append(blk)
        holes[f"torso_body_{side}"].append(screw_clear(head + n * 0.5, n * -1, BODY_T + 1.0))
        holes["torso_cradle"].append(pilot(head - n * (BODY_T + CLEAR - 0.01), n * -1, ENGAGE + 1.0))
        bom.append((f"body {side} -> cradle boss", head, n * -1, BODY_T + CLEAR + ENGAGE, "body -> cradle"))
    # front boss on the deck between the neck arms: one screw per half through its front wall
    x_in = x1 - BODY_T
    fb = BODY_FRONT_BOSS
    zb = DECK_Z + fb["h"] / 2
    add["torso_deck"].append(rbox(fb["x0"], x_in - CLEAR, -fb["hw"], fb["hw"], DECK_Z - 0.5, DECK_Z + fb["h"], 1.0))
    for side, sy in (("left", 1), ("right", -1)):
        head = V(x1, sy * fb["y"], zb)
        d = V(-1, 0, 0)
        holes[f"torso_body_{side}"].append(screw_clear(head - d * 0.5, d, BODY_T + 1.0))
        holes["torso_deck"].append(pilot(V(x_in - CLEAR + 0.01, sy * fb["y"], zb), d, ENGAGE + 1.0))
        bom.append((f"body {side} -> deck front boss", head, d, BODY_T + CLEAR + ENGAGE, "body -> deck"))
    # front seam under the deck: one more of the screws along y (below), against the front wall's inside, halfway
    # up its strip on the centre line
    seam = _shell.common(box(x1 - 10.0, x1 + 1.0, -0.1, 0.1, -500, DECK_Z - DECK_T - 1.0)).BoundBox   # front wall's strip at y = 0
    bolts = BODY_BOLTS + [(x_in - BOLT_BOSS_R + 1.0, (seam.ZMin + seam.ZMax) / 2)]
    # screws along y joining the halves: a boss on each half from its wall to the centre line (the two meet there and
    # clamp). The 24 mm screw bridges the seam: its head deep in the right boss (a tunnel in from the outside), its tip
    # LONG_SCREW engage into a blind pilot in the left boss (the left side stays closed). The rear one sits against the
    # rear wall's inside, the front one against the front wall's (their bosses fused to the wall along their length)
    up = V(0, 1, 0)
    y_head = -(LONG_SCREW["length"] - LONG_SCREW["engage"])
    for x, z in bolts:
        if x is None:
            ln = _outer.common(Part.makeLine(V(-200, 0, z), V(200, 0, z)))
            x = min(v.Point.x for v in ln.Vertexes) + BODY_T + BOLT_BOSS_R - 1.0
        ln = _outer.common(Part.makeLine(V(x, -200, z), V(x, 200, z)))
        y_out = min(-min(v.Point.y for v in ln.Vertexes), max(v.Point.y for v in ln.Vertexes))
        for side, sy in (("left", 1), ("right", -1)):
            add[f"torso_body_{side}"].append(Part.makeCylinder(BOLT_BOSS_R, y_out + 1.0, V(x, 0, z), V(0, sy, 0)).common(_outer))
        holes["torso_body_left"].append(Part.makeCylinder(LONG_SCREW["pilot_r"], LONG_SCREW["engage"] + 1.5, V(x, -0.01, z), up))
        holes["torso_body_right"].append(Part.makeCylinder(rp.M25_CLEAR, -y_head + 0.5, V(x, 0.5, z), V(0, -1, 0)).fuse(
            Part.makeCylinder(rp.M25_HEAD_R + 0.8, y_out + 12.0 + y_head, V(x, y_head, z), V(0, -1, 0))))   # clearance; tunnel to the head (out past the curve)
        bom.append((f"body halves screw (x={x:.0f}, z={z:.0f})", V(x, y_head, z), up, LONG_SCREW["length"], "body_right -> body_left"))
    # rear/top seam (roof behind the neck, rear wall over the pack): both halves thickened inward along it with a
    # groove down the middle; a loose key in the two grooves locates them. Kept off the HAT (3 mm under the roof)
    g0, g1, gd = SEAM_GROOVE
    hat = ELEC["hat"].BoundBox
    keep = box(hat.XMin - 1, hat.XMax + 1, hat.YMin - 1, hat.YMax + 1, hat.ZMin - 1, hat.ZMax + 1)
    keep_g = box(hat.XMin - 4, hat.XMax + 4, hat.YMin - 4, hat.YMax + 4, hat.ZMin - 4, hat.ZMax + 4)   # groove: band whole
    z_seam = _shell.common(box(-500, 0, -0.1, 0.1, -500, 500)).BoundBox.ZMin      # the seam's lower end (the open bottom)
    keep_g = keep_g.fuse(box(-500, 0, -50, 50, z_seam - 10, z_seam + 3.0))        # groove closed 3 mm above it
    ring = lambda t0, t1, hy: (body_rounded(_plan, _bz0, _bz1, t0).cut(body_rounded(_plan, _bz0, _bz1, t1))
                               .common(box(-500, 0, -hy, hy, -500, 500)).cut(_openings))
    band = ring(BODY_T - 0.5, BODY_T + SEAM_BAND, SEAM_BAND_W).cut(keep).common(box(-500, 0, -50, 50, z_seam + BODY_R_BOT, 500))   # (from over the bottom round)
    groove = ring(g0, g1, gd).fuse(ring(g0 - SEAM_FOOT[0], g1 + SEAM_FOOT[0], SEAM_FOOT[1])).cut(keep_g)
    for side, sy in (("left", 1), ("right", -1)):
        add[f"torso_body_{side}"].append(band.common(box(-500, 500, 0, sy * 500, -500, 500)))
        holes[f"torso_body_{side}"].append(groove)
    c = SEAM_KEY_CLEAR
    PARTS["torso_body_key"] = ring(g0 + c, g1 - c, gd - c).cut(keep_g).removeSplitter()
    return add, holes, bom


_skin = Part.makeCompound(_outer.Faces)                 # (before the neck opening: the arms show in it)
_gaps = {n: _skin.distToShape(sh)[0] for n, sh in (("deck", PARTS["torso_deck"]), ("hat", ELEC["hat"]))}
_gap = min(_gaps.values())
print("body envelope gaps", {n: round(g, 1) for n, g in _gaps.items()})
print(f"body envelope: closest board / deck to its surface {_gap:.1f} mm (wall + clearance {BODY_T + BODY_CLEAR:.1f})")
bb_ = BODY_ENV.BoundBox
print(f"body envelope: x {bb_.XMin:.1f}..{bb_.XMax:.1f} ({bb_.XLength:.0f} long), {bb_.YLength:.0f} wide, "
      f"z {bb_.ZMin:.1f}..{bb_.ZMax:.1f} ({bb_.ZLength:.0f} tall); battery inside it: "
      f"{BODY_ENV.common(ELEC['battery']).Volume / ELEC['battery'].Volume:.0%}")
_add, _bholes, _bbom = body_fasteners()
for n in PARTS:
    if n not in _add:
        continue
    if _add[n]:
        PARTS[n] = PARTS[n].fuse(union(_add[n])).removeSplitter()
    if _bholes[n]:
        PARTS[n] = PARTS[n].cut(union(_bholes[n])).removeSplitter()
BOM += _bbom
for n, s in PARTS.items():
    print(f"{n}: {s.Volume / 1000:.1f} cm3, valid {s.isValid()}, solids {len(s.Solids)}, "
          f"{s.BoundBox.XLength:.0f} x {s.BoundBox.YLength:.0f} x {s.BoundBox.ZLength:.0f} mm")

# --- export ---------------------------------------------------------------------------------------
import MeshPart  # noqa: E402

mesh_dir = REPO / "cad" / "vendor" / "meshes"
(REPO / "cad" / "print").mkdir(exist_ok=True)
pieces = {  # convex pieces for the sim's clearance checks (one hull per region)
    "torso_spine": [box(X_NEAR, X_BACK, -Y_RAIL, Y_RAIL, Z_BOT, Z_TOP)],
    "torso_deck": [box(DECK_X1, X_BACK, -Y_RAIL, Y_RAIL, Z_TOP, DECK_Z)],
    **{n: [a] for n, a in arms.items()},
    "torso_carrier": [carrier],
    "torso_body_left": [PARTS["torso_body_left"]],
    "torso_body_right": [PARTS["torso_body_right"]],
    "torso_body_key": [PARTS["torso_body_key"]],
    "torso_cradle": [cradle],
    **{n: [h_] for n, h_ in holders.items()},
    "torso_deck_brace": [brace],
}
entries = []
for n, s in PARTS.items():
    MeshPart.meshFromShape(Shape=s, LinearDeflection=0.15, AngularDeflection=0.25).write(str(mesh_dir / f"rx_{n}.stl"))
    MeshPart.meshFromShape(Shape=s, LinearDeflection=0.05, AngularDeflection=0.2).write(str(REPO / "cad" / "print" / f"{n}.stl"))
    for i, pc in enumerate(pieces[n]):
        MeshPart.meshFromShape(Shape=pc, LinearDeflection=0.3, AngularDeflection=0.5).write(str(mesh_dir / f"rx_{n}~{i}.stl"))
    bb = s.BoundBox
    entries.append(dict(name=n, link="trunk", mesh=f"cad/vendor/meshes/rx_{n}.stl", volume_mm3=s.Volume,
                        material="white" if n.startswith("torso_body") else "bracket",
                        check_meshes=[f"cad/vendor/meshes/rx_{n}~{i}.stl" for i in range(len(pieces[n]))],
                        center=[bb.Center.x, bb.Center.y, bb.Center.z], size=[bb.XLength, bb.YLength, bb.ZLength]))
L["brackets"] = [b for b in L["brackets"] if b["name"] not in {"torso", "neck_mount", "torso_bay"} and not b["name"].startswith("torso_")] + entries
cm = lambda sh: [v / 1000 for v in (sh.BoundBox.Center.x, sh.BoundBox.Center.y, sh.BoundBox.Center.z)]  # noqa: E731
sz = lambda sh: [v / 1000 for v in (sh.BoundBox.XLength, sh.BoundBox.YLength, sh.BoundBox.ZLength)]  # noqa: E731
L["backpack"] = {"battery": [MASS_G["battery"], sz(ELEC["battery"]), 0.0, cm(ELEC["battery"])],
                 "compute": [MASS_G["hat"] + MASS_G["imu"], sz(ELEC["hat"]), 0.0, cm(ELEC["hat"])]}
L["trunk_extra_g"] = MASS_G["wiring"]
L.pop("hat_access", None)
L["torso_screws"] = [dict(name=n, head=[h.x, h.y, h.z], dir=[d.x, d.y, d.z], length=round(ln, 1), joins=j) for n, h, d, ln, j in BOM]
(REPO / "cad" / "robot_layout_rx.json").write_text(json.dumps(L, indent=1))

doc = App.openDocument(str(REPO / "cad" / "xl_duck_rx_layout.FCStd"))
for o in list(doc.Objects):
    if o.Name.startswith(("bracket_torso", "bracket_neck_mount", "elec_")):
        doc.removeObject(o.Name)
for n, s in PARTS.items():
    doc.addObject("Part::Feature", f"bracket_{n}").Shape = s
for n, s in ELEC.items():
    doc.addObject("Part::Feature", f"elec_{n}").Shape = s
if doc.getObject("envelope_body"):
    doc.removeObject("envelope_body")
doc.addObject("Part::Feature", "envelope_body").Shape = BODY_ENV   # the body shell's outside (see-through)
for o in doc.Objects:
    o.Visibility = True
doc.save()
print(f"torso exported: {len(BOM)} screws; cad/print/torso_*.stl; robot_layout_rx.json + FCStd updated")
