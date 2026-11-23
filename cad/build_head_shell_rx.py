"""The all-RX head's shell: hood, face, jaw, jaw hubs and eye ring. exec'd by build_head_rx.py right before its
checks, in that script's namespace: it needs the envelope (envelope, loaf(), HS_*, SHELL_SCALE), the servos and
bearings (pl, SB, mouth_x/_z, JAW_BEARING_Y, BEARINGS, roll_z), the head frame (PARTS, bx0/bx1, br_z0, BR_T,
mpl) and the helpers (rp, V, Part, CLEAR, SCREWS). Kept apart so the brackets can be iterated on without it.

Laid out like MicroDuck's head (pollen-robotics.com/assets/microduck/squad.webp):
- hood (white, head-roll link): the envelope (MicroDuck's loaf x1.53) hollowed to HS_T, down to the jaw line
  JAW_Z all round and, behind the jaw, to the floor (no floor of its own: it lowers on over the deck, then
  4 M2.5 go sideways through its walls into the deck's lugs; its floor rim + bottom curl cleared for that). Its front rim leans forward HOOD_LEAN; the face sits back inside it. Round holes in its cheeks for the hinge hubs, nothing slotted.
- face (grey): vertical flat plate, FACE_BACK behind the lip's front, on a ledge inside the hood (glued); eye
  ring + ToF slot.
- lip (orange, MicroDuck's upper-lip plate): flat, full width, from the rim's bottom edge X_FRONT back to just
  ahead of the mouth servo (the mouth's ceiling), glued under the face; fitted from the front with it.
- jaw (orange, mouth link), MicroDuck's U: JAW_C outside the envelope, JAW_T thick. Each side one plate: the
  hinge disc, a concave fin down to the side wall's top (the mouth line), the wall on to the front, a leg
  straight down under the hinge; the floor only from X_JAW to X_FRONT (no underbite), its nose rounded.
  The hinge is ~39 mm over the floor (the mouth servo sits over the mouth's ceiling), so opening swings the
  floor's back edge back and down: X_JAW is where it just clears the neck (head-pitch link, any yaw) at JAW_OPEN.
  Straight back edge; it and the arms slide back over the outside of the hood's lower walls.
- hubs (mouth link): through the hood's cheek holes; left screwed to the mouth horn, right on the jaw's 688
  (on the head frame's pin). The jaw's arms screw onto their outer faces from outside.
Regions are side-profile prisms (xz_prism): rotated half-space boxes failed in OCC against the lofted shell.
"""

HS_T = 1.6
JAW_Z = HS_Z[0] + 7.4 * SHELL_SCALE             # mouth line: MicroDuck's (its lip's underside), ~15 % of the head's height
JAW_OPEN = 25.0
JAW_T, JAW_C = 2.4, 0.8                         # jaw wall, its gap to the hood
HOOD_LEAN, FACE_BACK = math.radians(12.0), 5.0
FACE_T, FACE_C, LIP_T = 2.0, 0.2, 5.0              # LIP_T: MicroDuck's 3.3, x1.53
LEDGE_W, LEDGE_T = 3.0, 1.6
JAW_G = 1.0                                      # jaw's back edge <-> the hood's lower walls (and the neck, opened)
EAR_R = 13.0                                     # hub radius; the hood's cheek holes are 1 more
FIN_RC = 18.0                                    # jaw side: the fillet between the fin's front edge and the wall's top
LEG_R = 20.0                                     # the leg's back bottom corner (under the hinge)
STEP_S = 6.0                                     # half-length of the hood edge's S-step up over the lip
LIP_R = 1.5                                      # the lip's bottom edges
LIP_CORNER_R = 3.0                               # the lip's front corners (front <-> sides), in plan
HOOD_EDGE_R = 1.0                                # the hood's bottom outer edge (behind the lip)
LIP_SKIN = 3.0                                   # the lip's sides behind the ceiling: this thick
JAW_TIP_R = 6.0                                  # the side wall's top front corner, at the nose
JAW_NOSE_R = 7.0                                 # jaw's front bottom corner (MicroDuck's ~4.5, x1.53)
ARM_SCREW_R = 10.5                              # jaw arm -> hub screws, between the horn screws (r 8, 45 deg)
EYE = dict(z=roll_z + 11.8 * SHELL_SCALE, r_hole=12.0, r_ring=24.0, proud=3.5, chamfer=1.2)
TOF = dict(y=22.5 * SHELL_SCALE, z=roll_z + 14.3 * SHELL_SCALE, w=14.0, h=6.0)
DECK_ROLL = 30                                   # deck cut clear of the yaw link rolling this far (deg) each way
DECK_RIM, DECK_SPOKE = 7.0, 6.0                  # deck: rim width round its windows; half-width of the spoke back from the bridge
DECK_LUGS = [(8.0, 1), (8.0, -1), (72.0, 1), (72.0, -1)]   # hood screws (x, side): sideways into lugs under the deck's edge;
                                                 # the front pair ahead of the mouth servo (at 48 one hung over it);
                                                 # none further back: the hood narrows there, over the rolling roll servo
LUG_W, LUG_H = 8.0, 7.5                         # lug: square in plan, down from the deck top (clear of the mouth servo's top)
HINGE = V(mouth_x, 0, mouth_z)
X_LO, X_HI, Z_LO, Z_HI = HS_X[0] - 30.0, HS_X[1] + 30.0, HS_Z[0] - 30.0, HS_Z[1] + 30.0
b8 = BEARINGS["688"]


def xz_prism(pts):
    """Region = polygon in the side (x-z) plane, through the whole head (y). Plain prisms: OCC's booleans
    of rotated half-space boxes with the lofted shell silently came out empty."""
    w = Part.makePolygon([V(x, -200, z) for x, z in pts] + [V(pts[0][0], -200, pts[0][1])])
    return Part.Face(w).extrude(V(0, 400, 0))


def x_rim(z):           # the hood's front rim: through the top wall's inside at the top (no strip of the envelope's
    return HS_X[1] - HS_T - (HS_Z[1] - z) * math.tan(HOOD_LEAN)   # front wall left there), leaning back below it


def x_face(z):          # the face plate's front surface: vertical, FACE_BACK behind the lip's front (the rim's bottom)
    return x_rim(JAW_Z) - FACE_BACK


def face_band(d0, d1, z0=Z_LO, z1=Z_HI):
    """Slab d0 .. d1 (> d0) behind the face's front, from z0 to z1."""
    return xz_prism([(x_face(z0) - d1, z0), (x_face(z0) - d0, z0), (x_face(z1) - d0, z1), (x_face(z1) - d1, z1)])


def hull2d(pts):        # convex hull (monotone chain), counter-clockwise
    pts = sorted(set(pts))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])   # noqa: E731
    lo, hi = [], []
    for p_ in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p_) <= 0:
            lo.pop()
        lo.append(p_)
    for p_ in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p_) <= 0:
            hi.pop()
        hi.append(p_)
    return lo[:-1] + hi[:-1]


inner = loaf(HS_T)
shell = envelope.cut(inner)
# the neck under the head: the head-pitch link (U + yaw bearing) as a cylinder about the yaw axis (it yaws +/-150
# under the head), and the yaw link (yaw servo, yoke) ahead of it
_pu = [q for q in PARTS if q.name == "pitch_u"][0].solid
R_NECK = max(math.hypot(x - yaw_x, y) for b_ in (_pu.BoundBox, bearings["yaw"].BoundBox)
             for x in (b_.XMin, b_.XMax) for y in (b_.YMin, b_.YMax))
NECK = Part.makeCylinder(R_NECK, HS_Z[0] + 20 - (yaw_horn_z - 60), V(yaw_x, 0, yaw_horn_z - 60))
x_neck = max(yaw_x + R_NECK, [q for q in PARTS if q.name == "yoke"][0].solid.BoundBox.XMax, SB["head_yaw"].BoundBox.XMax)
# the jaw's back edge: its floor's outer bottom corner, turned JAW_OPEN about the hinge, JAW_G ahead of x_neck
jaw_floor = HS_Z[0] - JAW_C - JAW_T
_a = math.radians(JAW_OPEN)
X_JAW = HINGE.x + (x_neck + JAW_G - HINGE.x - (jaw_floor - HINGE.z) * math.sin(_a)) / math.cos(_a)
# the jaw's sides: a strap down from the hinge disc to the wall's top at P_ (x_f)
disc = [(HINGE.x + EAR_R * math.cos(2 * math.pi * k / 32), HINGE.z + EAR_R * math.sin(2 * math.pi * k / 32)) for k in range(32)]
# arm: MicroDuck's fin, the disc on a broad base along the jaw line (stiff: the long thin band out to the front
# twisted), its front edge concave; it laps the hood's walls
leg_c = (HINGE.x - 3.0 + LEG_R, jaw_floor - 1.0 + LEG_R)        # the leg's back bottom corner, rounded
leg = [(leg_c[0] + LEG_R * math.cos(2 * math.pi * k / 48), leg_c[1] + LEG_R * math.sin(2 * math.pi * k / 48)) for k in range(48)]
# the leg's back edge: the outer tangent of the disc and that corner; the fin's front edge parallel to it (a strap of
# constant width down from the disc), down to the wall's top at P_
_w = (HINGE.x - leg_c[0], HINGE.z - leg_c[1]); _L = math.hypot(*_w)
_g = math.atan2(_w[1], _w[0]) + math.acos((LEG_R - EAR_R) / _L)   # the back edge's outward normal (pointing back)
nb = (math.cos(_g), math.sin(_g))
assert nb[0] < 0, "leg: picked the front tangent"
u2 = (-nb[1], nb[0]) if nb[0] > 0 else (nb[1], -nb[0])          # along the edges, upward
if u2[1] < 0:
    u2 = (-u2[0], -u2[1])
T_ = (HINGE.x - nb[0] * EAR_R, HINGE.z - nb[1] * EAR_R)          # the front edge's tangent point on the disc
P_ = (T_[0] - u2[0] * (T_[1] - JAW_Z) / u2[1], JAW_Z)            # ... down to the wall's top
x_f = P_[0]
# --- hood: above the mouth line behind the strap, LIP_T higher ahead of it (the lip shows under it); front cut
# on the rim; no floor
x_st = x_f - JAW_G                                             # the hood's bottom edge steps up LIP_T here, over 2 STEP_S


def z_edge(x):          # the hood's bottom edge ahead of the strap (the lip's top): a cosine S from JAW_Z up to JAW_Z + LIP_T
    k = min(max((x - (x_st - STEP_S)) / (2 * STEP_S), 0.0), 1.0)
    return JAW_Z + LIP_T * (1 - math.cos(math.pi * k)) / 2


edge_pts = [(x_st - STEP_S + 2 * STEP_S * k / 16, z_edge(x_st - STEP_S + 2 * STEP_S * k / 16)) for k in range(17)]
low_fixed = xz_prism([(X_LO, Z_LO), (x_st, Z_LO), (x_st, JAW_Z), (X_LO, JAW_Z)])   # (behind the jaw's sides)
upper = xz_prism([(X_LO, JAW_Z), *edge_pts, (X_HI, JAW_Z + LIP_T), (X_HI, Z_HI), (X_LO, Z_HI)])
front_cut = xz_prism([(x_rim(Z_LO), Z_LO), (X_HI, Z_LO), (X_HI, Z_HI), (x_rim(Z_HI), Z_HI)])
ledge = inner.cut(loaf(HS_T + LEDGE_W, rear=False)).common(face_band(FACE_T, FACE_T + LEDGE_T, JAW_Z + LIP_T))
cheek_holes = Part.makeCylinder(EAR_R + 1.0, 2 * HS_HW + 20, V(HINGE.x, -HS_HW - 10, HINGE.z), V(0, 1, 0))
hood = shell.common(upper.fuse(low_fixed)).cut(front_cut).fuse(ledge).cut(cheek_holes)
# --- face: vertical plate + upper lip, inside the hood's walls (FACE_C)
face_in = loaf(HS_T + FACE_C, rear=False)
plate = face_in.common(face_band(0.0, FACE_T, JAW_Z + LIP_T))   # on the lip
X_FRONT = x_rim(JAW_Z)                         # lip + jaw end under the hood rim's bottom edge (no underbite)
x_pal = SB["mouth"].BoundBox.XMax + CLEAR                      # the ceiling's back edge: just ahead of the mouth servo
_lz0, _lz1 = JAW_Z + 0.3, JAW_Z + LIP_T                         # off the jaw's wall tops; up against the hood's edge (glued)
lip_reg = lambda x0: xz_prism([(x0, _lz0), (x_rim(_lz0), _lz0), (x_rim(_lz1), _lz1), (x0, _lz1)])   # noqa: E731  (front: the rim's plane)
x_l0 = next(x for x, z in edge_pts if z - _lz0 >= 1.5)          # the sides' back end: where the S leaves them 1.5 thick
band = xz_prism([(x_l0, _lz0), (x_rim(_lz0), _lz0), (x_rim(_lz1), _lz1), *[(x, z) for x, z in reversed(edge_pts) if x >= x_l0]])
lip = face_in.common(lip_reg(x_pal)).fuse(                      # the ceiling, inside, ahead of the mouth servo ...
    envelope.cut(loaf(LIP_SKIN, rear=False)).common(band)).removeSplitter()   # ... and its sides out to the skin, under the S


_yl, _dx = lip.BoundBox.YMax, x_rim(_lz1) - x_rim(_lz0)        # its front corners (front <-> sides) rounded in plan, cut along
for sy_ in (1, -1):                                             # the rim's lean (OCC's fillets there fought the bottom edges')
    cx_, cy_ = x_rim(_lz0) - LIP_CORNER_R, sy_ * (_yl - LIP_CORNER_R)
    sq_ = Part.Face(Part.makePolygon([V(cx_, cy_, 0), V(cx_ + 5, cy_, 0), V(cx_ + 5, cy_ + sy_ * 5, 0), V(cx_, cy_ + sy_ * 5, 0), V(cx_, cy_, 0)]))
    cut_ = sq_.cut(Part.Face(Part.Wire(Part.makeCircle(LIP_CORNER_R, V(cx_, cy_, 0)))))
    cut_.translate(V(-_dx, 0, _lz0 - 1.0))
    lip = lip.cut(cut_.extrude(V(_dx * (LIP_T + 2.0) / (_lz1 - _lz0), 0, LIP_T + 2.0)))


def lip_outer(sh):      # the lip's outer bottom edges: on the head's skin or the front (the inner ones are hidden)
    return [e for e in sh.Edges if e.BoundBox.ZMax < _lz0 + 0.01 and (
        e.BoundBox.XMin > x_rim(_lz0) - 0.05 or e.distToShape(envelope.Shells[0])[0] < 0.05)]


_ok = 0
for _m in [e.CenterOfMass for e in lip_outer(lip)]:            # one at a time: OCC refused them all at once
    try:
        _e = min(lip_outer(lip), key=lambda e: e.CenterOfMass.distanceToPoint(_m))
        _l = lip.makeFillet(LIP_R, [_e])
        assert _l.isValid()
        lip, _ok = _l, _ok + 1
    except Exception:
        pass
REPORT.append(f"  lip: {_ok} of its outer bottom edges rounded R{LIP_R}")
n_face = V(1, 0, 0)                                            # the face's outward normal
eye_c = V(x_face(EYE["z"]), 0, EYE["z"])
tof = Part.makeBox(FACE_T + 6, TOF["w"], TOF["h"], V(-FACE_T - 3, TOF["y"] - TOF["w"] / 2, -TOF["h"] / 2))
tof.translate(V(x_face(TOF["z"]), 0, TOF["z"]))
face = plate.cut(Part.makeCylinder(EYE["r_hole"], FACE_T + 6, eye_c - n_face * (FACE_T + 3), n_face).fuse(tof))
eye = Part.makeCylinder(EYE["r_ring"], EYE["proud"], eye_c, n_face).cut(
    Part.makeCylinder(EYE["r_hole"], EYE["proud"] + 2, eye_c - n_face, n_face))
eye = eye.makeChamfer(EYE["chamfer"], [e for e in eye.Edges if all(abs(v.X - eye_c.x - EYE["proud"]) < 1e-3 for v in e.Vertexes)])
# --- jaw: shell JAW_C outside the envelope, JAW_T thick; tray ahead of X_JAW + arms up to the hinge discs
front_of = lambda x: xz_prism([(X_LO, Z_LO), (x, Z_LO), (x, Z_HI), (X_LO, Z_HI)])   # noqa: E731  (everything behind x)
jaw_shell = loaf(-(JAW_C + JAW_T), rear=False).common(front_of(X_FRONT)).cut(      # front half only; own front wall at X_FRONT
    loaf(-JAW_C, rear=False).common(front_of(X_FRONT - JAW_T)))
tray = xz_prism([(X_JAW, Z_LO), (X_HI, Z_LO), (X_HI, JAW_Z), (X_JAW, JAW_Z)])
far = 200.0
behind = xz_prism([(P_[0] - u2[0] * far, P_[1] - u2[1] * far), (P_[0] + u2[0] * far, P_[1] + u2[1] * far),
                   (X_LO - far, Z_HI + far), (X_LO - far, Z_LO - far)])   # behind the front edge's line
fin = xz_prism(hull2d(disc + leg + [(x_f, jaw_floor - 1.0), P_])).common(behind)
# fillet in the concave corner at P_: circle tangent to the front edge and the wall's top; the gap under it filled
u1 = (1.0, 0.0)
_h = math.acos(u1[0] * u2[0] + u1[1] * u2[1]) / 2               # half the corner's angle
_t = FIN_RC / math.tan(_h)
T1, T2 = (P_[0] + u1[0] * _t, P_[1]), (P_[0] + u2[0] * _t, P_[1] + u2[1] * _t)
bis = (u1[0] + u2[0], u1[1] + u2[1]); _n = math.hypot(*bis)
C_ = (P_[0] + bis[0] / _n * FIN_RC / math.sin(_h), P_[1] + bis[1] / _n * FIN_RC / math.sin(_h))
a1, a2 = math.atan2(T1[1] - C_[1], T1[0] - C_[0]), math.atan2(T2[1] - C_[1], T2[0] - C_[0])
a2 = a1 + (a2 - a1 + math.pi) % (2 * math.pi) - math.pi        # the short way round (the side facing P_)
arc = [(C_[0] + FIN_RC * math.cos(a1 + (a2 - a1) * k / 16), C_[1] + FIN_RC * math.sin(a1 + (a2 - a1) * k / 16)) for k in range(17)]
fin = fin.fuse(xz_prism([P_, *arc]))
side = fin.fuse(xz_prism([(x_f - 1.0, jaw_floor - 1.0), (X_HI, jaw_floor - 1.0), (X_HI, JAW_Z), (x_f - 1.0, JAW_Z)]))   # + the wall
y_in = HS_HW - R_BOT - 1.0                                     # the sides: the walls + their bottom curl (no floor behind X_JAW)
side = side.common(rp.box(X_LO, X_HI, y_in, 200, Z_LO, Z_HI).fuse(rp.box(X_LO, X_HI, -200, -y_in, Z_LO, Z_HI)))
# the wall's top front corner (at the nose) rounded JAW_TIP_R in side view
_c = (X_FRONT - JAW_TIP_R, JAW_Z - JAW_TIP_R)
tip = xz_prism([(_c[0], JAW_Z + 1.0), (X_HI, JAW_Z + 1.0), (X_HI, _c[1]),
                *[(_c[0] + JAW_TIP_R * math.cos(math.pi / 2 * k / 12), _c[1] + JAW_TIP_R * math.sin(math.pi / 2 * k / 12)) for k in range(13)]])
fill = loaf(-JAW_C, rear=False).common(front_of(X_FRONT - JAW_T)).common(tray)   # inside the tray, up to the mouth line
jaw = jaw_shell.common(tray.fuse(side)).fuse(fill).removeSplitter()
_nose = [e for e in jaw.Edges if e.BoundBox.XMin > X_FRONT - 0.5 and e.BoundBox.ZMax < jaw_floor + 0.5]   # front bottom edge
try:
    _j = jaw.makeFillet(JAW_NOSE_R, _nose)
    assert _j.isValid(), "invalid result"
    jaw = _j
except Exception as ex_:                                          # OCC: keep the sharp nose, say so
    REPORT.append(f"  jaw nose fillet failed ({ex_}), left sharp")
jaw = jaw.cut(tip)                                                # after the fillet: before it, the fillet came out invalid
# --- hubs: left on the mouth horn, right round the jaw's 688; out to the jaw arms' inside (the hood + JAW_C)
ln = envelope.common(Part.makeLine(V(HINGE.x, -HS_HW - 5, HINGE.z), V(HINGE.x, HS_HW + 5, HINGE.z)))
y_hl, y_hr = max(v.Point.y for v in ln.Vertexes) + JAW_C, min(v.Point.y for v in ln.Vertexes) - JAW_C
HORN_Y = mpl.multVec(V(0, 0, 0)).y                            # mouth horn face (left)
hub_l = Part.makeCylinder(EAR_R, y_hl - HORN_Y, V(HINGE.x, HORN_Y, HINGE.z), V(0, 1, 0))
y_br = JAW_BEARING_Y - CLEAR                                   # the right hub's inner face
hub_r = Part.makeCylinder(EAR_R, y_br - y_hr, V(HINGE.x, y_br, HINGE.z), V(0, -1, 0))
hl_holes, hr_holes, jaw_holes = [Part.makeCylinder(rp.HUB_BORE, 6, V(HINGE.x, HORN_Y - 0.01, HINGE.z), V(0, 1, 0))], [], []
for k in range(4):
    a_ = math.radians(45 + 90 * k)                               # horn screws: heads sunk from the hub's outer face
    c_ = V(HINGE.x + 8 * math.cos(a_), 0, HINGE.z + 8 * math.sin(a_))
    hl_holes.append(Part.makeCylinder(rp.M2_CLEAR, y_hl - HORN_Y + 1, c_ + V(0, HORN_Y - 0.5, 0), V(0, 1, 0)))
    hl_holes.append(Part.makeCylinder(rp.M2_HEAD_R, 30, c_ + V(0, HORN_Y + 5.0, 0), V(0, 1, 0)))
    SCREWS.append((f"jaw hub -> mouth horn {k}", c_ + V(0, HORN_Y + 5.0, 0), V(0, -1, 0)))
    b_ = math.radians(90 * k)                                    # arm screws: M2.5 into both hubs' outer faces
    c_ = V(HINGE.x + ARM_SCREW_R * math.cos(b_), 0, HINGE.z + ARM_SCREW_R * math.sin(b_))
    for sy, y_out, holes in ((1, y_hl, hl_holes), (-1, y_hr, hr_holes)):
        holes.append(Part.makeCylinder(rp.M25_PILOT, 7.0, c_ + V(0, y_out + 0.01 * sy, 0), V(0, -sy, 0)))
        jaw_holes.append(Part.makeCylinder(rp.M25_CLEAR, JAW_T + 2, c_ + V(0, y_out - sy, 0), V(0, sy, 0)))
        SCREWS.append((f"jaw arm -> {'left' if sy > 0 else 'right'} hub {k}", c_ + V(0, y_out + sy * JAW_T, 0), V(0, -sy, 0)))
hr_holes.append(Part.makeCylinder(b8["od"] / 2, b8["t"] + CLEAR + 0.01, V(HINGE.x, y_br + 0.01, HINGE.z), V(0, -1, 0)))   # seat
hr_holes.append(Part.makeCylinder(b8["od"] / 2 - 2.0, 40, V(HINGE.x, y_br, HINGE.z), V(0, -1, 0)))                       # pin access
jaw_in = loaf(-JAW_C, rear=False)                              # the hubs end on the arms' (curved) inside
hub_l, hub_r = hub_l.common(jaw_in).cut(Part.makeCompound(hl_holes)), hub_r.common(jaw_in).cut(Part.makeCompound(hr_holes))
jaw = jaw.cut(Part.makeCompound(jaw_holes)).removeSplitter()

pt = rp.Part3D("head_shell", "head_roll")
pt.solid = hood.removeSplitter()
pf = rp.Part3D("head_face", "head_roll")
pf.solid = face.removeSplitter()
plp = rp.Part3D("head_lip", "head_roll")
plp.solid = lip.removeSplitter()
pj = rp.Part3D("head_jaw", "mouth")
pj.solid = jaw
phl, phr = rp.Part3D("jaw_hub_left", "mouth"), rp.Part3D("jaw_hub_right", "mouth")
phl.solid, phr.solid = hub_l, hub_r
pe = rp.Part3D("head_eye", "head_roll")
pe.solid = eye
# deck (MicroDuck's head tray, moved up to the bridge: our yaw link fills the head's bottom): the bridge grown
# out to the hood's inside at its top (CLEAR off the wall), back to the face plate; a rim + the bridge solid,
# windows between (weight, cables). The hood lowers on over it (the dome narrows above it) and takes 4 M2.5
# sideways through its wall into lugs under the deck's edge.
hf = [q for q in PARTS if q.name == "head_frame"][0]
z_dt = br_z0 + BR_T                                            # deck top (= the bridge's)
x_dk = x_face(z_dt) - FACE_T - LEDGE_T - CLEAR                 # deck front: behind the face plate's ledge


def smooth_face(pts):
    """Face inside a closed polygon (list of V), its edge one periodic spline through it resampled every 1 mm:
    the deck's outlines come from polygons (OCC's offset of the hood's spline slice failed) and the hood's slice
    itself is many little spline pieces; as they were, the deck's edges were 2 mm facets and slivers."""
    dp = Part.makePolygon(pts + pts[:1]).discretize(Distance=1.0)
    if dp[-1].distanceToPoint(dp[0]) < 0.5:
        dp = dp[:-1]
    bs = Part.BSplineCurve()
    bs.interpolate(Points=dp, PeriodicFlag=True)
    return Part.Face(Part.Wire([bs.toShape()]))


_sl = Part.Face(inner.slice(V(0, 0, 1), z_dt)[0]).makeOffset2D(-CLEAR)
outline = smooth_face(_sl.OuterWire.discretize(Distance=1.0)[:-1]).cut(rp.box(x_dk, X_HI, -200, 200, z_dt - 1, z_dt + 1)).Faces[0]
in_c = loaf(HS_T + CLEAR)                                      # the hood's inside, CLEAR in: the deck's + lugs' sides follow it
deck = in_c.common(rp.box(X_LO, x_dk, -200, 200, z_dt - BR_T, z_dt))   # (the hood still lowers on: it only widens downward)
keep = bfp.fuse(rp.box(HS_X[0], bx0 + 1.0, -DECK_SPOKE, DECK_SPOKE, br_z0 - 1, z_dt + 3))   # bridge + a spoke back to the rear rim
_pts = outline.OuterWire.discretize(Distance=2.0)           # windows from a polygon of the outline: OCC's offset of
win = Part.Face(Part.makePolygon(_pts + _pts[:1])).makeOffset2D(-DECK_RIM, join=0)   # the spline one cut nothing
win = Part.makeCompound([smooth_face(f.OuterWire.discretize(Distance=1.0)[:-1]) for f in win.Faces])   # (smoothed)
win.translate(V(0, 0, 0.5))                                   # (no face coplanar with keep's: OCC's cut then silently did nothing)
win = win.extrude(V(0, 0, -BR_T - 1)).cut(keep)
assert win.Volume > 1000, f"deck windows: {win.Volume:.0f} mm3"
deck = deck.cut(win)
# clear of the yaw link (yaw + roll servos, yoke) rolling DECK_ROLL each way: the hood narrows at the back, over the roll servo
_yb = [q for q in PARTS if q.name == "yoke"][0].solid.BoundBox
_g = 1.0                                                       # clearance (cut exactly to them, they still touched)
_sw = []
for sh_ in [S["head_yaw"], S["head_roll"], [q for q in PARTS if q.name == "yoke"][0].solid]:
    # the real shapes (their boxes' corners stick out past the rounded cases: they notched the rim for nothing)
    # rolling about the x axis: their sweep is a side-view (y-z) region along their x span; the hull of their
    # side-view outline (+ _g round it), rotated (convex: it only over-covers toward the axis, where nothing is
    # cut). One solid each: fusing ~90 rotated shapes took OCC over 10 min, and a compound of them cut nothing
    b_ = sh_.BoundBox
    yz = rp._hull([(round(v.y, 3), round(v.z - roll_z, 3)) for v in sh_.tessellate(0.5)[0]])
    yz = rp._hull([(y_ + _g * math.cos(k_ * math.pi / 4), z_ + _g * math.sin(k_ * math.pi / 4)) for y_, z_ in yz for k_ in range(8)])
    pts = []
    for a_ in range(-DECK_ROLL, DECK_ROLL + 1, 2):
        c_, s_ = math.cos(math.radians(a_)), math.sin(math.radians(a_))
        pts += [(round(y_ * c_ - z_ * s_, 4), round(roll_z + y_ * s_ + z_ * c_, 4)) for y_, z_ in yz]
    hull = rp._hull(pts)
    _sw.append(smooth_face([V(b_.XMin, y_, z_) for y_, z_ in hull]).extrude(V(b_.XLength, 0, 0)))   # (rolling doesn't move them in x)
_v0 = deck.Volume
deck = deck.cut(_sw[0].fuse(_sw[1:])).removeSplitter()
REPORT.append(f"  deck: {(_v0 - deck.Volume) / 1000:.1f} cm3 cut clear of the yaw link's roll +/-{DECK_ROLL}")
lugs, lug_holes, hood_holes = [], [], []
for x, sy in DECK_LUGS:
    ln = outline.common(Part.makeLine(V(x, 0, z_dt), V(x, sy * 200, z_dt)))
    y_e = sy * max(abs(v.Point.y) for v in ln.Vertexes)       # the deck's edge at x
    z_c = z_dt - LUG_H / 2
    lugs.append(rp.box(x - LUG_W / 2, x + LUG_W / 2, y_e + sy * 5.0, y_e - sy * LUG_W, z_dt - LUG_H, z_dt).common(in_c))
    lug_holes.append(Part.makeCylinder(rp.M25_PILOT, 10.0, V(x, y_e + sy * 3.0, z_c), V(0, -sy, 0)))
    hood_holes.append(Part.makeCylinder(rp.M25_CLEAR, 12.0, V(x, y_e - sy * 2.0, z_c), V(0, sy, 0)))
    SCREWS.append((f"head shell -> deck ({x:+.0f}, {'left' if sy > 0 else 'right'})", V(x, y_e + sy * (CLEAR + HS_T + 1.0), z_c), V(0, -sy, 0)))
deck = deck.fuse(lugs).removeSplitter()
_rings = [Part.makeCylinder(ARM_RING, BR_T, V(x, y, z_dt - BR_T)) for x, y in ARM_SCREW_PTS]   # material round the arm screws
hf.solid = hf.solid.fuse(deck).fuse(_rings).cut(Part.makeCompound(lug_holes)).cut(ARM_CUTS).cut(keepout("mouth")).removeSplitter()
hf.pieces.append(deck)
# the hood lowers on over the deck and the yaw link: no floor, and its bottom edges' curl (R_BOT) trimmed to the
# straight walls' line all along (the curl caught the mouth servo, the jaw bearing and its pin support on the way down)
_v0 = pt.solid.Volume
z_w = HS_Z[0] + R_BOT + 2.0                                     # on the walls' straight part
_pts = inner.slice(V(0, 0, 1), z_w)[0].discretize(Distance=2.0)
curl = Part.Face(Part.makePolygon(_pts + _pts[:1])).makeOffset2D(-0.4, join=0)
curl.translate(V(0, 0, HS_Z[0] - 1 - z_w))
curl = curl.extrude(V(0, 0, z_w - HS_Z[0] + 1)).common(rp.box(X_LO, x_dk, -200, 200, Z_LO, Z_HI))   # behind the face's ledge
# the trim ran the curl out to a knife edge: cut the bottom flat where the wall is still HS_T thick
z_bot = HS_Z[0] + R_BOT - math.sqrt(R_BOT ** 2 - (R_BOT - 0.4) ** 2)
curl = curl.fuse(rp.box(X_LO, x_dk, -200, 200, Z_LO, z_bot))
pt.solid = pt.solid.cut(Part.makeCompound(hood_holes)).cut(curl).removeSplitter()
# ... and its outer edge there rounded HOOD_EDGE_R, behind the lip (OCC refused a fillet there at any radius): cut
# in 0.2 mm layers, each back to the round's profile (a print layer each: prints as the round)
_tools, _N = [], int(round(HOOD_EDGE_R / 0.2))
for i_ in range(_N):
    h_ = (i_ + 0.5) * HOOD_EDGE_R / _N                          # the layer's middle, above the bottom
    d_ = HOOD_EDGE_R - math.sqrt(HOOD_EDGE_R ** 2 - (HOOD_EDGE_R - h_) ** 2)
    _tools.append(envelope.cut(loaf(d_)).common(rp.box(X_LO, x_st - STEP_S, -200, 200, z_bot + i_ * HOOD_EDGE_R / _N - (1.0 if i_ == 0 else 0.0),
                                                       z_bot + (i_ + 1) * HOOD_EDGE_R / _N)))
pt.solid = pt.solid.cut(_tools[0].fuse(_tools[1:])).removeSplitter()
REPORT.append(f"  hood: bottom curl trimmed to the walls, {(_v0 - pt.solid.Volume) / 1000:.1f} cm3 off; jaw from x {X_JAW:.1f} "
              f"(neck to x {x_neck:.1f}), ceiling from x {x_pal:.1f}")
REPORT.append(f"  deck: top z {z_dt:.1f}, x {outline.BoundBox.XMin:.1f}..{x_dk:.1f}, {deck.Volume / 1000:.1f} cm3 (with lugs)")
SHELL_PARTS = (pt, pf, plp, pj, phl, phr, pe)
for q in SHELL_PARTS:
    assert q.solid.isValid(), f"{q.name}: invalid shape"
    q.pieces = [q.solid]
    PARTS.append(q)
MATERIAL = {"head_shell": "white", "head_face": "white", "head_lip": "orange", "head_jaw": "orange", "head_eye": "red"}
# the jaw opening: jaw + hubs turned about the hinge (front down) against the rest of the head
JAW_MOVING = [jaw, hub_l, hub_r]
JAW_FIXED = {"hood": pt.solid, "face": pf.solid, "lip": plp.solid, "head frame": hf.solid,
             **{a_.name: a_.solid for a_ in FRAME_ARMS}, "mouth servo": SB["mouth"],
             "roll servo": SB["head_roll"], "yaw servo": SB["head_yaw"], "yoke": [q for q in PARTS if q.name == "yoke"][0].solid,
             "jaw bearing": bearings["jaw"], "yaw bearing": bearings["yaw"], "neck": NECK}
for r_ in (-25, 25):                              # the yaw link + neck roll under the head
    for n_ in ("yaw servo", "yoke", "neck"):
        JAW_FIXED[f"{n_} rolled {r_:+d}"] = JAW_FIXED[n_].copy()
        JAW_FIXED[f"{n_} rolled {r_:+d}"].rotate(V(0, 0, roll_z), V(1, 0, 0), r_)
if os.environ.get("FAST") != "1":                 # (FAST=1: skip the sweep, see check_head_rx.py)
    jaw_hits = []
    for a_ in (5.0, 10.0, 15.0, 20.0, JAW_OPEN):
        for m_ in JAW_MOVING:
            t_ = m_.copy()
            t_.rotate(HINGE, V(0, 1, 0), a_)
            for fn_, f_ in JAW_FIXED.items():
                if t_.BoundBox.intersect(f_.BoundBox) and t_.common(f_).Volume > 0.5:
                    jaw_hits.append((a_, fn_))
    REPORT.append(f"  jaw opening 0..{JAW_OPEN:.0f} deg: {sorted(set(jaw_hits)) or 'free'}")
