"""Servo layout for xl-duck in FreeCAD: real XL430 STEP + 2XL430 (extracted) at the
MicroDuck joint frames scaled to our servos (cad/joint_frames.json).

Run inside FreeCAD:  exec(open("<repo>/cad/build_layout.py").read())

Servo local frame (both servos): origin on the output axis at the horn face, +Z out of
the horn, body on -Z. Each servo is mounted on its parent link with its body on the
parent's side of the joint.
"""
import json
from pathlib import Path

import FreeCAD as App
import Part

REPO = Path(__file__).resolve().parent.parent if "__file__" in dir() else Path.cwd()   # FreeCAD console: run from the repo root
FRAMES = json.loads((REPO / "cad" / "joint_frames.json").read_text())
J = FRAMES["joints"]
V = App.Vector

# --- XL430: STEP coords -> local frame -------------------------------------------
# From the STEP: output axis along STEP Z through (5.4, 116.6); driven-horn face at
# z = -99.94, body toward +z. Flip so +Z points out of the horn, origin at horn face.
xl430 = Part.Shape()
xl430.read(str(REPO / "cad" / "vendor" / "XL430_W250_T.step"))
xl430.translate(V(-5.4, -116.6, 99.94))
xl430.rotate(V(0, 0, 0), V(1, 0, 0), 180)  # now horn face at z=0, body z in [-37.9, 0]
xl430 = Part.Compound([xl430])  # bake the offset: obj.Placement would overwrite a bare shape's


# --- 2XL430 ---------------------------------------------------------------------
# Extracted from a third-party assembly (cad/reference/balancing-plate-1.snapshot.1,
# not in git) into cad/vendor/2XL430_local.brep. Local frame:
#   axis A (side horns, driven horn at +Z) = local Z through the origin
#   axis B (top/bottom horns, driven at +Y) = parallel to local Y, through (24, *, 0)
# Driven horns are the ones with the Phillips screw at the centre (confirmed in the model:
# ~5 mm screw on the +Z and +Y horns, 10 mm idler caps on the -Z and -Y horns).
# The two axes are perpendicular but offset by 24 mm; they do not intersect.
XL2_AXIS_OFFSET = 24.0
xl2 = Part.Shape()
xl2.importBrep(str(REPO / "cad" / "vendor" / "2XL430_local.brep"))


def frame(z_axis, y_hint):
    """Rotation whose Z = z_axis and Y as close as possible to y_hint."""
    z = V(*z_axis).normalize()
    y = V(*y_hint)
    y = (y - z * y.dot(z))
    if y.Length < 1e-6:
        y = V(1, 0, 0) - z * z.x
    y.normalize()
    x = y.cross(z)
    return App.Rotation(x, y, z, "ZYX")


# Servos whose body rides on the CHILD link (horn on the parent): the hip-pitch servo body
# hangs down as the top of the thigh; the knee servo body sits on the thigh below it.
BODY_ON_CHILD = {"left_hip_pitch", "right_hip_pitch"}
# Knee servo: "up" = in line with the hip-pitch servo (thigh = two XL430 lengths),
# "back"/"forward" = perpendicular to it, lying flat with its body pointing back/forward and
# its end flush with the hip-pitch servo's back/front face (compact L-shaped thigh block)
KNEE_SERVO = globals().get("KNEE_SERVO", "forward")
KNEE_DIR = {"up": None, "back": (-1, 0, 0), "forward": (1, 0, 0)}[KNEE_SERVO]
# per-joint override for the servo's long side (default: along the link)
# hip-pitch servo always hangs straight down (square), even when the knee axis is offset
Y_HINT = {f"{s}_hip_pitch": (0, 0, -1) for s in ("left", "right")}
if KNEE_DIR:
    Y_HINT.update({f"{s}_knee": KNEE_DIR for s in ("left", "right")})


def child_of(name):
    return next(k for k, v in J.items() if v["parent"] == name)


def placement_single(name):
    """XL430 at joint `name`: body toward the parent (or child, see BODY_ON_CHILD)."""
    j = J[name]
    p, a = V(*j["pos_mm"]), V(*j["axis"])
    if name in BODY_ON_CHILD:
        other = V(*J[child_of(name)]["pos_mm"])
    else:
        other = V(*J[j["parent"]]["pos_mm"]) if j["parent"] in J else V(*FRAMES["com_mm"])
    to_body = other - p
    # body is on local -Z; long side of the servo (local +Y after the flip) toward `other`
    z = a if to_body.dot(a) <= 0 else a * -1
    return App.Placement(p, frame(z, Y_HINT.get(name, to_body)))


# --- 2XL430 joint pairs ----------------------------------------------------------
# (axis A joint, kept where MicroDuck has it; axis B joint, moved to sit XL2_AXIS_OFFSET
#  from A on the `pref` side; other joints dragged along with B)
SIDES = ("left", "right")
for side in SIDES:  # ankle roll: not in MicroDuck; added (below the pitch, next to the foot)
    J[f"{side}_ankle_roll"] = dict(pos_mm=list(J[f"{side}_ankle"]["pos_mm"]), axis=[1, 0, 0],
                                   parent=f"{side}_ankle")
    # home ankle roll cancels the leg's 5 deg tilt: pitch axis level, ankle module upright
    J[f"{side}_ankle"]["axis"] = [0, 1 if J[f"{side}_ankle"]["axis"][1] > 0 else -1, 0]
# Pair entries: (module axis A joint, module axis B joint, joint that stays, pref side
# for the other one, joints dragged with the moved one, preferred direction of B's driven horn)
# Hip: 2XL430 on yaw (B, driven horn up into the trunk) + roll (A). Yaw stays at MicroDuck's
# position; the roll axis goes 24 mm OUTboard, nearly over the foot (short roll lever).
# The hip-pitch XL430 hangs below as the thigh.
def hip_pair(side):
    out = 1 if side == "left" else -1
    return (f"{side}_hip_roll", f"{side}_hip_yaw", f"{side}_hip_yaw", (0, out, 0), [], (0, 0, 1))


# Head 2XL430: yaw axis 24 mm behind (-x) or in front of (+x) the head-pitch axis.
# Behind puts the head's mass over the neck (head pitch at the front).
HEAD_YAW_SIDE = globals().get("HEAD_YAW_SIDE", (-1, 0, 0))

PAIRS = [p for side in SIDES for p in (
    hip_pair(side),
    (f"{side}_ankle", f"{side}_ankle_roll", f"{side}_ankle", (0, 0, -1), [], None),
)] + [("head_pitch", "head_yaw", "head_pitch", HEAD_YAW_SIDE, ["head_roll"], None)]
IN_PAIR = {j for a, b, *_ in PAIRS for j in (a, b)}

def line(name):
    return V(*J[name]["pos_mm"]), V(*J[name]["axis"]).normalize()


def closest(a, b):
    """Closest points on the axis lines of joints a and b (assumed not parallel)."""
    (pa, da), (pb, db) = line(a), line(b)
    w0 = pa - pb
    k, d, e = da.dot(db), da.dot(w0), db.dot(w0)
    return pa + da * ((k * e - d) / (1 - k * k)), pb + db * ((e - k * d) / (1 - k * k))


def seat_pair(a, b, pref, drag):
    """Move joint b (and `drag`) so its axis sits XL2_AXIS_OFFSET from a's (a stays)."""
    ca, cb = closest(a, b)
    n = line(a)[1].cross(line(b)[1]).normalize()
    if n.dot(V(*pref)) < 0:
        n = n * -1
    shift = ca + n * XL2_AXIS_OFFSET - cb
    for name in [b] + drag:
        J[name]["pos_mm"] = list(V(*J[name]["pos_mm"]) + shift)
    return shift


def placement_pair(a, b, b_driven=None):
    """2XL430 with axis A on joint a's axis and axis B on b's. Of the two orientations
    that fit the axis offset, prefer B's driven horn toward b_driven, else A's outward."""
    ca, cb = closest(a, b)
    da, db = line(a)[1], line(b)[1]
    best = None
    for z in (da, da * -1):
        for y in (db, db * -1):
            rot = frame(z, y)
            if rot.multVec(V(1, 0, 0)).dot(cb - ca) <= 0:
                continue
            score = y.dot(V(*b_driven)) if b_driven else z.y * (1 if ca.y >= 0 else -1)
            if best is None or score > best[0]:
                best = (score, rot)
    return App.Placement(ca, best[1])


LEG_WORDS = ("hip", "knee", "ankle")


def local_box(shape):
    bb = shape.BoundBox  # shapes here have identity placement, so this is the local frame
    return Part.makeBox(bb.XLength, bb.YLength, bb.ZLength, V(bb.XMin, bb.YMin, bb.ZMin))


# Interference: the vendor CAD imports as open shells (no solids), so boolean volume is
# always 0. Check each servo's local bounding box as a solid instead.
# ponytail: box envelope is conservative (counts horn corners); fine for packaging.
BOX = {"XL430": local_box(xl430), "2XL430": local_box(xl2)}


def ancestors(name):
    out = []
    while name in J:
        name = J[name]["parent"]
        out.append(name)
    return out


def subtree(name):
    return [n for n in J if n == name or name in ancestors(n)]


PLACEMENT = {}  # explicit placements that replace the placement_single() heuristic


def layout():
    """Placements for every servo: {key: (servo_type, Placement)}."""
    out = {}
    for name in J:
        if name not in IN_PAIR:
            out[name] = ("XL430", PLACEMENT.get(name) or placement_single(name))
    for a, b, _keep, _pref, _drag, b_driven in PAIRS:
        out[f"{a}+{b}"] = ("2XL430", placement_pair(a, b, b_driven))
    return out


def collisions(pl):
    env = {}
    for k, (typ, p) in pl.items():
        b = BOX[typ].copy()
        b.Placement = p
        env[k] = b
    names, hits = list(env), []
    for i in range(len(names)):
        for k in range(i + 1, len(names)):
            v = env[names[i]].common(env[names[k]]).Volume
            if v > 1:
                hits.append((names[i], names[k], round(v)))
    return hits


# 1) seat the 2XL430 pairs
for a, b, keep, pref, drag, _ in PAIRS:
    moving = b if keep == a else a
    sh = seat_pair(keep, moving, pref, drag)
    print(f"2XL430 {a} + {b}: moved {moving}{' + ' + ', '.join(drag) if drag else ''} by "
          f"({sh.x:.0f}, {sh.y:.0f}, {sh.z:.0f}) mm")

# 1b) ankle module as low as it can go: the module rolls relative to the foot, so its
#     lower corners swing down. Put the roll axis at the lowest height where the module
#     clears the foot plate over the whole roll range. Knee/hip stay -> shin length changes.
FOOT_T = 3.0           # mm, foot plate thickness (z = 0 is the ground)
ROLL_RANGE_DEG = 20.0  # ankle roll travel each way to stay clear over (calibration knob)
FOOT_GAP = 1.0         # mm, minimum gap module <-> foot plate
for side in SIDES:
    a, b = f"{side}_ankle", f"{side}_ankle_roll"
    p_roll, d_roll = line(b)
    lowest = 1e9
    for k in range(-4, 5):  # sample the roll range
        m = xl2.copy()  # real geometry: the box envelope puts horns at the bottom corners
        m.Placement = placement_pair(a, b)
        m.rotate(p_roll, d_roll, ROLL_RANGE_DEG * k / 4)
        lowest = min(lowest, min(v.Point.z for v in m.Vertexes))
    lift = FOOT_T + FOOT_GAP - lowest
    for n in (a, b):
        J[n]["pos_mm"] = list(V(*J[n]["pos_mm"]) + V(0, 0, lift))
    print(f"{side} ankle: pitch axis z={J[a]['pos_mm'][2]:.1f}, roll axis z={J[b]['pos_mm'][2]:.1f} "
          f"(clears the foot over +/-{ROLL_RANGE_DEG:.0f} deg roll)")

# 1c) square, straight legs built from the servo stack (not MicroDuck's pose):
#     - hip-pitch axis at the hip-roll axis height (axes cross, as in MicroDuck)
#     - hip-pitch servo beside the hip 2XL430, HIP_BRACKET_GAP outboard of it (room for the
#       roll bracket + horn, and for the leg to roll +/-22 deg)
#     - thigh = hip-pitch servo (body down) + knee servo (body up, or lying flat), touching
#     - hip pitch, knee, ankle module and foot in one column (y); shin vertical (ankle pitch
#       axis right below the knee axis, foot centred under it); pitch horns inboard
HIP_BRACKET_GAP = 9.0  # mm, module outer face -> hip-pitch horn face (roll sweep needs ~3)
SHIN = 55.0            # mm, knee axis -> ankle pitch axis (knob; sets the hip height)
xb = BOX["XL430"].BoundBox  # local frame: horn face at z=0, body toward -z, long side +y
# hip-pitch axis -> its far end, + knee servo's axis -> its top (far end if upright, half
# its width if lying flat): the two servos touch, no gap
THIGH = xb.YMax + (xb.YMax if KNEE_SERVO == "up" else xb.XMax)
SERVO_DEPTH = -xb.ZMin       # horn face -> back face


def box_of(key):
    typ, pl = layout()[key]
    b = BOX[typ].copy()
    b.Placement = pl
    return b.BoundBox


old_hip_z = J["left_hip_roll"]["pos_mm"][2]
hip_z = J["left_ankle"]["pos_mm"][2] + SHIN + THIGH
for side, sgn in (("left", 1), ("right", -1)):
    yaw, roll = f"{side}_hip_yaw", f"{side}_hip_roll"
    J[roll]["pos_mm"][2] = J[yaw]["pos_mm"][2] = hip_z
    mod = box_of(f"{roll}+{yaw}")
    outer = mod.YMax if sgn > 0 else -mod.YMin
    horn_y = sgn * (outer + HIP_BRACKET_GAP)
    col_y = horn_y + sgn * SERVO_DEPTH / 2
    col_x = J[yaw]["pos_mm"][0]  # on the yaw axis's x: symmetric, square to the module
    inboard = [0, -sgn, 0]
    J[f"{side}_hip_pitch"].update(pos_mm=[col_x, horn_y, hip_z], axis=inboard)
    J[f"{side}_knee"].update(pos_mm=[col_x, horn_y, hip_z - THIGH], axis=inboard)
    if KNEE_SERVO in ("back", "forward"):  # slide the knee so its end is flush with the hip servo
        hb, kb = box_of(f"{side}_hip_pitch"), box_of(f"{side}_knee")
        J[f"{side}_knee"]["pos_mm"][0] += hb.XMin - kb.XMin if KNEE_SERVO == "back" else hb.XMax - kb.XMax
    a, b = f"{side}_ankle", f"{side}_ankle_roll"
    knee_x = J[f"{side}_knee"]["pos_mm"][0]  # vertical shin: ankle pitch axis right below the knee
    for n in (a, b):
        J[n]["pos_mm"][0] = knee_x
    dy = col_y - box_of(f"{a}+{b}").Center.y
    for n in (a, b):
        J[n]["pos_mm"][1] += dy
    FRAMES["sites"][f"{side}_foot"] = [knee_x, col_y, 0.0]  # foot centred under the ankle
    print(f"{side} leg column at x={col_x:.1f}, y={col_y:.1f}: hip pitch z={hip_z:.1f}, "
          f"knee at x={J[f'{side}_knee']['pos_mm'][0]:.1f} z={hip_z - THIGH:.1f}, "
          f"ankle z={J[a]['pos_mm'][2]:.1f}")
# check: the thigh servo must clear the hip module while the leg rolls (boxes, conservative)
HIP_ROLL_RANGE_DEG = 22.0  # MicroDuck's hip roll range
for side in SIDES:
    roll = f"{side}_hip_roll"
    mod = BOX["2XL430"].copy()
    mod.Placement = layout()[f"{roll}+{side}_hip_yaw"][1]
    p_r, d_r = line(roll)
    worst = 1e9
    for k in range(-4, 5):
        th = BOX["XL430"].copy()
        th.Placement = placement_single(f"{side}_hip_pitch")
        th.rotate(p_r, d_r, HIP_ROLL_RANGE_DEG * k / 4)
        worst = min(worst, th.distToShape(mod)[0])
    print(f"{side} thigh servo <-> hip module over +/-{HIP_ROLL_RANGE_DEG:.0f} deg roll: "
          f"min gap {worst:.1f} mm")
# the trunk sits on the hip yaw horns: carry the neck/head along with the hip height change
NECK_FORWARD = globals().get("NECK_FORWARD", 15.0)  # mm, whole neck + head assembly forward (+x)
for n in subtree("neck_pitch"):
    J[n]["pos_mm"][2] += hip_z - old_hip_z
    J[n]["pos_mm"][0] += NECK_FORWARD
print(f"thigh {THIGH:.1f} mm, shin {SHIN:.1f} mm, stance {2 * abs(FRAMES['sites']['left_foot'][1]):.0f} mm")

# 1e) square neck and head:
#     - neck pitch: upright XL430 on the centreline, horn at the bottom (+y side) on the trunk,
#       body going up as the neck; its axis directly below the head-pitch axis (vertical neck),
#       its top NECK_GAP below the head 2XL430
#     - head roll: XL430 standing on a mounting plate bolted to the head 2XL430's yaw horn,
#       centred on the yaw axis, horn facing back, body hanging down from the roll axis
NECK_GAP = 8.0  # mm, neck servo top -> head module bottom (room for the head-pitch bracket)
hp_x = J["head_pitch"]["pos_mm"][0]
neck_z = box_of("head_pitch+head_yaw").ZMin - NECK_GAP - xb.YMax
J["neck_pitch"].update(pos_mm=[hp_x, SERVO_DEPTH / 2, neck_z], axis=[0, 1, 0])
PLACEMENT["neck_pitch"] = App.Placement(V(*J["neck_pitch"]["pos_mm"]), frame((0, 1, 0), (0, 0, 1)))
yaw_x = J["head_yaw"]["pos_mm"][0]
head_top = box_of("head_pitch+head_yaw").ZMax
HEAD_MOUNT_GAP = 4.0  # mm, yaw horn top -> top of the mounting plate on it (3 mm plate + 1 mm)
# Head roll servo upside down: body up, roll axis near its bottom. The head bracket wraps round the
# roll horn, so the axis sits HEAD_ROLL_AXIS_ABOVE_PLATE above the plate (horn r 10 + bracket 3 +
# clearance 3); the servo stands on a small riser.
HEAD_ROLL_FLIPPED = globals().get("HEAD_ROLL_FLIPPED", True)
HEAD_ROLL_AXIS_ABOVE_PLATE = 16.0
if HEAD_ROLL_FLIPPED:
    roll_z = head_top + HEAD_MOUNT_GAP + max(HEAD_ROLL_AXIS_ABOVE_PLATE, -xb.YMin)
else:
    roll_z = head_top + HEAD_MOUNT_GAP + xb.YMax  # body down: axis is YMax above the servo's bottom
J["head_roll"].update(pos_mm=[yaw_x - SERVO_DEPTH / 2, 0.0, roll_z], axis=[-1, 0, 0])
PLACEMENT["head_roll"] = App.Placement(V(*J["head_roll"]["pos_mm"]),
                                      frame((-1, 0, 0), (0, 0, 1 if HEAD_ROLL_FLIPPED else -1)))
print(f"neck pitch axis x={hp_x:.1f} z={neck_z:.1f} (under head pitch); "
      f"head roll axis z={roll_z:.1f}, centred on head yaw x={yaw_x:.1f}")

# 2) resolve servo-servo collisions by pushing a head/neck joint (and everything after it)
#    away. Leg joints are never moved: walking depends on that geometry, and moving one
#    side only would break left/right symmetry.
def movable(key):
    j = key.split("+")[-1]  # a 2XL430 module moves with its B joint
    return None if any(w in j for w in LEG_WORDS) else j


STEP_MM, moved = 2.0, {}
for _ in range(80):
    todo = []
    for ka, kb, _v in collisions(layout()):
        a, b = movable(ka), movable(kb)
        if a is None or (b is not None and a in ancestors(b)):
            ka, kb, a, b = kb, ka, b, a  # a = the movable one / the descendant
        if a is not None:
            todo.append((a, kb))
    if not todo:
        break
    a, kb = todo[0]
    d = V(*J[a]["pos_mm"]) - V(*J[kb.split("+")[-1]]["pos_mm"])
    d = V(0, 0, 1) if d.Length < 1e-6 else d.normalize()
    for n in subtree(a):
        J[n]["pos_mm"] = list(V(*J[n]["pos_mm"]) + d * STEP_MM)
    moved[a] = moved.get(a, 0) + STEP_MM
print("pushed apart (mm):", moved or "nothing")

doc = App.ActiveDocument or App.newDocument("xl_duck_layout")
for o in list(doc.Objects):
    doc.removeObject(o.Name)
servos = {}
for k, (typ, p) in layout().items():
    obj = doc.addObject("Part::Feature", f"{typ}_{k.replace('+', '__')}")
    obj.Shape = (xl2 if typ == "2XL430" else xl430).copy()
    obj.Placement = p
    servos[k] = obj


# skeleton: joint-to-joint bones + feet, so linkage is visible
def bone(n, a, b, r=2.5):
    a, b = V(*a), V(*b)
    if (b - a).Length < 1e-3:
        return
    o = doc.addObject("Part::Feature", "bone_" + n)
    o.Shape = Part.makeCylinder(r, (b - a).Length, a, b - a)
    if App.GuiUp:
        o.ViewObject.ShapeColor = (0.9, 0.5, 0.1)

for name, j in J.items():
    if j["parent"] in J:
        bone(name, J[j["parent"]]["pos_mm"], j["pos_mm"])
for side in ("left", "right"):
    f = FRAMES["sites"][f"{side}_foot"]
    bone(side + "_shank_to_foot", J[f"{side}_ankle_roll"]["pos_mm"], f)
    foot = doc.addObject("Part::Feature", f"foot_{side}")
    L, W = 34 * 2 * FRAMES["scale"], 22 * 2 * FRAMES["scale"]  # ~MicroDuck foot, scaled
    foot.Shape = Part.makeBox(L, W, FOOT_T, V(f[0] - L / 2, f[1] - W / 2, 0))

if App.GuiUp:
    for k, o in servos.items():
        o.ViewObject.ShapeColor = (0.15, 0.15, 0.15) if o.Name.startswith("XL") else (0.2, 0.35, 0.8)
doc.recompute()

hits = collisions(layout())
print("box-envelope overlaps (mm^3):", hits or "none")
for ka, kb, _v in hits:  # boxes are conservative; measure the real (shell) geometry
    gap = servos[ka].Shape.distToShape(servos[kb].Shape)[0]
    print(f"  {ka} vs {kb}: real min distance {gap:.2f} mm" + ("  <-- CONTACT" if gap < 0.01 else ""))
json_out = REPO / "cad" / "joint_frames_resolved.json"
json_out.write_text(json.dumps({k: v["pos_mm"] for k, v in J.items()}, indent=1))


# --- export for the MuJoCo builder (sim/build_mjcf.py) ------------------------------
# Every link is named after the joint that drives it ("trunk" for the root). A servo rides
# on the link that carries its body: a 2XL430 on the link between its two joints, an XL430
# on its joint's parent link unless its body is on the child (thigh, neck).
SERVO_ON_CHILD = BODY_ON_CHILD | {"neck_pitch"}
SERVO_MASS = {"XL430": 0.0575, "2XL430": 0.0982}  # kg, datasheet


def servo_link(key):
    if "+" in key:
        a, b = key.split("+")
        return a if J[b]["parent"] == a else b
    if key in SERVO_ON_CHILD:
        return key
    return J[key]["parent"] if J[key]["parent"] in J else "trunk"


def bbox_list(bb):
    return [[bb.XMin, bb.YMin, bb.ZMin], [bb.XMax, bb.YMax, bb.ZMax]]


export = {
    "joints": {k: dict(pos=v["pos_mm"], axis=list(v["axis"]),
                       parent=v["parent"] if v["parent"] in J else "trunk") for k, v in J.items()},
    "servo_types": {t: dict(mass=SERVO_MASS[t], bbox=bbox_list(BOX[t].BoundBox),
                            mesh=f"cad/vendor/meshes/{t}.stl") for t in BOX},
    "servos": {k: dict(type=t, link=servo_link(k), pos=list(p.Base),
                       quat_wxyz=[p.Rotation.Q[3], *p.Rotation.Q[:3]]) for k, (t, p) in layout().items()},
    "feet": {s: dict(center=FRAMES["sites"][f"{s}_foot"], size=[L, W, FOOT_T]) for s in SIDES},
}
(REPO / "cad" / "robot_layout.json").write_text(json.dumps(export, indent=1))
mesh_dir = REPO / "cad" / "vendor" / "meshes"
mesh_dir.mkdir(exist_ok=True)
import MeshPart  # noqa: E402  (FreeCAD module)
for t, shape in (("XL430", xl430), ("2XL430", xl2)):
    if not (mesh_dir / f"{t}.stl").exists():
        MeshPart.meshFromShape(Shape=shape, LinearDeflection=0.3, AngularDeflection=0.5).write(
            str(mesh_dir / f"{t}.stl"))
print("exported cad/robot_layout.json + servo meshes")
