"""Servo models shared by the RX build scripts (build_layout_rx.py: legs, build_head_rx.py: neck +
head): shapes and boxes in the common local frame, clearance-check shapes, placement helper.

Servo local frame (all types): output axis = local Z through the origin, horn face at z=0, horn
toward +Z, body toward -Z, long end toward +Y.
"""
from pathlib import Path

import FreeCAD as App
import Part

REPO = Path(__file__).resolve().parent.parent
V = App.Vector

xl430 = Part.Shape()
xl430.read(str(REPO / "cad" / "vendor" / "XL430_W250_T.step"))
xl430.translate(V(-5.4, -116.6, 99.94))
xl430.rotate(V(0, 0, 0), V(1, 0, 0), 180)
xl430 = Part.Compound([xl430])
xl2 = Part.Shape()
xl2.importBrep(str(REPO / "cad" / "vendor" / "2XL430_local.brep"))
rx = Part.Shape()
rx.importBrep(str(REPO / "cad" / "vendor" / "RX28_local.brep"))
SHAPES = {"XL430": xl430, "2XL430": xl2, "RX28": rx}
SERVO_MASS = {"XL430": 0.0575, "2XL430": 0.0982, "RX28": 0.072}  # kg, datasheet


def local_box(shape):
    bb = shape.BoundBox
    return Part.makeBox(bb.XLength, bb.YLength, bb.ZLength, V(bb.XMin, bb.YMin, bb.ZMin))


BOX = {t: local_box(s) for t, s in SHAPES.items()}
# RX-28: the horn hub (8 mm, 3 mm proud) goes into a hole in the bracket, so layout uses the horn
# disc face (z=0) as the servo's face; the hub is only in the visuals and clearance shapes
RX_HORN = dict(disc_r=11.0, disc_t=2.0, hub_r=4.0, hub_t=3.0)  # matches cad/extract_rx28.py
_rb = BOX["RX28"].BoundBox  # horn disc face (z=0) to idler disc face (hubs excluded)
_z0 = _rb.ZMin + RX_HORN["hub_t"]
BOX["RX28"] = Part.makeBox(_rb.XLength, _rb.YLength, -_z0, V(_rb.XMin, _rb.YMin, _z0))


def _octagon(pts):
    """Octagon (8 x,y points, CCW) = bounding box with each corner cut by the tightest 45-deg line."""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    h = {c: max(c[0] * x + c[1] * y for x, y, *_ in pts) for c in ((1, 1), (-1, 1), (-1, -1), (1, -1))}
    clampx = lambda v: min(max(v, x0), x1)  # noqa: E731
    clampy = lambda v: min(max(v, y0), y1)  # noqa: E731
    return [(x1, clampy(x1 - h[(1, -1)])), (x1, clampy(h[(1, 1)] - x1)),
            (clampx(h[(1, 1)] - y1), y1), (clampx(y1 - h[(-1, 1)]), y1),
            (x0, clampy(h[(-1, 1)] + x0)), (x0, clampy(-h[(-1, -1)] - x0)),
            (clampx(-h[(-1, -1)] - y0), y0), (clampx(h[(1, -1)] + y0), y0)]


def _points(shape):
    pts, _ = shape.tessellate(0.5)
    return [(p.x, p.y, p.z) for p in pts]


def check_shapes(t):
    """Clearance-check shapes in the servo's local frame: the body as an octagonal prism along the
    output axis (the cases have big corner chamfers), each horn as a disc."""
    if t == "2XL430":
        kids = SHAPES[t].childShapes()
        while len(kids) == 1:
            kids = kids[0].childShapes()
        body = max(kids, key=lambda k: k.BoundBox.DiagonalLength)
        horns = [k.BoundBox for k in kids if k is not body and
                 sorted((k.BoundBox.XLength, k.BoundBox.YLength, k.BoundBox.ZLength))[0] < 8.5 and
                 sorted((k.BoundBox.XLength, k.BoundBox.YLength, k.BoundBox.ZLength))[1] > 19.5]
        pts = _points(body)
    else:
        horn_t = RX_HORN["disc_t"] if t == "RX28" else 0.0  # the XL430 horn is ~flush with its case
        z_back = BOX[t].BoundBox.ZMin + (RX_HORN["disc_t"] if t == "RX28" else 0.0)  # case back face
        pts = [p for p in _points(SHAPES[t]) if z_back - 1e-6 <= p[2] <= -horn_t + 1e-6]
        horns = []
        if t == "RX28":  # horn + idler discs, and the hubs sticking out of them
            r, d, hr, ht = RX_HORN["disc_r"], RX_HORN["disc_t"], RX_HORN["hub_r"], RX_HORN["hub_t"]
            zi = z_back  # idler disc sits on the case back face
            horns = [App.BoundBox(-r, -r, -d, r, r, 0), App.BoundBox(-hr, -hr, 0, hr, hr, ht),
                     App.BoundBox(-r, -r, zi - d, r, r, zi), App.BoundBox(-hr, -hr, zi - d - ht, hr, hr, zi - d)]
    zs = [p[2] for p in pts]
    out = dict(prism=dict(poly=[list(v) for v in _octagon(pts)], z=[min(zs), max(zs)]), horns=[])
    for hb in horns:  # thin axis = disc axis
        dims = [hb.XLength, hb.YLength, hb.ZLength]
        ax = dims.index(min(dims))
        out["horns"].append(dict(center=[hb.Center.x, hb.Center.y, hb.Center.z], axis="xyz"[ax],
                                 radius=max(d for i, d in enumerate(dims) if i != ax) / 2, half=dims[ax] / 2))
    return out


def frame(z_axis, y_axis):
    """Rotation taking the servo's local z (output axis) and y (long end) to the given directions."""
    z, y = V(*z_axis).normalize(), V(*y_axis).normalize()
    return App.Rotation(y.cross(z), y, z, "ZYX")


def placed_box(typ, placement):
    b = BOX[typ].copy()
    b.Placement = placement
    return b


def bbox_list(bb):
    return [[bb.XMin, bb.YMin, bb.ZMin], [bb.XMax, bb.YMax, bb.ZMax]]


def servo_type_entry(t):
    """Layout JSON 'servo_types' entry for sim/build_mjcf.py."""
    return dict(mass=SERVO_MASS[t], bbox=bbox_list(BOX[t].BoundBox), check=check_shapes(t), mesh=f"cad/vendor/meshes/{t}.stl")


def write_mesh(t):
    import MeshPart
    mesh_dir = REPO / "cad" / "vendor" / "meshes"
    mesh_dir.mkdir(exist_ok=True)
    if not (mesh_dir / f"{t}.stl").exists():
        MeshPart.meshFromShape(Shape=SHAPES[t], LinearDeflection=0.3, AngularDeflection=0.5).write(str(mesh_dir / f"{t}.stl"))
