"""Collision primitives (boxes / cylinders) for the clearance parts, built from the same body-frame vertices
robot._part_points gathers. MuJoCo collides box/cylinder pairs analytically, cheaper and smoother on the GPU than
convex hulls. RX-28 housings: two crossed boxes (rx28_boxes); every other part: 1-4 boxes over slabs of it (fit_slabs,
SLABS), or a hand entry in PRIMITIVES; right_* parts that mirror a left_* part: the left fit mirrored (MIRRORED);
HULL_PARTS keep a convex-hull mesh (robot._spec). check_prims measures the fit."""
import mujoco
import numpy as np

Prim = tuple[str, tuple[float, ...], tuple[float, float, float], tuple[float, float, float, float]]   # type, size, pos, quat


def _rot(quat) -> np.ndarray:
    """3x3 rotation matrix of a (w, x, y, z) quaternion."""
    R9 = np.zeros(9)
    mujoco.mju_quat2Mat(R9, np.asarray(quat, float))
    return R9.reshape(3, 3)


def _corners(pts: np.ndarray) -> np.ndarray:
    """The convex hull's vertices (collinear edge samples dropped); a flat point set joggled."""
    from scipy.spatial import ConvexHull, QhullError
    try:
        return pts[ConvexHull(pts).vertices]
    except QhullError:
        return pts[ConvexHull(pts, qhull_options="QJ").vertices]


def fit_box(verts: np.ndarray, axes: np.ndarray | None = None) -> Prim:
    """Oriented bounding box: axes given, else the principal axes (PCA) of the convex hull's corners, centred on and
    sized to the points' extents along each axis (tighter than half-sizes = max |projection| about the mean)."""
    c = verts.mean(0)
    if axes is None:
        hv = _corners(verts)                                 # axes from the hull corners: edge samples (face
        _, axes = np.linalg.eigh(np.cov((hv - hv.mean(0)).T))   # diagonals) would tilt a near-square plate's box
    axes = axes.copy()
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1                                     # right-handed, so it is a rotation
    proj = (verts - c) @ axes
    lo, hi = proj.min(0), proj.max(0)
    c = c + axes @ ((lo + hi) / 2)                           # centre the box on the extents, not the mean
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, axes.flatten())
    return "box", tuple(np.maximum((hi - lo) / 2, 1e-4)), tuple(c), tuple(q)   # floor: a coplanar part


def fit_slabs(pts: np.ndarray, axis: int = 2, cuts: tuple[float, ...] = (), aligned: bool = False) -> list[Prim]:
    """Boxes over slabs of the points: cut along one of the part's box axes (fit_box's PCA, 0..2 smallest to largest
    variance) at the given fractions of its extent, a box per slab: its own fit_box, or (aligned) the part's axes,
    which keeps a tapered end slab from tilting out past the part. The points are robot._part_points' (vertices +
    edge samples), so neighbouring slabs meet at the cut planes."""
    if not cuts:
        return [fit_box(pts)]
    axes = _rot(fit_box(pts)[3])
    t = pts @ axes[:, axis]
    f = (t - t.min()) / np.ptp(t)
    edges = (0.0, *cuts, 1.0)
    tol = 1e-6
    slabs = [pts[(f >= a - tol) & (f <= b + tol)] for a, b in zip(edges[:-1], edges[1:])]
    return [fit_box(s, axes if aligned else None) for s in slabs if len(s) >= 4]   # separate pieces: empty slabs


def rx28_boxes(verts: np.ndarray) -> list[Prim]:
    """RX-28 housing (box_*~0: a box with the four edges along one axis chamfered): two crossed boxes, each the full
    extent along one of the chamfered faces' axes and inset by half the chamfer along the other: a two-step staircase
    that covers the chamfer, its corners 1.8 mm outside it for the 5.2 mm chamfer (one box: 3.7 mm)."""
    verts = _corners(verts)                                  # robot._part_points adds edge samples
    _, size, pos, quat = fit_box(verts)
    loc = np.abs((verts - np.array(pos)) @ _rot(quat))
    edge = int(np.argmin(np.ptp(loc, 0)))                    # the chamfered edges' axis: |coord| equal on every vertex
    u, v = (i for i in range(3) if i != edge)
    u1 = loc[np.isclose(loc[:, v], size[v], atol=1e-4), u].max()   # the chamfer's inner corners
    v1 = loc[np.isclose(loc[:, u], size[u], atol=1e-4), v].max()
    a, b = np.array(size), np.array(size)
    a[v], b[u] = (v1 + size[v]) / 2, (u1 + size[u]) / 2
    return [("box", tuple(a), pos, quat), ("box", tuple(b), pos, quat)]


# Collide as their convex hull (a mesh), not primitives (controller ruling 2026-11-05): the back get-up rolls over the
# head dome and the shell halves, and covering boxes' corners there (allowances 17-29 mm) held the robot bridged
# (stand net 0/3 from the back at derated servos; hull model 3/3).
HULL_PARTS = ("head_shell", "head_jaw", "torso_body_left", "torso_body_right")

# right_* part -> its left_* mirror image (in their body frames, y -> -y; within 0.6 mm, check_prims): built as the left
# fit mirrored, so both sides collide alike. (jaw_hub_left / _right are different meshes, not mirrored.)
MIRRORED = {f"right_{p}": f"left_{p}" for p in ("yaw_saddle", "roll_u", "shin", "thigh_in", "thigh_out")} | {
    "torso_neck_arm_right": "torso_neck_arm_left"}


def mirror(prims: list[Prim]) -> list[Prim]:
    """Primitives mirrored y -> -y (a box / cylinder is its own mirror image: the rotation's y row and column flip)."""
    return [(k, size, (pos[0], -pos[1], pos[2]), (q[0], -q[1], q[2], -q[3])) for k, size, pos, q in prims]


# Hand entries, over the fitter. Dropped 2026-11-05 (check_prims): the body shell halves (box + cylinder), head shell and
# jaw were 10-12 mm short of their hulls (hull out; the shell top is flat to the centre line, rounded at the outer edge);
# fit_slabs beat the cradle and matched the cell holders.
PRIMITIVES: dict[str, list[Prim]] = {
    "battery": [("box", (0.0203, 0.0203, 0.0256), (-0.065666, 0.0, 0.01495), (1.0, 0.0, 0.0, 0.0))],   # MJCF battery geom
}


# Slabs per part (fit_slabs): the fewest boxes (1..4) whose union meets the limits (hull out <= 3 mm, primitives out
# <= 4 mm), else the least primitives out; from python -m xl_duck_md.check_prims --fit. Parts not listed: one box.
SLABS: dict[str, tuple[int, tuple[float, ...], bool]] = {
    "head_arm_front": (2, (0.1,), True),
    "head_arm_rear": (2, (0.1,), True),
    "head_eye": (2, (0.1, 0.25, 0.85), True),
    "head_face": (1, (0.05, 0.15, 0.25), True),
    "head_frame": (1, (0.3, 0.7, 0.9), False),
    "jaw_hub_left": (1, (0.15, 0.85), True),
    "jaw_hub_right": (1, (0.15, 0.85), True),
    "jaw_support": (1, (0.7,), False),
    "left_roll_u": (2, (0.25, 0.5, 0.75), False),
    "left_shin": (2, (0.3, 0.55, 0.85), True),
    "left_thigh_in": (1, (0.2, 0.4, 0.85), True),
    "left_thigh_out": (2, (0.2, 0.75, 0.85), False),
    "neck_coupler": (2, (0.5,), False),
    "pitch_u": (2, (0.1, 0.95), True),
    "torso_body_key": (2, (0.7,), False),
    "torso_carrier": (0, (0.25, 0.85), False),
    "torso_cell_holder_bottom": (2, (0.1, 0.9), True),
    "torso_cell_holder_top": (2, (0.1, 0.9), True),
    "torso_cradle": (0, (0.85, 0.9), True),
    "torso_deck_brace": (0, (0.35, 0.55, 0.8), True),
    "torso_neck_arm_left": (0, (0.25, 0.3, 0.7), False),
    "yoke": (2, (0.15, 0.3, 0.65), False),
}   # part -> (box axis cut along, cuts as fractions of its extent, boxes in the part's axes)

# Parts no 1..4 boxes bring under 4 mm primitives out (rounded shells / domes, U and L brackets, curved plates: covering
# boxes stick out at the rounding): the measured value, rounded up. tests/test_prims_fit holds them to it.
ALLOW_OUT_MM: dict[str, float] = {
    "head_eye": 5.6,
    "head_face": 5.9,
    "head_frame": 11.8,
    "left_roll_u": 8.1,
    "left_shin": 7.5,
    "left_thigh_in": 8.0,
    "left_thigh_out": 7.6,
    "pitch_u": 6.3,
    "right_roll_u": 8.1,
    "right_shin": 7.5,
    "right_thigh_in": 8.0,
    "right_thigh_out": 7.6,
    "torso_carrier": 5.5,
    "torso_cradle": 5.9,
    "torso_neck_arm_left": 8.3,
    "torso_neck_arm_right": 8.3,
    "yoke": 13.5,
}


def primitives_for(part: str, verts: np.ndarray, is_housing: bool, horn: Prim | None = None,
                   mirror_verts: np.ndarray | None = None) -> list[Prim]:
    """A part's collision primitives: its hand entry, else (a MIRRORED right part, mirror_verts its left part's points)
    the left fit mirrored, else its slab boxes (an RX-28 housing: two crossed boxes plus its horn boss, horn: the
    box_*~1 cylinder, radius 0.011, half-length 0.001, at the horn face). HULL_PARTS are not primitives: robot._spec."""
    if part in PRIMITIVES:
        return PRIMITIVES[part]
    if part in MIRRORED:
        return mirror(primitives_for(MIRRORED[part], mirror_verts, is_housing))
    if is_housing:
        return rx28_boxes(verts) + ([horn] if horn else [])
    return fit_slabs(verts, *SLABS.get(part, (2, (), False)))
