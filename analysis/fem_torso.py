"""Static FEM of the torso (CalculiX via FreeCAD FEM, Gmsh tet10 mesh), three load cases.

  ~/Downloads/FreeCAD_1.1.1-Linux-x86_64-py311.AppImage freecadcmd analysis/fem_torso.py

Model: the three torso parts fused into one solid (screwed joints treated as bonded), FDM PLA
(E = 3.5 GPa, nu = 0.36, isotropic). Single support on the LEFT leg: every torso face touching the
left yaw servo is fixed (the servo case is far stiffer than the print). Everything else hangs off
the torso and is applied as surface loads, scaled by the load case's acceleration:
  swing leg + right yaw servo   on the faces touching the right yaw servo
  neck + head                   on the neck pad (XL430 horn face)
  battery                       on the backpack's shelf, divider and lips
  Pi + HAT + IMU                on the backpack standoffs' tips
  XL4015 + switch               on the cradle ledges
  torso self weight             body load
Results -> analysis/fem_torso_results.json (max von Mises, max displacement, per case).
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import FreeCAD as App
import Part

REPO = Path(__file__).resolve().parent.parent if "__file__" in dir() else Path.home() / "code" / "xl-duck"
V = App.Vector
G = 9.81
MASS_KG = dict(swing_leg=0.492, neck_head=0.380, battery=0.190, compute=0.044, power=0.018)
CASES = {  # name: (acceleration in g as a vector: the inertial load direction, allowable von Mises MPa)
    "LC1 walking heel strike (3 g down)": ((0, 0, -3), 15.0),
    "LC2 fall landing (10 g down)": ((0, 0, -10), 25.0),
    "LC3 side jolt (3 g side + 1 g down)": ((0, 3, -1), 15.0),
}
MESH_MAX, MESH_MIN = 2.0, 0.8   # mm

src = App.openDocument(str(REPO / "cad" / "xl_duck_rx_layout.FCStd"))
parts = [src.getObject(n).Shape for n in ("bracket_torso_spine", "bracket_torso_deck", "bracket_torso_neck_mount", "bracket_torso_backpack", "bracket_torso_imu_mount")]
torso = parts[0].fuse(parts[1:]).removeSplitter()
assert len(torso.Solids) == 1, f"torso parts do not fuse into one solid ({len(torso.Solids)}): a part is not touching"
torso = torso.Solids[0]
# defeature for meshing: fill the M2.5 pilot / clearance holes (r <= 1.6) - local details that leave
# sliver tets next to edges; they do not change the global load paths (noted in docs/torso.md)
small = [f for f in torso.Faces if f.Surface.TypeId == "Part::GeomCylinder" and f.Surface.Radius <= 1.6]
try:
    df = torso.defeaturing(small)
    if df.isValid() and len(df.Solids) == 1:
        print(f"defeatured {len(small)} hole faces: {torso.Volume:.0f} -> {df.Volume:.0f} mm^3", flush=True)
        torso = df.Solids[0]
except Exception as e:  # noqa: BLE001
    print("defeaturing failed:", e, flush=True)
yaw = {s: src.getObject(f"RX28_{s}_hip_yaw").Placement for s in ("left", "right")}
L = json.loads((REPO / "cad" / "robot_layout_rx.json").read_text())
neck_pl = src.getObject("XL430_neck_pitch").Placement
bp = L["backpack"]


def faces_touching_servo(pl, grow=0.6):
    """Torso faces whose centre lies on/in the yaw servo's case envelope (local frame) + grow."""
    inv = pl.inverse()
    out = []
    for i, f in enumerate(torso.Faces):
        c = inv.multVec(f.CenterOfMass)
        if -18.0 - grow < c.x < 18.0 + grow and -12.2 - grow < c.y < 38.8 + grow and -34.75 - grow < c.z < -4.75 + grow:
            out.append(f"Face{i + 1}")
    return out


def faces_in_box(bb, normal_z=None):
    out = []
    for i, f in enumerate(torso.Faces):
        c = f.CenterOfMass
        if bb.isInside(c):
            if normal_z is not None:
                try:
                    n = f.normalAt(*f.Surface.parameter(c))
                except Exception:  # noqa: BLE001
                    continue
                if n.z * normal_z < 0.9:
                    continue
            out.append(f"Face{i + 1}")
    return out


def bb_of(center_m, size_m, pad=(2, 2, 2)):
    c, s = [v * 1000 for v in center_m], [v * 1000 for v in size_m]
    return App.BoundBox(c[0] - s[0] / 2 - pad[0], c[1] - s[1] / 2 - pad[1], c[2] - s[2] / 2 - pad[2],
                        c[0] + s[0] / 2 + pad[0], c[1] + s[1] / 2 + pad[1], c[2] + s[2] / 2 + pad[2])


SEL = {"fixed": faces_touching_servo(yaw["left"]), "swing_leg": faces_touching_servo(yaw["right"])}
def faces_where(pred):
    return [f"Face{i + 1}" for i, f in enumerate(torso.Faces) if pred(f)]


def normal(f):
    try:
        return f.normalAt(*f.Surface.parameter(f.CenterOfMass))
    except Exception:  # noqa: BLE001
        return V(0, 0, 0)


bb_b = bb_of(bp["battery"][3], bp["battery"][1], (0.5, 0.5, 0.5))
# battery: shelf top (under it) + the divider and lips it leans on
SEL["battery"] = faces_where(lambda f: bb_b.isInside(f.CenterOfMass) or (abs(f.CenterOfMass.z - bb_b.ZMin) < 0.6 and
                             bb_b.XMin < f.CenterOfMass.x < bb_b.XMax and abs(f.CenterOfMass.y) < bb_b.YMax and normal(f).z > 0.9))
bb_c = bb_of(bp["compute"][3], bp["compute"][1], (0, 0, 0))
# Pi + HAT: the standoff tips (faces pointing -x, inside the board footprint, behind the plate)
SEL["compute"] = faces_where(lambda f: normal(f).x < -0.9 and bb_c.YMin < f.CenterOfMass.y < bb_c.YMax and
                             bb_c.ZMin < f.CenterOfMass.z < bb_c.ZMax and bb_c.XMax - 1 < f.CenterOfMass.x < bb_c.XMax + 16)
p = bp["power"]
bb = bb_of(p[3], p[1], (4, 4, 0))
bb = App.BoundBox(bb.XMin, bb.YMin, bb.ZMin - 1.5, bb.XMax, bb.YMax, bb.ZMin + 0.5)
SEL["power"] = faces_in_box(bb, normal_z=1)
# both neck pads (drive horn at local z -36.0, idler horn at +0.7, faces 0.3 off): the load splits over them
SEL["neck_head"] = []
for zl in (-36.3, 1.0):
    pad_c = neck_pl.multVec(V(0, 0, zl))
    SEL["neck_head"] += [f"Face{i + 1}" for i, f in enumerate(torso.Faces)
                         if f.CenterOfMass.distanceToPoint(pad_c) < 13.0 and abs(f.CenterOfMass.y - pad_c.y) < 0.6]
for k, v in SEL.items():
    print(f"selection {k}: {len(v)} faces", flush=True)
    assert v, f"no faces selected for {k}"

import ObjectsFem  # noqa: E402
from femmesh.gmshtools import GmshTools  # noqa: E402
from femtools import ccxtools  # noqa: E402

results = {}
work = Path(tempfile.mkdtemp(prefix="fem_torso_"))
MESHERS = [("HXT", MESH_MAX), ("Delaunay", MESH_MAX), ("Frontal", MESH_MAX), ("HXT", 1.7), ("Delaunay", 1.6)]


def solve(case, acc, algo, hmax):
    doc = App.newDocument("fem")
    try:
        body = doc.addObject("Part::Feature", "torso")
        body.Shape = torso
        ana = ObjectsFem.makeAnalysis(doc, "Analysis")
        solver = ObjectsFem.makeSolverCalculiXCcxTools(doc, "ccx")
        solver.WorkingDir = str(work)
        solver.AnalysisType = "static"
        solver.GeometricalNonlinearity = "linear"
        ana.addObject(solver)
        mat = ObjectsFem.makeMaterialSolid(doc, "PLA")
        mat.Material = {"Name": "PLA (FDM)", "YoungsModulus": "3500 MPa", "PoissonRatio": "0.36", "Density": "1240 kg/m^3"}
        ana.addObject(mat)
        mesh = ObjectsFem.makeMeshGmsh(doc, "mesh")
        mesh.Shape = body
        mesh.CharacteristicLengthMax = f"{hmax} mm"
        mesh.CharacteristicLengthMin = f"{MESH_MIN} mm"
        mesh.ElementOrder = "2nd"
        mesh.SecondOrderLinear = True    # straight-sided tet10: curved mid-nodes invert at the small fillets
        mesh.OptimizeNetgen = True       # remove sliver tets
        mesh.Algorithm3D = algo
        mesh.MeshSizeFromCurvature = 8
        ana.addObject(mesh)
        doc.recompute()
        GmshTools(mesh).create_mesh()
        fix = ObjectsFem.makeConstraintFixed(doc, "fixed")
        fix.References = [(body, SEL["fixed"])]
        ana.addObject(fix)
        a = V(*acc)
        line = doc.addObject("Part::Feature", "dir")
        line.Shape = Part.makeLine(V(0, 0, 0), V(*acc).normalize() * 10)
        for k in ("swing_leg", "neck_head", "battery", "compute", "power"):
            f = ObjectsFem.makeConstraintForce(doc, f"F_{k}")
            f.References = [(body, SEL[k])]
            f.Force = f"{MASS_KG[k] * G * a.Length:.3f} N"
            f.Direction = (line, ["Edge1"])
            f.Reversed = False
            ana.addObject(f)
        sw = ObjectsFem.makeConstraintSelfWeight(doc, "self")
        sw.GravityAcceleration = f"{G * a.Length * 1000:.1f} mm/s^2"
        sw.GravityDirection = V(*acc).normalize()
        ana.addObject(sw)
        doc.recompute()
        fea = ccxtools.FemToolsCcx(ana, solver)
        fea.update_objects()
        fea.setup_working_dir()
        fea.setup_ccx()
        fea.purge_results()
        fea.write_inp_file()
        fea.ccx_run()
        fea.load_results()
        res = [o for o in doc.Objects if o.isDerivedFrom("Fem::FemResultObject")]
        if not res or not res[0].vonMises:
            return None
        res = res[0]
        vm = max(res.vonMises)
        i = list(res.vonMises).index(vm)
        pk = mesh.FemMesh.getNodeById(res.NodeNumbers[i])
        # 99.9th percentile too: single-node peaks at re-entrant corners are mesh-sensitive
        p999 = sorted(res.vonMises)[int(0.999 * (len(res.vonMises) - 1))]
        return dict(max_von_mises_MPa=round(vm, 2), p99_9_von_mises_MPa=round(p999, 2),
                    max_displacement_mm=round(max(res.DisplacementLengths), 3),
                    peak_at_mm=[round(pk.x, 1), round(pk.y, 1), round(pk.z, 1)], nodes=mesh.FemMesh.NodeCount,
                    mesher=f"gmsh {algo} {MESH_MIN}-{hmax} mm tet10")
    finally:
        App.closeDocument(doc.Name)


for case, (acc, allow) in CASES.items():
    r = None
    for algo, hmax in MESHERS:
        r = solve(case, acc, algo, hmax)
        if r:
            break
        print(f"{case}: mesh {algo} {hmax} rejected by ccx, retrying", flush=True)
    assert r, f"{case}: no mesh accepted"
    r.update(allowable_MPa=allow, safety_factor_vs_25MPa=round(25.0 / r["max_von_mises_MPa"], 2), ok=r["max_von_mises_MPa"] <= allow)
    results[case] = r
    print(f"{case}: von Mises max {r['max_von_mises_MPa']} MPa (99.9% {r['p99_9_von_mises_MPa']}) at {r['peak_at_mm']}, "
          f"disp max {r['max_displacement_mm']} mm, {r['nodes']} nodes, {r['mesher']} -> {'OK' if r['ok'] else 'OVER'} (allow {allow})", flush=True)

(REPO / "analysis" / "fem_torso_results.json").write_text(json.dumps(dict(
    model="torso spine+deck+bay fused, PLA E=3.5 GPa nu=0.36, Gmsh tet10 "
          f"{MESH_MIN}-{MESH_MAX} mm, fixed at the left yaw servo contacts", masses_kg=MASS_KG, cases=results), indent=1))
print("written analysis/fem_torso_results.json", flush=True)
os._exit(0 if all(r["ok"] for r in results.values()) else 1)
