"""Export the RX layout (every shape, in the colours cad/gui_view.py gives it) to web/cad/xl_duck_rx.glb for the
browser viewer web/cad/index.html. Last step of cad/rebuild.sh; on its own:

    FreeCAD freecadcmd cad/export_web.py
    SRC=cad/xl_duck_rx_skate.FCStd OUT=web/cad/xl_duck_rx_skate.glb FreeCAD freecadcmd cad/export_web.py   # another doc
"""
import json
import os
import struct
import sys
from array import array
from pathlib import Path

import FreeCAD as App

REPO = Path(__file__).resolve().parent.parent if "__file__" in dir() else Path.cwd()
sys.path.insert(0, str(REPO / "cad"))
import gui_view  # noqa: E402

TOL = 0.4                                   # tessellation deviation, mm
GREY = (0.8, 0.8, 0.8)                      # FreeCAD's default shape colour
OUT = REPO / os.environ.get("OUT", "web/cad/xl_duck_rx.glb")      # env overrides: SRC=cad/x.FCStd OUT=web/cad/x.glb

doc = App.openDocument(str(REPO / os.environ.get("SRC", "cad/xl_duck_rx_layout.FCStd")))
own = gui_view.own_colors()
mats, meshes, nodes, views, accs = {}, [], [], [], []


def view(arr, target):
    views.append({"buffer": 0, "byteOffset": 0, "byteLength": 0, "target": target, "_a": arr})
    return len(views) - 1


for o in doc.Objects:
    if not o.TypeId.startswith("Part::") or o.Name.startswith("bone_") or o.Shape.isNull() or not o.Shape.Faces:
        continue
    p, t = array("f"), array("I")
    for f in o.Shape.Faces:                 # per face: hard edges between faces, smooth within one
        pts, tris = f.tessellate(TOL)
        base = len(p) // 3
        for v in pts:
            p.extend((v.x, v.y, v.z))
        for a, b, c in tris:
            t.extend((base + a, base + b, base + c))
    if not t:
        continue
    c = tuple(o.Color[:3]) if "Color" in o.PropertiesList else gui_view.color(o.Name, own) or GREY   # own Color property wins
    see = o.Name.startswith("envelope_")
    key = (c, see)
    if key not in mats:
        mats[key] = {"pbrMetallicRoughness": {"baseColorFactor": [*c, 0.2 if see else 1.0], "metallicFactor": 0.0,
                                              "roughnessFactor": 0.6},
                     **({"alphaMode": "BLEND", "doubleSided": True} if see else {})}
    xs, ys, zs = p[0::3], p[1::3], p[2::3]
    accs.append({"bufferView": view(p, 34962), "componentType": 5126, "count": len(p) // 3, "type": "VEC3",
                 "min": [min(xs), min(ys), min(zs)], "max": [max(xs), max(ys), max(zs)]})
    accs.append({"bufferView": view(t, 34963), "componentType": 5125, "count": len(t), "type": "SCALAR"})
    meshes.append({"primitives": [{"attributes": {"POSITION": len(accs) - 2}, "indices": len(accs) - 1,
                                   "material": list(mats).index(key)}]})
    nodes.append({"name": o.Label, "mesh": len(meshes) - 1})

blob = bytearray()
for v in views:
    v["byteOffset"] = len(blob)
    data = v.pop("_a").tobytes()
    v["byteLength"] = len(data)
    blob += data + b"\0" * (-len(data) % 4)
# FreeCAD is z-up in mm, glTF y-up in m: one root node turns it
gltf = {"asset": {"version": "2.0", "generator": "cad/export_web.py"}, "scene": 0,
        "scenes": [{"nodes": [len(nodes)]}],
        "nodes": nodes + [{"name": "xl_duck_rx", "children": list(range(len(nodes))),
                           "rotation": [-0.7071068, 0, 0, 0.7071068], "scale": [0.001] * 3}],
        "meshes": meshes, "materials": list(mats.values()), "accessors": accs, "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}]}
js = json.dumps(gltf, separators=(",", ":")).encode()
js += b" " * (-len(js) % 4)
OUT.parent.mkdir(exist_ok=True)
with open(OUT, "wb") as fh:
    fh.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)))
    fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
    fh.write(struct.pack("<II", len(blob), 0x004E4942) + blob)
print(f"{OUT.relative_to(REPO)}: {len(nodes)} parts, {sum(a['count'] for a in accs[1::2]) // 3} triangles, "
      f"{OUT.stat().st_size / 1e6:.1f} MB", flush=True)
os._exit(0)
