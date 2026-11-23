"""Group the RX layout into its kinematic links and join them: an Assembly with one App::Part per link (servo
bodies, brackets, shells, bearings, electronics riding on it), the trunk grounded, and a Revolute joint per
robot joint on its axis, limited to the sim's range. Drag a link, or set a joint's Offset/angle, to pose it.
Run by cad/build_all.sh after the sim (it reads the joint ranges from sim/xl_duck_rx.xml), before gui_view.py
(which writes the joints' view providers); rerun it after building one stage on its own, since the stages
re-add their objects at the document root:

    FreeCAD freecadcmd cad/assemble_rx.py && python3 cad/gui_view.py cad/xl_duck_rx_layout.FCStd
"""
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import FreeCAD as App
import JointObject

REPO = Path(__file__).resolve().parent.parent if "__file__" in dir() else Path.cwd()
L = json.loads((REPO / "cad" / "robot_layout_rx.json").read_text())
RANGE = {j.get("name"): [float(v) for v in j.get("range").split()]
         for j in ET.parse(REPO / "sim" / "xl_duck_rx.xml").iter("joint") if j.get("range")}
V = App.Vector

link_of = {k: s["link"] for k, s in L["servos"].items()}
link_of.update({b["name"]: b["link"] for b in L["brackets"]})
# objects the layout JSON doesn't list: where they ride
EXTRA = {"foot_left": "left_ankle", "foot_right": "right_ankle", "envelope_head": "head_roll", "envelope_body": "trunk",
         "bearing_yaw": "head_yaw", "bearing_roll": "head_roll", "bearing_jaw": "mouth"}   # bearings: with their outer ring


def link_for(o):
    n = o.Name
    for key in (n, n.replace("RX28_", ""), n.replace("bracket_", ""), n.replace("bracket_torso_", "")):
        if key in EXTRA:
            return EXTRA[key]
        if key in link_of:
            return link_of[key]
    if n.startswith("bone_"):                        # a bone runs from the parent joint to this one
        return L["joints"][n[5:]]["parent"]
    if n.startswith(("elec_", "bracket_torso_")):
        return "trunk"
    return None


doc = App.openDocument(str(REPO / "cad" / "xl_duck_rx_layout.FCStd"))
# start over: the old assembly, its joints and link parts (their contents go back to the root, not deleted)
old = doc.getObject("Assembly")
if old:
    for o in list(old.Group):                         # (walk the groups: OutListRecursive chokes on link cycles)
        for q in list(getattr(o, "Group", [])):
            if q.TypeId == "App::FeaturePython":      # joints
                doc.removeObject(q.Name)
        if o.TypeId == "App::Part":
            o.Group = []
        doc.removeObject(o.Name)
    doc.removeObject(old.Name)
for o in list(doc.Objects):   # stray origins left from a removed part
    if o.TypeId in ("App::Origin", "App::Line", "App::Plane") and not o.InList:
        doc.removeObject(o.Name)

asm = doc.addObject("Assembly::AssemblyObject", "Assembly")
asm.Label = "xl_duck_rx"
jg = asm.newObject("Assembly::JointGroup", "Joints")
links = ["trunk"] + list(L["joints"])
part = {}
for ln in links:
    p = asm.newObject("App::Part", f"link_{ln}")
    p.Label = ln
    part[ln] = p
unplaced = []
for o in list(doc.Objects):
    if o.TypeId.startswith("Part::"):
        ln = link_for(o)
        if ln in part:
            part[ln].addObject(o)
        else:
            unplaced.append(o.Name)

g = jg.newObject("App::FeaturePython", "Ground_trunk")
JointObject.GroundedJoint(g, part["trunk"])
g.Label = "trunk grounded"
for name, j in L["joints"].items():
    jo = jg.newObject("App::FeaturePython", f"joint_{name}")
    JointObject.Joint(jo, 1)                         # Revolute
    jo.Label = f"{name} joint"
    jo.Detach1 = jo.Detach2 = True                   # our own JCS: on the joint axis, not picked off a face
    jo.Reference1 = [part[j["parent"]], ["", ""]]   # FreeCAD 1.1: the reference object is the moving component
    jo.Reference2 = [part[name], ["", ""]]
    plc = App.Placement(V(*j["pos"]), App.Rotation(V(0, 0, 1), V(*j["axis"])))   # JCS z = joint axis (as in the sim)
    jo.Placement1 = jo.Placement2 = plc              # the parts sit at zero pose, so both JCS coincide
    if name in RANGE:
        jo.EnableAngleMin = jo.EnableAngleMax = True
        jo.AngleMin, jo.AngleMax = RANGE[name]
doc.recompute()
res = asm.solve()
moved = [p.Label for p in part.values() if not p.Placement.isIdentity(1e-6)]
doc.save()
print(f"assembly: {len(part)} links, {len(L['joints'])} revolute joints, solve {res}, "
      f"moved by the solve: {moved or 'none'}, not in a link: {unplaced or 'none'}", flush=True)
os._exit(0)
