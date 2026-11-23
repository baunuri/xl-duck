"""Add a GuiDocument.xml to a headless-built FCStd so the GUI opens it with every object visible and
coloured (freecadcmd saves none, and the GUI then shows everything hidden). Last step of build_all.sh.

    python3 cad/gui_view.py cad/xl_duck_rx_layout.FCStd
"""
import json
import re
import sys
import zipfile
from pathlib import Path

# first matching name prefix wins; everything else keeps FreeCAD's default grey
COLORS = [("bracket_", (0.95, 0.55, 0.15)), ("foot_", (0.8, 0.12, 0.1)), ("RX28", (0.24, 0.24, 0.27)),
          ("_2XL", (0.2, 0.35, 0.8)), ("XL430", (0.15, 0.15, 0.15)), ("envelope_", (0.93, 0.93, 0.9)), ("bearing_", (0.75, 0.75, 0.8))]
MATERIALS = {"white": (0.93, 0.93, 0.9), "orange": (0.95, 0.4, 0.1), "yellow": (0.95, 0.75, 0.1), "grey": (0.6, 0.6, 0.6), "black": (0.12, 0.12, 0.12), "red": (0.8, 0.12, 0.1)}  # as in the sim
LAYOUT = Path(__file__).parent / "robot_layout_rx.json"   # brackets with a "material" (shell, head) take its colour;
# FCStd names them bracket_<name> or bracket_torso_<name>


def rgba(c):
    r, g, b = (round(v * 255) for v in c)
    return (r << 24) | (g << 16) | (b << 8)


VIS = '<Property name="Visibility" type="App::PropertyBool" status="1"><Bool value="{}"/></Property>'
GROUP_EXT = {"App::Part": "Gui::ViewProviderOriginGroupExtension", "Assembly::AssemblyObject": "Gui::ViewProviderOriginGroupExtension",
             "Assembly::JointGroup": "Gui::ViewProviderGroupExtension"}
JOINT_VP = {"Joint": "ViewProviderJoint", "GroundedJoint": "ViewProviderGroundedJoint"}   # cad/assemble_rx.py's joints


def other_view_provider(name, typ, proxy):
    """Assembly pieces (cad/assemble_rx.py): groups with their extension, joints with their Python view
    provider (as the GUI saves them), origins hidden; None for shapes."""
    if typ in GROUP_EXT:
        ext, props = GROUP_EXT[typ], [VIS.format("true")]
    elif proxy in JOINT_VP:
        ext = "Gui::ViewProviderSuppressibleExtensionPython" if proxy == "Joint" else None
        props = [f'<Property name="Proxy" type="App::PropertyPythonObject" status="1"><Python value="bnVsbA==" encoded="yes" '
                 f'module="JointObject" class="{JOINT_VP[proxy]}"/></Property>', VIS.format("true")]
    elif typ.startswith("App::"):          # origins, axes, planes
        ext, props = None, [VIS.format("false")]
    else:
        return None
    exts = f' Extensions="True"><Extensions Count="1"><Extension type="{ext}" name="{ext.split("::")[1]}"></Extension></Extensions>' if ext else ">"
    return (f'<ViewProvider name="{name}" expanded="0"{exts}<Properties Count="{len(props)}" TransientCount="0">'
            + "".join(props) + "</Properties></ViewProvider>")


def color(name, own):
    """An object's colour: its layout material, else the first matching name prefix (None = FreeCAD grey)."""
    return (own.get(re.sub(r"^bracket_", "", name)) or own.get(re.sub(r"^bracket_(torso_)?", "", name))
            or next((c for p, c in COLORS if name.startswith(p)), None))


def own_colors():
    if not LAYOUT.exists():
        return {}
    return {b["name"]: MATERIALS[b["material"]]
            for b in json.loads(LAYOUT.read_text())["brackets"] if b.get("material") in MATERIALS}


def view_provider(name, own):
    props = [VIS.format("false" if name == "envelope_head" else "true")]   # the head's envelope: hidden (the shell is the shape)
    c = color(name, own)
    if c:
        props.append(f'<Property name="ShapeColor" type="App::PropertyColor" status="1"><PropertyColor value="{rgba(c)}"/></Property>')
    if name.startswith("envelope_"):   # outer envelopes (layout studies): see-through
        props.append('<Property name="Transparency" type="App::PropertyPercent" status="1"><Integer value="80"/></Property>')
    # FreeCAD 1.1 skips a view provider's properties unless its extension block is there too
    return (f'<ViewProvider name="{name}" expanded="0" Extensions="True"><Extensions Count="1">'
            '<Extension type="Gui::ViewProviderFaceTexture" name="ViewProviderFaceTexture"></Extension></Extensions>'
            f'<Properties Count="{len(props)}" TransientCount="0">'
            + "".join(props) + "</Properties></ViewProvider>")


def main(path):
    path = Path(path)
    with zipfile.ZipFile(path) as z:
        files = {i: z.read(i) for i in z.namelist() if i != "GuiDocument.xml"}
    own = own_colors()
    doc_xml = files["Document.xml"].decode()
    objs = re.findall(r'<Object type="([^"]+)" name="([^"]+)"', doc_xml)
    data = doc_xml.split("<ObjectData", 1)[1]
    proxy = dict(re.findall(r'<Object name="([^"]+)"[^>]*>(?:(?!</Object>).)*?module="JointObject" class="([^"]+)"', data, re.S))
    names = [n for _, n in objs]
    gui = ("<?xml version='1.0' encoding='utf-8'?>\n<Document SchemaVersion=\"1\" HasExpansion=\"1\"><Expand/>"
           f'<ViewProviderData Count="{len(names)}">'
           + "".join(other_view_provider(n, t, proxy.get(n)) or view_provider(n, own) for t, n in objs)
           + '</ViewProviderData><Camera settings=""/></Document>\n')
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for i, data in files.items():
            z.writestr(i, data)
        z.writestr("GuiDocument.xml", gui)
    tmp.replace(path)
    print(f"{path.name}: GuiDocument.xml with {len(names)} visible objects")


if __name__ == "__main__":
    assert rgba((1, 0, 0)) == 0xFF000000 and rgba((0, 0, 1)) == 0x0000FF00
    main(sys.argv[1])
