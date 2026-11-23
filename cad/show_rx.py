"""Open the RX layout in the FreeCAD GUI, visible and coloured (headless saves carry no view data).

    exec(open("cad/show_rx.py").read())   # from the repo root
"""
import FreeCAD as App
import FreeCADGui as Gui

PATH = "cad/xl_duck_rx_layout.FCStd"
COLORS = {"bracket_": (0.95, 0.55, 0.15), "foot_": (0.95, 0.75, 0.2), "RX28": (0.55, 0.55, 0.58),
          "_2XL": (0.2, 0.35, 0.8), "XL430": (0.15, 0.15, 0.15)}

if "xl_duck_rx_layout" in App.listDocuments():
    App.closeDocument("xl_duck_rx_layout")
doc = App.openDocument(PATH)
for o in doc.Objects:
    o.Visibility = True
    if o.ViewObject:
        o.ViewObject.Visibility = True
        for prefix, c in COLORS.items():
            if o.Name.startswith(prefix):
                o.ViewObject.ShapeColor = c
Gui.activeDocument().activeView().viewIsometric()
Gui.SendMsgToActiveView("ViewFit")
