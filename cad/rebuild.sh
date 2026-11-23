#!/bin/sh
# Rebuild only some stages, then regroup + recolour (every stage re-adds its objects at the document root).
#   sh cad/rebuild.sh torso            # one stage: layout | head | torso | sim
#   FAST=1 sh cad/rebuild.sh head      # head without its slow checks (cad/check_head_rx.py)
#   sh cad/rebuild.sh head torso sim
#   sh cad/rebuild.sh layout sim       # (layout pulls in head + torso: they extend its JSON)
set -e
cd "$(dirname "$0")/.."
FC=${FREECAD:-$HOME/Downloads/FreeCAD_1.1.1-Linux-x86_64-py311.AppImage}
# the layout stage rewrites the layout JSON with the legs only: head + torso must follow it
STAGES=$(echo " $* " | sed 's/ layout / layout head torso /')
for s in $STAGES; do
    case $s in
        layout|head|torso) "$FC" freecadcmd "cad/build_${s}_rx.py" | grep -av "%)" ;;
        sim) DISPLAY=${DISPLAY:-:1} .venv/bin/python sim/build_mjcf.py --layout cad/robot_layout_rx.json --name xl_duck_rx ;;
        *) echo "unknown stage: $s (layout | head | torso | sim)"; exit 1 ;;
    esac
done
"$FC" freecadcmd cad/assemble_rx.py | grep -a "assembly:"
python3 cad/gui_view.py cad/xl_duck_rx_layout.FCStd
"$FC" freecadcmd cad/export_web.py | grep -a "glb"
