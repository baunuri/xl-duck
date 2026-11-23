#!/bin/sh
# Full RX build: legs layout, neck + head, then the torso (it reads and extends the layout's JSON), then the sim.
set -e
cd "$(dirname "$0")/.."
FC=${FREECAD:-$HOME/Downloads/FreeCAD_1.1.1-Linux-x86_64-py311.AppImage}
"$FC" freecadcmd cad/build_layout_rx.py
"$FC" freecadcmd cad/build_head_rx.py
"$FC" freecadcmd cad/build_torso_rx.py
DISPLAY=${DISPLAY:-:1} .venv/bin/python sim/build_mjcf.py --layout cad/robot_layout_rx.json --name xl_duck_rx   # display: stance snapshot
"$FC" freecadcmd cad/assemble_rx.py   # links -> App::Parts in an Assembly, revolute joints (needs the sim's ranges)
python3 cad/gui_view.py cad/xl_duck_rx_layout.FCStd   # GUI opens it visible + coloured
