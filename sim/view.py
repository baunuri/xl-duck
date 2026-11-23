"""Interactive MuJoCo viewer, starting in the fitted "home" stance with the actuators holding it.

    .venv/bin/python sim/view.py        (run sim/build_mjcf.py first)
"""
from pathlib import Path

import mujoco
import mujoco.viewer

m = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parent / "scene.xml"))
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
mujoco.viewer.launch(m, d)
