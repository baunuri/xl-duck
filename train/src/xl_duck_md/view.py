"""Look at the collision geometry robot.py builds, over the faded visual model.

    cd train && .venv/bin/python -m xl_duck_md.view allcollisions     # walk | groundcontact | allcollisions
    .venv/bin/python -m xl_duck_md.view allcollisions --render out.png  # stills instead of the viewer

Colours: RX-28 housings red, other collision hulls blue, feet green, self-collision-only (walk) yellow. In the viewer,
toggle geom groups with the number keys: 2 = visual meshes, 3 = collision hulls.
"""
import argparse

import mujoco
import mujoco.viewer
import numpy as np

from xl_duck_md import robot as R

COLOURS = {"servo": (0.9, 0.2, 0.2, 0.75), "hull": (0.25, 0.45, 0.95, 0.55), "foot": (0.2, 0.8, 0.3, 0.8),
           "self": (0.95, 0.8, 0.15, 0.7)}


def model(family: str) -> mujoco.MjModel:
    spec = {"walk": R.get_walk_spec, "groundcontact": R.get_standup_spec, "allcollisions": R.get_allcollisions_spec}[family]()
    for g in spec.geoms:
        if g.group == 2:
            g.rgba = [0.8, 0.8, 0.8, 0.15]                 # faded visual model
        elif g.contype or g.conaffinity:
            kind = ("servo" if g.name.endswith(R.SERVO_GEOM_SUFFIX) else "foot" if g.name.endswith("foot_collision")
                    else "self" if g.contype == 2 else "hull")
            g.rgba, g.group = list(COLOURS[kind]), 3
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.5, 0.5, 0.01], rgba=[0.3, 0.3, 0.32, 1])
    spec.worldbody.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1], diffuse=[0.9, 0.9, 0.9])
    return spec.compile()


def home(m: mujoco.MjModel, d: mujoco.MjData) -> None:
    d.qpos[2] = R.HOME_Z
    d.qpos[3] = 1.0
    for name, q in R.rx.HOME_JOINTS_RX.items():
        if name != "mouth":
            d.qpos[m.jnt_qposadr[m.joint(name).id]] = q
    mujoco.mj_forward(m, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family", nargs="?", default="allcollisions", choices=("walk", "groundcontact", "allcollisions"))
    ap.add_argument("--render", metavar="PNG", help="write front / side / back / top stills side by side")
    args = ap.parse_args()
    m = model(args.family)
    d = mujoco.MjData(m)
    home(m, d)
    if not args.render:
        with mujoco.viewer.launch_passive(m, d) as v:
            v.opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]      # 0 floor, 2 visual, 3 collision
            v.cam.lookat[:], v.cam.distance = d.xpos[1], 0.6
            while v.is_running():
                v.sync()
        return
    import imageio
    r = mujoco.Renderer(m, 400, 400)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]
    tiles = []
    for az, el in ((180, -10), (90, -10), (0, -10), (90, -89)):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = d.xpos[1] + [0, 0, 0.04]
        cam.distance, cam.azimuth, cam.elevation = 0.8, az, el
        r.update_scene(d, cam, opt)
        tiles.append(r.render())
    imageio.imwrite(args.render, np.concatenate(tiles, axis=1))
    print(args.render)


if __name__ == "__main__":
    main()
