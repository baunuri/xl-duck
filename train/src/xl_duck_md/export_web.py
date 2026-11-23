"""Export what web/playground (the browser MuJoCo player) needs: physics models, robot visuals, policies, config.

    cd train && .venv/bin/python -m xl_duck_md.export_web                      # newest checkpoint of each task
    .venv/bin/python -m xl_duck_md.export_web --walk logs/rsl_rl/velocity/<run>/model_N.pt --stand <ckpt>
    .venv/bin/python -m xl_duck_md.export_web --parity                         # + parity_ref.json for parity.mjs
    .venv/bin/python -m xl_duck_md.export_web --int8                           # + walk_w8 / walk_w8a8 (quant.py)
    .venv/bin/python -m xl_duck_md.export_web --skate logs/rsl_rl/skate/<run>/model_N.pt   # only add / refresh the
                       skating policy (skate.mjb with the CAD sole / hubs / tires as meshes, skate.onnx) in the existing
                       playground.json; the other policies stay as exported

Writes web/playground/assets/:
  <family>.mjb       robot.sim_spec(family) (play.py's model) without the visual meshes, saved as MJB, so the
                     browser (same MuJoCo version, 3.16) steps the same compiled model. The visual geoms are
                     contype 0 / density 0 and the MJCF has inertiafromgeom=false: removing them changes no
                     physics (asserted below on masses / inertias / contact settings).
  robot_vis.json/bin the visual meshes per body (A1 playground format), drawn at the bodies' poses
  <task>.onnx        rsl_rl actor with the obs normalizer baked in: obs (1, 61) -> action (1, 14)
  playground.json    joint addresses, home, goal clamp (joint ranges), RX-28 constants, start states per family
                     (play.py Robot.reset), policies.
A task (play.py EXPERIMENT: walk / stand / velstand) is exported when it has a checkpoint; velstand appears in the
app's menu as soon as logs/rsl_rl/velstand has one.
"""
import argparse
import glob
import json
import os
import re
from pathlib import Path

import mujoco
import numpy as np
import torch

from xl_duck_md import robot as R
from xl_duck_md.play import CMD_MAX, DECIMATION, DT, EXPERIMENT, FAMILY, START_RPY, Policy, Robot, latest_ckpt

OUT = Path(__file__).resolve().parents[3] / "web" / "playground" / "assets"


def is_visual(m, g):
    return m.geom_group[g] == 2 and not (m.geom_contype[g] or m.geom_conaffinity[g])


def physics_mjb(family, path, extra=None):
    """sim_spec(family) minus its visual geoms (and the meshes only they use), saved as MJB. extra(spec): adds geoms
    for the page to draw after the checks (non-colliding, massless: no physics)."""
    full = R.sim_model(family, DT)
    spec = R.sim_spec(family)
    used = set()
    for g in list(spec.geoms):
        if g.group == 2 and not (g.contype or g.conaffinity):
            spec.delete(g)
        elif g.type == mujoco.mjtGeom.mjGEOM_MESH:
            used.add(g.meshname)
    for msh in list(spec.meshes):
        if msh.name not in used:
            spec.delete(msh)
    m = spec.compile()
    m.opt.timestep = DT
    for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat", "jnt_range", "dof_armature", "dof_damping",
              "dof_frictionloss", "qpos0"):
        assert np.array_equal(getattr(m, f), getattr(full, f)), f
    coll = [g for g in range(full.ngeom) if not is_visual(full, g)]
    for f in ("geom_contype", "geom_conaffinity", "geom_condim", "geom_priority", "geom_friction", "geom_solref",
              "geom_solimp", "geom_margin", "geom_size", "geom_bodyid"):
        assert np.array_equal(getattr(m, f), getattr(full, f)[coll]), f
    assert m.nexclude == full.nexclude and m.nsensor == full.nsensor and m.nu == 0
    if extra:
        extra(spec)
        m = spec.compile()
        m.opt.timestep = DT
    mujoco.mj_saveModel(m, str(path), None)
    return full


def visuals(m):
    """Visual geoms per body as robot_vis.json + .bin (float32 verts, uint32 faces), deduplicated by mesh."""
    geoms, chunks, off, seen = [], [], 0, {}
    for g in range(m.ngeom):
        if not is_visual(m, g) or m.geom_bodyid[g] == 0:
            continue
        rgba = (m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]).tolist()
        if rgba[3] == 0:
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            i = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
            f = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            i = ("box", *m.geom_size[g].round(6))
            v = (np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1], indexing="ij")).reshape(3, -1).T * m.geom_size[g])
            f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                          [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        else:
            raise ValueError(f"visual geom type {m.geom_type[g]} not exported")
        if i not in seen:
            vb, fb = v.astype("<f4").tobytes(), f.astype("<u4").tobytes()
            seen[i] = (off, off + len(vb), len(v), len(f))
            chunks += [vb, fb]
            off += len(vb) + len(fb)
        vo, fo, nv, nf = seen[i]
        geoms.append(dict(body=m.body(m.geom_bodyid[g]).name, pos=m.geom_pos[g].tolist(), quat=m.geom_quat[g].tolist(),
                          rgba=rgba, vert_offset=vo, nvert=nv, face_offset=fo, nface=nf))
    return {"geoms": geoms}, b"".join(chunks)


SKATE_STL = Path(__file__).resolve().parents[3] / "cad" / "print"   # cad/build_skate_rx.py's STLs, mm, skate frame


def skate_meshes(spec):
    """The skate parts as the page draws them (group 1 meshes, no contact, no mass): the sole on each foot (STL frame:
    ground at z 0, so the foot site, the old pad bottom, is at z = ground_offset), hub + tire on each wheel body
    (STL frame: the wheel's, axle along y), so the wheels visibly spin."""
    rgba = dict(skate_sole=[0.86, 0.87, 0.9, 1], skate_hub=[0.95, 0.55, 0.15, 1], skate_tire=[0.14, 0.14, 0.16, 1])
    for n in rgba:
        spec.add_mesh(name=n, file=str(SKATE_STL / f"{n}.stl"), scale=[1e-3] * 3)
    vis = lambda body, n, pos: body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=n, pos=pos, rgba=rgba[n], group=1,
                                             contype=0, conaffinity=0, density=0, mass=0)   # noqa: E731
    for foot in ("ankle_left", "ankle_right"):
        b = spec.body(foot)
        site = next(x for x in b.sites if x.name.endswith("_foot"))
        vis(b, "skate_sole", (np.array(site.pos) - [0, 0, R.SKATE_DZ]).tolist())
    for w in ("LFwheel", "LRwheel", "RFwheel", "RRwheel"):
        for n in ("skate_hub", "skate_tire"):
            vis(spec.body(w), n, [0, 0, 0])


def export_skate(ckpt):
    """Add / refresh the skating policy in the existing playground.json (skate.mjb + skate.onnx)."""
    path = OUT / "playground.json"
    cfg = json.loads(path.read_text())
    physics_mjb("skate", OUT / "skate.mjb", skate_meshes)
    rob, starts = Robot("skate"), {}
    for s in START_RPY:
        rob.reset(s)
        starts[s] = rob.d.qpos.tolist()
    cfg["models"]["skate"] = dict(file="skate.mjb", qadr=rob.qadr.tolist(), dadr=rob.dadr.tolist(), gyro=int(rob.gyro),
                                  home=rob.home.tolist(), goal_lo=rob.goal_lo.tolist(), goal_hi=rob.goal_hi.tolist(),
                                  starts=starts)
    export_onnx(ckpt, OUT / "skate.onnx")
    from xl_duck_md.tasks.microduck_skate_env_cfg import make_microduck_skate_env_cfg
    ranges = make_microduck_skate_env_cfg().commands["twist"].ranges
    vx = ranges.lin_vel_x
    cfg["policies"]["skate"] = {**policy_entry("skate", "skate", ckpt), "vx": list(vx), "wz": ranges.ang_vel_z[1],
                                **({"clock": R.SKATE_SWIZZLE_HZ} if Policy(ckpt).mean.numel() == 63 else {})}   # page: vx only, no head
    path.write_text(json.dumps(cfg, indent=1))
    print(f"skate.mjb ({(OUT / 'skate.mjb').stat().st_size / 1e6:.1f} MB), skate.onnx <- {ckpt}; vx {vx}")


class Actor(torch.nn.Module):
    """play_mujoco.Policy as one graph: (obs - mean) / (std + 1e-2) -> ELU MLP."""

    def __init__(self, pol):
        super().__init__()
        self.mlp = pol.mlp
        self.register_buffer("mean", pol.mean.reshape(1, -1).float())
        self.register_buffer("den", (pol.std + 1e-2).reshape(1, -1).float())

    def forward(self, obs):
        return self.mlp((obs - self.mean) / self.den)


class EstActor(torch.nn.Module):
    """A MICRODUCK_CENET net (play_mujoco.Policy with .enc) as one graph: the last H raw obs frames, oldest first,
    flattened (1, H * D) -> normalize each -> estimator (v_hat, latent mean) -> its normalizer -> actor."""

    def __init__(self, pol):
        super().__init__()
        self.mlp, self.enc, self.heads, self.H = pol.mlp, pol.enc, torch.nn.ModuleList(pol.heads), pol.hist_len
        D = pol.mean.numel()
        self.register_buffer("mean", pol.mean.reshape(1, 1, D).float())
        self.register_buffer("den", (pol.std + 1e-2).reshape(1, 1, D).float())
        fm = pol.sd.get("feat_normalizer._mean"); fs = pol.sd.get("feat_normalizer._std")
        n = sum(h.out_features for h in pol.heads)
        self.register_buffer("fmean", (fm if fm is not None else torch.zeros(n)).reshape(1, -1).float())
        self.register_buffer("fden", ((fs + 1e-2) if fs is not None else torch.ones(n)).reshape(1, -1).float())

    def forward(self, obs):
        x = (obs.reshape(1, self.H, -1) - self.mean) / self.den
        f = self.enc(x.reshape(1, -1))
        feat = (torch.cat([h(f) for h in self.heads], 1) - self.fmean) / self.fden
        return self.mlp(torch.cat([x[:, -1], feat], 1))


def export_onnx(ckpt, path):
    pol = Policy(ckpt)
    if pol.enc is not None:   # estimator net: input = the last hist_len obs frames (the page keeps them, sim.js)
        actor = EstActor(pol).eval()
        frames = [torch.randn(pol.mean.numel()) * 0.3 for _ in range(pol.hist_len)]
        frames[0][34:48] = 0
        for fr in [frames[0]] + frames[1:]:
            want = pol(fr.numpy())
        obs = torch.cat(frames)[None]
        assert torch.allclose(actor(obs)[0], torch.as_tensor(want), atol=1e-5)
        torch.onnx.export(actor, (obs,), str(path), input_names=["obs"], output_names=["action"], dynamo=False,
                          opset_version=17)
        return pol.hist_len
    actor = Actor(pol).eval()
    obs = torch.randn(1, pol.mean.numel()) * 0.3
    assert torch.allclose(actor(obs)[0], torch.as_tensor(pol(obs[0].numpy())), atol=1e-6)
    torch.onnx.export(actor, (obs,), str(path), input_names=["obs"], output_names=["action"], dynamo=False,
                      opset_version=17)


def parity_ref(tasks, secs=4.0):
    """play.py's Robot + torch Policy, per task from its default start: trunk pos/quat, joints, actions per policy
    step. parity.mjs runs the browser loop on the same and compares."""
    out = {}
    for task, ckpt in tasks.items():
        rob, pol = Robot(task), Policy(ckpt)
        start = "back" if task == "stand" else "stand"
        cmd = np.zeros(3) if task == "stand" else np.array([0.2, 0.0, 0.0])
        rob.reset(start)
        steps = []
        for _ in range(int(secs / (DT * DECIMATION))):
            o = rob.obs(cmd)
            rob.step(pol, cmd)
            steps.append(dict(obs=o.tolist(), act=rob.last.tolist(), qpos=rob.d.qpos.tolist()))
        out[task] = dict(start=start, cmd=cmd.tolist(), steps=steps)
    return out


# head_pose command (obs 51:55) final curriculum range, rad: neck_pitch, head_pitch, head_yaw, head_roll
# (microduck_velocity_env_cfg head_pose_range); every policy family tracks it
HEAD_RANGE = [[-0.87, 1.10], [-1.10, 1.10], [-1.40, 1.40], [-0.31, 0.31]]


def body_range(kind):
    """Trained body-pose command range (obs 55:61, standing only) as {z: [lo, hi] m, angle: rad} for the web's
    body sliders; None for policies trained without body control (walk, one_*)."""
    if kind == "stand":
        from xl_duck_md.tasks import microduck_standup_env_cfg as c
        return dict(z=[-c.BODY_CMD_MAX_Z_DOWN, c.BODY_CMD_MAX_Z_UP], angle=c.BODY_CMD_MAX_ANGLE)
    if kind == "velstand":
        from xl_duck_md.tasks import microduck_velstand_env_cfg as c
        return dict(z=list(c.BODY_CMD_Z_RANGE), angle=c.BODY_CMD_MAX_ANGLE)
    return None


def policy_entry(name, family, ckpt, body=None):
    it = re.fullmatch(r"model_(\d+)", Path(ckpt).stem)
    return dict(file=f"{name}.onnx", family=family, ckpt=os.path.relpath(ckpt), run=Path(ckpt).parent.name,
                iteration=int(it[1]) if it else None, body=body)


def main():
    ap = argparse.ArgumentParser()
    for t in EXPERIMENT:
        ap.add_argument(f"--{t}", metavar="CKPT", help=f"default: newest under logs/rsl_rl/{EXPERIMENT[t]}")
    ap.add_argument("--parity", action="store_true", help="also write parity_ref.json (play.py run) for parity.mjs")
    ap.add_argument("--int8", action="store_true", help="also <walk policy>_w8 / _w8a8: quantized (quant.py), for every "
                    "walk-model policy (walk and --extra)")
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=CKPT",
                    help="another policy in the menu, e.g. walk_small=logs/distill/walk_small_128_128_64.pt; a name starting "
                    "stand_ runs on the stand model (stand_small pairs with walk_small in the web's auto small), one_ on the "
                    "velstand model (the single walk + get-up policy)")
    ap.add_argument("--skate", metavar="CKPT", help="only add / refresh the skating policy in the existing playground.json")
    ap.add_argument("--add", action="append", default=[], metavar="NAME=CKPT",
                    help="only add / refresh walk-model policies in the existing playground.json (estimator nets too)")
    args = ap.parse_args()
    if args.skate:
        return export_skate(args.skate)
    if args.add:
        path = OUT / "playground.json"
        cfg = json.loads(path.read_text())
        fam, servo = "walk", None
        if R.BACKLASH:   # the net's own training model: backlash, its COM (MICRODUCK_COM_X) and, with MICRODUCK_SERVO_FIT, the fitted
            # servo (hinge ranges here, the servo constants in the policy entry); without backlash: the page's walk model
            fam = "walkfit" if R.SERVO_FIT else f"walk_com{round(1000 * R.COM_X)}"
            physics_mjb("walk", OUT / f"{fam}.mjb")
            rob = Robot("walk")
            starts = {}
            for s in START_RPY:
                rob.reset(s)
                starts[s] = rob.d.qpos.tolist()
            blq, bld = [-1] * 14, [-1] * 14
            for k, j in enumerate(rob.bl):
                blq[j], bld[j] = int(rob.bl_q[k]), int(rob.bl_d[k])
            cfg["models"][fam] = dict(file=f"{fam}.mjb", qadr=rob.qadr.tolist(), dadr=rob.dadr.tolist(), blq=blq, bld=bld,
                                      gyro=int(rob.gyro), home=rob.home.tolist(), goal_lo=rob.goal_lo.tolist(),
                                      goal_hi=rob.goal_hi.tolist(), starts=starts)
            servo = None if not R.SERVO_FIT else dict(kp=(R.rx.RX_KP * R.KP_V).tolist(), kd=(R.rx.RX_KD * R.KD_V).tolist(), deadband=float(R.DEADBAND),
                         stall=R.rx.RX_STALL * R.STALL_X, v0=R.rx.RX_V0 * R.V0_X)
            print(f"{fam}.mjb (backlash, COM +{1000 * R.COM_X:g} mm" + (f", fitted servo model, {R.SUPPLY_V or 15.2:g} V)" if R.SERVO_FIT else ")"))
        for spec in args.add:
            name, ck = spec.split("=", 1)
            hist = export_onnx(ck, OUT / f"{name}.onnx")
            cfg["policies"][name] = {**policy_entry(name, fam, ck), **({"hist": hist} if hist else {}),
                                     **({"servo": servo} if servo else {})}
            print(f"{name}.onnx <- {ck}" + (f" (estimator, {hist}-frame history)" if hist else ""))
        path.write_text(json.dumps(cfg, indent=1))
        return
    tasks = {}
    for t in EXPERIMENT:
        ckpt = getattr(args, t)
        if not ckpt and glob.glob(f"logs/rsl_rl/{EXPERIMENT[t]}/*/model_*.pt"):
            ckpt = latest_ckpt(t)
        if ckpt:
            tasks[t] = ckpt
    OUT.mkdir(parents=True, exist_ok=True)
    families = sorted({FAMILY[t] for t in tasks})
    cfg = dict(dt=DT, decimation=DECIMATION, joint_order=R.JOINT_ORDER, cmd_max=CMD_MAX, stand_z=R.STAND_Z,
               kp=R.rx.RX_KP, kd=R.rx.RX_KD, stall=R.rx.RX_STALL, v0=R.rx.RX_V0, starts=list(START_RPY), models={},
               policies={}, head_range=HEAD_RANGE,
               # the firmware's Sit (duck.ino): glide to stance, hold, squat, then the sit on the battery cradle (ticks each)
               sit=dict(segs=[25, 25, 50, 50], squat=[R.SIT_SQUAT_JOINTS[j] for j in R.JOINT_ORDER],
                        cradle=[R.SIT_CRADLE_JOINTS[j] for j in R.JOINT_ORDER]))
    for fam in families:
        full = physics_mjb(fam, OUT / f"{fam}.mjb")
        rob = Robot(next(t for t in tasks if FAMILY[t] == fam))
        starts = {}
        for s in START_RPY:
            rob.reset(s)
            starts[s] = rob.d.qpos.tolist()
        cfg["models"][fam] = dict(file=f"{fam}.mjb", qadr=rob.qadr.tolist(), dadr=rob.dadr.tolist(),
                                  gyro=int(rob.gyro), home=rob.home.tolist(), goal_lo=rob.goal_lo.tolist(),
                                  goal_hi=rob.goal_hi.tolist(), starts=starts)
        print(f"{fam}.mjb: {(OUT / f'{fam}.mjb').stat().st_size / 1e6:.1f} MB")
    # backlash twins (<family>_bl): the same models with robot.py's backlash hinges, for the page's backlash toggle
    R.BACKLASH = True; R._xml.cache_clear()
    for fam in families:
        physics_mjb(fam, OUT / f"{fam}_bl.mjb")
        rob = Robot(next(t for t in tasks if FAMILY[t] == fam))
        starts = {}
        for s in START_RPY:
            rob.reset(s)
            starts[s] = rob.d.qpos.tolist()
        blq, bld = [-1] * 14, [-1] * 14
        for k, j in enumerate(rob.bl):
            blq[j], bld[j] = int(rob.bl_q[k]), int(rob.bl_d[k])
        cfg["models"][f"{fam}_bl"] = dict(file=f"{fam}_bl.mjb", qadr=rob.qadr.tolist(), dadr=rob.dadr.tolist(),
                                          blq=blq, bld=bld, gyro=int(rob.gyro), home=rob.home.tolist(),
                                          goal_lo=rob.goal_lo.tolist(), goal_hi=rob.goal_hi.tolist(), starts=starts)
        print(f"{fam}_bl.mjb: {(OUT / f'{fam}_bl.mjb').stat().st_size / 1e6:.1f} MB")
    R.BACKLASH = False; R._xml.cache_clear()
    vis, binary = visuals(full)
    (OUT / "robot_vis.json").write_text(json.dumps(vis))
    (OUT / "robot_vis.bin").write_bytes(binary)
    for t, ckpt in tasks.items():
        export_onnx(ckpt, OUT / f"{t}.onnx")
        cfg["policies"][t] = policy_entry(t, FAMILY[t], ckpt, body_range(t))
        print(f"{t}.onnx <- {ckpt}")
    walk_models = {"walk": tasks["walk"]} if "walk" in tasks else {}
    for spec in args.extra:
        name, ckpt = spec.split("=", 1)
        export_onnx(ckpt, OUT / f"{name}.onnx")
        stand = name.startswith("stand_")   # by prefix: stand and velstand now share the allcollisions family
        fam = FAMILY["stand"] if stand else FAMILY["velstand"] if name.startswith("one_") else "walk"
        cfg["policies"][name] = policy_entry(name, fam, ckpt, body_range("stand") if stand else None)
        if not stand:
            walk_models[name] = ckpt
        print(f"{name}.onnx <- {ckpt}")
    if args.int8:
        from xl_duck_md import quant
        for base, ckpt in walk_models.items():
            scales = quant.calibrate(ckpt, "walk")
            for mode in ("w8", "w8a8"):
                actor = quant.QActor(ckpt, mode, scales).eval()
                torch.onnx.export(actor, (torch.randn(1, 61) * 0.3,), str(OUT / f"{base}_{mode}.onnx"),
                                  input_names=["obs"], output_names=["action"], dynamo=False, opset_version=17)
                cfg["policies"][f"{base}_{mode}"] = {**cfg["policies"][base], "file": f"{base}_{mode}.onnx"}
                print(f"{base}_{mode}.onnx <- {ckpt} (int8, {mode})")
    (OUT / "playground.json").write_text(json.dumps(cfg, indent=1))
    if args.parity:
        (OUT / "parity_ref.json").write_text(json.dumps(parity_ref(tasks)))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
