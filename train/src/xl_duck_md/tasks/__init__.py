# XL-DUCK: MicroDuck's tasks/__init__.py cut to the three tasks of the VelStand pipeline (Velocity -> StandUp
# expert -> VelStand), registered under XlDuckMD-* ids. The runner class is theirs, verbatim.
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner


class MicroduckOnPolicyRunner(VelocityOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        # resolve_symmetry_config injects _env into train_cfg["algorithm"]["symmetry_cfg"]
        # in-place, sharing the same dict object with self.alg.symmetry.  Replace the
        # train_cfg reference with a copy that omits _env so dump_yaml can serialize the
        # config (MjSpec is not picklable), without touching the PPO's internal reference.
        alg = train_cfg.get("algorithm", {})
        sym = alg.get("symmetry_cfg") if isinstance(alg, dict) else None
        if isinstance(sym, dict) and "_env" in sym:
            alg["symmetry_cfg"] = {k: v for k, v in sym.items() if k != "_env"}


from .microduck_velocity_env_cfg import (  # noqa: E402
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
)
from .microduck_standup_env_cfg import (  # noqa: E402
    make_microduck_standup_env_cfg,
    MicroduckStandUpRlCfg,
)
from .microduck_skate_env_cfg import (  # noqa: E402
    make_microduck_skate_env_cfg,
    MicroduckSkateRlCfg,
)
from .microduck_velstand_env_cfg import (  # noqa: E402
    make_microduck_velstand_env_cfg,
    MicroduckVelStandRlCfg,
)

for _name, _make, _rl in (("Velocity", make_microduck_velocity_env_cfg, MicroduckRlCfg),
                          ("StandUp", make_microduck_standup_env_cfg, MicroduckStandUpRlCfg),
                          ("VelStand", make_microduck_velstand_env_cfg, MicroduckVelStandRlCfg),
                          ("Skate", make_microduck_skate_env_cfg, MicroduckSkateRlCfg)):
    for _rough in (False, True):
        register_mjlab_task(
            task_id=f"XlDuckMD-{_name}-{'Rough' if _rough else 'Flat'}",
            env_cfg=_make(rough=_rough),
            play_env_cfg=_make(play=True, rough=_rough),
            rl_cfg=_rl,
            runner_cls=MicroduckOnPolicyRunner,
        )
