from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from dataclasses import replace

from .env_cfg import xl_duck_flat_env_cfg, xl_duck_getup_env_cfg, xl_duck_ppo_cfg

register_mjlab_task(
    task_id="XlDuck-Velocity-Flat",
    env_cfg=xl_duck_flat_env_cfg(),
    play_env_cfg=xl_duck_flat_env_cfg(play=True),
    rl_cfg=xl_duck_ppo_cfg(),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="XlDuckRx-Velocity-Flat",
    env_cfg=xl_duck_flat_env_cfg(rx=True),
    play_env_cfg=xl_duck_flat_env_cfg(play=True, rx=True),
    rl_cfg=xl_duck_ppo_cfg(rx=True),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="XlDuckRx-Velocity-Rough",
    env_cfg=xl_duck_flat_env_cfg(rx=True, rough=True),
    play_env_cfg=xl_duck_flat_env_cfg(play=True, rx=True, rough=True),
    rl_cfg=xl_duck_ppo_cfg(rx=True, rough=True),
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="XlDuckRx-GetUp",
    env_cfg=xl_duck_getup_env_cfg(),
    play_env_cfg=xl_duck_getup_env_cfg(play=True),
    rl_cfg=replace(xl_duck_ppo_cfg(rx=True), experiment_name="xl_duck_rx_getup", max_iterations=5000),
    runner_cls=VelocityOnPolicyRunner,
)
