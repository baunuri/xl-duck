# train/tests/test_walk_recipe.py
import os, unittest
from unittest import mock
from xl_duck_md.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg

_env = mock.patch.dict(os.environ, dict(MICRODUCK_VX_MAX="0.3", MICRODUCK_CMD_RESAMPLE="1.5,6", MICRODUCK_STAND_FRAC="0.25"))   # scoped to this module's tests: discovery must not configure the others
def setUpModule(): _env.start()
def tearDownModule(): _env.stop()

class WalkRecipe(unittest.TestCase):
    def test_knobs(self):
        cfg = make_microduck_velocity_env_cfg()
        self.assertEqual(cfg.commands["twist"].ranges.lin_vel_x, (-0.3, 0.3))
        self.assertEqual(cfg.commands["twist"].resampling_time_range, (1.5, 6.0))
        self.assertEqual(cfg.commands["twist"].rel_standing_envs, 0.25)
        self.assertNotIn("standing_envs", cfg.curriculum)

    def test_head_bias_weight_knob(self):
        with mock.patch.dict(os.environ, dict(MICRODUCK_HEAD_BIAS_W="8")):
            stages = make_microduck_velocity_env_cfg().curriculum["head_pose_bias_weight"].params["weight_stages"]
        self.assertEqual([st["weight"] for st in stages], [0.0, 8 / 3, 16 / 3, 8.0])
