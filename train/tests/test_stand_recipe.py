import os, unittest
from unittest import mock
from xl_duck_md.tasks.microduck_standup_env_cfg import make_microduck_standup_env_cfg

_env = mock.patch.dict(os.environ, {"MICRODUCK_STAND_SLOW": "1"})   # scoped to this module's tests: discovery must not configure the others
def setUpModule(): _env.start()
def tearDownModule(): _env.stop()

class StandRecipe(unittest.TestCase):
    def test_slow_recipe_terms(self):
        cfg = make_microduck_standup_env_cfg()
        self.assertEqual(cfg.rewards["com_upward_velocity"].weight, 0.0)
        self.assertEqual(cfg.rewards["trunk_ang_rate_over"].params["limit"], 3.0)
        self.assertEqual(cfg.rewards["neck_goal_over_limit"].params["joint_ids"], [5, 6, 7, 8])
        self.assertTrue(cfg.rewards["neck_goal_over_limit"].params["goal_range"])

    def test_v05_knobs(self):
        knobs = {"MICRODUCK_TRUNK_RATE_LIMIT": "4", "MICRODUCK_TRUNK_RATE_W": "0.2", "MICRODUCK_COM_UP_W": "0.2",
                 "MICRODUCK_SLOW_RAMP_ITERS": "800"}
        os.environ.update(knobs)
        try:
            cfg = make_microduck_standup_env_cfg()
        finally:
            for k in knobs:
                del os.environ[k]
        self.assertEqual(cfg.rewards["trunk_ang_rate_over"].params["limit"], 4.0)
        self.assertEqual(cfg.rewards["trunk_ang_rate_over"].weight, 0.0)   # ramped in from 0
        self.assertEqual(cfg.rewards["com_upward_velocity"].weight, 0.2)
        for name, final in (("trunk_rate_weight", -0.2), ("neck_over_weight", -5.0)):
            stages = cfg.curriculum[name].params["weight_stages"]
            self.assertEqual(stages[0]["weight"], 0.0)
            self.assertAlmostEqual(stages[-1]["weight"], final)
            self.assertEqual(stages[-1]["step"], 800 * 24)
            self.assertTrue(cfg.curriculum[name].params["from_launch"])


class StandRewardAfter(unittest.TestCase):
    def test_unset_leaves_funcs(self):
        os.environ.pop("MICRODUCK_STAND_REWARD_AFTER", None)
        from xl_duck_md.tasks import mdp as m
        cfg = make_microduck_standup_env_cfg()
        for name in ("height_stand", "upright_linear", "standing_composite", "head_pose_tracking"):
            self.assertIsNot(cfg.rewards[name].func, m.gate_after)
            self.assertNotIn("inner", cfg.rewards[name].params)

    def test_gated_zero_before_t(self):
        import torch
        from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
        from xl_duck_md.tasks import mdp as m
        from xl_duck_md.tasks.microduck_standup_env_cfg import STAND_REWARD_GATED
        os.environ["MICRODUCK_STAND_REWARD_AFTER"] = "4.0"
        try:
            cfg = make_microduck_standup_env_cfg()
        finally:
            del os.environ["MICRODUCK_STAND_REWARD_AFTER"]
        cfg.scene.num_envs = 16
        env = ManagerBasedRlEnv(cfg, device="cuda:0")
        env.reset()
        for _ in range(10):
            env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim, device="cuda:0"))
        rm = env.reward_manager
        names = [n for n in STAND_REWARD_GATED if n in rm.active_terms]
        self.assertIn("body_pose_tracking", names)
        for n in ("body_ang_vel", "pose_stand_l1", "height_stand_l1"):              # penalties ungated
            self.assertIsNot(rm.get_term_cfg(n).func, m.gate_after, n)
        env.episode_length_buf[:] = 150
        for n in ("pose_stand_l1", "height_stand_l1"):                              # lying still is never free
            t = rm.get_term_cfg(n)
            self.assertTrue(bool((t.func(env, **t.params) != 0).any()), n)
        for steps, on in ((150, False), (250, True)):
            env.episode_length_buf[:] = steps
            self.assertEqual(steps * env.step_dt > 4.0, on)
            for n in names:
                t = rm.get_term_cfg(n)
                self.assertIs(t.func, m.gate_after)
                p = {k: v for k, v in t.params.items() if k not in ("t_after", "inner")}
                got, inner = t.func(env, **t.params), t.params["inner"](env, **p)
                if on:
                    self.assertTrue(torch.equal(got, inner), n)
                    self.assertTrue(bool((got != 0).any()), n)
                else:
                    self.assertTrue(bool((got == 0).all()), n)
        env.close()
