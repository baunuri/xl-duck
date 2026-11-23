import os, unittest, torch
from unittest import mock
from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
from xl_duck_md.robot import ServoDcMotorActuator
from xl_duck_md.tasks.microduck_standup_env_cfg import make_microduck_standup_env_cfg

_env = mock.patch.dict(os.environ, dict(MICRODUCK_VOLT_RANGE="0.4,1.1", MICRODUCK_KP_RANGE="1,1", MICRODUCK_STALL_RANGE="1,1"))   # scoped to this module's tests: discovery must not configure the others
def setUpModule(): _env.start()
def tearDownModule(): _env.stop()

class VoltageDR(unittest.TestCase):
    def setUp(self):
        cfg = make_microduck_standup_env_cfg(); cfg.scene.num_envs = 16
        self.env = ManagerBasedRlEnv(cfg, device="cuda:0")
        self.act = next(a for a in self.env.scene["robot"].actuators if isinstance(a, ServoDcMotorActuator))
    def test_common_factor_and_no_accumulation(self):
        for _ in range(2):
            self.env.reset()
            v = self.act.stiffness / self.act.default_stiffness
            self.assertTrue(torch.allclose(v, v[:, :1].expand_as(v), atol=1e-5))       # same v on all joints
            self.assertTrue(((v[:, 0] >= 0.65 - 1e-5) & (v[:, 0] <= 1.1 + 1e-5)).all())  # stage 0 floor is 0.65
            self.assertGreater(float(v[:, 0].std()), 0.02)                               # differs across envs
            self.assertTrue(torch.allclose(self.act.saturation_effort / self.act._default_saturation, v, atol=1e-5))
            self.assertTrue(torch.allclose(self.act.velocity_limit_motor / self.act._default_velocity_limit, 0.5 + 0.5 * v, atol=1e-5))
    def test_event_order(self):
        names = self.env.event_manager._mode_term_names["reset"]   # mjlab EventManager: term names per mode, in cfg order
        self.assertLess(names.index("randomize_motor_gains"), names.index("randomize_servo_voltage"))
        self.assertLess(names.index("randomize_servo_stall"), names.index("randomize_servo_voltage"))

class VoltageDROff(unittest.TestCase):
    def test_unset_registers_nothing(self):   # default off: existing recipes reproduce
        from xl_duck_md.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg
        saved = os.environ.pop("MICRODUCK_VOLT_RANGE")
        try:
            for make in (make_microduck_standup_env_cfg, make_microduck_velocity_env_cfg):
                cfg = make()
                self.assertNotIn("randomize_servo_voltage", cfg.events)
                self.assertNotIn("voltage_floor", cfg.curriculum)
        finally:
            os.environ["MICRODUCK_VOLT_RANGE"] = saved

    def test_velocity_cfg_registers_after_gains_and_stall(self):
        from xl_duck_md.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg
        cfg = make_microduck_velocity_env_cfg()
        names = list(cfg.events)
        self.assertLess(names.index("randomize_motor_gains"), names.index("randomize_servo_voltage"))
        self.assertLess(names.index("randomize_servo_stall"), names.index("randomize_servo_voltage"))
        stages = cfg.curriculum["voltage_floor"].params["stages"]
        self.assertEqual([s["step"] for s in stages], [i * 200 * 24 for i in range(5)])
        self.assertAlmostEqual(stages[0]["lo"], 0.65); self.assertAlmostEqual(stages[-1]["lo"], 0.4)

    def test_helper_stages_unchanged(self):   # add_voltage_dr: same stages as the inlined blocks for lo <= 0.65 <= hi
        from xl_duck_md.tasks.microduck_velocity_env_cfg import make_microduck_velocity_env_cfg
        old = [{"step": i * 200 * 24, "lo": 0.65 + (0.4 - 0.65) * i / 4} for i in range(5)]
        for make in (make_microduck_standup_env_cfg, make_microduck_velocity_env_cfg):
            self.assertEqual(make().curriculum["voltage_floor"].params["stages"], old, make.__name__)
