import unittest, numpy as np, torch
from xl_duck_md.play import Robot
from xl_duck_md import robot as R

class PlayDerate(unittest.TestCase):
    def test_scales_reach_the_torque_law(self):
        rob = Robot("stand", kp=0.5, stall=0.65, speed=0.8)
        self.assertEqual((rob.kp, rob.stall, rob.speed), (0.5, 0.65, 0.8))
        rob.reset("stand")
        class Pol:  # commands every joint 1 rad past home: the clipped torque must be stall-limited at 0.65 x
            mean = torch.zeros(61)
            def __call__(self, o): return np.ones(14)
        rob.step(Pol(), np.zeros(3))
        tau = np.abs(rob.d.qfrc_applied[rob.dadr])
        self.assertLessEqual(tau.max(), 0.65 * R.rx.RX_STALL + 1e-6)
        self.assertGreater(tau.max(), 0.5 * R.rx.RX_STALL)
