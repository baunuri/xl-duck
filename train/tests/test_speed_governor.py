import importlib, os, unittest
from unittest import mock
import numpy as np, torch


class SpeedGovernor(unittest.TestCase):
    def gov(self, cap):
        with mock.patch.dict(os.environ, dict(MICRODUCK_SPEED_CAP=str(cap))):
            import xl_duck_md.robot as R
            return importlib.reload(R).speed_governor

    def test_off_passes_through(self):
        self.assertEqual(self.gov(0)(1.0, 9.0, 2.0), 1.0)

    def test_cap(self):
        g = self.gov(5)
        qd = np.array([0.0, 4.75, 5.0, 6.0, -6.0])
        out = g(np.full(5, 2.0), qd, 2.0, np.ones(5, bool))  # full drive torque requested
        np.testing.assert_allclose(out, [2.0, 1.0, 0.0, -2.0, 2.0])  # full, half in the band, zero at cap, brake past it
        self.assertEqual(g(-2.0, 0.0, 2.0, True), -2.0)    # below the cap: untouched both ways
        t = g(torch.full((1, 5), 2.0), torch.tensor([qd], dtype=torch.float32), torch.full((1, 5), 2.0),
              torch.ones(5, dtype=torch.bool))
        np.testing.assert_allclose(t.numpy()[0], out)


    def test_head_uncapped(self):
        import xl_duck_md.robot as R
        g = self.gov(5)
        out = g(np.full(14, 2.0), np.full(14, 6.0), 2.0)    # default mask: legs braked, head (5-8) untouched
        np.testing.assert_allclose(out[5:9], 2.0); np.testing.assert_allclose(out[:5], -2.0)

    def test_cmd_delay(self):
        import xl_duck_md.robot as R
        d = R.CmdDelay(2)
        self.assertEqual([d(x) for x in [1, 2, 3, 4]], [1, 1, 1, 2])   # holds the first, then 2 steps late
        d0 = R.CmdDelay(0)
        self.assertEqual([d0(x) for x in [1, 2]], [1, 2])


if __name__ == "__main__":
    unittest.main()
