# train/tests/test_prims_fit.py
import os, re, unittest
from xl_duck_md import check_prims
from xl_duck_md.collision_prims import ALLOW_OUT_MM

class PrimsFit(unittest.TestCase):
    def test_deviation_limits(self):   # limits as amended by the controller 2026-11-05: prims out 4 mm or the allowance
        dev = check_prims.deviation()
        bad = {p: d for p, d in dev.items() if d[0] > 3.0 or d[1] > max(4.0, ALLOW_OUT_MM.get(p, 0.0))}
        self.assertEqual(bad, {}, f"over limit (hull out > 3 mm or prims out > max(4 mm, allowance)): {bad}")
    def test_rest_on_back(self):
        for fam in ("groundcontact", "allcollisions"):
            with self.subTest(fam):
                s = check_prims.settle(fam, "back")
                # a part touches if any of its primitives does (<part>_collision, <part>_<i>_collision; which slab is i is arbitrary)
                touching = {re.sub(r"(_\d+)?_collision$", "", c) for c in s["contacts"]}
                self.assertIn("torso_body_left", touching); self.assertIn("head_shell", touching)
                self.assertAlmostEqual(s["grav"][0], -1.0, delta=0.05)
    def test_home_pose_no_self_contacts(self):
        for fam in ("groundcontact", "allcollisions"):
            with self.subTest(fam): self.assertEqual(check_prims.settle(fam, "stand")["self_contacts"], [])
    @unittest.skipUnless(os.path.exists(check_prims.GETUP_CKPT), "stand checkpoint missing")
    def test_getup_from_back_derated(self):   # Task 3 fix 1 gate: one seed, back, kp x0.5 stall x0.65 speed x1
        self.assertIsNotNone(check_prims.getup("back", 0, 0.5, 0.65, 1.0))
