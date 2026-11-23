# train/tests/test_collision_prims.py
import unittest, mujoco
from xl_duck_md import robot as R

def collides(m, g1, g2):
    return bool(m.geom_contype[g1] & m.geom_conaffinity[g2] or m.geom_contype[g2] & m.geom_conaffinity[g1])

class Prims(unittest.TestCase):
    def test_no_mesh_collision_geoms(self):   # but the HULL_PARTS and the feet (Task 3 fix 1)
        hulls = {f"{p}_collision" for p in R.HULL_PARTS + R.rx.FOOT_GEOMS}
        for fam in ("walk", "groundcontact", "allcollisions"):
            m = R.sim_model(fam)
            meshes = {m.geom(g).name for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
                      and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
            self.assertLessEqual(meshes, hulls, fam)
    def test_contact_bits_groundcontact(self):
        m = R.sim_model("groundcontact"); floor = m.geom("floor").id
        body = m.geom("torso_body_left_collision").id
        fl = next(g for g in range(m.ngeom) if m.geom(g).name.endswith("_floor_collision"))
        self.assertTrue(collides(m, body, floor)); self.assertTrue(collides(m, fl, floor))
        self.assertTrue(collides(m, body, m.geom("head_shell_collision").id))
        self.assertFalse(collides(m, fl, body)); self.assertFalse(collides(m, fl, m.geom("left_foot_collision").id))
        self.assertTrue(collides(m, m.geom("left_foot_collision").id, m.geom("right_foot_collision").id))
        self.assertEqual(int(m.geom_condim[body]), 3); self.assertAlmostEqual(float(m.geom_friction[body, 0]), 0.8)
    def test_part_membership(self):
        m = R.sim_model("groundcontact"); names = {m.geom(g).name for g in range(m.ngeom)}
        for p in R.GROUNDCONTACT_PARTS: self.assertIn(f"{p}_collision", names)
        self.assertIn("battery_floor_collision", names)
        self.assertIn("right_hip_pitch_floor_collision", names)   # a housing, floor-only in this family
        self.assertIn("left_foot_collision", names)
    def test_mjlab_cfg_bits(self):   # the bits mjlab writes from the cfgs (first-match regex dicts) match _spec's
        for spec_fn, cfg, foot in ((R.get_standup_spec, R.BODY_COLLISION, (3, 2)), (R.get_walk_spec, R.FULL_COLLISION, (1, 1)),
                                   (R.get_allcollisions_spec, R.BODY_COLLISION, (3, 2))):
            spec = spec_fn(); cfg.edit_spec(spec)
            if spec_fn is R.get_allcollisions_spec:   # the stand trains here: every part collides with everything
                self.assertFalse([g.name for g in spec.geoms if g.name.endswith("_floor_collision")])
                servos = [g for g in spec.geoms if g.name.endswith("_servo_collision")]
                self.assertTrue(servos)
                for g in servos: self.assertEqual((g.contype, g.conaffinity), (3, 2), g.name)
            for g in spec.geoms:
                if g.name.endswith("_floor_collision"): self.assertEqual((g.contype, g.conaffinity), (1, 0), g.name)
                elif g.name.endswith("foot_collision"): self.assertEqual((g.contype, g.conaffinity), foot, g.name)
                elif g.name.endswith("_collision"):
                    self.assertEqual((g.contype, g.conaffinity, g.condim), (3, 2, 3), g.name)
                    self.assertAlmostEqual(g.friction[0], 0.8)
