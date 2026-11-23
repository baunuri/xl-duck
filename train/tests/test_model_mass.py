import unittest, mujoco, json
from xl_duck_md import robot as R

class ModelMass(unittest.TestCase):
    def test_pack_mass_and_size(self):
        L = json.load(open(R.XML_RX.parents[1] / "cad" / "robot_layout_rx.json"))
        self.assertEqual(L["backpack"]["battery"][0], 220.0)
        self.assertEqual([round(x, 4) for x in L["backpack"]["battery"][1]], [0.0406, 0.0406, 0.0512])
    def test_trunk_mass_includes_pack(self):
        m = mujoco.MjModel.from_xml_path(str(R.XML_RX))
        self.assertAlmostEqual(float(m.body_mass[m.body("trunk").id]), 0.59748 + 0.020, delta=0.002)
