"""No raw sensor files or weights required."""
from pathlib import Path
import json
import unittest
from .as4 import aggregate, digest, groups, intervals, np, ROOT


class Scoring(unittest.TestCase):
    def test_direction_change_no_level_separator(self):
        points = np.zeros((7,3))
        points[:,2] = [0,.49,.97,.47,.44,.43,.99]
        self.assertEqual(groups(points),[(0,2,"up"),(2,3,"down"),(3,4,"landing"),
                                         (4,5,"landing"),(5,6,"up")])

    def test_chord_and_path_turns_and_missing(self):
        points = np.array([[0.,0.,0.],[3.,0.,4.],[3.,1.,4.]])
        ref = np.array([0,1499,2500])
        sample = [[2.,0.,"moving"],[-1.,0.,"moving"],[0.,1.,"moving"],[0.,0.,"stopped"]]
        first,second = intervals(points,ref,sample,groups(points))
        self.assertEqual((first["ticks"],first["net"],first["distance"]),(2,1,3))
        self.assertEqual((first["horizontal"],first["slope"]),(3,5))
        self.assertEqual((second["ticks"],second["missing"],second["distance"]),(3,1,1))
        self.assertEqual(aggregate([second])["stopped"],1)
        self.assertEqual(aggregate([first])["path_minus_inclined_m"][1],-2)
        self.assertEqual(aggregate([first])["path_minus_horizontal_m"][1],0)
        self.assertEqual(aggregate([first])["net_minus_horizontal_m"][1],-2)

    def test_device_aggregate_and_partition(self):
        data = json.loads(Path(__file__).with_name("summary.json").read_text("utf8"))
        self.assertEqual((data["people"],data["walks"],len(data["devices"])),(1,1,4))
        self.assertFalse(data["field_verified"] or data["independent_test"])
        for name,h in data["source_sha256_lf"].items():
            self.assertEqual(digest(ROOT/name),h)
        for d in data["devices"].values():
            for name,n in (("up",24),("down",24),("flights",48),("landing",38),
                           ("subsegments",144)):
                g=d[name]
                self.assertEqual(g["count"],n)
                self.assertEqual(g["moving"]+g["stopped"]+g["missing"],g["ticks"])
                self.assertLessEqual(g["net_m"][1],g["path_m"][1])
                self.assertLessEqual(g["horizontal_m"][1],g["inclined_m"][1])
            for k in ("moving","stopped","missing","ticks"):
                self.assertEqual(d["up"][k]+d["down"][k],d["flights"][k])
                self.assertEqual(d["subsegments"][k],d["flights"][k])


if __name__=="__main__":
    unittest.main()
