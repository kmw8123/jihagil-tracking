import unittest
import json
from pathlib import Path
from hashlib import sha256

HERE=Path(__file__).resolve().parents[1]/"imu_bridge"


def read(name):
    data=json.loads((HERE/(name+'.json')).read_text('utf8'))
    for file,expected in data['source'].items():
        stamp=sha256((HERE/file).read_text('utf8').encode()).hexdigest()
        if stamp!=expected:
            raise AssertionError(file)
    return data


class BridgeTests(unittest.TestCase):
    def test_dev_imu(self):
        run=read("results")
        self.assertEqual((run["walks"],run["ticks"],run["featureDiff"]),(42,10757,0))
        self.assertLess(run["err"],1.e-8)

    def test_every_station(self):
        r=read("stations")
        self.assertFalse(r["fieldVerified"])
        self.assertEqual(len(r["stations"]),105)
        for k,v in r["total"].items():
            self.assertEqual(v,sum(d.get(k,0) for d in r["stations"].values()))
        t=r["total"]
        self.assertEqual(t["origins"],632)
        self.assertEqual(t["reachable"],632)
        self.assertEqual(t["trials"],4*t["origins"])
        self.assertEqual(t["ticks"],16*t["trials"])
        self.assertEqual(t["ticks"],t["mapped"]+t["blocked"]+t["unresolved"])
        self.assertEqual(len(r["previous"]),11)
        self.assertTrue(all(p["directions"] for p in r["previous"]))
        self.assertEqual(sum(p["movedOnFirst"] for p in r["previous"]),10)

    def test_stuck_reproduced_with_physical_input(self):
        r=read("blocked")
        self.assertEqual(r["cases"],3)
        self.assertEqual(r["arrived"],r["menus"])
        self.assertEqual(r["arrived"],28)
        for group in r["stations"].values():
            for case in group:
                for k in case["failed"]:
                    self.assertFalse(case["tests"][k]["adjacent"])
                    self.assertLessEqual(case["tests"][k]["directMm"],100)
                    self.assertTrue(case["checks"]["controls"][("-" if k[0]=="+" else "+")+k[1]])
