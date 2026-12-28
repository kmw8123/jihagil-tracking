"""Keep the two interpretations of a single prefix out of independent totals."""
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


class TraversalTest(unittest.TestCase):
    def test_sources(self):
        for name in ["report.json", "cache.json", "pairs.json", "fold.json"]:
            row = read(name)
            self.assertTrue(row["synthetic"])
            self.assertFalse(row["fieldVerified"])
            for file, sha in row["source"].items():
                raw = (ROOT / file).read_text(encoding="utf8").encode()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), sha, file)

    def test_replay(self):
        cache = read("cache.json")
        report = read("report.json")
        self.assertFalse(report["deployed"])
        self.assertEqual(report["liveChecks"], 27)
        self.assertEqual(set(report["stations"]), {"gangnam", "ddp", "wangsimni"})
        self.assertEqual(sum(v["trials"] for v in cache["stations"].values()), 2106)
        for name, station in report["stations"].items():
            self.assertEqual(sum(r["base"]["n"] for r in station.values()), cache["stations"][name]["trials"])
        for condition, group in report["total"].items():
            for arm, scores in group.items():
                for metric, count in scores.items():
                    self.assertEqual(count, sum(s.get(condition, {}).get(arm, {}).get(metric, 0)
                                                for s in report["stations"].values()))
            a, b, delta = group["confirm"], group["traverse"], group["paired"]
            self.assertEqual(a["hit"]-delta["lost"]+delta["gained"], b["hit"])
            self.assertEqual(a["wrong"]-delta["averted"]+delta["newWrong"], b["wrong"])

    def test_all_times(self):
        total = read("report.json")["total"]
        walk = [total[k] for k in ["straight", "left", "right", "through"]]
        for arm in ["base", "confirm", "traverse"]:
            self.assertEqual(sum(q[arm]["n"] for q in walk), 134)
            self.assertEqual(sum(q[arm]["stamps"] for q in walk), 2183)
            for q in walk:
                s = q[arm]
                self.assertLessEqual(s["within3"], s["within5"])
                self.assertLessEqual(s["within5"]+s["missed"]+s["wrongFloor"], s["stamps"])
        self.assertEqual(sum(q["confirm"]["within5"] for q in walk), 1019)
        self.assertEqual(sum(q["base"]["within5"] for q in walk), 45)

    def test_do_not_trade_recall_for_silence(self):
        t = read("report.json")["total"]
        self.assertEqual(t["almost"]["confirm"]["wrong"], 88)
        self.assertLess(t["almost"]["traverse"]["wrong"], t["almost"]["confirm"]["wrong"])
        self.assertGreater(t["almost"]["traverse"]["home"], 0)
        self.assertGreater(t["inclined"]["paired"]["lost"], 0)
        self.assertGreater(t["biased"]["paired"]["lost"], 0)
        for name in ["flat", "opposite", "standing", "half", "fold", "earlyPlateau"]:
            self.assertEqual(t[name]["traverse"]["wrong"], 0)

    def test_no_pause_return(self):
        stations = read("fold.json")["stations"]
        self.assertEqual(sum(row["n"] for row in stations.values()), 116)
        self.assertEqual(sum(row["any"] for row in stations.values()), 2)
        self.assertEqual(sum(row["early"] for row in stations.values()), 0)
        self.assertEqual(sum(row["home"] for row in stations.values()), 2)
        for key, row in stations.items():
            self.assertEqual(row["any"], read("report.json")["stations"][key]["fold"]["traverse"]["rejoins"])

    def test_twins(self):
        t = read("pairs.json")["total"]
        for arm, row in t.items():
            self.assertEqual(row["pairs"], 60)
            self.assertLessEqual(row["both"], min(row["forward5"], row["backHome"]))
            self.assertLessEqual(row["backFalse"]+row["backHome"], row["pairs"])
        self.assertEqual(t["confirm"]["prefixChange"], 45)
        self.assertEqual(t["traverse"]["forward5"], 1)
        self.assertEqual(t["delayed"]["forward5"], 26)
        self.assertEqual(t["delayed"]["both"], 20)
        self.assertEqual(t["delayed"]["backFalse"], 1)
