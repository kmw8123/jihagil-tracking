"""Offline consistency checks. The engine and private captures are checked by audit.mjs."""
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "gate_repeat"


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


class GateRepeat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = read("audit.json")

    def test_version_pair(self):
        expected = self.report["source"]
        for name, digest in expected.items():
            data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest, name)
        preview = self.report["preview"]
        self.assertEqual(preview["clientFiles"], 284)
        self.assertEqual(preview["requests"], self.report["stations"] + 4 * 2)
        self.assertNotEqual(preview["original"], preview["candidate"])
        self.assertEqual(preview["candidate"],
                         "48b5ad9091f8426f1d7b73e9f26d52b0d5def23fc4bcb4f5ff4675221c194f25")

    def test_same_menus_and_boarding(self):
        reference = read("../sample_recovery/edges.json")
        seen = set()
        totals = {k: 0 for k in self.report["total"]}
        for f in ("final-0.json", "final-1.json"):
            old, new = read("../route_refresh/" + f), read(f)
            for k in ("engine", "base", "package", "stations", "simulation", "replay", "total"):
                self.assertEqual(old[k], new[k])
            self.assertEqual(new["engine"], self.report["preview"]["engine"])
            self.assertEqual(new["base"], reference["engine"])
            self.assertEqual(new["check"], self.report["source"]["final.mjs"])
            self.assertEqual(new["replay"], self.report["source"]["../route_refresh/phase.mjs"])
            self.assertEqual(new["simulation"], self.report["source"]["../route_refresh/rolling.mjs"])
            self.assertEqual(new["changed"],
                             "d9f4b0d2f0a3621880078b3122002492badcf6a4733a1cbe484bffb9b49ceef8")
            self.assertEqual(len(new["stations"]), 51)
            self.assertTrue(seen.isdisjoint(new["stations"]))
            seen.update(new["stations"])
            for station, row in new["stations"].items():
                self.assertEqual(row["normal"] + row["elevator"], row["menus"])
                self.assertEqual(row["dual"], row["menus"], station)
                self.assertEqual(row["arrived"], row["menus"], station)
                self.assertEqual(row["failed"], 0, station)
                self.assertEqual(row["backtracks"], 0, station)
            for key, n in new["total"].items():
                self.assertEqual(sum(row[key] for row in new["stations"].values()), n)
                totals[key] += n
        self.assertEqual(seen, {r["id"] for r in reference["rows"]})
        self.assertEqual(len(seen), self.report["stations"])
        self.assertEqual(totals, self.report["total"])
        self.assertEqual((totals["menus"], totals["steps"], totals["rides"], totals["frames"]),
                         (3658, 4775733, 3362, 528336))

    def test_origins_are_not_interchangeable(self):
        menu = self.report["menus"]
        for k, r in menu.items():
            self.assertEqual(r["numbered"] + r["separate"], self.report["total"][k])
        self.assertEqual(menu["normal"], {"numbered": 1868, "separate": 119, "noRide": 1987})
        self.assertEqual(menu["elevator"], {"numbered": 1435, "separate": 236, "noRide": 10})
        self.assertFalse(self.report["scope"]["fieldTested"])

    def test_gate_edges_and_two_arrival_criteria(self):
        levels = self.report["gates"]
        self.assertEqual(set(levels), {"1F", "2F"})
        self.assertEqual(sum(g["edges"] for g in levels.values()), 7)
        for g in levels.values():
            self.assertEqual(g["cases"], 3 * 2 * g["edges"])
            self.assertEqual((g["oldErrors"], g["newErrors"]), (6, 0))
        counts = self.report["scope"]
        self.assertEqual((counts["gateMenus"], counts["keyboard"]), (15, 15))
        self.assertEqual(counts["targetSteps"] - counts["arrivalSteps"], 5 * counts["gateMenus"])
        self.assertEqual((counts["gateSamples"], counts["bodyBlocks"], counts["posts"]), (136, 106, 8))

    def test_unconfirmed_ramp_remains_outside_pc(self):
        decisions = read("../stepfree_audit/rows.json")
        pending = [r for r in decisions if r["reason"] != "fixed"]
        kw = [r for r in pending if r["station"] == "st-1019"]
        self.assertEqual(len(set(r["station"] for r in pending)), 27)
        self.assertEqual(self.report["ledger"], dict(reviewed=len(decisions), pending=len(pending),
                                                     fixed=len(decisions)-len(pending), kwPending=len(kw)))
        self.assertEqual(len(pending), 422)
        self.assertEqual(len(kw), 15)
        self.assertEqual(sum(r["reason"] == "potential" for r in kw), self.report["scope"]["rampResearchOnly"])
        stations = {st: entry for batch in [0, 1]
                    for st, entry in read(f"final-{batch}.json")["stations"].items()}
        self.assertEqual(stations["st-1019"]["elevator"], 0)
        self.assertEqual(stations["st-1019"]["normal"], self.report["scope"]["gateMenus"])


if __name__ == "__main__":
    unittest.main()
