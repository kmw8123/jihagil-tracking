"""Paired aggregate checks for public-map development replays."""
import hashlib
import json
from pathlib import Path
import unittest

DIR = Path(__file__).resolve().parents[1] / "height_guard"

def read(f):
    return json.loads(f.read_text(encoding="utf-8"))

class TestHeightGuard(unittest.TestCase):
    def test_reproducible_source(self):
        for p in DIR.glob("*.json"):
            d = read(p)
            if "source" not in d:
                continue
            for key, saved in d["source"].items():
                b=(DIR/key).read_text(encoding="utf-8").encode()
                self.assertEqual(hashlib.sha256(b).hexdigest(), saved, key)

    def test_original_is_unchanged(self):
        for batch in ["first", "second"]:
            stem=batch+".json"
            original=read(DIR.parent/"surface_height"/stem)
            recheck=read(DIR/stem)
            self.assertEqual(len(recheck["stations"]),100)
            self.assertEqual(set(recheck["stations"]), set(original["stations"]))
            for key, v in original["stations"].items():
                for mode, value in v.items():
                    self.assertEqual(recheck["stations"][key][mode],value,(key,mode))
            for mode, value in original["total"].items():
                self.assertEqual(recheck["total"][mode],value)
            self.assertEqual(sum(s["identical"] for s in recheck["stations"].values()),2 if batch=="second" else 0)

    def test_strict_denominator_and_events(self):
        for batch in ["first","second"]:
            orig=read(DIR/ (batch+".json"))
            for prefix in ("","forecast-"):
                d=read(DIR/(prefix+batch+".json"))
                self.assertEqual(set(d["stations"]),set(orig["stations"]))
                for mode, total in d["total"].items():
                    base="lag_safe" if mode.startswith("lag_") else "safe"
                    self.assertEqual(total["trips"],100)
                    for key, n in total.items():
                        self.assertEqual(n,sum(v[mode][key] for v in d["stations"].values()))
                    for s, entry in d["stations"].items():
                        q=entry[mode]
                        self.assertEqual(entry["identical"],orig["stations"][s]["identical"])
                        for col in ("ticks","missing","trips"):
                            self.assertEqual(q[col],orig["stations"][s][base][col])
                        self.assertEqual(q["joint5"]+q["wrong"]+q["far"]+q["pending"],q["ticks"])
                        self.assertLessEqual(q["joint3"],q["joint5"])
                        self.assertLessEqual(q["passBoth"],q["joint5"])
                        self.assertLessEqual(q["both"],q["wrong"])
                        self.assertEqual(q["visibleLevel"]+q["wrong"],q["visible"])
                        self.assertEqual(q["pending"]+q["visible"],q["ticks"])
                        self.assertEqual(q["pending"],sum(q[k] for k in ("blocked","missing","level_pending","unresolved")))
                        self.assertEqual(q["zone"],sum(q[k] for k in ("unpaid","paid","other","transfer")))
                        self.assertLessEqual(q["within10s"],q["recovered"])
                        self.assertLessEqual(q["recovered"],q["diverged"])
                        self.assertLessEqual(q["end"],1)

    def test_recovery_and_bearing(self):
        for batch in ["first","second"]:
            t=read(DIR/(batch+".json"))["total"]
            self.assertEqual(t["guard"]["corrections"],0)
            self.assertGreater(t["lag_guard"]["corrections"],0)
            self.assertGreater(t["lag_guard"]["cancels"],0)
            self.assertGreater(t["lag_guard"]["updates"],0)
            self.assertEqual(t["lag_resume"]["updates"],0)
            self.assertEqual(t["lag_calibrate"]["corrections"],0)
            self.assertGreater(t["lag_guard"]["joint5"],t["lag_safe"]["joint5"])
            self.assertLess(t["lag_guard"]["zone"],t["lag_safe"]["zone"])
            self.assertGreater(t["lag_guard"]["end"],t["lag_safe"]["end"])

    def test_frozen_inputs_and_model(self):
        def digest(f):
            return hashlib.sha256(f.read_text(encoding="utf8").encode()).hexdigest()
        lock = DIR / "lock.json"
        self.assertEqual(digest(lock), "ee156b8a2c454ce3933c4d8ff79ae53d471cb07d114385d10084748b1d43c7b7")
        for p, value in read(lock).items():
            self.assertEqual(digest(DIR.parent / p), value, p)

    def test_paired_regression(self):
        from height_guard.compare import build
        audit = DIR / "audit.json"
        self.assertEqual(build(), read(audit))
        # Freeze all per-condition counts and IDs, including regressions, with an independent digest.
        self.assertEqual(hashlib.sha256(audit.read_text(encoding="utf8").encode()).hexdigest(),
                         "14a046d449de48ed0c25ae4f19f92594768472fd4fc17590a6e4f65e58df6b16")
        cases = read(audit)["cases"]
        expected = {
            "first": (1, ["st-0159"]),
            "second": (3, []),
            "first_lag": (9, ["st-0150"]),
            "second_lag": (8, ["st-1803"]),
            "direct": (10, ["st-0156"]),
            "turn": (5, []),
        }
        self.assertEqual(set(cases), set(expected))
        for condition, (won, lost) in expected.items():
            q = cases[condition]
            self.assertEqual(len(q["gained"]), won)
            self.assertEqual(q["lost"], lost)
            a, b = q["baseline"], q["candidate"]
            self.assertEqual(a["end"] + won - len(lost), b["end"])
            self.assertEqual(a["ticks"], b["ticks"])
            self.assertEqual(a["missing"], b["missing"])
            self.assertGreater(b["joint5"], a["joint5"])
            self.assertGreater(b["joint3"], a["joint3"])
        falling_short = [set(cases[c]["candidate"]["under95"])
                         for c in ("first_lag", "second_lag", "direct", "turn")]
        self.assertEqual(set.intersection(*falling_short), {"st-1718", "st-1906"})

    def test_new_menu_coverage_and_reversals(self):
        result = read(DIR / "challenge.json")
        stations = result["stations"]
        self.assertEqual(set(stations), set(read(DIR / "first.json")["stations"]))
        self.assertEqual({k for k, v in stations.items() if not v},
                         {"st-1703", "st-1002", "st-1715", "st-1916", "st-1408"})
        for k, s in stations.items():
            if not s:
                continue
            self.assertEqual(set(s), {"direct_safe", "direct_forecast", "turn_safe", "turn_forecast"})
            for mode, row in s.items():
                self.assertEqual(row["trips"], 1)
                self.assertEqual(row["turns"], 2 if mode.startswith("turn_") else 0)
                self.assertEqual(row["ticks"], row["joint5"] + row["pending"] + row["wrong"] + row["far"])
                self.assertEqual(row["pending"], sum(row[t] for t in ("level_pending", "missing", "unresolved", "blocked")))
                self.assertEqual(row["zone"], sum(row[t] for t in ("paid", "unpaid", "other", "transfer")))
                self.assertLessEqual(row["turnRecovered"], row["turns"])
                self.assertLessEqual(row["after3"], row["after5"])
                self.assertLessEqual(row["after5"] + row["afterMissing"] + row["afterWrong"], row["after"])
                self.assertLessEqual(row["after"], row["turns"] * 8)
        for mode, total in result["total"].items():
            self.assertEqual(total["trips"], 95)
            for key, n in total.items():
                self.assertEqual(n, sum(s[mode][key] for s in stations.values() if s))
            if mode.startswith("turn_"):
                self.assertEqual((total["turns"], total["turnRecovered"]), (190, 189))
                self.assertEqual((total["after"], total["afterMissing"]), (1356, 52))
                self.assertEqual(stations["st-1811"][mode]["turnRecovered"], 1)
                self.assertEqual(stations["st-1811"][mode]["pending"], 63)
        for metric, expected in [("after3", (1278, 1278)), ("after5", (1288, 1287)), ("afterZone", (4, 3))]:
            self.assertEqual(tuple(result["total"][mode][metric] for mode in ("turn_safe", "turn_forecast")), expected)
        self.assertEqual(tuple(stations["st-0151"][m]["after5"] for m in ("turn_safe", "turn_forecast")), (9, 8))

if __name__ == "__main__":
    unittest.main()
