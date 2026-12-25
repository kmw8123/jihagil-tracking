"""Check aggregate score conservation and reproduce the frozen paired runs."""
import unittest

from height_recovery.audit import build, load, stamp

class HeightRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {stage:load(stage + ".json") for stage in ("fixed","independent")}
        cls.audit = load("audit.json")

    def test_integrity(self):
        self.assertEqual(build(), self.audit)
        self.assertEqual(stamp("lock.json"), "487b5360a249a6bf048ec9acadaa344da7ab6654541d3af142b703db702114a6")
        self.assertEqual(stamp("audit.json"), "e02ecad705bd795e87f47e9c0d080ec79ca26ad11352d46b443981b141518066")
        for k, expected in load("lock.json").items():
            self.assertEqual(stamp(k), expected, k)
        for run in self.runs.values():
            for k, expected in run["source"].items():
                self.assertEqual(stamp(k), expected, k)
        for k, expected in load("../height_guard/lock.json").items():
            self.assertEqual(stamp("../"+k), expected, k)

    def test_archived_pilot(self):
        pilot=load("pilot.json")
        fixed=self.runs["fixed"]["stations"]
        for key,value in pilot["source"].items():
            self.assertEqual(stamp("pilot.mjs" if key=="live.mjs" else key),value)
        for k,entries in pilot["stations"].items():
            for mode,pair in entries.items():
                self.assertEqual(pair["base"],fixed[k][mode]["base"])
        for mode,initial in (("second",134),("second_lag",113)):
            self.assertEqual(pilot["stations"]["st-0150"][mode]["after"]["held"],initial)
            self.assertLess(fixed["st-0150"][mode]["after"]["held"],initial)

    def test_fixed_baseline(self):
        prior=load("../height_guard/audit.json")["cases"]
        fixed=self.audit["cases"]["fixed"]
        self.assertEqual(set(prior),set(fixed))
        for tag, result in fixed.items():
            for k,v in prior[tag]["candidate"].items():
                if k in ("joint3Pct","joint5Pct"):
                    k=k[:-3]+"Percent"
                self.assertEqual(result["base"][k], v, (tag,k))

    def test_coverage_and_equal_inputs(self):
        expected=set(load("../height_guard/forecast-first.json")["stations"])
        new={k for k,r in load("../height_guard/challenge.json")["stations"].items() if r}
        self.assertEqual((len(expected),len(new)),(100,95))
        for stage,run in self.runs.items():
            self.assertEqual(set(run["stations"]),expected)
            for st,cases in run["stations"].items():
                keys={"direct","turn"} if st in new else set()
                if stage=="fixed":
                    keys.update(("first","first_lag","second","second_lag"))
                self.assertEqual(set(cases),keys)
                for tag,pair in cases.items():
                    self.assertEqual(set(pair),{"base","after"})
                    for key in ("ticks","trips","turns","missing","afterMissing","after"):
                        self.assertEqual(pair["base"][key],pair["after"][key],(st,tag,key))
                    self.assertEqual(pair["base"]["turns"],2 if tag=="turn" else 0)

    def test_complete_denominators(self):
        for run in self.runs.values():
            for group in run["stations"].values():
                for pair in group.values():
                    for r in pair.values():
                        self.assertEqual(r["trips"],1)
                        self.assertEqual(r["ticks"],r["pending"]+r["visible"])
                        self.assertEqual(r["visible"],r["joint5"]+r["far"]+r["wrong"])
                        self.assertEqual(r["visible"],r["visibleLevel"]+r["wrong"])
                        self.assertEqual(r["pending"],sum(r[k] for k in ("blocked","unresolved","missing","level_pending")))
                        self.assertEqual(r["zone"],sum(r[k] for k in ("paid","unpaid","other","transfer")))
                        self.assertLessEqual(r["joint3"],r["joint5"])
                        self.assertLessEqual(r["passBoth"],r["joint5"])
                        self.assertLessEqual(r["both"],r["wrong"])
                        self.assertLessEqual(r["within10s"],r["recovered"])
                        self.assertLessEqual(r["recovered"],r["diverged"])
                        self.assertLessEqual(r["steps"],10*(r["ticks"]-r["missing"]))
                        self.assertLessEqual(r["after3"],r["after5"])
                        self.assertLessEqual(r["after5"]+r["afterMissing"]+r["afterWrong"],r["after"])
                        self.assertLessEqual(r["after"],8*r["turns"])
                        self.assertLessEqual(r["turnRecovered"],r["turns"])
                        self.assertLessEqual(r["end"],1)

    def test_per_route_regressions(self):
        for batch in self.audit["cases"].values():
            for item in batch.values():
                a,b = item["base"],item["after"]
                self.assertEqual(b["end"]-a["end"], len(item["gained"])-len(item["lost"]))
                self.assertEqual(b["ticks"],a["ticks"])
                for k,sites in item["deltas"].items():
                    self.assertEqual(b[k]-a[k],sum(sites.values()))

    def test_independent_perturbation(self):
        fixed=self.runs["fixed"]["stations"]
        fresh=self.runs["independent"]["stations"]
        for k,entry in fresh.items():
            if not entry:
                continue
            fixed_trip=fixed[k]["turn"]["after"]
            trip=entry["turn"]["after"]
            # Shorter backtrack, two actual direction reversals and different pauses.
            self.assertEqual(trip["turns"],2)
            self.assertIn(trip["after"],(12,15))
            self.assertIn(fixed_trip["after"],(14,16))
            self.assertNotEqual(trip["after"],fixed_trip["after"])
        for tag in ("turn","direct"):
            self.assertNotEqual(self.audit["cases"]["independent"][tag]["after"]["ticks"],
                                self.audit["cases"]["fixed"][tag]["after"]["ticks"])

    def test_known_deterioration(self):
        for result in self.audit["cases"]["fixed"].values():
            self.assertTrue(all(d > 0 for d in result["deltas"]["joint5"].values()))
            self.assertEqual(result["lost"], [])
        blocked=self.runs["independent"]["stations"]["st-1716"]["turn"]
        self.assertEqual((blocked["base"]["joint5"],blocked["after"]["joint5"]),(221,200))
        self.assertEqual((blocked["base"]["unresolved"],blocked["after"]["unresolved"]),(0,20))
        self.assertEqual((blocked["base"]["wrong"],blocked["after"]["wrong"]),(2,3))
        self.assertEqual(blocked["after"]["held"],1)
        zone=self.runs["fixed"]["stations"]["st-0154"]["second_lag"]
        self.assertEqual((zone["base"]["zone"],zone["after"]["zone"]),(0,1))
        self.assertEqual((zone["base"]["crosses"],zone["after"]["crosses"]),(1,1))
        trial=self.audit["cases"]["independent"]["turn"]
        self.assertEqual(trial["after"]["joint5"]-trial["base"]["joint5"],-16)
        self.assertEqual(trial["after"]["after5"],trial["base"]["after5"])
        self.assertEqual(trial["after"]["turnRecovered"],190)

    def test_named_recoveries(self):
        rows=self.runs["fixed"]["stations"]
        for station,tag in (("st-0159","first"),("st-0150","first_lag"),("st-1803","second_lag"),
                            ("st-0156","direct"),("st-1811","turn")):
            trial=rows[station][tag]
            self.assertEqual((trial["base"]["end"],trial["after"]["end"]),(0,1),station)
        turn=rows["st-1811"]["turn"]
        self.assertEqual((turn["base"]["joint5"],turn["after"]["joint5"]),(64,125))
        self.assertEqual(turn["after"]["longRepairs"],0)
        self.assertEqual(turn["after"]["turnRecovered"],2)
        self.assertEqual(turn["after"]["missing"],2)
        self.assertEqual(turn["after"]["ticks"],127)
        self.assertGreater(turn["after"]["held"],0)
        self.assertGreater(rows["st-0156"]["direct"]["after"]["local"],0)
        self.assertGreater(rows["st-0150"]["first_lag"]["after"]["small"],0)

if __name__=="__main__":
    unittest.main()
