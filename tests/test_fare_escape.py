"""Simulator-only checks. No path coordinates are stored or required."""
from pathlib import Path
import hashlib
import json
import unittest

HERE=Path(__file__).resolve().parents[1]/"fare_escape"

def load(name):
    return json.loads((HERE / name).read_text("utf8"))

def digest(name):
    return hashlib.sha256((HERE / name).read_text("utf8").encode()).hexdigest()

class FareEscapeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first=load("scores.json")
        cls.detail=load("detail.json")

    def test_sources(self):
        self.assertEqual(digest("scores.json"), "20a6189be46beb96b233cfe8a3ea098ab253e6b8480a5c932f486e102be806c3")
        self.assertEqual(digest("detail.json"), "9221068818e271a4584b2d343f397b1d898470f5c5b9545c038d9e9a972fdc48")
        for spec in (self.first["input"]["source"], self.detail["source"]):
            for f,v in spec.items():
                self.assertEqual(digest(f),v,f)

    def test_maps_and_modes(self):
        rows=self.first["stations"]
        self.assertEqual(set(rows),{r["id"] for r in load("../sample_recovery/edges.json")["rows"]})
        self.assertEqual(len(rows),102)
        self.assertEqual({k for k,v in rows.items() if v["overlay"]},{"st-1005","st-0155","st-1801","st-1019"})
        for r in rows.values():
            s=r["stats"]
            self.assertGreater(s["menus"],0)
            self.assertGreaterEqual(s["cells"],s["visited"])
            self.assertGreaterEqual(s["gates"],s["verified"])
            self.assertEqual(s["axis"]+s["diagonal"]+s["other"],s["confirmed"])
            self.assertEqual(s["sideAxis"]+s["sideDiagonal"]+s["sideOther"],s["sideLeaks"])
            self.assertEqual(s["confirmed"]+s["replayFailed"]+s["openInBoth"],s["potential"])
        for key,total in self.first["total"].items():
            self.assertEqual(total,sum(v["stats"][key] for v in rows.values()))

    def test_receipts(self):
        t=self.first["total"]
        self.assertEqual((t["cells"],t["menus"],t["exits"],t["platforms"]),(40724494,1987,472,393))
        self.assertEqual((t["gates"],t["verified"],t["sideLeaks"]),(275,274,22))
        self.assertEqual((t["confirmed"],t["axis"],t["diagonal"]),(56,52,4))
        self.assertEqual((t["replayFailed"],t["sideReplayFailed"],t["openInBoth"]),(0,0,0))
        cases={k:v for k,v in self.first["stations"].items() if v["stats"]["confirmed"]}
        self.assertEqual(set(cases),set(self.detail["stations"]))
        self.assertEqual(set(cases),{"st-1702","st-1801","st-1701","st-1813","st-0150","st-1018",
                       "st-1032","st-1007","st-1017","st-1006","st-0158"})

    def test_confirmed_menus(self):
        for station,record in self.detail["stations"].items():
            s=self.first["stations"][station]["stats"]
            q=record["row"]
            banks=record["banks"]
            self.assertEqual(q["menus"],s["menus"])
            self.assertLessEqual(q["affectedTargets"],s["confirmed"])
            self.assertEqual(q["reachable"],q["confirmed"]+q["replayFailed"]+q["openInBoth"])
            self.assertEqual(q["confirmed"],q["axis"]+q["diagonal"]+q["other"])
            self.assertEqual(q["confirmed"],sum(q[k] for k in ("endpoint","height","range","spacing","readers","posts","unassigned")))
            self.assertEqual(sum(b["menus"] for b in banks)+q["unassigned"],q["confirmed"])
            self.assertEqual(len(banks),s["gates"])
            self.assertEqual(sum(b["local"]["state"]=="leak" for b in banks),s["sideLeaks"])
        for key,total in self.detail["total"].items():
            self.assertEqual(total,sum(v["row"][key] for v in self.detail["stations"].values()))

    def test_control_and_attribution(self):
        totals=self.detail["total"]
        self.assertEqual((totals["menus"],totals["confirmed"],totals["affectedTargets"],totals["affectedStarts"]),(437,246,54,63))
        self.assertEqual((totals["axis"],totals["diagonal"]),(186,60))
        cause=load("cause.json")
        self.assertEqual(digest("cause.json"),"fd72f74713ec83c5cbad12bc97922677ecc20e3fdf74c6afa667550a23360e16")
        for f,d in cause["source"].items():
            self.assertEqual(digest(f),d)
        self.assertEqual(set(cause["stations"]),set(self.detail["stations"]))
        total={}
        for st,row in cause["stations"].items():
            self.assertEqual(row["remaining"],0)
            self.assertEqual(sum(row["counts"].values()),self.detail["stations"][st]["row"]["confirmed"])
            sums={}
            for bank,events in row["banks"].items():
                self.assertIn(int(bank),range(len(self.detail["stations"][st]["banks"])))
                for reason,n in events.items():
                    sums[reason]=sums.get(reason,0)+n
                    total[reason]=total.get(reason,0)+n
            self.assertEqual(sums,row["counts"])
        self.assertEqual(total,{"rangeOnly":99,"singleWidth":108,"postMask":33,"reverseGap":6})

    def test_split_reader_on_separate_pc_data(self):
        before=self.detail["stations"]["st-0158"]
        with_rail=self.detail["control"]["withRails"]
        without=self.detail["control"]["withoutRails"]
        self.assertEqual(before["banks"][1]["local"]["state"],"leak")
        for i in (1,4):
            self.assertEqual(with_rail["banks"][i]["local"]["state"],"closed")
            self.assertEqual(without["banks"][i]["local"]["state"],"open")
        self.assertEqual(with_rail["banks"][2]["local"]["state"],"notVerified")
        self.assertEqual(with_rail["row"]["confirmed"],12)
        self.assertEqual(without["row"]["openInBoth"],12)
        self.assertEqual(load("cause.json")["control"]["banks"],{"2":{"reverseGap":12}})

    def test_radius_counterfactual(self):
        self.assertEqual(digest("range.json"),"57f57237b37c2ca1caed877073e84db3ae986952232d4d25e7abcb855aad0687")
        data=load("range.json")
        for f,d in data["source"].items():
            self.assertEqual(digest(f),d)
        rows=data["stations"]
        self.assertEqual(set(rows),{"st-1702","st-1032","st-1007","st-0158"})
        self.assertEqual(sum(r["oldPathCharged"] for r in rows.values()),99)
        self.assertEqual(sum(r["before"]-r["stillReachable"] for r in rows.values()),93)
        self.assertEqual(sum(r["totals"]["changed"] for r in rows.values()),216)
        self.assertEqual(sum(b["slots"] for r in rows.values() for b in r["changed"].values()),13)
        for r in rows.values():
            self.assertEqual(r["newLeak"],0)
            for k in ("multiple","unidentified","overwritten"):
                self.assertEqual(r["totals"][k],0)
            self.assertEqual(sum(b["explicit"] for b in r["changed"].values()),0)
            self.assertEqual(sum(b["periodic"] for b in r["changed"].values()),r["totals"]["changed"])
        self.assertEqual(rows["st-0158"]["stillReachable"],12)

if __name__=="__main__":
    unittest.main()
