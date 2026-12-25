from pathlib import Path
import json
from hashlib import sha256
import unittest
import numpy as np
from pace_transfer.check import metric,summary,manifest,HERE


def read(name):
    return json.loads((HERE/(name+".json")).read_text("utf8"))


class PaceTransfer(unittest.TestCase):
    def test_no_overlapping_or_unobserved_distance(self):
        v=np.ones(61)
        truth=v*.5
        signal=np.ones(61,bool)
        signal[21]=False
        truth[48]=np.nan
        record=metric(truth,v,signal,20,np.isfinite(truth))
        self.assertEqual(record,([2.5],1,1))
        scores=summary([record])
        self.assertEqual((scores["n"],scores["within5"],scores["missing"],scores["unlabelled"]),(2,1,1,1))
        self.assertEqual(scores["macroMAE"],2.5)

    def test_locked_comparison(self):
        d=read("distance")
        r=read("zone")
        self.assertEqual(d["source"],manifest())
        self.assertEqual(d["source"],r["source"])
        self.assertEqual(r["weights"],d["weights"])
        self.assertTrue(r["accept"])
        by=d["scores"]
        self.assertEqual(by["joint"]["all"]["10"]["n"],196)
        self.assertEqual(by["joint"]["all"]["10"]["unlabelled"],1)
        for k in by:
            for width in ("5","10","30"):
                group=by[k]["all"][width]
                self.assertEqual(group["walks"],26)
                self.assertEqual(group["n"],sum(by[k][place][width]["n"] for place in ("hand","pocket")))
                self.assertLessEqual(group["within3"],group["within5"])
                self.assertLessEqual(group["within5"]+group["missing"],group["n"])
        self.assertLess(by["joint"]["slow"]["10"]["macroMAE"],by["original"]["slow"]["10"]["macroMAE"])
        # Keep the failed slice visible. Future variants must compare against both controls.
        self.assertGreater(by["joint"]["hand-fast"]["10"]["macroMAE"],by["original"]["hand-fast"]["10"]["macroMAE"])
        self.assertEqual([r["scores"][k]["hit5"] for k in ("original","joint","optical")],[991,1004,969])
        for stats in r["scores"].values():
            self.assertEqual((stats["marks"],stats["trips"],stats["fast"]),(1034,64,0))

    def test_portable(self):
        p=read("portable")
        self.assertEqual(p["weights"],read("zone")["weights"]["joint"])
        for path,digest in p["source"].items():
            self.assertEqual(sha256((HERE/path).read_text("utf8").encode()).hexdigest(),digest)
        for k,n in [("train",33396),("val",8404),("graph",10757)]:
            self.assertEqual(p[k]["ticks"],n)
            self.assertEqual(p[k]["different"],[0,0,0])
