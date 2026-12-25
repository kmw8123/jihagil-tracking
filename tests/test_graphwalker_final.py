import json
import unittest
import numpy as np
from graph_walker.data import Label
from graph_walker.final import distances
from graph_walker.match import evaluate
from graph_walker.seal import config,hashes,HERE
from graph_walker.clock_guard import invalid_indices,FIRST


def read(stem):
    return json.loads((HERE/(stem+".json")).read_text(encoding="utf-8"))


class TestFinal(unittest.TestCase):
    def test_time_failure_kept_on_all_controls(self):
        a=np.column_stack([np.arange(22,dtype=float),np.zeros((22,2))])
        self.assertEqual(invalid_indices(a),[])
        a[21,0]=19.825652
        ids=invalid_indices(a)
        self.assertEqual(ids,[20,21])
        a[ids,0]=np.nan
        y=Label(a[:,0],a[:,1:],np.arange(22)>=2)
        pred=np.arange(22.),np.zeros((22,2))
        self.assertEqual(np.isfinite(distances(pred,y)).sum(),18)
        r=evaluate(pred,y)
        self.assertEqual((r["marks"],r["hit5"],r["missing"],r["ends"]),(20,18,2,0))
        with self.assertRaises(ValueError):
            invalid_indices(a)
        b=np.column_stack([[0.,1.,1.],np.ones((3,2))])
        with self.assertRaises(ValueError):
            invalid_indices(b)

    def test_locked_inputs(self):
        self.assertEqual(hashes(["seal.json"])["seal.json"],FIRST)
        self.assertEqual(config(),read("seal"))
        for obj in [read("clock"),read("freeze")["setup"],read("follow")]:
            self.assertEqual(hashes(obj["source"]),obj["source"])
        self.assertEqual(read("seal")["choice"],"agree")
        for v in read("follow")["scores"].values():
            self.assertEqual(len({r["missing"] for r in v.values()}),1)

    def test_complete_final(self):
        result=read("region-3")
        self.assertEqual(result["seal"],FIRST)
        self.assertEqual(result["weights"],read("freeze")["weights"])
        self.assertEqual(result["primary"],"agree")
        d=result["data"]
        self.assertEqual(d["trips"],46)
        self.assertEqual(d["used"]+2*d["trips"]+d["anchorExtra"],d["all"])
        for r in result["total"].values():
            self.assertEqual(r["marks"],d["used"])
            self.assertEqual(r["trips"],d["trips"])
            self.assertGreaterEqual(r["missing"],2)
            self.assertGreaterEqual(r["endMissing"],1)
            self.assertLessEqual(r["hit3"],r["hit5"])
            self.assertLessEqual(r["hit5"]+r["missing"],d["used"])
            self.assertEqual(r["episodes"]-r["recovered"],r["lostAtEnd"])
        self.assertEqual(result["selectedMotion"]["fast"],0)
        p=result["paired"]
        self.assertEqual(p["better"]+p["worse"]+p["same"],46)
        self.assertEqual(p["gain"]-p["loss"],
            result["total"]["agree"]["hit5"]-result["total"]["original"]["hit5"])
