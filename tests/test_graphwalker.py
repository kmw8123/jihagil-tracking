"""Causality, units, graph connectivity and replay provenance."""
from hashlib import sha256
import json
from pathlib import Path
import unittest
import numpy as np
from graph_walker.data import Inputs,Label
from graph_walker.pace import prepare
from graph_walker.beam import Network
from graph_walker.display import Paths,display
from graph_walker.dev import assess

HERE=Path(__file__).resolve().parents[1]/"graph_walker"


def network():
    pos=[(0,0),(2,0),(2,1),(2,2),(0,2),(2,0),(2,-2)]
    doc={"nodes":[{"id":str(k),"position":p} for k,p in enumerate(pos)],
         "edges":[{"source":str(a),"target":str(b)}
                  for a,b in [(0,1),(1,2),(2,3),(3,4),(5,6)]]}
    return Network(doc,1.)


def inputs(future):
    t=np.arange(1,1001)/100
    h=9.81+np.sin(10*t)
    a=np.column_stack((t,h*0,h*0,h))
    g=np.column_stack((t,h*0,h*0,.01*np.cos(2*t)))
    y=np.column_stack((t,h*0))
    if future:
        a[t>5,1:]+=100.
        g[t>5,1:]+=5.
        y[t>5,1:]+=1.0
    return Inputs(np.array([0.,0.]),0.,
           dict(TotalAcceleration=a,Gravity=a,Gyroscope=g,Orientation=y))


class GraphTest(unittest.TestCase):
    def test_preserves_graph_distance(self):
        paths=Paths(network())
        origin=paths.nearest([0.,0.])
        target=paths.nearest([0.,2.])
        pose=origin
        for n in range(8):
            prev=paths.position(*pose)
            pose,gap=paths.move(pose,target,.75)
            self.assertAlmostEqual(gap,6.-.75*n)
            self.assertLessEqual(np.linalg.norm(paths.position(*pose)-prev),.75001)
        np.testing.assert_allclose(paths.position(*pose),[0,2])
        with self.assertRaises(ValueError):
            paths.move(origin,target,1.)

    def test_no_jump_to_coincident_but_disconnected_point(self):
        paths=Paths(network())
        pose=paths.nearest([1.99,0.])
        check,res=paths.move(pose,paths.nearest([2.,-1.]),.75)
        self.assertFalse(np.isfinite(res))
        self.assertEqual(pose,check)

    def test_prefix_invariance(self):
        a,b=prepare(inputs(False)),prepare(inputs(True))
        for x,y in zip(a[:4],b[:4]):
            np.testing.assert_equal(x[:20],y[:20])
        out=[]
        for values in [a,b]:
            _,(_,positions),stats=display(Paths(network()),values,np.ones(len(values[0])))
            self.assertEqual(stats["shownFast"],0)
            out.append(positions)
        np.testing.assert_equal(out[0][:20],out[1][:20])

    def test_no_future_or_retrospective_nearest(self):
        y=Label(np.array([.24,.49,.50,.76]),np.zeros((4,2)),np.ones(4,bool))
        r=assess((np.array([.25,.50]),np.array([[7.,0.],[0.,0.]])),y)
        self.assertEqual((r["marks"],r["missing"],r["hit5"]),(4,2,1))

    def test_replays(self):
        for stem in ("dev","match","motion"):
            report=json.loads((HERE/(stem+".json")).read_text(encoding="utf8"))
            for name,stamp in report["source"].items():
                self.assertEqual(sha256((HERE/name).read_text(encoding="utf8").encode()).hexdigest(),stamp,name)
            for method,stats in report["all"].items():
                for k,n in stats.items():
                    self.assertEqual(n,sum(f[method][k] for f in report["folds"].values()))
                if "marks" in stats:
                    self.assertEqual(stats["trips"],42)
                    self.assertEqual(stats["marks"],921)
                    self.assertLessEqual(stats["hit3"],stats["hit5"])
                    self.assertLessEqual(stats["hit5"]+stats["missing"],stats["marks"])
        self.assertEqual(report["all"]["motion"]["shownFast"],0)
        self.assertEqual(report["all"]["raw"]["hit5"],891)
