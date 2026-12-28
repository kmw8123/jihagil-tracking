import unittest
from collections import defaultdict,Counter
from types import SimpleNamespace
import numpy as np
from .stream import infer,new_signals,edge
from .learn import snapshots,registry,fit
from .grade import visits
from unseen_site.metrics import score


class Check(unittest.TestCase):
    def setUp(self):
        self.anchors={0:{'a':0j},1:{'a':0j}}
        self.model=SimpleNamespace(X_thresholds_=np.array([-90.,-50.]),y_thresholds_=np.array([0.,1.]))
        self.t=np.arange(1,11)
        self.signals=[(i,0j,1,x) for i,x in zip([1,2,3,4,6,7],[-50,-50,-90,-90,-50,-50])]
        self.ok=np.zeros(11,bool)
        self.x=np.tile([1.,2.,1.],(10,1))

    def play(self,signals=None,n=10):
        return infer(self.t[:n],self.ok[:n+1],self.x[:n],self.signals if signals is None else signals,
                     [1],self.anchors,self.model)

    def test_causal(self):
        x,h=self.play()
        np.testing.assert_array_equal(x[:,2],[1,1,1,0,0,0,1,1,1,1])
        for n in range(1,11):
            a,b=self.play([q for q in self.signals if q[0]<=n],n)
            np.testing.assert_array_equal(a,x[:n])
            self.assertEqual(h[:n],b)

    def test_block(self):
        self.ok[4]=True
        np.testing.assert_array_equal(self.play()[0],self.x)
        self.ok[:]=False
        self.anchors[2]={'a':0j}
        self.assertIsNone(edge(self.anchors,[1]))
        np.testing.assert_array_equal(self.play()[0],self.x)
        self.assertIsNone(edge(self.anchors,[0,1]))

    def test_sparse(self):
        for seq in (self.signals[:2],self.signals[:3]+self.signals[2:3],self.signals[2:4]):
            np.testing.assert_array_equal(self.play(seq)[0],self.x)
        self.assertEqual(list(new_signals([8],self.signals[:2])),[None])
        slots=list(new_signals([1,2],[(1,1j,1,-80),(1,1j,1,-60)]))
        self.assertEqual(slots,[(1,1j,1,-60),None])

    def test_minimum_time(self):
        self.anchors[1]['a']=60j
        np.testing.assert_array_equal(self.play()[0],self.x)

    def test_train_only(self):
        x=list(snapshots(b'WIFI;1;x;x;A;x;-60\nWIFI;3;x;x;A;x;-30\n',[0,1,3,6]))
        self.assertEqual(x,[{},{b'a':-60.},{b'a':-30.},{}])
        walk=[(1,(0,0),x[1])]
        self.assertEqual(registry([walk,walk]),{})
        self.assertEqual(registry([walk]*3),{1:{b'a'}})
        m=fit(np.array([[-90,0],[-60,1]]))
        np.testing.assert_array_equal(m.predict([-90,-60]),[0.,1.])

    def test_censored(self):
        y=np.array([[0,0,0,0],[1,0,0,1],[2,0,0,1],[3,0,0,0]])
        t=np.array([1,2,3])
        x=np.array([[0,0,0],[0,0,1],[np.nan,np.nan,np.nan]])
        c=defaultdict(Counter)
        v=score(t,x,y)
        visits(c,y,t,[(0,None,0,0)]*3,[1],{'guard':v})
        d=c['absent']
        self.assertEqual((d['visits'],d['one_mark'],d['guard_floor_never'],d['guard_floor_later']),(2,1,1,1))
        self.assertEqual((d['guard_floor_short'],d['never_target_unregistered']),(1,1))
