"""Counterfactual input and sensor timestamp regression tests. No trajectory files."""
from unittest import TestCase
import numpy as np
from pressure_pair import controller as c,signals as s,predict as p,replay as r,evaluate as e,propagate as g


def observation(n=30):
    return dict(t=np.arange(n)*.5,mag=np.ones((n,3)),valid=np.ones(n,bool),
                time=np.array([.4,4.,4.,5.8]),kind=np.array([0,0,1,0]),source=np.array([0,0,1,0]),
                age=np.zeros(4),db=np.array([-65,-64,-72,-69.]))


class Controller(TestCase):
    def setUp(self):
        self.a=c.Storey([-3,-1,1],-3)
        self.a.update(-3)
        self.p=np.array([.1,.7,.2])

    def test_weak_once_not_enough(self):
        self.assertEqual(self.a.update(-3,radio=self.p),-3)
        for _ in range(11):
            self.assertEqual(self.a.update(-3),-3)
        self.assertEqual(self.a.update(-3,radio=self.p),-3)
        self.assertEqual(self.a.update(-3,radio=self.p),-1)

    def test_use_evidence_only_once(self):
        self.assertEqual(self.a.update(-3,radio=[.05,.9,.05]),-1)
        self.assertEqual(self.a.update(-1),-1)
        self.assertEqual(self.a.update(1),1)

    def test_expiry(self):
        self.a.update(-3,radio=[.05,.9,.05])
        for i in range(24):
            self.a.update(-3)
        self.assertEqual(self.a.update(-1),1)

    def test_motion_refractory(self):
        self.a.update(-1)
        for i in range(5):
            self.assertEqual(self.a.update(-1,radio=[1,0,0]),-1)
        self.assertEqual(self.a.update(-1,radio=[1,0,0]),-3)

    def test_magnetic_and_tie(self):
        for k in range(11):
            self.assertEqual(self.a.update(-3,mag=[.02,.96,.02]),-3)
        self.assertEqual(self.a.update(-3,mag=[.02,.96,.02],radio=[.03,.05,.92]),1)

    def test_magnetic_changes_without_radio(self):
        for i in range(11):
            self.a.update(-3,mag=[.05,.9,.05])
        self.assertEqual(self.a.update(-3,mag=[.05,.9,.05]),-1)
        self.assertEqual(len(self.a.mag),0)

    def test_copies_inputs(self):
        a=self.p.copy()
        self.a.update(-3,radio=a)
        a[:]=[1,0,0]
        self.assertEqual(self.a.update(-3,radio=self.p),-1)

    def test_bad_input_does_not_advance(self):
        for t,m in [(0,None),(-3,[np.nan,0.,0.]),(-3,[-.1,.1,1.]),(-3,[.5,.5]),(-3,[.5,.5,.5])]:
            with self.assertRaises(ValueError):
                self.a.update(t,mag=m)
        self.assertEqual(self.a.tick,0)
        with self.assertRaises(ValueError):
            c.Storey([],1)

    def test_no_evidence_reproduces_prior(self):
        for item in [-1,-1,1,-3,1,1,-1]:
            self.assertEqual(self.a.update(item),item)


class Sensors(TestCase):
    def setUp(self):
        self.keys=[np.array([0]),np.array([1])]

    def test_input_mask(self):
        data={k:np.ones((2,4)) for k in r.rec.CHANNELS}
        data['PRES']=np.ones((5,2))
        m=r.without_pressure(data)
        self.assertEqual(m['PRES'].shape,(0,2))
        self.assertEqual(data['PRES'].shape,(5,2))
        for key in set(data)-{'PRES'}:
            self.assertIs(m[key],data[key])
        with self.assertRaises(ValueError):
            r.without_pressure(data|dict(POSI=np.zeros(1)))

    def test_turn_interval_unlabelled(self):
        t=np.arange(1,7)*.5
        y=np.array([[0,0,0,1],[1.,0,0,1],[2.,0,0,2],[3.,0,0,2]])
        out,k=s.labels(t,y)
        np.testing.assert_array_equal(out,[1,1,np.nan,2,2,2])
        np.testing.assert_array_equal(k,[1,3,5])
        y[2,0]=1.1
        with self.assertRaises(ValueError):
            s.labels(t,y)

    def test_feature_prefix(self):
        w=observation()
        for kind in s.MODELS:
            a,b=s.inputs(w,self.keys,kind)
            x,y=s.inputs(p.truncate(w,10),self.keys,kind)
            np.testing.assert_array_equal(a[:10],x)
            np.testing.assert_array_equal(b[:10],y)

    def test_no_receiver_reuse(self):
        w=observation()
        x,b=s.wireless(w,self.keys)
        np.testing.assert_array_equal(np.flatnonzero(b),[1,8,12])
        self.assertTrue(x[6].any())
        self.assertFalse(x[7].any())
        self.assertFalse(x[0].any())

    def test_future_excluded(self):
        w=observation()
        for k in ('mark','f','v','POSI','z'):
            with self.assertRaises(ValueError):
                p.packets(w|{k:None},np.array([]),0,np.zeros(30),np.arange(2),{})

    def test_output_guard(self):
        with self.assertRaises(ValueError):
            g.path('test','2019',0)
        with self.assertRaises(ValueError):
            p.path('2022',24)

    def test_diagnostic(self):
        a=np.zeros((2,3))
        b=np.ones_like(a)
        x=e.swap(a,b)
        np.testing.assert_array_equal(x[:,:2],a[:,:2])
        np.testing.assert_array_equal(x[:,2],b[:,2])
        with self.assertRaises(ValueError):
            e.swap(a,b[:1])
        y=np.zeros((25,3))
        y[2:22,2]=2.
        self.assertEqual(e.counts(y)['returns10'],1)
        y[22,2]=2.
        self.assertEqual(e.counts(y)['returns10'],0)
