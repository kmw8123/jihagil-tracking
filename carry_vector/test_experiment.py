"""Synthetic invariants for the causal motion evaluator. No personal data."""
import unittest
import numpy as np
from . import experiment as e


def example(n=20):
    t=np.arange(e.HZ*n+1)/e.HZ
    return dict(pos=np.c_[t,np.zeros_like(t),np.ones_like(t)],
                valid=np.ones(len(t),bool),start=2,end=n)


def channels():
    t=np.linspace(0.,6.,1201)
    a=np.c_[t,np.zeros((len(t),2)),np.full(len(t),9.80665)]
    g=np.c_[t,np.zeros((len(t),2)),np.full(len(t),np.pi/2.)]
    return a,g


class Motion(unittest.TestCase):
    def test_positive_yaw(self):
        a,g=channels()
        u,_=e.relative(e.project(a,g,6),1)
        np.testing.assert_allclose(u,1j**(np.arange(6)-1),atol=1.e-8)

    def test_no_future(self):
        a,g=channels()
        before=e.relative(e.project(a,g,6),1)
        g[g[:,0]>3.,1:]=0.
        a[a[:,0]>3.,1:]=[2.,0.,7.]
        after=e.relative(e.project(a,g,6),1)
        for p,q in zip(before,after):
            np.testing.assert_allclose(p[:3],q[:3],atol=1.e-8)

    def test_gap(self):
        a,g=channels()
        with self.assertRaises(ValueError):
            e.project(a,g[(g[:,0]<2.)|(g[:,0]>3.)],6)

    def test_origin(self):
        r=example()
        self.assertEqual(e.origin(r),2)
        r['valid'][e.HZ+20]=False
        self.assertEqual(e.origin(r),3)
        r['valid'][:]=False
        with self.assertRaises(ValueError):
            e.origin(r)

    def test_course_without_yaw(self):
        r=example()
        p=np.ones(r['end'],complex)*1j
        self.assertEqual(e.course(r,dict(turned=p))['angle_change_deg']['turned']['mae'],0.)
        metrics=e.offsets(r,dict(turned=p),1)['scores']['turned']
        self.assertAlmostEqual(metrics['angle_deg']['mae'],90.)
        self.assertAlmostEqual(metrics['length_m']['mae'],0.)
        self.assertAlmostEqual(metrics['vector_m']['mae'],np.sqrt(2),places=4)

    def test_startup_wait(self):
        r=example()
        r['pos'][:,0]=np.maximum(0.,r['pos'][:,0]-8.)
        with self.assertRaises(ValueError):
            e.origin(r)
        self.assertEqual(e.origin(r,extended=True),9)

    def test_exclusions(self):
        r=example()
        r['valid'][5*e.HZ:7*e.HZ]=False
        v=dict(motion=np.ones(r['end'],complex))
        self.assertEqual(e.offsets(r,v,1)['excluded'],3)
        self.assertEqual(e.cumulative(r,v)['excluded'],2)
        self.assertEqual(e.cumulative(r,v)['position_m']['motion']['mae'],0.)

    def test_no_motion_not_zero_angle(self):
        self.assertEqual(e.direction(np.array([0j]),np.array([1j]))[0],180.)
        with self.assertRaises(ValueError):
            e.direction(np.array([1j]),np.array([0j]))

    def test_no_other_ids(self):
        for i in (-1,4,5):
            with self.assertRaises(ValueError):
                e.files(i)
