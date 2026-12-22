import unittest
from unittest.mock import patch

import numpy as np

from outage import course, training, recovery, cache, evaluate
from uah_trial import sensitivity, tracker, compare


def motion(n):
    u = np.linspace(-1.,1.,n)
    return dict(quality=np.linspace(.45,.95,n),v=.7*np.exp(1j*u),turn=np.full(n,2./n))


def signals(n):
    # These local test-plan values are synthetic.
    return dict(t=.5*np.arange(1,n+1),start=np.zeros(4),origin=np.zeros(2),
                pressure=np.full(n+1,1013.),gps=np.full((n,3),np.nan),s=np.zeros((n,3)),height=4.)


class Course(unittest.TestCase):
    def test_rotation_equivariance_and_prefix(self):
        raw = motion(601)
        r = np.exp(.87j)
        x,q = course.inputs(raw,raw['turn'])
        a,b = course.inputs(dict(raw,v=r*raw['v']),raw['turn'])
        np.testing.assert_allclose(a,x*r,atol=1e-10)
        np.testing.assert_allclose(b,q,atol=1e-10)
        for n in (1,10,60,316,539):
            prefix = {k:v[:n] for k,v in raw.items()}
            px,pq = course.inputs(prefix,prefix['turn'])
            np.testing.assert_allclose(px,x[:n],atol=1e-10)
            np.testing.assert_allclose(pq,q[:n],atol=1e-10)

    def test_fit_complex_correction_without_fitting_outlier(self):
        x = np.zeros((96,9),complex)
        x[:,0] = np.exp(1j*np.linspace(0,3,96))
        y = x[:,0]*(.9+.42j)
        y[0] = -200.
        coef = course.fit([(x,y)])
        self.assertLess(abs(coef[0]-(.9+.42j)),.05)
        with self.assertRaises(ValueError):
            course.fit([(x[:4],y[:4])])

    def test_unknown_context_and_invalid_inputs(self):
        raw = motion(61)
        with self.assertRaises(ValueError):
            course.inputs(dict(raw,route=1),raw['turn'])
        with self.assertRaises(ValueError):
            course.inputs(raw,raw['turn'][:-1])
        with self.assertRaises(ValueError):
            recovery.estimate(dict(signals(61),reference=[]),None,raw,{})
        with self.assertRaises(ValueError):
            cache.name(44)

    def test_no_movement_and_no_heading(self):
        raw = motion(80)
        raw['v'][:] = 0
        k = course.predict(raw,raw['turn'],np.ones(9))
        self.assertTrue(np.isfinite(k['quality']).all())
        self.assertFalse(k['v'].any())

    def test_route_exclusion(self):
        for r in (*cache.sv.ROUTES,None):
            coef,c = training.parameters(r)
            self.assertEqual(coef.shape,(9,))
            self.assertTrue(.8<=abs(c)<=1.25)


class Recovery(unittest.TestCase):
    def test_no_radio_is_exact_control(self):
        a = signals(101)
        x = motion(101)
        got = recovery.estimate(a,None,x,{})
        base = tracker.estimate(a,None,x,{})
        np.testing.assert_array_equal(got,base)
        compare.profile(got)

    def test_consensus_is_fresh_and_same_level(self):
        proposal = (np.array([8.+0j]),np.ones(1),.95)
        with patch.object(tracker.Cloud,'correct',return_value=None):
            c = recovery.Recovery(0j,0,None)
            c.tick = 1
            c.correct(proposal)
            self.assertEqual(abs(c.z.mean()),0.)
            c.tick = 46
            c.correct(proposal)
            self.assertEqual(abs(c.z.mean()),0.)
            c.arrival = c.tick = 50
            c.correct(proposal)
            self.assertEqual(abs(c.z.mean()),0.)
            c.tick += 1
            c.correct(proposal)
            self.assertGreater(c.z.mean().real,0.)
            self.assertLessEqual(c.z.mean().real,5.)

    def test_sparse_only_at_receipt(self):
        t = np.arange(130)*.5
        events = {4:1,61:2,65:3,67:4,125:5}
        sparse = sensitivity.limited(t,events,30.)
        self.assertEqual(sparse,{4:1,65:3,125:5})
        self.assertTrue(np.isinf(sensitivity.age(t,sparse)[:4]).all())

    def test_gain_loss_and_missing(self):
        x = np.array([[5.,1,0],[4.,0,1],[np.inf,0,0]])
        y = np.array([[6.,1,0],[4.,1,1],[5.,1,0]])
        self.assertEqual(evaluate.delta(x,y),dict(n=3,before=1,after=2,gain=2,loss=1))


if __name__=='__main__':
    unittest.main()
