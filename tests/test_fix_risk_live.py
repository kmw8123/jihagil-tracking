import unittest
import numpy as np
from fix_risk import live, experts
from tests.test_fix_risk import inputs


class Constant:
    def __init__(self,p):
        self.p = p
    def predict_proba(self,_):
        return np.array([[1.-self.p,self.p]])


class Live(unittest.TestCase):
    def setUp(self):
        self.f,self.v,self.p,self.t,self.z,_ = inputs(50)
        self.x = np.zeros(len(experts.NAMES))
    def frame(self,i):
        return i*.5,self.f[i],self.v[i],self.p[i],self.t[i],self.z[i],self.x

    def test_missing_conflict_and_epoch(self):
        g = live.Gate(Constant(.7))
        fix,p = g.update(*self.frame(0))
        self.assertAlmostEqual(p,.7)
        self.assertTrue(np.isnan(fix).all())
        self.assertTrue(np.isfinite(self.z[0]).all())
        with self.assertRaises(ValueError):
            g.update(*self.frame(0))
        with self.assertRaises(ValueError):
            g.update(*self.frame(3))
        g.reset()
        self.f[3]=2
        fix,p = g.update(*self.frame(3))
        self.assertIsNone(p)
        np.testing.assert_array_equal(fix,self.z[3])

    def test_bound_and_invalid(self):
        g = live.Gate(Constant(.01))
        for i in range(len(self.f)):
            fix,p = g.update(*self.frame(i))
            np.testing.assert_array_equal(fix,self.z[i])
        self.assertEqual(len(g.window.rows),32)
        g.reset()
        self.x[0] = np.nan
        with self.assertRaises(ValueError):
            g.update(*self.frame(0))
        with self.assertRaises(ValueError):
            live.Gate(Constant(-.3)).update(*self.frame(0)[:-1],np.zeros_like(self.x))
