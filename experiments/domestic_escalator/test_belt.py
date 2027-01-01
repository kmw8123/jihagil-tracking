"""Mechanical checks independent of private validation data."""
import unittest
import numpy as np
from experiments.domestic import state
from experiments.domestic.escalator import Belt

class TestBelt(unittest.TestCase):
    def setUp(self):
        self.z=np.zeros((20,24))
        self.h=np.full(20,1j)
        self.v=np.full(20,.1)
        self.s=np.full(20,.25)

    def test_nominal(self):
        b=Belt()
        self.assertAlmostEqual(b.vertical,.25)
        self.assertAlmostEqual(b.horizontal,.433012701892)
        self.assertAlmostEqual(b.horizontal**2+b.vertical**2,.25)
        for s in (self.s,-self.s):
            speed,w,_=b.velocities(self.v,self.z,s,self.h)
            np.testing.assert_allclose(speed[3:],b.horizontal)
            np.testing.assert_array_equal(w[:3],0)
            self.assertGreater(w[3],.99)

    def test_only_speed_is_replaced(self):
        b=Belt("fixed")
        self.z[:,0]=.775
        s=self.s*.8
        v,_,_=b.velocities(self.v,self.z,s,self.h)
        np.testing.assert_allclose(v,self.v*.5+b.horizontal*.5)

    def test_spike_and_fast_lift_do_not_engage_new_prior(self):
        for s in (np.zeros(20),np.r_[np.zeros(19),.25],self.s*4):
            v,w,g=Belt().velocities(self.v,self.z,s,self.h)
            np.testing.assert_array_equal(w+g,0.)
            np.testing.assert_allclose(v,state.transport(self.v,self.z,abs(s),np.sqrt(3.)))

    def test_stairs_without_previous_ride(self):
        self.z[:,[0,5,15,16,18]]=[2.,2.,1.8,1.4,.8]
        v,w,g=Belt().velocities(self.v,self.z,self.s*2,self.h)
        np.testing.assert_allclose(v,self.v)
        np.testing.assert_array_equal(w+g,0.)

    def test_add_relative_speed_only(self):
        self.z[6:,[0,5,15,16,18]]=[2.,2.,1.8,1.4,.8]
        self.s[6:]=.45
        v,_,g=Belt().velocities(self.v*10,self.z,self.s,self.h)
        self.assertAlmostEqual(v[6],.45*np.sqrt(3))
        self.assertLess(v[6],1.+Belt().horizontal)
        self.assertTrue(g[6]>0)
        self.assertEqual(g[-1],0.)

    def test_turn_or_reversal(self):
        for turn in (True,False):
            h=self.h.copy()
            s=self.s.copy()
            if turn:
                h[8:]=1.
            else:
                s[8:]*=-1.
            _,w,_=Belt().velocities(self.v,self.z,s,h)
            self.assertTrue(w[7]>0)
            self.assertEqual(w[8],0.)

    def test_smoothing_stays_on_one_flight(self):
        self.h[8:]=-1.
        v,_,_=Belt("axis").velocities(self.v,self.z,self.s,self.h)
        np.testing.assert_allclose(v[12:],Belt().horizontal)

    def test_invalid_settings(self):
        for kw in (dict(speed=0),dict(speed=np.nan),dict(degrees=90),dict(mode="other")):
            with self.assertRaises(ValueError):
                Belt(**kw)

if __name__=="__main__":
    unittest.main()
