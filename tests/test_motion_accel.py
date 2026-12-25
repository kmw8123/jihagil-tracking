"""No participant or archive required. Check interfaces, masks and the pre-test lock."""
import json
import unittest

import numpy as np

from motion_accel.evaluate import markers
from motion_accel.model import DT, features, graph, optical, predict
from motion_accel.pilot import bouts
from motion_accel.run import HERE
from motion_accel.distance import aligned_windows
from motion_accel.lock import freeze


def fixture(duration=10, hz=100):
    t = np.arange(0, int(duration*hz)+1) / hz
    return np.column_stack((t, np.sin(t), np.cos(2*t), 9.81 + np.sin(12*t)))


class Constant:
    def predict(self, x):
        assert x.shape[1] == 16
        return np.full(len(x), 1.2)


class Accelerometer(unittest.TestCase):
    def test_rate_and_causality(self):
        a = fixture()
        t, x, ok = features(a)
        short_t, low, low_ok = features(a[::2])
        self.assertEqual(x.shape, (40,16))
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(t, short_t)
        np.testing.assert_array_equal(x, low)
        np.testing.assert_array_equal(ok, low_ok)
        earlier = features(a[:501])[1]
        a[a[:,0] > 5, 1:] *= 13
        np.testing.assert_array_equal(earlier, features(a)[1][:20])
        np.testing.assert_array_equal(earlier, x[:20])

    def test_missing_and_recovery(self):
        a = fixture()
        t, v, ok = predict(Constant(), a[(a[:,0] < 4) | (a[:,0] >= 5)])
        self.assertTrue(np.isnan(v[(t > 4) & (t <= 5)]).all())
        self.assertTrue(ok[t>5].all())
        self.assertTrue((v[t>5] > 0).all())
        self.assertTrue(np.array_equal(np.isfinite(v), ok))
        stationary = fixture()
        stationary[:, 1:] = [0,0,9.81]
        _, v, ok = predict(Constant(),stationary)
        self.assertTrue(ok.all() and (v == 0).all())

    def test_marker_clock_and_missing(self):
        times = np.array([0,.32,.97,1.26,2.21])
        p = np.column_stack(([0,.25,.75,1.25,2.],np.zeros(5)))
        use = np.array([False,False,True,True,True])
        v = np.ones(8)
        ok = np.ones(len(v),bool)
        self.assertEqual(markers(times,p,use,v,ok), ([0.,0.,0.],0,0))
        ok[5] = False
        self.assertEqual(markers(times,p,use,v,ok), ([0.,0.],0,1))
        self.assertEqual(markers(times,p,use,v[:3],ok[:3]), ([0.],0,2))

    def test_forbidden_groups_and_unusable_recording(self):
        for loader in (graph, optical):
            for bad in ("test", "holdout", 3, None):
                with self.assertRaises(ValueError):
                    next(loader(bad))
        for bad in (fixture()[::-1], fixture()[:1], fixture()[:,:3], fixture()*np.nan):
            with self.assertRaises(ValueError):
                features(bad)

    def test_activity_edges_are_diagnostics(self):
        t = DT*np.arange(1,101)
        self.assertIsNone(bouts(t,t<1))
        np.testing.assert_array_equal(bouts(t,(t>5)&(t<=15)),[5.,15.])

    def test_clock_bound_is_required(self):
        t = DT * np.arange(1, 41)
        v = np.ones_like(t)
        ref = np.column_stack((t,v))
        for value in (None, .126, -1., float("nan"), False):
            with self.assertRaises(ValueError):
                aligned_windows(t, v, v > 0, ref, 10, clock_error_bound_s=value)

    def test_aligned_truth_and_early_phone_shutdown(self):
        t = DT * np.arange(1, 41)
        rt = np.linspace(0,20,1202)
        ref = np.column_stack([rt, rt*.1])
        pred = np.full(len(t),.5)
        errors, bad, missing = aligned_windows(t,pred,pred>0,ref,10,clock_error_bound_s=.1)
        self.assertEqual((len(errors),bad,missing),(1,0,1))
        self.assertAlmostEqual(errors[0],0)
        ref[5,1] = -.01
        self.assertEqual(aligned_windows(t,pred,pred>0,ref,10,clock_error_bound_s=0),([],1,1))
        ref[5,1] = -.0001
        valid = pred>0
        valid[5] = False
        self.assertEqual(aligned_windows(t,pred,valid,ref,10,clock_error_bound_s=0),([],0,2))
        clipped = np.delete(ref,np.arange(10,20),axis=0)
        self.assertEqual(aligned_windows(t,pred,valid,clipped,10,clock_error_bound_s=0),([],1,1))

    def test_locked_setup_and_independent_groups(self):
        lock = json.loads((HERE / "lock.json").read_text("utf8"))
        self.assertEqual(lock,freeze())
        self.assertEqual(lock["independent"]["opened"],0)
        self.assertEqual(lock["independent"]["sealedPeople"],18)
        self.assertFalse(lock["independent"]["approved"])
        self.assertEqual(lock["features"],16)
        d = json.loads((HERE / "development.json").read_text("utf8"))
        self.assertFalse(d["pilot"]["modelAccuracyComputed"])
        self.assertEqual(d["wu"]["models"]["accel"]["all"]["10"]["n"],196)
        self.assertEqual(d["wu"]["models"]["oneSecondGap"]["all"]["10"]["missing"],26)
        self.assertEqual(d["graph"]["models"]["accel"]["n"],1034)
        self.assertEqual(d["graph"]["models"]["accel"]["missing"],1)
