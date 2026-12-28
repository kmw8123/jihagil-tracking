import json
import unittest

import numpy as np

from ..lift_imu_evidence.test_evidence import sample, ride
from ..lift_imu_evidence import horizontal
from .model import ARMS, Release, signs, infer, Restore
from .score import add_stats
from .run import HERE, code


def series(bins, d=.25, axis=0):
    return [[.5*(i+1), 'moving', d, 0., bool(axis), axis] for i in range(len(bins)//2)]


class ReturnTests(unittest.TestCase):
    def test_confirmed_recovery_conserves_the_original_target(self):
        for d in [1, -1]:
            b = ride(d)
            f = series(b,d=.52)
            new = infer(f,b)
            old = horizontal.infer(f,b)
            close = np.flatnonzero(old[:, 2] != old[:, 0])
            self.assertEqual(len(close),1)
            self.assertGreater(abs(old[close[0], 2]),1.5)
            self.assertLessEqual(np.max(np.abs(new)),.925)
            self.assertAlmostEqual(old[:, 2].sum(),new[:,0].sum())
            self.assertLess(abs(new[:,1].sum()),abs(new[:,0].sum()))
            np.testing.assert_equal(new[:close[0],0],old[:close[0],0])

    def test_one_way_signals_do_not_release_past_motion(self):
        b = ride(1)[:28]+[sample(height=3.)]*100
        f = series(b)
        new = infer(f,b)
        np.testing.assert_equal(new[:, :2],.25)

    def test_delayed_samples_cannot_change_the_past(self):
        x = ride(1)+ride(-1)
        f = series(x)
        out = infer(f,x)
        for n in range(len(f)+1):
            np.testing.assert_equal(infer(f[:n],x[:n*2]),out[:n])

    def test_stopped_and_missing_during_a_correction(self):
        p = Release()
        self.assertEqual(p.step(0j,False,3+0j),0j)
        self.assertLessEqual(abs(p.step(.6+0j,True)),.925)
        self.assertGreater(abs(p.debt),0)
        self.assertEqual(p.step(0j,False,clear=True),0j)
        self.assertEqual(p.step(.6+0j,True),.6+0j)

    def test_limits_on_oblique_inputs_and_time_expiry(self):
        p = Release()
        d = .3+.75j
        for i in range(5):
            v = p.step(d,True,4+7j if i == 0 else None)
            self.assertLessEqual(abs(v),.9250001)
            self.assertLessEqual(abs(v-d),.7500001)
            if i==4:
                self.assertEqual(v,d)
        with self.assertRaises(ValueError):
            p.step(.1j, False)
        with self.assertRaises(ValueError):
            p.step(1+0j,True)

    def test_contradictory_signs_and_noise(self):
        f = series([sample()]*2,axis=-1)[0]
        self.assertEqual(signs(f,[sample(.7)]*2),(-1,1,False))
        self.assertEqual(signs(f,[sample(-.7)]*2),(-1,-1,True))
        f[4] = False
        for row in (sample(spread=1.,accel=.8),sample(accel=.7,spin=.8),sample()):
            self.assertEqual(signs(f,[row]*2),(0,0,False))
        self.assertEqual(signs(f,[sample(.7)]),(0,0,False))
        self.assertEqual(signs(f,[sample(.7)]*2),(0,1,True))

    def test_no_double_correction_after_inertial_suppression(self):
        b = ride(1)
        f = series(b,axis=1)
        for j, row in enumerate(f):
            if b[j*2].acceleration < 9.81:
                row[5] = -1
        out = infer(f,b)
        np.testing.assert_equal(out[:,2],0.)
        np.testing.assert_equal(out[:,5],0.)

    def test_missing_tick_breaks_the_recovery(self):
        b = ride(-1)
        f = series(b)
        old = horizontal.infer(f,b)
        t = np.flatnonzero(old[:,2]!=old[:,0])[0]
        f[t-1][1:4] = ['missing',0.,0.]
        out = infer(f,b)
        np.testing.assert_equal(out[t-1],0.)
        np.testing.assert_equal(out[t:,:2],.25)

    def test_invalid_clock(self):
        with self.assertRaises(ValueError):
            Restore().step([1.,'moving',.2,.2,False,0],[])
        with self.assertRaises(ValueError):
            infer(series([sample()]*6),[])

    def test_interval_accounting(self):
        v = np.asarray([[1.,0.,-1.],[1.,0.,2.],[2.,0.,-1.]])
        summary = add_stats([(0.,v,1,True)])
        self.assertEqual(summary['backwardTicks'],[0,0,2])
        self.assertEqual(summary['tailsWithoutOutput'],1)
        self.assertEqual(summary['acquiredThree'],[0,1,1])
        self.assertEqual(summary['lostThree'],[0,0,0])
