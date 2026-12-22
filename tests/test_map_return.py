"""Check new gate, displayed speed and published comparison against control."""
from unittest import TestCase
import numpy as np
from map_motion import fallback, returning, verify


def row(x, level=0):
    return np.array([x, 0., level])


class ReturnTests(TestCase):
    def test_delay_restarts_with_radio(self):
        self.assertEqual(fallback.delay(np.inf, 25.),0.)
        self.assertEqual(fallback.delay(30., 400.),0.)
        self.assertEqual(fallback.delay(37.5, 300.),.5)
        self.assertEqual(fallback.delay(np.inf, 75.),1.)
        self.assertEqual(fallback.delay(0., 100.),0.)
        with self.assertRaises(ValueError):
            fallback.delay(np.nan, 1.)

    def test_feature_clock(self):
        state = fallback.Evidence()
        x = [state.tick(np.inf,2j,3j,np.ones(3),np.ones(3),.1)[0] for _ in range(100)]
        self.assertEqual(x[59],0.)
        self.assertEqual(x[89],1.)
        self.assertTrue((np.diff(x)>=0).all())

    def test_silent_movement(self):
        state = returning.Bridge(np.r_[10.,np.zeros(16)])
        for j in range(300):
            q = row(.35*j)
            a, b = state.tick(q,q, np.inf, np.zeros(3), np.ones(3),0.)
            np.testing.assert_allclose(a, q, atol=1.e-8)
            np.testing.assert_allclose(b, q, atol=1.e-8)

    def test_return_over_several_ticks(self):
        state = returning.Bridge(np.r_[10.,np.zeros(16)])
        raw,smoothed = [],[]
        for j in range(300):
            a,b = state.tick(row(0.),row(9.), np.inf if j<140 else 0.,
                             np.ones(3),np.ones(3),0.)
            raw.append(a[0])
            smoothed.append(b[0])
        self.assertGreater(raw[139]-raw[140],1.)
        self.assertLess(smoothed[139]-smoothed[140],.5)
        self.assertLess(abs(smoothed[-1]),1.e-5)
        self.assertLessEqual(abs(np.diff(smoothed)).max(),1.50001)

    def test_level_conflict(self):
        state = returning.Bridge(np.ones(17))
        with self.assertRaises(ValueError):
            state.tick(row(0.),row(1.,1), 0., np.ones(3),np.ones(3),0.)

    def test_preference(self):
        x = np.arange(-22,23,dtype=float)[:,None]
        y = np.sign(x.ravel())
        w = fallback.fit(x,y)
        self.assertGreater(fallback.probability(x[-1],w),.5)
        with self.assertRaises(ValueError):
            fallback.fit(x,np.zeros(len(x)))

    def test_bad_count(self):
        from map_motion.policy import read
        d = read('regression')['tables']['blended']
        r = d['candidates']['full']
        r['old_empty']['n'] += 1
        with self.assertRaisesRegex(ValueError,'Candidate split'):
            verify.candidates(r,None,None,None)
