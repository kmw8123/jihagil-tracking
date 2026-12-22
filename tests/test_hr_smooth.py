"""Causal screen filter regression tests without model or data access."""
import unittest
import numpy as np
from history_rank.smooth import render, Screen


class FilterTest(unittest.TestCase):
    def test_no_lag_when_inertial_and_display_agree(self):
        v = .7*np.exp(.4j*np.arange(60))
        z = np.cumsum(v)
        a = np.c_[z.real, z.imag, np.full(len(z), -2)]
        np.testing.assert_allclose(render(a, v), a, rtol=0., atol=1.e-12)

    def test_level_gap_and_unavailable_imu(self):
        s = Screen()
        np.testing.assert_equal(s.update([0,0,-2], 1), [0.,0.,-2.])
        self.assertAlmostEqual(s.update([1,0,-2], 0)[0], .4)
        self.assertEqual(s.update([1,0,-1], 0)[0], 1.)
        self.assertTrue(np.isnan(s.update([np.nan]*3, 1)).all())
        self.assertEqual(s.update([3,0,-1], 0)[0], 3.)
        self.assertEqual(s.update([4,0,-1], np.nan)[0], 4.)

    def test_speed_limit_and_no_lookahead(self):
        rng = np.random.default_rng(23)
        v = 1.49*np.exp(.25j*np.cumsum(rng.normal(size=160)))
        z = np.cumsum(v)
        a = np.c_[z.real, z.imag, np.zeros(len(z))]
        y = render(a, -3*v)
        d = np.linalg.norm(y[:, :2]-a[:, :2], axis=1)
        self.assertLessEqual(d.max(), 2.00001)
        self.assertGreater(d.max(), 1.99)
        self.assertLessEqual(np.linalg.norm(np.diff(y[:, :2], axis=0), axis=1).max(), 1.50001)
        for n in (2, 9, 43, 50, 123):
            np.testing.assert_array_equal(y[:n], render(a[:n], -3*v[:n]))

    def test_suppress_jitter_while_standing(self):
        a = np.zeros((41, 3))
        a[1:, 0] = (-1.)**np.arange(40)*.7
        y = render(a, np.zeros(len(a), complex))
        self.assertLess(abs(y[:, 0]).max(), .3)
        np.testing.assert_equal(y[:, 2], 0.)


if __name__ == '__main__':
    unittest.main()
