import unittest
import numpy as np

from perfloc_track.direction import alarms, measure


class Direction(unittest.TestCase):
    def test_sustained_direction_and_reversal(self):
        z = np.r_[np.linspace(0., 5., 45), np.linspace(5., -3., 65)]
        e = alarms(z)
        self.assertEqual(e[e != 0].tolist(), [1, -1])
        for i in range(len(z)):
            np.testing.assert_array_equal(e[:i], alarms(z[:i]))

    def test_slow_drift_and_gap(self):
        z = np.r_[np.linspace(0., 4., 401), np.nan, np.full(21, 7.)]
        self.assertFalse(alarms(z).any())

    def test_no_cherry_picking(self):
        t = np.arange(1., 9.)
        y = np.array([[100., 0., 0., 0.], [102., 0., 0., 3.], [104., 0., 0., 6.],
                      [107., 0., 0., 3.], [108., 0., 0., 3.]])
        r = measure(t, np.array([1, -1, 0, 0, -1, 0, -1, 1]), y)
        self.assertEqual(r, dict(spans=3, correct=1, mixed=1, no_onset=1, opposite=0,
                                 repeated_correct=1, outside=1, onsets=5))
        self.assertEqual(measure(t[:0], np.zeros(0), y)['no_onset'], 3)
