"""Synthetic UAH pressure tracking checks, independent of all survey files."""
import unittest

import numpy as np

from uah_trial.vertical import predict


def pressure(levels, height=4., base=980.):
    return base*np.exp(-np.asarray(levels)*height/8434.5)


class Vertical(unittest.TestCase):
    def test_three_floor_ride_and_separate_descending_flights(self):
        trace = np.r_[np.zeros(25), np.linspace(0., 3., 33), np.full(30, 3.),
                      np.linspace(3., 2., 39), np.full(28, 2.),
                      np.linspace(2., 1., 39), np.ones(28),
                      np.linspace(1., 0., 39), np.zeros(28)]
        for h, p in ((3.1, 1012.), (4.6, 905.)):
            out = predict(pressure(trace, h, p), 0, h, np.zeros(len(trace)-1))
            switches = out[np.diff(np.r_[0., out]) != 0.]
            np.testing.assert_array_equal(switches, [1., 2., 3., 2., 1., 0.])
            np.testing.assert_array_equal(out[[69, 130, 197, -1]], [3., 2., 1., 0.])

    def test_slow_offset_is_absorbed_before_new_flight(self):
        bias = np.r_[np.linspace(0., 1.2, 180), np.full(60, 1.2)]
        z = np.r_[bias, np.linspace(1.2, 2.2, 41), np.full(50, 2.2)]
        for sign, launch in ((1., 1.), (-1., 2.)):
            out = predict(pressure(sign*z), launch, 4., np.zeros(len(z)-1))
            np.testing.assert_array_equal(out[:len(bias)-1], launch)
            np.testing.assert_array_equal(out[-20:], launch+sign)
            self.assertEqual(np.count_nonzero(np.diff(out)), 1)

    def test_impulses_partial_flight_and_building_limits(self):
        z = np.zeros(210)
        z[10] = -1.3
        z[30:32] = 1.
        z[70:91] = np.linspace(0., .54, 21)
        z[91:112] = np.linspace(.54, 0., 21)
        np.testing.assert_array_equal(predict(pressure(z), 2., 4., np.ones(209)), 2.)
        for origin, direction in ((0., -1.), (3., 1.)):
            straight = direction*np.linspace(0., 2., 40)
            np.testing.assert_array_equal(predict(pressure(straight), origin, 4., np.zeros(39)),
                                          origin)

    def test_missing_pressure_fallback_and_restart(self):
        old = np.array([0., 1., 1., 2., 2., 3.])
        np.testing.assert_array_equal(predict(np.full(7, np.nan), 0., 4., old), old)
        z = np.r_[np.zeros(24), np.nan, np.nan, np.full(37, 1.8)]
        p = pressure(z)
        fallback = np.zeros(len(p)-1)
        fallback[23:26] = [1., 2., 2.]
        out = predict(p, 0., 4., fallback)
        np.testing.assert_array_equal(out[:23], 0.)
        self.assertEqual(out[23], 1.)
        np.testing.assert_array_equal(out[24:], 2.)
        np.testing.assert_array_equal(predict([np.nan, 0., np.inf], 3., 4., [np.nan, -1.]), 3.)

    def test_causal_prefix_and_pressure_precedence(self):
        trace = np.r_[np.zeros(15), np.linspace(0., 2., 26), np.full(50, 2.),
                      np.linspace(2., .1, 50), np.zeros(44)]
        p = pressure(trace)
        old = np.arange(len(trace)-1, dtype=float) % 4
        out = predict(p, 1., 4., old)
        np.testing.assert_array_equal(out, predict(p, 1., 4., np.full(len(old), np.nan)))
        for k in (0, 1, 17, 29, 42, 95, 132, len(old)):
            np.testing.assert_array_equal(out[:k], predict(p[:k+1], 1., 4., old[:k]))

    def test_reject_invalid_geometry_and_shape(self):
        for bad in (0., -1., np.nan):
            with self.assertRaises(ValueError):
                predict([980., 980.], 1., bad, [0.])
        for level in (-1., .5, 4.):
            with self.assertRaises(ValueError):
                predict([980., 980.], level, 4., [0.])
        with self.assertRaises(ValueError):
            predict([980.], 1., 4., [0.])


if __name__ == '__main__':
    unittest.main()
