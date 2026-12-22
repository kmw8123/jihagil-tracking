"""Synthetic training-only survey geometry. No archive or sensor cache access."""
import unittest

import numpy as np

from field16.survey import align, withheld


def markers(*rows):
    t, east, north, floor = np.asarray(rows).T
    return np.column_stack([t, north/111320., east/111320., floor])


class SurveyTest(unittest.TestCase):
    def test_corner_preserved_without_heading_or_scale(self):
        t = np.arange(.5, 4.1, .5)
        y = markers((0, 1, 2, 2), (4, 4, 5, 2))
        v = np.repeat([.5j, -.5], 4)
        z, floor, quality = align(t, y, [0, 0], v)
        np.testing.assert_allclose(z, 1+2j+np.cumsum(np.repeat([.75, .75j], 4)))
        np.testing.assert_array_equal(floor, 2.)
        self.assertTrue(np.all((quality > 0) & (quality <= 1)))
        self.assertLess(quality[3], quality[0])
        self.assertEqual(quality[-1], 1.)

    def test_fractional_endpoints_and_pauses(self):
        t = np.arange(.5, 4.1, .5)
        y = markers((.75, 0, 0, 0), (3.25, 1.5, 0, 0))
        v = np.full(len(t), .5)
        v[2:4] = 0.
        z, floor, q = align(t, y, [0, 0], v)
        np.testing.assert_allclose(z[q > 0], [.25, .25, .25, .75, 1.25])
        np.testing.assert_array_equal(q == 0, [1, 0, 0, 0, 0, 0, 1, 1])
        self.assertTrue(np.isnan(z[q == 0]).all() and np.isnan(floor[q == 0]).all())

    def test_no_vertical_interpolation_or_impossible_speed(self):
        t = np.arange(.5, 6.1, .5)
        y = markers((0, 0, 0, 0), (2, 2, 0, 1), (4, 22, 0, 1), (6, 24, 0, 1))
        z, floor, q = align(t, y, [0, 0], np.full(len(t), .5))
        np.testing.assert_array_equal(q[:8], [0, 0, 0, 1, 0, 0, 0, 1])
        np.testing.assert_allclose(z[7:], 22+np.arange(5)*.5)
        np.testing.assert_array_equal(floor[q > 0], 1.)

    def test_bad_inertial_span_stays_local(self):
        t = np.arange(.5, 4.1, .5)
        y = markers((0, 0, 0, 0), (2, 2, 0, 0), (4, 4, 0, 0))
        for first in (np.nan, 12., -1.5):
            v = np.full(len(t), .5)
            v[0] = first
            z, _, q = align(t, y, [0, 0], v)
            np.testing.assert_array_equal(q[:3], 0.)
            np.testing.assert_allclose(z[3:], t[3:])
        with self.assertRaises(ValueError):
            align(t, y[::-1], [0, 0], v)
        with self.assertRaises(ValueError):
            align(t[:-1], y, [0, 0], v)

    def test_held_marker_is_not_a_constraint(self):
        t = np.arange(.5, 4.1, .5)
        v = np.repeat([.5j, -.5], 4)
        y = markers((0, 0, 0, 0), (2, 2, 0, 0), (4, 2, 2, 0))
        n, error = withheld(t, y, [0, 0], v)
        self.assertEqual(n, 1)
        np.testing.assert_allclose(error, [[np.sqrt(2.), 0.]], atol=1.e-9)
        y[1, 2] = 0.
        _, error = withheld(t, y, [0, 0], v)
        self.assertAlmostEqual(error[0, 1], 2.)


if __name__ == "__main__":
    unittest.main()
