"""Synthetic drawings and public totals only. Do not open any private survey."""
from types import SimpleNamespace
import unittest

import numpy as np

from passability import segments


def drawings():
    y, x = np.mgrid[:5, :9]
    z = x+1j*y
    a = np.array([[1., 0.], [0., 1.], [0., 0.]])
    raw = z.copy()
    raw[:, 3:6] = np.where(x[:, 3:6] <= 4, 2, 6)+1j*y[:, 3:6]
    return {-1: SimpleNamespace(raw=raw, frame=a), 2: SimpleNamespace(raw=z, frame=a)}


class SegmentQueries(unittest.TestCase):
    def test_gap_between_supported_endpoints_has_a_nonzero_fraction(self):
        row = segments(drawings(), -1, 1j, 8+1j, step=1.)
        self.assertTrue(row['valid'])
        self.assertEqual(row['max_m'], 2.)
        self.assertEqual(row['end_m'], 0.)
        self.assertAlmostEqual(float(row['outside']), 3/9)

    def test_broadcast_and_unsupported_layer(self):
        q = segments(drawings(), [[-1], [2], [3]], [0., 4.], 8., step=1.)
        self.assertEqual(q['outside'].shape, (3, 2))
        np.testing.assert_array_equal(q['valid'], [[1, 1], [1, 1], [0, 0]])
        np.testing.assert_allclose(q['outside'][:2], [[3/9, 2/5], [0., 0.]])
        self.assertTrue(np.isnan(q['outside'][2]).all())

    def test_unavailable_is_distinct_from_free(self):
        q = segments(drawings(), [2, np.nan, 2, 2, 2], [2, 2, np.nan, 1, 2],
                     [3, 3, 3, 9., np.inf])
        np.testing.assert_array_equal(q['valid'], [1, 0, 0, 0, 0])
        for k in ('max_m', 'end_m', 'outside'):
            self.assertTrue(np.isnan(q[k][1:]).all())
        self.assertFalse(segments({}, 1., 1., 2.)['valid'])
        self.assertEqual(segments(drawings(), -1, [], [])['valid'].size, 0)

    def test_point_margin_and_reverse(self):
        a = drawings()
        self.assertEqual(segments(a, -1, 4., 4., margin=2.)['outside'], 0.)
        self.assertEqual(segments(a, -1, 4., 4., margin=1.)['outside'], 1.)
        q = segments(a, -1, [1., 4.], [4., 1.])
        for key in ('max_m', 'outside'):
            self.assertEqual(q[key][0], q[key][1])
        np.testing.assert_array_equal(q['end_m'], [2., 0.])

    def test_world_to_pixel_rotation_and_scale(self):
        # Map coordinates (east, north) to pixel (2*north, 4-2*east).
        y, x = np.mgrid[:5, :9]
        a = np.array([[0., -2.], [2., 0.], [0., 4.]])
        layer = SimpleNamespace(frame=a, raw=(4-y)/2+1j*x/2)
        q = segments({0: layer}, 0, 0j, 2+4j, step=.1)
        self.assertTrue(q['valid'])
        self.assertEqual(q['outside'], 0.)
        self.assertEqual(q['end_m'], 0.)

    def test_chunk_boundary_and_invalid_query(self):
        n = 13000
        q = segments(drawings(), -1, np.zeros(n), 8., step=1.)
        np.testing.assert_allclose(q['outside'], 1/3)
        for kw in ({'step': 0.}, {'step': np.nan}, {'margin': -1.}):
            with self.assertRaises(ValueError):
                segments(drawings(), -1, 0., 1., **kw)

    def test_prefix_and_floor_reset_in_statistics(self):
        from passability.audit import inspect, grades
        v = np.zeros((21, 3))
        v[:, 2] = -1
        v[8, 0] = 4.
        v[10:, 2] = 2
        counts, state = inspect(drawings(), v)
        self.assertEqual((counts['change'], counts['valid'], counts['flagged']), (1, 19, 2))
        self.assertFalse(state[2][17])
        self.assertTrue(state[2][18])
        prefix = inspect(drawings(), v[:9])[1]
        for x, y in zip(state, prefix, strict=True):
            np.testing.assert_array_equal(x[:9], y)
        score = np.array([[6., 1., 0.], [0., 0., 1.], [4., 1., 0.]])
        totals = grades(score, np.array([8, 10, 18]), state)
        self.assertEqual(totals['last_flagged_wrong_xy'], 1)
        self.assertEqual(totals['past4_unknown_wrong_floor'], 1)
        self.assertEqual(totals['past4_clear_hit'], 1)
