"""Synthetic coverage of the long profile and the dual-window vote."""
import unittest

import numpy as np

from field16 import model, sequence
from match_guard import longer


def walk(n=130):
    x = np.arange(n)
    field = np.zeros((n, 6))
    field[:, 0] = -30.+6.*np.sin(x/4.)
    field[:, 1] = 22.+5.*np.cos(x/7.)
    field[:, 2] = np.hypot(field[:, 0], field[:, 1])
    delta = np.full(n, .5+0j)
    return field, delta, delta.copy(), np.ones(n), np.zeros(n)


def survey(args):
    field, move, heading, quality, floor = args
    position = move.cumsum()
    tags = (position, floor, quality)
    parts = []
    for reverse in (False, True):
        x = longer._trail(field, move, heading, quality, floor, atlas=tags, reverse=reverse)
        parts.append(model.Reference(x, position[x.tick], floor[x.tick]))
    return model.union(parts)


class LongMatchTests(unittest.TestCase):
    def test_distance_window_and_bias_cancellation(self):
        args = walk()
        bank = survey(args)
        z, p = longer.lookup(bank, *args)
        self.assertEqual(p.shape, (130, 16))
        self.assertTrue(np.all(p[:30] == 0.))
        self.assertTrue(np.all(p[30:, 0] > .29999))
        self.assertTrue(np.all(np.diff(p, axis=1) <= 0.))
        np.testing.assert_allclose(z[30:, 0], args[1].cumsum()[30:])
        shifted = args[0].copy()
        shifted[:, :2] += [13., -5.]
        _, shifted_p = longer.lookup(bank, shifted, *args[1:])
        np.testing.assert_allclose(shifted_p[:, 0], p[:, 0], atol=1.e-7)
        np.testing.assert_array_equal(sequence.LAGS, np.arange(11))

    def test_opposite_survey_direction(self):
        args = walk(70)
        bank = survey(args)
        f, v, h, q, level = args
        z, p = longer.lookup(bank, f[::-1], -v, -h, q, level)
        np.testing.assert_allclose(z[30:, 0], v.cumsum()[::-1][30:])
        self.assertGreater(p[30:, 0].min(), .29999)

    def test_online_prefix_pause_and_floor_reset(self):
        args = walk(176)
        bank = survey(args)
        args[1][44:97] = 0j
        args[-1][111:116] = 1.
        z, p = longer.lookup(bank, *args)
        self.assertFalse(p[95:97].any())
        self.assertFalse(p[111:146].any())
        self.assertTrue(p[-1].any())
        live = longer.Live(bank)
        for i in range(len(p)):
            x, y = live(*(u[max(0, i-80):i+1] for u in args))
            np.testing.assert_array_equal(x, z[i:i+1])
            np.testing.assert_array_equal(y, p[i:i+1])
        with self.assertRaises(ValueError):
            live(*args)

    def test_unavailable_and_short_bank(self):
        args = walk(31)
        bank = survey(args)
        _, p = longer.lookup(bank, *args)
        self.assertEqual(len(bank.z), 2)
        self.assertTrue(np.all(p[:, 2:] == 0.))
        args[0][-1] = np.nan
        self.assertFalse(longer.lookup(bank, *args)[1].any())

    def test_vote_is_reciprocal_and_time_local(self):
        z = np.zeros((2, 32), complex)
        p = np.zeros((2, 32))
        y = np.zeros((2, 16), complex)
        q = np.zeros((2, 16))
        z[:, :2] = (50j, 3j)
        p[:, :2] = (.3, .2)
        y[0, 0], q[0, 0] = 3j, .3
        locations, scores = longer.combine(z, p, y, q)
        self.assertEqual(scores.shape, (2, 32))
        self.assertEqual(locations[0, 0], 3j)
        self.assertEqual(locations[1, 0], 50j)
        self.assertAlmostEqual(scores[1, 0], .3*.3*1.2)
        self.assertAlmostEqual(scores[0, 0], .2*1.2)
        self.assertTrue(np.all(np.diff(scores, axis=1) <= 0.))
        with self.assertRaises(ValueError):
            longer.combine(z, p, y, q[:1])


if __name__ == '__main__':
    unittest.main()
