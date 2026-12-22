"""Offline tests. Only synthetic arrays, no cached trials or models."""
import unittest
import numpy as np

from .metrics import diagnostic, measure
from .survey import split, zone_of, keep, clean_context


class TestSurveyGap(unittest.TestCase):
    def test_horizontal_padding_cross_floor(self):
        points = np.array([[v, 0., i % 3] for i, v in enumerate(range(0, 81, 10))])
        layout = split(points)
        self.assertEqual(layout[0], 0)
        check = np.array([[x, 7., z] for x, z in
                          [(14.99, 0), (15., 8), (20., 1), (39., 1), (40., 9), (45., 1), (45.01, 0)]])
        np.testing.assert_array_equal(keep(check, layout, 1), [1, 0, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(zone_of(check, layout), [0, 0, 1, 1, 2, 2, 2])
        with self.assertRaises(ValueError):
            keep(check, layout, 4)

    def test_context_includes_older_and_newer_bracket(self):
        fixes = np.arange(0., 101., 10.)
        ok = fixes != 30.
        # A hidden marker at 30 can affect examples until the older bracket
        # reaches 40, and the next bracket can be a hidden marker too.
        use = clean_context(np.array([10., 18., 32., 62., 72., 73., 100.]), fixes, ok)
        np.testing.assert_array_equal(use, [1, 0, 0, 0, 0, 1, 1])
        with self.assertRaises(ValueError):
            clean_context(np.array([20.]), fixes[::-1], ok)

    def test_diagnostic_counts_once_and_retains_missing(self):
        base = np.array([[5., 1, 0], [7., 1, 0], [2., 0, 1], [np.inf, 0, 0]])
        a = dict(plain=base, full=base, full_vote=base)
        for i in range(4):
            q = base.copy()
            q[:, 0] = 99.
            q[i, 0] = [8., 1., 1., np.inf][i]
            a[f"gap{i}"] = a[f"gap{i}_vote"] = q
        z = diagnostic(a, np.arange(4), ("gap",))
        m = measure(z["gap"], base)
        self.assertEqual((m["gain"], m["loss"], m["pass5"], m["missing"]), (1, 1, 1, 1))
        with self.assertRaises(ValueError):
            diagnostic(a, np.array([0, 1, 2, 4]), ("gap",))

    def test_interleaved_prefixes(self):
        train = np.c_[np.zeros(100), np.arange(100), np.arange(100) % 2]
        layout = split(train)
        self.assertEqual(layout[0], 1)
        samples = np.c_[np.ones(201), np.linspace(-3., 102., 201)]
        bands = zone_of(samples, layout)
        for i in range(4):
            anchors = train[keep(train, layout, i)]
            distance = np.linalg.norm(samples[bands == i, None, :] - anchors[None, :, :2], axis=2)
            self.assertGreater(distance.min(), 5.)
        np.testing.assert_array_equal(zone_of(samples[:35], layout), bands[:35])


if __name__ == "__main__":
    unittest.main()
