"""Synthetic tests only. No archive access."""
import unittest
import numpy as np
from types import SimpleNamespace
from .features import diagnostics, features
from .compare import filtered
from pace_sources.wu import _features


class TestBand(unittest.TestCase):
    def wave(self):
        t = np.arange(0., 8.005, .01)
        a = np.zeros((len(t), 9))
        a[:, 0] = t
        a[:, 3] = 9.81 + 9 * np.sin(2*np.pi * 2.9 * t)
        a[:, 4] = 6.0
        return a

    def extract(self, a):
        t, x, _ = _features(a)
        b = SimpleNamespace(t=t, x=x)
        ext = diagnostics(a, b)
        return {key: features(b, ext, key) for key in ('base', 'band', 'amplitude', 'both')}

    def test_limits(self):
        f = self.extract(self.wave())
        self.assertEqual(f['base'].shape[1], 24)
        self.assertEqual(f['base'][-1, 19], 2.6)
        self.assertEqual(f['band'][-1, 19], 2.9)
        self.assertEqual(f['base'][-1, 8], 5.)
        self.assertEqual(f['amplitude'][-1, 8], 6.)
        np.testing.assert_equal(f['amplitude'][:, 19:21], f['base'][:, 19:21])
        np.testing.assert_equal(f['band'][:, :16], f['base'][:, :16])
        np.testing.assert_equal(f['both'][:, 19:21], f['band'][:, 19:21])
        np.testing.assert_equal(f['both'][:, :16], f['amplitude'][:, :16])

    def test_past_only(self):
        a = self.wave()
        f = self.extract(a)
        a[a[:, 0] > 5., 3:5] *= 2.
        g = self.extract(a)
        for k in f:
            np.testing.assert_equal(f[k][:20], g[k][:20])

    def test_upper_stop_and_missing(self):
        raw = np.array([2.4, .7, 1.3, 1.2])
        x = np.ones((4, 24))
        x[1, 0] = .10
        ok = np.array([True, True, False, True])
        for ceiling, first in [(1.85, 1.25), (np.inf, 1.36)]:
            np.testing.assert_allclose(filtered(raw, x, ok, ceiling), [first, 0., 0., .8*first+.24])


if __name__ == '__main__':
    unittest.main()
