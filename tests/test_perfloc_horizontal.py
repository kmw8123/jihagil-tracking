"""Synthetic launch, heading, dropout and checkpoint tests. No recordings."""
import unittest
from unittest.mock import patch

import numpy as np
from perfloc_track import horizontal as h


def stream(angle=0., duration=8., launch=1500000000.):
    elapsed = np.arange(-100, int(duration*50)+1, dtype=float)/50.
    t = launch + elapsed
    base = np.zeros_like(t)
    z = np.sin(np.deg2rad(-angle/2.))
    return dict(ACCE=np.c_[t, np.sin(elapsed*8.), base, 9.8 + np.cos(elapsed*13.)],
                GYRO=np.c_[t, base, base, base], PRES=np.empty((0, 2)),
                AHRS=np.c_[t, base, base, base + z], MAGN=np.empty((0, 4)))


class Horizontal(unittest.TestCase):
    def test_cardinal_screen_bearings(self):
        with patch.object(h.motion, 'predict', return_value=np.full(16, 2.)):
            for angle, direction in [(0., (0, 1)), (90., (1, 0)), (-90., (-1, 0)), (180., (0, -1))]:
                t, xy = h.predict(stream(angle), 1500000000.)
                np.testing.assert_array_equal(t, np.arange(1, 17)/2.)
                np.testing.assert_allclose(xy, 2*t[:, None]*direction, atol=1.e-8)

    def test_fixed_network_prefix(self):
        x = stream(37.)
        launch = 1500000000.
        t, xy = h.predict(x, launch)
        self.assertTrue(np.isfinite(xy).all())
        self.assertGreater(np.linalg.norm(xy[-1]), 0.)
        self.assertTrue(np.all(np.linalg.norm(np.diff(xy, axis=0), axis=1) <= 1.5))
        for elapsed in (.5, 3., 5.5):
            short = {key:a[a[:, 0] <= launch + elapsed] for key, a in x.items()}
            q, p = h.predict(short, launch)
            np.testing.assert_array_equal(q, t[:len(q)])
            np.testing.assert_allclose(p, xy[:len(q)], rtol=0., atol=1.e-7)

    def test_no_backfill(self):
        x = stream(duration=4., launch=10.)
        x['AHRS'] = x['AHRS'][x['AHRS'][:, 0] >= 12.]
        with patch.object(h.motion, 'predict', return_value=np.full(8, 2.)):
            t, xy = h.predict(x, 10.)
        self.assertTrue(np.isnan(xy[t <= 2.]).all())
        np.testing.assert_allclose(xy[-1], [0., 4.])

    def test_missing_horizontal_orientation(self):
        for key in ('GYRO', 'ACCE', 'AHRS', 'vertical'):
            x = stream()
            if key == 'vertical':
                x['AHRS'][:, 1] = np.sqrt(.5)
            else:
                x[key] = np.empty((0, 4))
            _, xy = h.predict(x, 1500000000.)
            self.assertTrue(np.isnan(xy).all())

    def test_causal_marker_scoring(self):
        labels = np.array([[10., 90., 120., 1.], [10.25, 90., 120., 2.],
                           [10.5, 93., 120., 7.], [11., 95., 120., 7.],
                           [11.25, 95., 120., 8.], [11.6, 95., 120., 8.]])
        normal = np.array([False, True, True, False, False, False])
        result = h.score(np.array([.5, 1.]), np.zeros((2, 2)), labels, normal)
        self.assertEqual(result['all']['zero'], dict(references=5, pass3=2, pass5=5, missing=0))
        self.assertEqual(result['all']['ipin'], dict(references=5, pass3=1, pass5=3, missing=2))
        self.assertEqual(result['normal']['ipin'], dict(references=2, pass3=1, pass5=1, missing=1))
        doubled = h._aggregate([result]*2)
        self.assertEqual(doubled['normal']['zero']['missing'], 0)
        self.assertEqual(doubled['all']['ipin']['pass5'], 6)

    def test_late_launch_or_malformed_clock(self):
        x = stream(launch=0.)
        t, xy = h.predict(x, 9.)
        self.assertEqual((t.shape, xy.shape), ((0,), (0, 2)))
        x['AHRS'] = x['AHRS'][::-1]
        with self.assertRaises(ValueError):
            h.predict(x, 0.)


if __name__ == '__main__':
    unittest.main()
