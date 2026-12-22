"""Synthetic scans for the frozen station-expert interface."""
import unittest
import numpy as np
from scipy.sparse import csr_matrix
from aihub71420 import timing
from aihub71420.model import Signals, fit_atlas
from aihub71420.transfer_data import Events
from fix_risk import experts


class Expert:
    def __init__(self, scale):
        self.scale = scale

    def predict(self, x):
        return self.scale*x[:, 0].astype(float)


def events(t):
    n = len(t)
    power = np.tile([[49., 35., 9.], [11., 29., 40.]], ((n+1)//2, 1))[:n]
    return Events(np.array(t), np.tile(np.arange(3), n), np.repeat(np.arange(n), 3),
                  power.ravel(), np.zeros(n))


class Quality(unittest.TestCase):
    def setUp(self):
        self.models = [Expert(.4), Expert(.95)]
        self.keys = np.arange(3)
        points = np.array([[0., 0., 0.], [0., 2., 1.], [0., 18., 0.], [1., 0., 0.]])
        data = csr_matrix(np.array([[49, 35, 9], [42, 29, 8], [11, 29, 40], [10, 29, 39]], 'f4'))
        scans = Signals(data, csr_matrix(data.shape, dtype='f4'), np.zeros(4))
        self.atlas = fit_atlas(scans, np.arange(4), points)

    def check(self, ev, t, atlas=None):
        args = (ev, np.asarray(t), self.models, self.keys, self.atlas if atlas is None else atlas)
        fix, q = experts.compute(*args)
        expected, n = timing.measurements(*args)
        np.testing.assert_array_equal(fix, expected)
        self.assertEqual(q.shape, (len(t), len(experts.NAMES)))
        self.assertEqual(len(set(experts.NAMES)), len(experts.NAMES))
        self.assertTrue(np.isfinite(q).all())
        scans = q[:, experts.NAMES.index('scan')] > 0.
        self.assertEqual(int(scans.sum()), n)
        self.assertFalse(q[~scans].any())
        return fix, q

    def test_latest_scan_only(self):
        ev = events([0., .05, .25, 1.4, 5.])
        fix, q = self.check(ev, [.5, 1., 1.5])
        self.assertTrue(np.isnan(fix[1]).all())
        self.assertEqual(q[0, experts.NAMES.index('peak_power')], 49.)
        self.assertEqual(q[2, experts.NAMES.index('peak_power')], 40.)
        self.assertGreater(q[2, experts.NAMES.index('other_floor_peak')], 0.)

    def test_no_scans_and_no_overlap(self):
        self.check(events([]), [.5, 1.])
        ev = events([.2])
        ev.source += 20
        fix, q = self.check(ev, [.5])
        self.assertTrue(np.isnan(fix[0, 0]))
        self.assertEqual(q[0, experts.NAMES.index('mapped_count')], 0.)

    def test_rigid_motion_and_floor_renumbering(self):
        t = np.arange(1, 145)*.5
        ev = events(t)
        _, q = self.check(ev, t)
        points = self.atlas['xy'].copy()
        points[:, 0] += 10.
        points[:, 1:] = points[:, 1:] @ [[0., 1.], [-1., 0.]] + [64., -23.]
        _, rotated = self.check(ev, t, dict(self.atlas, xy=points))
        np.testing.assert_allclose(q, rotated, rtol=1.e-6, atol=1.e-6)
        _, prefix = self.check(events(t[:103]), t[:103])
        np.testing.assert_array_equal(q[:103], prefix)

    def test_no_positive_model_support(self):
        self.models = [Expert(-1.), Expert(0.)]
        fix, q = self.check(events([.1, .8]), [.5, 1.])
        self.assertTrue(np.isnan(fix[:, 0]).all())
        for key in ('peak_weight', 'entropy', 'spread_m', 'agree_5m', 'rival_ratio'):
            self.assertFalse(q[:, experts.NAMES.index(key)].any())


if __name__ == '__main__':
    unittest.main()
