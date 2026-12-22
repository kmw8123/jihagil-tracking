"""Sensor-only and split checks on synthetic streams."""
import unittest
from unittest.mock import patch

import numpy as np
from carry_field import study as cf


def sensor():
    t = np.arange(501)/100.
    a = np.column_stack((np.sin(t), np.cos(t), 9.8+.1*np.cos(t)))
    m = np.column_stack((11.+np.sin(t), 7.+np.cos(t*5), -33.+t))
    return t, a, m


def row(i, fold):
    t, a, m = sensor()
    return cf.session('hand', 'normal', fold, t, a, m+i, np.column_stack((t, -t)))


class TestObservations(unittest.TestCase):
    def test_prefix_and_rotation(self):
        t, a, m = sensor()
        ticks, x, valid = cf.features(t, a, m)
        self.assertEqual(x.shape, (10, 3, 12))
        self.assertTrue(valid.all())
        for cut in (51, 115, 251, 398):
            ts, xs, _ = cf.features(t[:cut], a[:cut], m[:cut])
            np.testing.assert_array_equal(ts, ticks[ticks <= t[cut-1]])
            np.testing.assert_array_equal(xs, x[:len(ts)])
        r = np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
        y = cf.features(t, a@r, m@r)[1]
        np.testing.assert_allclose(y, x, atol=1.e-6)

    def test_components_and_outages(self):
        t, a, m = sensor()
        a[:] = [0., 0., 9.81]
        m[:] = [3., 4., -12.]
        _, x, live = cf.features(t, a, m)
        np.testing.assert_allclose(x[:, :, 0], np.tile([13., -12., 5.], (10, 1)))
        self.assertTrue(live.all())
        keep = (t <= 1.) | (t > 1.4)
        _, x, live = cf.features(t[keep], a[keep], m[keep])
        self.assertTrue(live[:2].all() and live[-1])
        self.assertFalse(live[2])
        self.assertTrue((x[~live] == 0.).all())
        self.assertFalse(cf.features(t, a, m*0.)[2].any())
        with self.assertRaises(ValueError):
            cf.features(t[::-1], a, m)

    def test_reference_and_unavailable_tick(self):
        t = np.array([.49, .501, 1.])
        y = np.array([[1., 2.], [99., 9.], [3., 4.]])
        np.testing.assert_array_equal(cf.measured(t, y, np.array([.5, 1.])), y[[0, 2]])
        with self.assertRaises(ValueError):
            cf.measured(t, y, np.array([.7]))
        out = cf.metrics(np.array([np.nan, 1., 3., 4.]))
        self.assertEqual(out['within_1m_pct'], 25.)
        self.assertEqual(out['within_5m_pct'], 75.)
        self.assertEqual(out['missing'], 1)

    def test_log_splits(self):
        rows = [row(i, i % 5) for i in range(15)]
        queries = []
        for train, query in cf.folds(rows, 'OxIOD'):
            self.assertEqual((len(train), len(query)), (12, 3))
            self.assertTrue({s.fingerprint for s in train}.isdisjoint(
                {s.fingerprint for s in query}))
            queries.extend(s.fingerprint for s in query)
        self.assertEqual(len(set(queries)), 15)
        with self.assertRaises(ValueError):
            list(cf.folds(rows+[rows[0]], 'OxIOD'))
        with self.assertRaises(ValueError):
            list(cf.folds(rows, 'WU'))

    def test_only_train_positions_enter_predict(self):
        train, query = row(0, 0), row(1, 1)
        query.y[:] = 1.e6
        with patch.object(cf, 'predict', wraps=cf.predict) as predict:
            out = cf.evaluate([train, query], 'WU')
            (x, y, q, live), kwargs = predict.call_args
            self.assertFalse(kwargs)
            np.testing.assert_array_equal(x, train.x)
            np.testing.assert_array_equal(y, train.y)
            np.testing.assert_array_equal(q, query.x)
            np.testing.assert_array_equal(live, query.live)
        self.assertEqual(out['scores']['all']['field']['within_5m_pct'], 0.)


if __name__ == '__main__':
    unittest.main()
