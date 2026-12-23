"""Synthetic data and public aggregate consistency. No sensor files needed."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from carry_chord import model as m
from carry_chord import experiment as e


class Chord(unittest.TestCase):
    def test_reversal_cancels_distance_and_global_rotation_does_not_matter(self):
        speed = np.array([[2., 2., 2.], [2., 2., 2.]])
        angle = np.array([[1., 1., 1.], [1., -1., 1.]], complex)
        local = np.ones((2, 3, 10), complex)
        x, old = m.features(speed, angle, local, 2.)
        np.testing.assert_allclose(old['speed'], [6., 2.])
        np.testing.assert_allclose(old['distance_sum'], [6., 6.])
        z, _ = m.features(speed, angle*np.exp(1.23j), local, 2.)
        np.testing.assert_allclose(x, z, rtol=0., atol=1.e-10)

    def test_invalid_windows_and_scope_are_rejected(self):
        with patch.dict(e.os.environ, JIHAGIL_DATA=str(e.ROOT.parent)), self.assertRaises(ValueError):
            e.check_cache([4])
        with self.assertRaises(ValueError):
            e.development(4, None, None, None)
        for speed in ([1., 1., np.nan], [1., -1., 1.], [1., 1.]):
            h = len(speed)
            with self.assertRaises(ValueError):
                m.features(np.array([speed]), np.ones((1, h)), np.ones((1, h, 10)), 1.)

    def test_block_purge_and_equal_group_mass(self):
        parts = m.blocks(2, 119)
        for held in ((0,), (1, 3), (2,)):
            mask = m.training_mask(parts, held, 119)
            training = set(np.flatnonzero(mask))
            reserved = set(np.concatenate([parts[i] for i in held]))
            self.assertTrue(training)
            for lag in (-1, 0, 1):
                self.assertFalse(training & {k+lag for k in reserved})
        group = np.repeat([0, 1, 2, 3], [22, 7, 9, 1])
        np.testing.assert_allclose(np.bincount(group, weights=m.weights(group)), .25)

    def test_residual_bound_and_nonnegative_length(self):
        x = np.ones((24, 11))
        x[:, 0] = np.linspace(.05, 5., 24)
        for target in (50., -50.):
            fit = m.fit(x, np.full(len(x), target), np.arange(24) % 4, 3, .1)
            pred = m.apply(x, fit)
            np.testing.assert_allclose(pred, np.maximum(0., x[:, 0]+np.sign(target)))

    def test_completed_windows_have_no_future_input(self):
        n = 20
        data = dict(angle=np.exp(.3j*np.arange(n)), local=np.ones((n, 10), complex))
        speed = np.linspace(.3, 2., n)
        x, _ = e.extract(data, speed, 1.5, np.array([2, 7]), 5)
        data['local'][12:] = -1j
        data['angle'][12:] = 1j
        speed[12:] = 0.
        y, _ = e.extract(data, speed, 1.5, np.array([2, 7]), 5)
        np.testing.assert_array_equal(x, y)

    def test_report_matches_frozen_development(self):
        report = json.loads(e.OUTPUT.read_text('utf8'))
        old = json.loads((e.ROOT/'carry_vector/metrics.json').read_text('utf8'))
        self.assertEqual(report['source'], e.version())
        self.assertEqual(len(report['model_sha256']), 64)
        self.assertEqual(report['training']['seconds'], old['training_count'])
        self.assertEqual(set(report['development']), {'hand', 'pocket'})
        for group, rows in report['development'].items():
            self.assertEqual(set(rows), {'3', '5'})
            for h, row in rows.items():
                ref = old['development'][group]['intervals'][h]
                self.assertEqual(row['better']+row['worse']+row['tie'], row['n'])
                for key in ('n', 'excluded', 'shift_n'):
                    self.assertEqual(row[key], ref[key])
                for k in ('speed', 'rotate'):
                    for q in ('mae', 'p90'):
                        self.assertEqual(row['scores'][k][q+'_m'], ref['scores'][k]['length_m'][q])
        for k, val in report['macro_mae_m'].items():
            errs = [d['scores'][k]['mae_m'] for a in report['development'].values() for d in a.values()]
            self.assertEqual(val, round(float(np.mean(errs)), 5))


if __name__ == '__main__':
    unittest.main()
