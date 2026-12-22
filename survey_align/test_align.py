"""Offline checks on synthetic walks and tracked summaries. No IPIN cache needed."""
import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import numpy as np

from . import fit, validate


def read(name):
    return json.loads((fit.HERE / (name + '.json')).read_text('utf8'))


def walk(end=12+0j, seconds=10):
    # A 1 m/s eastward IMU trace. Marker offset is in local east/north metres.
    t = .5 * np.arange(1, 2*seconds+1)
    d = dict(t=t, v=np.full(len(t), .5+0j), origin=np.zeros(2),
             prior=np.c_[t, np.zeros(len(t)), np.ones(len(t))])
    y = np.array([[0., 0., 0., 1.], [seconds, end.imag/111320, end.real/111320, 1.]])
    return d, y


class Alignment(unittest.TestCase):
    def test_rotation_scale_and_fixed_anchors(self):
        d, y = walk(8+4j)
        a, b, use, w, dt, ok = fit.aligned(d, y)
        self.assertTrue(ok[0])
        for observed, expected in zip((a, use, w, dt), fit.targets(d, y)):
            np.testing.assert_array_equal(observed, expected)
        # +2 m from first marker, -2 m from second marker, then at the end.
        corr = np.array([-.4, .8, 0.]) * 100/164
        np.testing.assert_allclose((b-a)[[3, 15, -1]], [corr, -corr, np.zeros(3)])
        np.testing.assert_array_equal(a[:, 2], b[:, 2])

    def test_cap_and_time_limit(self):
        d, y = walk(40+20j, 30)
        a, b, use, w, dt, ok = fit.aligned(d, y)
        self.assertTrue(ok[0])
        shift = np.linalg.norm(b-a, axis=1)
        self.assertAlmostEqual(shift[19], 3.)
        self.assertLessEqual(shift.max(), 3.+1.e-12)
        np.testing.assert_array_equal(use, dt <= 10)
        np.testing.assert_array_equal(a[~use], b[~use])

    def test_rejected_segments_keep_original(self):
        for offset, seconds in [(4, 10), (5, 4), (6, 10), (16, 10), (10j, 10)]:
            with self.subTest(end=offset, seconds=seconds):
                self.check_rejected(*walk(offset, seconds))
        for floor in (0., np.nan):
            d, y = walk()
            d['prior'][8, 2] = floor
            self.check_rejected(d, y)
        d, y = walk()
        y[-1, 3] = 2.
        self.check_rejected(d, y)

    def check_rejected(self, d, y):
        a, b, *_, ok = fit.aligned(d, y)
        self.assertFalse(ok[0])
        np.testing.assert_array_equal(a, b)

    def test_fit_three_variants_in_memory(self):
        # Capture the effective inputs but fit the real trees and run packed inference.
        d, y = walk(14+0j)
        a, b, use, w, *_ = fit.aligned(d, y)
        valid = np.ones(len(w), bool)
        valid[-1] = False
        take = use & valid
        obs = {'combined': (np.column_stack([d['t'], np.ones(len(w))]), valid)}
        captured = []
        original = fit.ExtraTreesClassifier.fit

        def record(clf, x, label, sample_weight):
            self.assertEqual(clf.class_weight, 'balanced')
            captured.append((label.copy(), sample_weight.copy()))
            return original(clf, x, label, sample_weight=sample_weight)

        dest = Mock()
        dest.exists.return_value = False
        with (patch.multiple(fit, train_fixes=lambda yr: [y], motion_file=lambda yr, i: None,
                             load=lambda f: d, observations=lambda job, t: obs,
                             path=lambda yr, key: dest, checksum=lambda f: 'unused'),
              patch.object(fit.np, 'savez_compressed') as output,
              patch.object(fit.ExtraTreesClassifier, 'fit', record), redirect_stdout(io.StringIO())):
            report = fit.one('2018')
        self.assertEqual(report['samples'], int(take.sum()))
        self.assertEqual(len(captured), 3)
        self.assertEqual(output.call_count, 3)
        self.assertFalse(np.array_equal(captured[0][0], captured[1][0]))
        for key, (label, weight), call in zip(fit.KEYS, captured, output.call_args_list):
            centers, group = fit.bins((a if key == 'root' else b)[take], w[take])
            expected = w[take] if key == 'align' else w[take] * np.sqrt(np.bincount(group)[group])
            np.testing.assert_array_equal(label, group)
            np.testing.assert_allclose(weight, expected)
            np.testing.assert_allclose(call.kwargs['points'], centers)

    def test_validation_rejects_other_partitions_before_io(self):
        with patch.object(validate, 'load') as load, patch.object(validate, 'dest') as dest:
            for part in ('train', 'test'):
                with self.assertRaises(ValueError):
                    validate.one(('2018', part, 0))
            load.assert_not_called()
            dest.assert_not_called()


class TrackedResults(unittest.TestCase):
    def test_source_locks_and_training_population(self):
        self.assertEqual(fit.signature(), read('train_lock'))
        self.assertEqual(validate.lock(), read('validation_lock'))
        data = read('training')
        baseline = read('../walking_signal/training')
        self.assertEqual(set(data), set(fit.YEARS))
        for yr, row in data.items():
            self.assertEqual(row['records'], fit.N[yr])
            self.assertEqual(row['samples'], baseline[yr]['combined']['samples'])
            self.assertLessEqual(row['max_shift'], 3.)
            models = row['models']
            self.assertEqual(models['root']['classes'], baseline[yr]['combined']['cells'])
            self.assertEqual(models['both']['classes'], models['align']['classes'])
        cols = ('records', 'segments', 'accepted', 'samples', 'shifted', 'over_one')
        self.assertEqual([sum(r[k] for r in data.values()) for k in cols],
                         [311, 4032, 2090, 97442, 58151, 14197])

    def test_same_floor_and_paired_counts(self):
        data = read('validation')
        scores = data['scores']
        prior = read('../walking_signal/factor')['scores']
        for name, group in scores.items():
            self.assertEqual(group['prior']['pass5'], prior[name]['floor_input']['pass5'])
            for s in group.values():
                self.assertEqual(s['floor_count'], group['prior']['floor_count'])
                self.assertEqual(s['references'], group['prior']['references'])
                self.assertEqual(s['pass5'] + s['wrong_xy_only'], s['floor_count'])
                self.assertEqual(s['pass5'] + s['wrong_floor_only'] + s['wrong_xy_only']
                                 + s['wrong_both'] + s['missing'], s['references'])
        for key, n5, n3 in [('prior', 579, 475), ('align', 581, 480),
                            ('root', 566, 460), ('both', 566, 457)]:
            s = scores['all'][key]
            self.assertEqual((s['references'], s['floor_count'], s['pass5'], s['pass3']),
                             (691, 675, n5, n3))
            self.assertEqual(sum(scores[yr][key]['pass5'] for yr in fit.YEARS), n5)
            pair = data['paired'][key]
            self.assertEqual(sum(pair.values()), 691)
            self.assertEqual(pair['both'] + pair['lost'], 579)
            self.assertEqual(pair['both'] + pair['gained'], n5)
            routes = data['routes'][key]
            self.assertEqual(routes['delta'], n5-579)
            self.assertEqual(routes['improved'] + routes['lost'] + routes['unchanged'], 25)


if __name__ == '__main__':
    unittest.main()
