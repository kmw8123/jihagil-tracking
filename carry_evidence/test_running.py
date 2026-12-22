"""Offline regression tests of the frozen protocol, not the independent participant."""
import json
import unittest

import numpy as np

from . import running as run


def read(name):
    return json.loads((run.HERE/(name+'.json')).read_text('utf8'))


class Protocol(unittest.TestCase):
    def test_declared_sources_only(self):
        for i in (-1, 4, 5):
            with self.assertRaises(ValueError):
                run.source(i, 'ref.mat')
        with self.assertRaises(ValueError):
            run.source(1, 'other.mat')
        manifest = read('manifest')
        self.assertEqual(set(manifest), {f'run{i}-{key}' for i in range(4) for key in run.FILES})
        self.assertEqual(sum(v[0] for v in manifest.values()), 17052819)
        self.assertEqual(len({v[1] for v in manifest.values()}), 16)

    def test_imu_uses_latest_event_only(self):
        acc = np.c_[np.arange(6)*.01, np.arange(18).reshape(6, 3)]
        gyro = acc.copy()
        gyro[:, 0] += .004
        merged = run.align(acc, gyro, -.004)
        self.assertAlmostEqual(merged[0, 0], 0.)
        np.testing.assert_array_equal(merged[1, 1:4], acc[1, 1:])
        np.testing.assert_array_equal(merged[1, 4:], gyro[0, 1:])
        gyro[-1, 0] += .1
        with self.assertRaises(ValueError):
            run.align(acc, gyro, 0.)

    def test_reference_and_nonoverlapping_blocks(self):
        # Three metres east and four north. Height changes must not inflate either target.
        t = np.arange(0, 13*run.HZ)/run.HZ
        pos = np.c_[np.clip(t-2, 0, 1)*3., np.clip(t-3, 0, 1)*4., 2*t]
        row = dict(pos=pos, valid=np.ones(len(t), bool), end=12, x=np.zeros((12,60)))
        chord, path = run.reference(row, 2, 3)
        self.assertEqual((chord, path), (5., 7.))
        self.assertEqual([q[0] for q in run.windows(row, 3)], [2, 5, 8])
        self.assertEqual([q[0] for q in run.windows(row, 3, train=True)], list(range(2, 10)))
        row['valid'][2*run.HZ+3] = False
        self.assertIsNone(run.reference(row, 2, 3))
        self.assertEqual([q[0] for q in run.windows(row, 3)], [5, 8])

    def test_prefix_with_changed_future(self):
        t = np.arange(0, 6.01, .01)
        imu = np.c_[t, np.sin(t), np.cos(t), np.full(len(t),9.8), np.ones((len(t), 3))]
        x, y = run.imu_features(imu, 6)
        imu[t > 3, 1:] += 7.
        a, b = run.imu_features(imu, 6)
        np.testing.assert_allclose(x[:3], a[:3])
        np.testing.assert_allclose(y[:3], b[:3])

    def test_real_quality(self):
        r = read('results')
        self.assertEqual(r['revision'], run.REV)
        self.assertEqual(set(r['quality']), {'A_pocket','A_hand','B_pocket','B_hand'})
        for q in r['quality'].values():
            self.assertEqual(q['frames'], 7200)
            self.assertLess(q['max_sensor_gap_ms'], 6.)
            self.assertTrue(q['sync']['usable'])
            self.assertGreaterEqual(q['sync']['peak_corr'], .90)
            self.assertLessEqual(abs(q['sync']['peak_shift_ms']), 100)
        self.assertEqual(r['quality']['B_hand']['marked_bad'], 691)

    def test_real_scores(self):
        r = read('results')
        scores = r['development']
        for key, total, pocket, hand in [('1',205,111,94), ('3',57,33,24), ('5',28,18,10)]:
            self.assertEqual(scores['all'][key]['n'], total)
            for place, n in [('pocket', pocket), ('hand', hand)]:
                v = scores[place][key]
                self.assertEqual(v['n'], n)
                self.assertEqual(v['sensitivity']['n'], n)
                self.assertGreaterEqual(v['sum_1s']['mean_m'], v['displacement']['mean_m'])
        self.assertEqual(scores['pocket']['5']['displacement']['fitted']['mae_m'], 1.03087)
        self.assertEqual(scores['hand']['5']['sum_1s']['fitted']['mae_m'], .58565)
        self.assertGreater(scores['all']['5']['displacement']['fitted']['mae_m'],
                           scores['all']['5']['displacement']['constant']['mae_m'])


if __name__ == '__main__':
    unittest.main()
