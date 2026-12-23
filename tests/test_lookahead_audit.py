"""Synthetic cases and public aggregates. No development cache required."""
import json
import unittest
import numpy as np
from lookahead_audit import audit as a


class Propagation(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(36)*.5
        self.p = np.zeros((36, 3))
        self.p[:, 0] = np.arange(36)*2
        self.v = np.arange(36) + 1j

    def test_anchor_excluded_no_feedback_or_future(self):
        paths, valid = a.predict(self.t, self.p, self.v)
        for lag in a.LAGS:
            n = 2*lag
            self.assertFalse(valid[lag][:n].any())
            self.assertTrue(valid[lag][n:].all())
            np.testing.assert_array_equal(paths[lag][:n], self.p[:n])
            # Both ends use their own original earlier display.
            for k in (n, n+3, 35):
                expected = self.p[k-n] + [sum(range(k-n+1, k+1)), n, 0]
                np.testing.assert_array_equal(paths[lag][k], expected)
        self.v[27:] = 0j
        self.p[27:] = -10
        altered, _ = a.predict(self.t, self.p, self.v)
        for lag in a.LAGS:
            np.testing.assert_array_equal(paths[lag][:27], altered[lag][:27])

    def test_return_to_same_floor_gap_and_outage_fall_back(self):
        self.p[1, 2] = 1
        self.t[8:] += .5
        self.p[12, 0] = np.nan
        self.v[17] = np.nan
        paths, available = a.predict(self.t, self.p, self.v)
        fallback = [0,1,2,3,8,9,12,13,14,17,18,19]
        np.testing.assert_array_equal(np.flatnonzero(~available[1]), fallback)
        np.testing.assert_array_equal(paths[1][fallback], self.p[fallback])
        self.assertTrue(np.isfinite(paths[1][20:]).all())
        for p in paths.values():
            np.testing.assert_array_equal(p[:, 2], self.p[:, 2])

    def test_reject_ambiguous_order_or_lengths(self):
        with self.assertRaises(ValueError):
            a.predict(self.t, self.p, self.v[:-1])
        self.t[4] = self.t[3]
        with self.assertRaises(ValueError):
            a.predict(self.t, self.p, self.v)

    def test_count_boundaries_and_only_one_credit_per_marker(self):
        r = np.zeros((3, 6, 3))
        r[:2, :, 1] = 1
        r[:, :, 0] = [[6,3,3,6,6,5], [5,6,6,5,4,5], [7,0,0,0,0,0]]
        usable = np.ones((3, 5), bool)
        result = a.summarize(r, usable)
        self.assertEqual(result['5'], dict(previous=1, gain_any=1, loss_any=1,
                                           gain_all=0, loss_all=0))
        self.assertEqual(result['windows']['1']['5'], dict(hits=1, gain=1, loss=1, net=0))
        self.assertEqual(result['windows']['1']['3']['gain'], 1)
        usable[0, 0] = False
        with self.assertRaises(ValueError):
            a.summarize(r, usable)

    def test_public_counts_and_hashes(self):
        doc = json.loads((a.HERE/'aggregate.json').read_text('utf8'))
        self.assertEqual(doc['source'], a.version())
        for mode, previous, gain, loss in [('research',658,8,205), ('phone',523,18,150)]:
            g = doc['modes'][mode]
            self.assertEqual([g[k]['n'] for k in ('all','multi','single','changed','research_xy22')],
                             [691,475,216,98,22])
            summary = g['all']['5']
            self.assertEqual((summary['previous'],summary['gain_any'],summary['loss_any']),
                             (previous,gain,loss))
            for k, win in g['all']['windows'].items():
                for metric in ['3','5']:
                    r = win[metric]
                    self.assertEqual(r['hits'], g['all'][metric]['previous']+r['gain']-r['loss'])
                    for field in ['hits','gain','loss']:
                        self.assertEqual(r[field], sum(g[part]['windows'][k][metric][field]
                                                       for part in ('multi','single')))
                if mode == 'research':
                    self.assertEqual(win['5']['gain'],g['research_xy22']['windows'][k]['5']['hits'])


if __name__ == '__main__':
    unittest.main()
