"""Synthetic live-scan cases and anonymous replay counters only."""
from hashlib import blake2b
import json
import unittest
from unittest.mock import patch

import numpy as np

from station_radius import network, raw_check, read
from station_radius.snapshot import SnapshotLocator


class TestLiveScan(unittest.TestCase):
    def setUp(self):
        self.salt = b's' * 32
        self.keys = np.array([blake2b(ap.encode(), key=self.salt, digest_size=16).digest()
                              for ap in ('a', 'b', 'c')], dtype='V16')
        atlas, _ = network.basis(np.array([[0., 0., 0.], [0., 20., 0.], [1., 0., 0.],
                                            [2., 1., 0.], [3., 2., 0.]]))
        self.net = dict(atlas, slots=np.arange(3), A=np.zeros((6, 128)), b=np.zeros(128),
                        B=np.zeros((128, 80)), c=np.zeros(80), C=np.zeros((80, 5)),
                        d=np.log([.24, .24, .30, .13, .09]))
        self.scan = {'a': -49, 'b': -82}
        self.loc = SnapshotLocator(self.net, self.salt, self.keys)

    def test_candidates_distinct_from_local_radius(self):
        # The most probable zone has two separate peaks. The strongest disk is in zone 1.
        pos = self.loc.locate(self.scan)
        self.assertIsNone(pos['floor'])
        self.assertEqual(pos['zone_index'], 1)
        self.assertEqual(pos['grid_xy'], [0., 0.])
        self.assertEqual([c['zone_index'] for c in pos['candidates']], [0, 1, 2])
        np.testing.assert_allclose([c['mass'] for c in pos['candidates']], [.48, .30, .13])
        json.dumps(pos, allow_nan=False)

    def test_minimum_two_and_no_stale_fix(self):
        self.assertIsNotNone(self.loc.locate({'a': -96, 'b': -96}))
        for scan in (None, 5, [], {}, {'a': -96, 'b': -97}, {'a': -50, ' A ': -45},
                     {'c': -50, 'other': -55}, {'a': -50, 'b': True, 'c': np.nan}):
            self.assertIsNone(self.loc.locate(scan, [30., 10., 20.]))

    def test_canonical_merge_and_magnet(self):
        scan = {' A ': -46, 'a': -58, 'B': np.float32(-62), 'x': -31,
                'c': 0., 1: -42., '': -50., 'ㄱ': -80.}
        for row in (scan, dict(reversed(list(scan.items())))):
            np.testing.assert_array_equal(self.loc.features(row, [3., 4., 0.]), [[58, 42, 0, 5]])

    def test_invalid_magnet_ignored(self):
        for v in (0, None, np.array(1), 'foo', [1., 2.], [1., 2., False], [1., np.inf, 2.],
                  [1., 2., 5001], [1., 2., [3.]], np.zeros((3, 1))):
            np.testing.assert_array_equal(self.loc.features(self.scan, v), [[55, 22, 0, 0]])

    def test_corrupt_atlas_and_dictionary(self):
        for key in ('points', 'centres'):
            for dtype in ['i', 'f']:
                with self.assertRaises(ValueError):
                    SnapshotLocator(dict(self.net, **{key: self.net[key].astype(dtype)}),
                                    self.salt, self.keys)
        for options in (dict(kernel=np.zeros_like(self.net['kernel'])),
                        dict(d=np.full(5, np.nan)), dict(slots=np.array([0, 0, 2]))):
            with self.assertRaises(ValueError):
                SnapshotLocator(dict(self.net, **options), self.salt, self.keys)
        for salt, keys in [(b'', self.keys), (self.salt, self.keys[[0, 0, 1]])]:
            with self.assertRaises(ValueError):
                SnapshotLocator(self.net, salt, keys)

    def test_unknown_site_and_source_change(self):
        with self.assertRaises(ValueError):
            SnapshotLocator.load('invalid')
        with patch('station_radius.snapshot.read', return_value={'source': {}}), \
                patch('station_radius.assess.source', return_value={'changed': True}), \
                patch('numpy.load') as load:
            with self.assertRaises(ValueError):
                SnapshotLocator.load('gangnam')
            load.assert_not_called()

    def test_published_counts(self):
        record = read('raw')
        self.assertEqual(record['source'], raw_check.source())
        self.assertEqual(set(record['stations']), {'gangnam', 'ddp'})
        for site, resolved in [('gangnam', 128), ('ddp', 125)]:
            metrics = record['stations'][site]
            self.assertEqual(set(metrics), {'replayed', 'resolved', 'missing', 'top3_agree',
                                            'max_error_grid', 'max_leader_delta'})
            self.assertEqual(metrics['replayed'], 128)
            self.assertEqual(metrics['missing'], 128 - resolved)
            self.assertEqual(metrics['resolved'], resolved)
            self.assertEqual(metrics['top3_agree'], resolved)
            self.assertTrue(0. <= metrics['max_error_grid'] <= 1.e-4)
            self.assertTrue(0. <= metrics['max_leader_delta'] <= 1.e-5)


if __name__ == '__main__':
    unittest.main()
