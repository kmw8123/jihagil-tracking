"""Synthetic scoring fixtures only. No recordings, caches or deployment code."""
import json
import unittest
import numpy as np
from blind_track import grade


def fixture(before, after=None, *, times=None, markers=None, site='A',
            gyro=False, pressure=True, gnss=()):
    before = np.asarray(before, float).reshape(-1, 3)
    if after is None:
        after = before
    if times is None:
        times = np.arange(1, 1 + len(before))
    if markers is None:
        markers = [(t, 0., 0., 0.) for t in times]
    start = np.zeros(4)
    y = np.vstack([start, markers])
    return grade.compute(times, before, after, [0., 0.], start, y,
                         np.asarray(gnss, float).reshape(-1, 4), site, gyro, pressure)


class Grade(unittest.TestCase):
    def test_exhaustive_failures_and_boundaries(self):
        old = [[3, 0, 0], [5, 0, 0], [6, 0, 0], [0, 0, 1], [6, 0, 1], [np.nan, 0, 0]]
        new = [[4, 0, 0], [0, 6, 0], [0, 3, 0], [0, 0, 0], [0, 6, 1], [1, 0, np.nan]]
        data = grade.summarize([fixture(old, new)])
        row = data['scores']['before']
        self.assertEqual((row['references'], row['pass3'], row['pass5']), (6, 1, 2))
        self.assertEqual((row['xy_count'], row['floor_count']), (3, 3))
        for key in ('wrong_xy_only', 'wrong_floor_only', 'wrong_both', 'missing'):
            self.assertEqual(row[key], 1)
        self.assertEqual(row['joint_pct'], 33.33)
        self.assertEqual(row['median_m'], 5.)
        self.assertEqual(data['scores']['after']['pass3'], 2)
        for radius in ('3', '5'):
            self.assertEqual(data['paired'][radius],
                             dict(gain=2, loss=1, delta_pp=16.6667,
                                  better_walks=1, worse_walks=0, equal_walks=0))

    def test_empty_display_counts_every_non_start_marker(self):
        data = grade.summarize([fixture([], markers=[(1, 0, 0, 0), (2, 0, 0, 1)])])
        self.assertEqual(data['scores']['start']['pass5'], 1)
        for key in ('before', 'after'):
            row = data['scores'][key]
            self.assertEqual(row['references'], row['missing'])
            self.assertEqual(row['missing'], 2)
            self.assertIsNone(row['median_m'])
            self.assertIsNone(row['p90_m'])
            self.assertEqual(row['joint_pct'], 0.)
            self.assertEqual(data['equal_walk'][key]['joint_pct'], 0.)
        self.assertEqual(data['groups']['change']['scores']['after']['missing'], 1)
        empty = data['groups']['strong_device']
        self.assertEqual(empty['walks'], 0)
        self.assertIsNone(empty['scores']['after']['joint_pct'])
        self.assertIsNone(empty['paired']['5']['delta_pp'])
        json.dumps(data, allow_nan=False)

    def test_latest_received_only(self):
        tags = [(t, 0, 0, 0) for t in (.99, 1., 1.501, 1.50101, 2., 2.3, 3.)]
        old = [[0, 0, 0], [np.nan, 0, 0], [0, 0, 0]]
        row = grade.summarize([fixture(old, markers=tags)])['scores']['after']
        self.assertEqual((row['pass5'], row['missing']), (3, 4))

    def test_no_fallback_after_a_missing_tick(self):
        before = [[0, 0, 0], [0, np.nan, 0], [0, 0, 0]]
        walk = fixture(before, times=[1., 1.1, 1.3], markers=[(1.2, 0, 0, 0)])
        self.assertEqual(grade.summarize([walk])['scores']['after']['missing'], 1)

    def test_coordinate_order_changes_and_below(self):
        y = [[0, 60, 20, 0], [1, 60, 20 + 20/111320, -1], [2, 60 + 7/111320, 20, -1],
             [3, 60, 20, 1], [4, 60, 20, 0]]
        view = [[10, 0, -1], [0, 7, -1], [10, 0, 1], [0, 0, -1]]
        walk = grade.compute([1, 2, 3, 4], view, view, [60, 20], y[0], y, np.empty((0, 4)),
                             'A', True, False)
        data = grade.summarize([walk])
        row = data['scores']['after']
        self.assertEqual((row['level_changes'], row['first_floor'], row['changes_joint']), (3, 2, 1))
        self.assertEqual(row['pass3'], 2)
        self.assertEqual(data['groups']['below']['scores']['after']['pass5'], 2)
        self.assertEqual(data['groups']['change']['scores']['after']['pass5'], 1)
        for name in ('no_pressure', 'strong_device', 'multi_level', 'A'):
            self.assertEqual(data['groups'][name]['scores']['after'], row)
        self.assertEqual(data['groups']['single_level']['walks'], 0)

    def test_gnss_quality_and_gap_boundary(self):
        gps = [[50, 0, 0, 5], [45, 0, 0, 50.1], [15, 0, 0, 0], [41, np.nan, 0, 1], [10, 0, 0, 50]]
        walk = fixture([[0, 0, 0]] * 6, times=[9, 10, 40, 40.1, 49, 50], gnss=gps)
        groups = grade.summarize([walk])['groups']
        self.assertEqual(groups['gap30']['scores']['after']['references'], 3)
        self.assertEqual(groups['recent30']['scores']['after']['references'], 3)

    def test_equal_walk_includes_misses_and_excludes_empty_subgroups(self):
        good = [[0, 0, 0]]
        bad = [[20, 0, 0]]
        a = fixture(bad*3, good*3, gyro=True, site='A')
        b = fixture(good, [[0, 0, np.nan]], pressure=False, site='B')
        data = grade.summarize([a, b])
        self.assertEqual(data['walks'], 2)
        self.assertEqual(data['scores']['after']['joint_pct'], 75.)
        self.assertEqual(data['equal_walk']['after']['joint_pct'], 50.)
        self.assertEqual(data['paired']['5'], dict(gain=3, loss=1, delta_pp=50.,
                                                  better_walks=1, worse_walks=1, equal_walks=0))
        self.assertEqual(data['groups']['A']['equal_walk']['after']['joint_pct'], 100.)
        self.assertEqual(data['groups']['weak_device']['walks'], 1)
        self.assertEqual(data['groups']['pressure']['walks'], 1)
        self.assertEqual(data['groups']['B']['scores']['after']['missing'], 1)
        self.assertEqual(grade.summarize([b, a]), data)

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            grade.summarize([])
        with self.assertRaises(ValueError):
            fixture([[0, 0, 0]], after=[])
        with self.assertRaises(ValueError):
            fixture([[0, 0, 0], [0, 0, 0]], times=[2, 1])
        with self.assertRaises(ValueError):
            fixture([[0, 0, 0]], site='change')
        with self.assertRaises(ValueError):
            grade.compute([], np.empty((0, 3)), np.empty((0, 3)), [0, 0], [1, 2, 3, 4],
                          np.zeros((2, 4)), np.empty((0, 4)), 'A', False, False)


if __name__ == '__main__':
    unittest.main()
