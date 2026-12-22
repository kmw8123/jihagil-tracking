"""Offline tests use synthetic arrays and aggregate reports only."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from .measure import bounds, offsets, integrate, measure, sequence
from .summarize import BASE, HERE, evidence
from .peers import same_path


class ReferenceWindows(unittest.TestCase):
    def test_validation_only_before_io(self):
        with patch('signal_gaps.measure.record') as read:
            for job in [('2018', 'test', 0), ('2022', 'train', 0), ('2018', 'validation', 15)]:
                with self.assertRaises(ValueError):
                    measure(job)
            read.assert_not_called()

    def test_recovery_never_crosses_record_end(self):
        a = sequence(np.array([5., 8., 9., 4., 6., 7.]),
                     np.array([True, True, False, False, True, True]),
                     np.array([10., 18., 27., 40., 64., 89.]))
        np.testing.assert_array_equal(a['streak'], [0, 2, 2, 0, 2, 2])
        np.testing.assert_array_equal(a['wait_marks'], [0, 2, 1, 0, -1, -1])
        np.testing.assert_allclose(a['wait_seconds'], [0, 22, 13, 0, np.nan, np.nan])
        self.assertTrue(a['joint'][0])
        self.assertTrue(a['next_floor_bad'][1])
        self.assertFalse(a['next_joint'][2])  # XY recovers before the floor.
        self.assertTrue(a['prev_bad'][5])
        self.assertFalse(a['next_joint'][5])
        self.assertTrue(a['last'][5])

    def test_boundaries_and_direction(self):
        t, i = np.arange(.5, 3.5, .5), np.array([1, 3, 5])
        receipts = [0., .2, .2, 1., 1.01, 3.001]
        np.testing.assert_array_equal(bounds(t, i, receipts), [2, 1, 0])
        np.testing.assert_array_equal(integrate(np.array([1j, 1, -1j, 2j, 1, -1]), i), [1+1j, 1j, 0])
        angle = offsets(np.array([1j, 5, 6j, 5+0j]), np.array([1j, .2, 1, -1]))
        np.testing.assert_allclose(angle, [np.nan, np.nan, 90, 180])

    def test_control_records_exclude_self_and_other_sites(self):
        def row(year, path, pressure):
            return dict(yr=year, route=path, pres=pressure, mag=True,
                        scores=dict(references=1, pass5=1, floor_count=1, wrong_xy_only=0))
        a = row('2022', (1, 2), False)
        peers = same_path([a, row('2022', (2, 1), True), row('2022', (1, 2), False),
                           row('2022', (1, 3), False), row('2018', (1, 2), False)], 0)
        self.assertEqual(peers['either_direction']['records'], 2)
        self.assertEqual(peers['same_direction']['records'], 1)
        self.assertEqual(peers['same_pressure']['records'], 1)

    def test_hypotheses_are_exclusive(self):
        s = dict(local=np.array([5., 7., 8., 8., 8.]), prior=np.array([1., 1., 1., 1., 6.]),
                 top_now=np.array([True, True, False, False, False]),
                 top_history=np.array([True, True, True, False, False]),
                 grid=np.array([True, True, True, True, False]), before_smooth=np.zeros(5))
        z = evidence(s)
        self.assertEqual(list(z['partition'].values()), [1, 1, 1, 1, 1])
        self.assertEqual(z['grid_missing_when_none'], 1)


class AggregateChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        report = json.loads((HERE/'evidence.json').read_text('utf8'))
        cls.groups = report['by_group']
        cls.records = report['records']
        cls.base = json.loads(BASE.read_text('utf8'))

    def test_original_step_align_counts(self):
        self.assertEqual(len(self.records), 63)
        names = ('references', 'pass3', 'pass5', 'floor_count', 'wrong_xy_only',
                 'wrong_floor_only', 'wrong_both', 'changes_joint')
        for year, data in self.groups.items():
            rows = [r for name, r in self.records.items() if year == 'all' or name.startswith(year+'-')]
            self.assertEqual(len(rows), self.base[year]['records'])
            for k in names:
                self.assertEqual(sum(r[k] for r in rows), self.base[year][k])
                self.assertEqual(data['metrics'][k], self.base[year][k])
            for k in ('median_m', 'p90_m'):
                self.assertEqual(data['metrics'][k], self.base[year][k])

    def test_sensor_and_timing_consistency(self):
        for data in self.groups.values():
            seq = data['sequence']
            n = data['metrics']['wrong_xy_only']
            for k in ('previous', 'following', 'streak_members'):
                self.assertEqual(sum(seq[k].values()), n)
            wait = seq['next_xy_hit']
            self.assertEqual(sum(wait[k] for k in ('one', 'two', 'later', 'not_observed')), n)
            self.assertEqual(wait['one'], seq['following']['pass5'] + seq['following']['floor_only'])
            for kind in ('xy_only', 'joint'):
                signals = data[kind]['signals']
                self.assertEqual(sum(data[kind]['evidence']['partition'].values()), signals['markers'])
                self.assertEqual(signals['mag']['missing_now'],
                                 sum(signals[k] for k in ('mag_range','mag_async','mag_gravity')))
                for k in ('imu','mag','wifi','ble','radio','any'):
                    self.assertLessEqual(signals[k]['empty_intervals'], signals[k]['some_gap'])
                    self.assertLessEqual(signals[k]['missing_ticks'], signals['covered_ticks'])

    def test_sensor_absence_record(self):
        p = json.loads((HERE/'peers.json').read_text('utf8'))
        self.assertEqual(list(p['without_magnetic']), ['2022-012'])
        identified = p['without_magnetic']['2022-012']
        self.assertFalse(identified['pressure'])
        subset = identified['peers']['same_direction']
        self.assertEqual((subset['references'], subset['pass5']), (63, 53))
        self.assertEqual(self.records['2022-012']['max_xy_streak'], 9)
        self.assertEqual(self.groups['all']['mag_missing']['motion']['step_angle']['over45'], 7)

    def test_error_subgroups(self):
        all_rows = self.groups['all']
        self.assertEqual(all_rows['onset']['sequence']['markers'], 55)
        self.assertEqual(all_rows['continued']['sequence']['markers'], 39)
        self.assertEqual(all_rows['sequence']['following']['pass5'], 45)
        self.assertEqual(all_rows['xy_only']['signals']['radio']['missing_now'], 0)
        self.assertEqual(all_rows['xy_only']['evidence']['top3_with_history_in_5m'], 86)
        self.assertEqual(all_rows['xy_only']['evidence']['partition']['local_in_5m'], 26)
        self.assertEqual(all_rows['joint']['evidence']['partition']['local_in_5m'], 571)


if __name__ == '__main__':
    unittest.main()
