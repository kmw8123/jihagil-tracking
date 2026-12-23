"""Synthetic clocks, display replay and public aggregates. No private session inputs."""
import unittest

import numpy as np

from moving_grid import timed, read
from moving_grid.verify import check_values


KEYS = (np.array([3, 7]), np.array([8]))


def stream(rows=(), ticks=181):
    t = .5 + .5*np.arange(ticks)
    values = np.asarray(rows, dtype=float).reshape(-1, 5)
    return dict(t=t, mag=np.zeros((ticks, 3)), valid=np.zeros(ticks, bool),
                time=values[:, 0], kind=values[:, 1].astype(int),
                source=values[:, 2].astype(int), db=values[:, 3], age=values[:, 4])


class TimedTests(unittest.TestCase):
    def test_open_start_inclusive_five_seconds_and_no_future(self):
        t = stream()['t']
        arrival = [0., .501, 25.5, 30.501, 55.5, 85.4999, 90.501]
        stamp, delivery = timed.clock(t, arrival)
        np.testing.assert_array_equal(stamp, [25.5, 55.5])
        np.testing.assert_array_equal(delivery, [30.5, 60.5])

    def test_no_clock_reset_after_empty_slots(self):
        t = stream()['t'] + 6.25
        stamp, delivery = timed.clock(t, [6.4, 6.75, 60.5, 96.75])
        np.testing.assert_array_equal(stamp, [6.75, 96.75])
        np.testing.assert_array_equal(delivery, t[[0, 180]])
        self.assertFalse(timed.clock(t, [])[0].size)

    def test_same_receipt_batch_preserves_order_and_charge_for_delay(self):
        w = stream([(.4, 0, 3, -60, 0.), (.5, 0, 7, -65, .25),
                    (.5, 1, 8, -44, 0.), (.5, 0, 3, -72, 1.),
                    (26., 0, 3, -60, .5), (26., 0, 7, -61, .501)])
        copy = {k: v.copy() for k, v in w.items()}
        shifted, counts = timed.select(w, np.array([.4, .5, .5, 26., 26.]))
        np.testing.assert_array_equal(shifted['time'], [.5, .5, 30.5, 30.5])
        np.testing.assert_array_equal(shifted['source'], [7, 3, 3, 7])
        np.testing.assert_allclose(shifted['age'], [.25, 1., 5., 5.001])
        self.assertEqual(counts['scheduled'], 4)
        self.assertEqual(counts['no_recent'], 2)
        used = timed.s.r.select(shifted, KEYS, 'full')
        np.testing.assert_array_equal(used['source'], [7, 3, 3])
        for k in copy:
            np.testing.assert_array_equal(w[k], copy[k])

    def test_ineligible_latest_cannot_be_replaced_by_earlier_good_batch(self):
        w = stream([(.1, 0, 3, -50, 0.), (30., 0, 3, -50, 0.),
                    (30.3, 0, 99, -50, 0.), (60., 0, 7, -65, 0.),
                    (60.3, 0, 7, -104, 0.), (90., 0, 7, -31, 0.),
                    (90.25, 0, 7, -54, 4.9)])
        # The anonymous .4 s batch has no registered radio rows at all.
        clock = np.sort(np.r_[w['time'], .4])
        shifted, counts = timed.select(w, clock)
        self.assertEqual(counts['no_registered_rows'], 1)
        self.assertEqual(counts['no_recent'], 0)
        np.testing.assert_array_equal(shifted['source'], [99, 7, 7])
        self.assertEqual(len(timed.s.r.select(shifted, KEYS, 'full')['time']), 0)
        # Strength, identity and quality can affect eligibility, never the observation clock.
        other = dict(w, source=np.full(7, 3), age=np.zeros(7), db=np.full(7, -52.))
        changed, second = timed.select(other, clock)
        self.assertEqual(second, counts)
        np.testing.assert_array_equal(changed['time'], shifted['time'])
        self.assertEqual(len(timed.s.r.select(changed, KEYS, 'full')['time']), 3)

    def test_empty_and_ble_only(self):
        for w in (stream(), stream([(30.5, 1, 8, -30., 0.)])):
            selected, counts = timed.select(w, [])
            self.assertEqual(counts['no_recent'], 4)
            self.assertFalse(selected['time'].size)

    def test_clock_rejects_disorder_and_nonfinite_data(self):
        for t, arrivals in (([], []), ([.5, 1.5], []), ([0.], [1., .1]),
                            ([np.nan], []), ([0.], [np.inf])):
            with self.assertRaises(ValueError):
                timed.clock(t, arrivals)

    def test_synthetic_replay_includes_all_empty_reasons_and_prefix(self):
        w = stream([(.3, 0, 3, -40., 0.), (29., 0, 7, -104., 0.),
                    (61., 0, 7, -40., 0.)])
        clock = np.sort(np.r_[w['time'], 60.25])
        n = len(w['t'])
        a = dict(t=w['t'], base=np.zeros((n, 3)), v=np.zeros(n, complex))
        centres = np.array([[0., 0., 0.]])
        grid = timed.s.field.Grid(centres, np.ones(1))
        width = 182+3*sum(map(len, KEYS))
        model = dict(centres=centres, A=np.zeros((width, 4)), b=np.zeros(4),
                     B=np.zeros((4, 2)), c=np.zeros(2), C=np.zeros((2, 1)), d=np.zeros(1))
        out, samples, counts = timed.one(w, clock, grid, a, timed.s.Atlas(model), KEYS)
        np.testing.assert_array_equal(out['prior'], a['base'])
        self.assertEqual(samples['wifi'], 1)
        self.assertEqual(samples['ble'], 0)
        self.assertEqual(timed.rates(counts),
                         dict(scheduled=4, no_recent=1, no_registered_rows=1, all_filtered=1,
                              usable=1, empty=3, usable_pct=25.))

    def test_inconsistent_total_is_rejected(self):
        with self.assertRaises(ValueError):
            timed.rates(dict(scheduled=3, no_recent=1, no_registered_rows=1, all_filtered=1, usable=1))


class TimedReportTests(unittest.TestCase):
    def test_frozen_baseline_and_denominators(self):
        report = read('timed')
        self.assertEqual(report['source'], timed.version())
        self.assertEqual(report['schedule'], 'timed')
        self.assertEqual(report['routes'], 25)
        self.assertEqual(report['values']['prior'], read('results-phone')['values']['prior'])
        check_values(report['values'], report['stats'])
        samples = report['samples']
        self.assertEqual((samples['walks'], samples['ticks'], samples['ble']), (63, 56533, 0))
        data = report['diagnostics']
        self.assertEqual((data['period_s'], data['max_delay_s'], data['prefix_checks']), (30., 5., 63))
        total = data['total']
        self.assertEqual(total['usable'], samples['times'])
        self.assertEqual(total['usable'], samples['ticks_with_reception'])
        self.assertEqual(set(data['by_site']), set(timed.SITES))
        for k in ('scheduled', 'no_recent', 'no_registered_rows', 'all_filtered', 'usable', 'empty'):
            self.assertEqual(total[k], sum(site[k] for site in data['by_site'].values()))
        for row in [total, *data['by_site'].values()]:
            self.assertEqual(timed.rates(row), row)
            self.assertEqual(row['empty']+row['usable'], row['scheduled'])
            self.assertTrue(0 <= row['usable_pct'] <= 100)


if __name__ == '__main__':
    unittest.main()
