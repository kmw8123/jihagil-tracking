"""Synthetic pressure, inertial, transfer and scoring regressions. No data files."""
import unittest

import numpy as np

from perfloc_track import score, transfer, turns


def stairs():
    """Half-second observations. A flight takes 10 s including a turning landing."""
    i = np.arange(360)
    flights = i//20 + np.interp(i % 20, [0, 8, 19], [0, 1, 1])
    truth = 1.8*(5.-abs(flights % 10-5.))
    z = truth + .004*i
    turn = np.pi/2*((i % 20 >= 16) & (i % 20 < 18))
    return truth, z, turn, np.ones(len(i), bool)


def stream():
    _, z, turn, _ = stairs()
    launch = 1660000000.123
    t = np.arange(len(z)*25+1)/50.
    level = np.interp(t, .5*np.arange(1, len(z)+1), z)
    rate = 2.*np.repeat(np.r_[turn, 0.], 25)[:len(t)]
    xy = np.zeros((len(t), 2))
    channels = dict(ACCE=np.c_[launch+t, xy, np.full(len(t), 9.80665)],
                    GYRO=np.c_[launch+t, xy, rate],
                    PRES=np.c_[launch+t, 1000*np.exp(-level/8434.5)])
    return launch, channels


class Switchbacks(unittest.TestCase):
    def test_fit_pitch_on_reversals_and_reject_broken_sequences(self):
        observations = [(20., 1, 1.8), (40., 2, 3.6), (60., 1, 1.8), (80., 0, 0.)]
        np.testing.assert_allclose(turns.fit(observations), [1.8, 0., 0.], atol=1.e-10)
        for bad in (observations[:2], observations[::-1], observations[:2]+[(60., 0, 0.)]):
            with self.assertRaises(ValueError):
                turns.fit(bad)

    def test_false_turns_on_flat_and_invalid_inertial_data(self):
        _, z, turn, ok = stairs()
        for height, valid in ((.1*np.sin(np.arange(len(z))), ok), (z, ~ok)):
            state = turns.Switchback()
            displayed = [state.update(*row) for row in zip(height, turn, valid, strict=True)]
            np.testing.assert_array_equal(displayed, height)
            self.assertEqual(state.events, [])
        continuous = turns.Switchback()
        for a in z:
            continuous.update(a, .25*np.pi, True)
        self.assertEqual(continuous.events, [])

    def test_drift_correction_limited_and_causal(self):
        truth, z, turn, ok = stairs()
        original = z.copy()
        views, events = turns.variants(z, turn, ok)
        self.assertEqual(set(views), set(transfer.KEYS))
        np.testing.assert_array_equal(z, original)
        np.testing.assert_array_equal(views['base'], z)
        self.assertGreater(len(events[0]), 2)
        self.assertAlmostEqual(events[0][-1][1], 1.8, delta=.1)
        for name, cap in [('fast', .16), ('slow', .02), ('both', .02)]:
            bias = z-views[name]
            self.assertLessEqual(np.max(abs(np.diff(bias))), cap+1.e-10)
            self.assertLess(np.mean(abs(views[name]-truth)), .5*np.mean(abs(z-truth)))
        k = 223
        prefix, steps = turns.variants(z[:k], turn[:k], ok[:k])
        for key in views:
            np.testing.assert_array_equal(prefix[key], views[key][:k])
        for short, full in zip(steps, events, strict=True):
            self.assertEqual(short, [e for e in full if e[0] <= k])

    def test_anchor_cannot_refit_on_another_level_or_after_gap(self):
        near = np.linspace(0., .8, 160)
        for departure in (np.full(9, 4.4), [np.nan]):
            z = np.r_[near, departure, np.full(150, .2)]
            shown = turns.anchor(z)
            np.testing.assert_array_equal(shown[:39], z[:39])
            self.assertLess(shown[159], .3)
            self.assertTrue(np.isfinite(shown[-1]))
            np.testing.assert_allclose((z-shown)[-150:], z[159]-shown[159], atol=1.e-12)

    def test_predict_raw_prefix_and_absolute_clock(self):
        start, channels = stream()
        snapshot = {k: v.copy() for k, v in channels.items()}
        t, full, events = turns.predict(channels, start)
        self.assertTrue(events[0])
        self.assertGreater(np.max(abs(full['base']-full['fast'])), .5)
        for key, value in channels.items():
            np.testing.assert_array_equal(value, snapshot[key])
        for k in (11, 178, 221):
            subset = {key: a[a[:, 0] <= start+.5*k] for key, a in channels.items()}
            clock, short, _ = turns.predict(subset, start)
            np.testing.assert_array_equal(clock[:k], t[:k])
            for key in full:
                np.testing.assert_allclose(short[key][:k], full[key][:k], atol=1.e-9, rtol=0.)
        shifted = {key: a.copy() for key, a in channels.items()}
        for a in shifted.values():
            a[:, 0] += 101.
        clock, moved, _ = turns.predict(shifted, start+101.)
        np.testing.assert_array_equal(clock, t)
        for key in full:
            np.testing.assert_array_equal(moved[key], full[key])

    def test_turn_tick_between_packets_matches_live_cut(self):
        start, channels = stream()
        # The last allowed packet arrives 20 ms before the third reversal.
        # No packet lands exactly at the tick in either copy of this stream.
        k = 58
        cutoff = start + .5*k
        packets = {key: a[a[:, 0] != cutoff] for key, a in channels.items()}
        prefix = {key: a[a[:, 0] < cutoff] for key, a in packets.items()}
        _, full, events = turns.predict(packets, start)
        clock, short, hits = turns.predict(prefix, start)
        self.assertEqual(clock[-1], .5*k)
        self.assertEqual(events[0][0][0], k)
        self.assertEqual(hits[0], [events[0][0]])
        for key in full:
            np.testing.assert_allclose(short[key], full[key][:k], atol=1.e-9, rtol=0.)

    def test_predict_absent_barometer_or_gyro(self):
        start, channels = stream()
        empty = dict(channels, PRES=np.empty((0, 2)))
        clock, forecasts, events = turns.predict(empty, start)
        self.assertEqual(len(clock), 0)
        self.assertTrue(all(not len(x) for x in forecasts.values()))
        self.assertEqual(events, ([], []))
        _, forecasts, events = turns.predict(dict(channels, GYRO=np.empty((0, 4))), start)
        np.testing.assert_array_equal(forecasts['base'], forecasts['fast'])
        self.assertEqual(events, ([], []))


class Grading(unittest.TestCase):
    def test_paired_changes_prior_tick_and_stale_coverage(self):
        clock = np.array([.5, 1., 1.5, 2., 600., 601.])
        q = np.array([0., .45, .5, 1.499, 1.5, 2.55, 600., 601.])
        labels = np.c_[1660000000.123+q, np.zeros((len(q), 2)), [8, 8, 8, 11, 8, 8, 8, 12]]
        base = np.array([0., 1., 0., 0., 2., 4.])
        fast = np.array([0., 3., 2., 0., .4, 4.])
        result = score.grade(clock, dict(base=base, fast=fast), labels)
        self.assertEqual(result, score.grade(clock, dict(fast=fast, base=base), labels))
        for row in result.values():
            self.assertEqual(row['references'], 7)
            self.assertEqual(row['missing'], 2)
            self.assertEqual(row['right_direction'], 3)
        self.assertEqual(result['base']['within_1m'], 3)
        row = result['fast']
        self.assertEqual(row['within_1m'], 4)
        self.assertEqual((row['gained'], row['lost'], row['changed']), (2, 1, 3))
        self.assertAlmostEqual(row['late_bias_m'], .2)

    def test_no_predictions_are_failures(self):
        labels = np.array([[100., 0., 0., 0.], [102., 0., 0., -3.]])
        report = score.grade(np.empty(0), dict(base=np.empty(0)), labels)['base']
        self.assertEqual(report['missing'], 1)
        self.assertEqual(report['within_1m'], 0)
        self.assertEqual(report['right_direction'], 0)
        self.assertIsNone(report['late_bias_m'])


class Transfer(unittest.TestCase):
    def test_shifted_initial_level_and_radio_override_preserved(self):
        _, z, turn, ok = stairs()
        geo = dict(levels=np.arange(-4., 8.), height=3.6)
        obs = dict(p=1000*np.exp(-np.r_[0., z]/8434.5), turn=turn, valid=ok)
        def floors(start):
            return transfer.pressure_floors(np.array([0., 0., 0., start]), obs, geo)[0]
        a, b = floors(-2.), floors(1.)
        for key in transfer.KEYS:
            self.assertEqual(a[key][0], -2.)
            np.testing.assert_array_equal(a[key]+3., b[key])
        change = np.flatnonzero(a['base'] != a['fast'])
        self.assertGreater(len(change), 2)
        view = np.c_[np.arange(len(z)), -np.arange(len(z)), a['base']]
        view[change[:2], 2] = [7., np.nan]
        old = view.copy()
        result = transfer.apply(view, a)
        np.testing.assert_array_equal(view, old)
        np.testing.assert_array_equal(result['base'], view)
        for key, display in result.items():
            np.testing.assert_array_equal(display[:, :2], view[:, :2])
            np.testing.assert_array_equal(display[change[:2]], view[change[:2]])
            np.testing.assert_array_equal(display[change[2:], 2], a[key][change[2:]])

    def test_missing_initial_pressure_has_no_effect(self):
        obs = dict(p=np.array([np.nan, 1000.]))
        variants, events = transfer.pressure_floors(np.zeros(4), obs, {})
        self.assertIsNone(variants)
        self.assertEqual(events, ([], []))
        view = np.array([[3., 2., -2.]])
        results = transfer.apply(view, variants)
        self.assertEqual(set(results), set(transfer.KEYS))
        for candidate in results.values():
            np.testing.assert_array_equal(candidate, view)
            self.assertFalse(np.shares_memory(candidate, view))


if __name__ == '__main__':
    unittest.main()
