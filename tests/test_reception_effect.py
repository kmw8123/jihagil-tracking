"""Synthetic receiver tests and anonymous aggregate checks. No sensor caches required."""
import copy
import json
import unittest

import numpy as np
from reception_effect import effect as f


KEYS = (np.array([101, 3]), np.array([77]))


def received(rows, n=16):
    cols = np.array(rows, float).reshape(-1, 5)
    return dict(t=.5*np.arange(1, n+1), time=cols[:, 0], source=cols[:, 1].astype(int),
                kind=cols[:, 2].astype(int), db=cols[:, 3].astype('f4'), age=cols[:, 4].astype('f4'))


def descriptor(w):
    return np.column_stack([4.*f.history.unit(np.maximum(a-5., 0.)**1.4)
                            for a in f.history.streams(w, 'full', KEYS)])


class EffectiveReceipt(unittest.TestCase):
    def test_categories_and_counter_reset(self):
        w = received([(.5, 3, 0, -100., 0.), (1., 3, 0, -70., 0.),
                      (1.5, 3, 0, -80., 0.), (2., 3, 0, -60., 0.),
                      (2.5, 101, 0, -80., 0.), (2.5, 77, 1, -99., 1.)])
        flags = f.analyze(w, KEYS)
        np.testing.assert_array_equal(flags[-1, :6], [1, 4, 2, 3, 4, 0])
        np.testing.assert_array_equal(flags[1, :6], [0, 0, 0, 0, 1, 0])
        self.assertEqual(f.counts(flags)['combined_changed'], 2)
        self.assertFalse(f.analyze(received([]), KEYS).any())

    def test_comparison_excludes_the_tenth_old_tick(self):
        w = received([(.5, 3, 0, -50., 0.), (5.5, 3, 0, -75., 0.)])
        self.assertEqual(f.analyze(w, KEYS)[-1, 10], 4)
        w['time'][1] = 5.
        self.assertEqual(f.analyze(w, KEYS)[-1, 9], 2)

    def test_both_radio_types_and_duplicate_rows(self):
        a = [(.49, 3, 0, -50., 0.), (.51, 3, 0, -60., 0.), (.51, 77, 1, -58., 1.)]
        flags = f.analyze(received(a), KEYS)
        np.testing.assert_array_equal(flags[:, 1], [2, 4, 4])
        np.testing.assert_array_equal(flags, f.analyze(received(a+a[-1:]), KEYS))

    def test_fast_window_matches_literal_sensor_removal_and_prefix(self):
        rng = np.random.default_rng(22)
        t = np.sort(rng.integers(1, 201, 82))/10.
        key = rng.choice([101, 3, 77], len(t))
        rows = list(zip(t, key, key == 77, rng.integers(-103, -38, len(t)),
                        rng.uniform(0., 5., len(t)), strict=True))
        w = received(rows, 40)
        flags = f.analyze(w, KEYS)
        full = descriptor(w)
        for i, stop in enumerate(w['t']):
            short = received([row for row in rows if row[0] <= stop], i+1)
            np.testing.assert_array_equal(flags[:, :i+1], f.analyze(short, KEYS))
            without = received([row for row in rows if not stop-.5 < row[0] <= stop], 40)
            self.assertEqual(flags[-1, i] == 4, abs(full[i]-descriptor(without)[i]).max() > f.EPS)

    def test_unregistered_stale_or_invalid_packet_fails_closed(self):
        for bad in [(.2, 55, 0, -50., 2.), (.2, 77, 1, -55., 5.1), (.3, 3, 0, -104., 0.),
                    (0., 3, 0, -55., 0.), (1., 3, 0, -55., -1.), (np.nan, 3, 0, -55., 0.)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                f.analyze(received([bad]), KEYS)

    def test_frozen_public_aggregate(self):
        from reception_effect import replay
        record = json.loads(replay.OUTPUT.read_text('utf8'))
        self.assertEqual(record['source'], replay.version())
        control = replay.read('policy')
        replay.validate(record, control)
        changed = copy.deepcopy(record)
        changed['reception']['all']['combined_changed'] += 1
        with self.assertRaises(ValueError):
            replay.validate(changed, control)


if __name__ == '__main__':
    unittest.main()
