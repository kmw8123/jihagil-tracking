import unittest

import numpy as np

from lift_causal import fusion, run as base
from lift_inertial import review
from . import check, replay, score, slow
from .replay import HERE


class Timing(unittest.TestCase):
    def setUp(self):
        self.q = np.array([[0., 1., 0.], [.5, 1., 1.], [1., 1., 1.]])
        self.clock = np.array([10., 10.5, 11.])
        self.times = np.r_[np.linspace(8., 10., 21), 10., 10.7, 11.1]

    def test_same_and_future(self):
        corrected = replay.gate(self.q, self.clock, self.times)
        np.testing.assert_array_equal(corrected[:, 2], [0, 0, 1])
        np.testing.assert_array_equal(corrected[:, :2], self.q[:, :2])
        np.testing.assert_array_equal(replay.gate(self.q[:2], self.clock[:2], self.times[:-2]),
                                      corrected[:2])
        np.testing.assert_array_equal(self.q[:, 2], [0, 1, 1])

    def test_timestamp_not_pressure_value(self):
        equal_values = np.c_[self.times, np.full(len(self.times), 1013.0)]
        equal_values[-3, 0] = 10.5
        self.q[:, 2] *= -1
        np.testing.assert_array_equal(replay.gate(self.q, self.clock, equal_values[:, 0]),
                                      self.q)

    def test_bad_clock(self):
        with self.assertRaises(ValueError):
            replay.gate(self.q, self.clock, self.times[::-1])
        unpaired = self.q.copy()
        unpaired[0, 1] = 0
        with self.assertRaises(ValueError):
            replay.gate(unpaired, self.clock, self.times)
        with self.assertRaises(ValueError):
            replay.gate(self.q, self.clock, self.times[:4])

    def test_inertial_fallback(self):
        q = np.zeros_like(self.q)
        q[:, 0] = self.q[:, 0]
        fresh = replay.gate(q, self.clock, np.array([]))
        e = [(t, i, -1, .95) for i, t in enumerate([.25, .50, .75])]
        self.assertEqual(fusion.replay(fresh, e, 2.25, 'observed')['wait'], [(2.25, -1)])
        self.assertFalse(fusion.replay(fresh, e, 2., 'observed')['wait'])
        full = replay.gate(self.q, self.clock, self.times)
        self.assertEqual(fusion.replay(full, e, 3., 'missing')['wait'], [(2.25, -1)])
        self.assertEqual(fusion.replay(full, e, 3., 'observed')['wait'], [(1., 1)])

    def test_integer_seconds(self):
        p = np.array([[.1, 0], [.2, 920], [.3, 930], [1, 910], [1.9, 920], [2., 912]])
        retained = slow.limit(p)
        np.testing.assert_array_equal(retained[:, 0], p[:, 0])
        np.testing.assert_array_equal(retained[:, 1], [0, 920, 0, 910, 0, 912])
        np.testing.assert_array_equal(slow.limit(p[:3]), retained[:3])

    def test_delay_is_not_omission(self):
        old = [[(1., 1)], [(1., -1), (2., -1)], [(1., 1), (2., -1)], []]
        new = [[], [(2., -1)], [(2., -1)], []]
        r = score.timing(old, new, np.array([1, -1, -1, 0]))['lifts']
        self.assertEqual((r['correctLost'], r['correctGained'], r['firstLost']), (1, 1, 1))
        self.assertEqual((r['first']['paired'], r['clean']['paired'], r['clean']['p50DeltaMs']),
                         (2, 1, 1000))


class Frozen(unittest.TestCase):
    def checked(self, tag):
        path = HERE/(tag + '.json')
        name = 'lock.json' if tag == 'report' else 'slow-lock.json'
        doc = review.read(path)
        seal = review.read(HERE/name)
        self.assertEqual(doc['lock'], review.stamp(HERE/name))
        self.assertEqual(doc['scoreSource'], review.stamp(HERE/'score.py'))
        self.assertFalse(doc['fieldVerified'] or doc['independentTest'] or doc['deployed'])
        self.assertEqual(seal['prefixChecks'], 16974)
        for mode, rows in doc['results'].items():
            for p, both in rows.items():
                before, after, delay = (both[k] for k in ('reference', 'fresh', 'timing'))
                for r in (before, after):
                    v = r['totals']
                    self.assertEqual(v['elevator'], 125)
                    self.assertEqual((r['up']['n'], r['down']['n']), (61, 64))
                    self.assertEqual(v['correct_direction_only'] + v['omitted'] +
                                     v['opposite_at_least_once'], 125)
                    self.assertEqual(sum(k[0] for k in r['other'].values()), v['false_alarm'])
                    self.assertEqual(sum(k[1] for k in r['other'].values()), 818)
                if mode == 'missing':
                    self.assertEqual(before, after)
                    self.assertEqual(delay['beforeTicks'], delay['afterTicks'])
                self.assertGreaterEqual(delay['beforeTicks'], delay['afterTicks'])
                self.assertEqual(after['totals']['correct_direction_only'] -
                                 before['totals']['correct_direction_only'],
                                 delay['lifts']['correctGained'] - delay['lifts']['correctLost'])
                self.assertLessEqual(delay['lifts']['clean']['paired'],
                                     delay['lifts']['first']['paired'])
        return doc, seal

    def test_reference(self):
        doc, seal = self.checked('report')
        self.assertEqual(seal['source'], replay.provenance())
        history = review.read(base.REPORT)
        self.assertEqual(seal['signatures']['reference'], history['seal']['signature'])
        for m, group in doc['results'].items():
            for k, both in group.items():
                self.assertEqual(both['reference'], history['results'][m]['all']['policies'][k])
        self.assertEqual((seal['support']['approved'], seal['support']['kept']), (2045, 2042))
        self.assertEqual(doc['results']['observed']['wait']['timing']['lifts']['first']['delayed'], 0)

    def test_throttled(self):
        doc, seal = self.checked('slow')
        self.assertEqual(seal['source']['original'], replay.provenance())
        self.assertEqual(seal['source']['code'], review.stamp(HERE/'slow.py'))
        self.assertLessEqual(seal['support']['validAfter'], seal['support']['validBefore'])
        self.assertEqual(doc['results']['missing'], review.read(HERE/'report.json')['results']['missing'])
        slow_wait = doc['results']['observed']['wait']
        self.assertEqual(slow_wait['reference'], slow_wait['fresh'])
        self.assertEqual(slow_wait['fresh']['totals']['correct_direction_only'], 107)
        d = slow_wait['timing']['lifts']['first']
        self.assertEqual((d['paired'], d['delayed'], d['maxDeltaMs']), (109, 37, 500))
        self.assertEqual(doc['results']['delayed']['wait']['timing']['lifts']['firstLost'], 1)

    def test_device_format(self):
        doc = review.read(HERE/'port.json')
        self.assertEqual(doc['source'], check.sources())
        self.assertTrue(doc['postHoc'])
        self.assertFalse(doc['fieldVerified'] or doc['independentTest'] or doc['deployed'])
        self.assertLessEqual(doc['maxErrorNs'], 1000.)
        c = doc['counts']
        self.assertEqual((c['cases'], c['checks'], c['reference'] - c['fresh']), (3, 6, 3))


if __name__ == '__main__':
    unittest.main()
