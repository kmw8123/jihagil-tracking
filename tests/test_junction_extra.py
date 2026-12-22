"""Synthetic fallback tests and source checks. No private replay input is opened."""
from pathlib import Path
import hashlib
import json
import unittest
import numpy as np
from sequence_match import policy
from sequence_junction import extra


def request(use, gain, goal):
    return dict(strict=np.asarray(use, bool), expected=np.asarray(gain, float),
                goal=np.full(len(use), goal, complex))


def packet(z, score):
    return dict(z=np.asarray(z, complex), score=np.asarray(score, 'f4'))


class Extra(unittest.TestCase):
    def test_original_twelve_and_only_new_places(self):
        z = np.arange(12).reshape(1, -1)
        old = packet(z, np.ones_like(z))
        new = packet(z + .0000001, np.ones_like(z))
        new['z'][0, 8] = 20.
        new['z'][0, 9] = 22.
        new['score'][0, 9] = 0.
        np.testing.assert_array_equal(np.flatnonzero(extra.new_slots(old, new)), [8])
        np.testing.assert_array_equal(old['z'], z)
        self.assertEqual(np.count_nonzero(old['score']), 12)

    def test_invalid_slots_no_vote_and_same_tick_only(self):
        old = packet([[0, 1], [1, 2]], [[0, 1], [1, 1]])
        new = packet([[0, 2], [0, 2]], [[1, 1], [1, 1]])
        np.testing.assert_array_equal(extra.new_slots(old, new), [[1, 1], [1, 0]])

    def test_fallback_primary_priority_and_ties(self):
        a = request([1, 1, 0, 1, 1, 0, 1], [.8] * 7, 3.)
        b = request([1, 1, 1, 0, 1, 1, 0], [.9, .9, .6, .6, .8, .9, .9], -3.)
        masks = extra.select(a, b)
        np.testing.assert_array_equal(np.flatnonzero(masks['primary']), [0, 4, 6])
        np.testing.assert_array_equal(np.flatnonzero(masks['fallback']), [2])
        np.testing.assert_array_equal(np.flatnonzero(masks['higher']), [0, 2])

    def test_no_extra_exactly_reproduces_display(self):
        s = np.zeros((12, 3))
        v = np.ones(12, complex) * .5
        s[7:, 2] = 1.
        a = request([0, 0, 1, 1, 1, 0, 1, 0, 1, 0, 0, 0], [.9] * 12, 4.)
        b = request([0] * 12, [0.] * 12, -4.)
        views, _ = extra.merge(s, v, a, b)
        original = policy.control.follow(s, v, a['goal'], a['strict'] & (np.arange(12) % 2 == 0),
                                         blend=.8, limit=12., hold=4)
        for screen in views.values():
            np.testing.assert_array_equal(screen, original)
        np.testing.assert_array_equal(views['fallback'][:, 2], s[:, 2])

    def test_distinct_goals_and_prefix(self):
        s = np.zeros((10, 3))
        v = np.zeros(10, complex)
        a = request([0, 0, 1, 1] + [0] * 6, [.7] * 10, 4.)
        b = request([0, 0, 1, 1, 1] + [0] * 5, [.9] * 10, -4.)
        screens, _ = extra.merge(s, v, a, b)
        self.assertGreater(screens['fallback'][2, 0], 0.)
        self.assertLess(screens['higher'][2, 0], 0.)
        early, _ = extra.merge(s[:4], v[:4], *({k: x[:4] for k, x in q.items()} for q in (a, b)))
        for k in screens:
            np.testing.assert_array_equal(early[k], screens[k][:4])


class Report(unittest.TestCase):
    def setUp(self):
        self.folder = Path(__file__).resolve().parents[1] / 'sequence_junction'
        self.data = json.loads((self.folder / 'extra_metrics.json').read_text('utf8'))
        self.prior = json.loads((self.folder / 'metrics.json').read_text('utf8'))

    def test_provenance(self):
        def digest(name):
            return hashlib.sha256((self.folder / name).read_bytes()).hexdigest()
        s = self.data['source']
        self.assertEqual(s['aggregate'], digest('metrics.json'))
        self.assertEqual(s['prior'], self.prior['source'])
        for name in ('extra.py', 'extra_eval.py', 'EXTRA_PLAN.md'):
            self.assertEqual(s[name], digest(name))

    def test_same_cohort_and_nonshrinking_pool(self):
        self.assertEqual(set(self.data['modes']), {'full', 'fast'})
        for mode, d in self.data['modes'].items():
            self.assertEqual(d['counts']['walks'], 63)
            self.assertGreaterEqual(d['counts']['higher'], d['counts']['fallback'])
            old = d['scores']['baseline']
            self.assertEqual(old, self.prior['modes'][mode]['scores']['baseline'])
            self.assertEqual(old['pass5'], 650)
            for key, n in [('all', 691), ('neither', 21)]:
                a = d[key]
                self.assertEqual(a['marks'], n)
                self.assertEqual(a['union'], a['pool'] + a['extra_only'])
                self.assertGreaterEqual(a['union'], a['pool'])
            for name in ('fallback', 'higher'):
                ref = d['scores'][name]
                self.assertEqual(ref['floor_count'], old['floor_count'])
                for radius in ('3', '5'):
                    cohort = ref['vs_baseline'][radius + 'm']
                    self.assertEqual(ref['pass' + radius], d['all'][name + '_' + radius])
                    self.assertEqual(ref['pass' + radius],
                                     old['pass' + radius] + cohort['gain'] - cohort['loss'])


if __name__ == '__main__':
    unittest.main()
