"""Construct synthetic mark sequences or inspect the published aggregate only."""
import copy
import json
import unittest

import numpy as np
from marker_context import context as c


def walk(number, states, coords=None, site='test', t=None):
    n = len(states)
    coords = coords if coords is not None else [(j, 0, int(j > 0)) for j in range(n+1)]
    change = np.diff([p[2] for p in coords]) != 0
    distances = [dict(hit=5., xy=5.01, level=1.)[s] for s in states]
    correct = [s != 'level' for s in states]
    return c.walk(site, number, coords, np.arange(n+1) if t is None else np.asarray(t),
                  np.c_[distances, correct, change])


class MarkerContext(unittest.TestCase):
    def test_phases_separate_adjacent_and_sandwiched_transitions(self):
        self.assertEqual(c.phases([False, True, True, False, True, False, False]),
                         ['before', 'changed', 'changed', 'between', 'changed', 'following', 'other'])
        self.assertEqual(c.phases([True]), ['changed'])
        self.assertEqual(c.phases([False]), ['other'])

    def test_no_bridging_between_walks_or_launch_as_a_hit(self):
        report = c.diagnose([walk(0, ['hit', 'xy']), walk(1, ['xy', 'hit'])])
        self.assertEqual(report['groups']['multi']['n'], 4)
        self.assertEqual(report['sequence']['cross']['start']['hit'], 1)
        self.assertEqual(report['sequence']['cross']['hit']['end'], 1)
        self.assertEqual(report['sequence']['next_hit']['not_observed'], 1)
        self.assertEqual(report['episodes']['n'], 2)
        self.assertEqual(report['episodes']['recovered'], 1)

    def test_consecutive_misses_share_one_observed_recovery(self):
        rows = walk(0, ['xy', 'level', 'xy', 'hit', 'xy'], t=[0, 1, 7, 40, 49, 60])
        a = c.followup(rows)
        self.assertEqual(a['next_hit'], dict(one=1, two=0, later=1, not_observed=1))
        self.assertEqual(a['lag'], dict(up_to_10s=1, over_10_to_30s=0, over_30s=1))
        self.assertEqual(a['previous']['level'], 1)
        runs = c.episodes([rows])
        self.assertEqual((runs['n'], runs['recovered'], runs['mixed_level']), (2, 1, 1))

    def test_reversed_route_aligns_same_mark_across_distinct_walks(self):
        points = [(0, 0, 0), (1, 1, 0), (2, 2, 1), (3, 3, 1)]
        a = walk(0, ['xy', 'hit', 'hit'], points)
        b = walk(1, ['xy', 'hit', 'hit'], points)
        rev = walk(2, ['hit', 'xy', 'hit'], points[::-1])
        other = walk(0, ['xy', 'hit', 'hit'], points, site='another')
        d = c.directions(a+b+rev+other)
        self.assertEqual(d['same_repeated'], 2)
        self.assertEqual(d['opposite_repeated'], 3)
        self.assertEqual(d['any_repeated'], 3)
        self.assertEqual(d['both_repeated'], 2)
        self.assertEqual(d['no_peer'], 1)
        self.assertEqual(c.concentrate(a+b+rev+other, 'place')['repeated_errors'], 3)

    def test_local_revisit_and_ambiguous_orientation_are_not_new_walks(self):
        points = [(0, 0, 2), (1, 0, 2), (2, 1, 1), (1, 0, 2), (0, 0, 2)]
        a = walk(0, ['xy', 'hit', 'xy', 'hit'], points)
        self.assertEqual(c.directions(a)['ambiguous'], 2)
        self.assertEqual(c.concentrate(a, 'place')['repeated_units'], 0)
        self.assertEqual(c.concentrate(a, 'place')['failed_units'], 1)

    def test_rejects_inconsistent_clock_labels_and_missing_scores(self):
        with self.assertRaises(ValueError):
            walk(0, ['xy', 'hit'], t=[0, 1, 1])
        for bad in ([1., 1., 0.], [np.inf, 0., 1.]):
            with self.assertRaises(ValueError):
                c.walk('test', 0, [(0, 0, 0), (0, 0, 1)], np.arange(2), np.array([bad]))

    def test_published_groups_and_hashes_match(self):
        from marker_context import audit
        report = json.loads(audit.OUTPUT.read_text('utf8'))
        self.assertEqual(report['source'], audit.version())
        ref = audit.read('floors')['groups']
        audit.validate(report, ref)
        wrong = copy.deepcopy(report)
        wrong['phases']['before']['xy'] += 1
        with self.assertRaises(ValueError):
            audit.validate(wrong, ref)


if __name__ == '__main__':
    unittest.main()
