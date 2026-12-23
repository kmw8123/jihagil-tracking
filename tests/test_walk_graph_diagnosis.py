"""Aggregate and synthetic checks, with no private file access."""
from collections import Counter, defaultdict
import copy
import unittest

import numpy as np
from walk_graph import diagnose as d


def outcomes():
    floor = [0, 0, 1, 1, 1, 1, 1]
    def score(*errors):
        return np.c_[np.r_[np.inf, errors], floor, np.zeros(len(floor))]
    return dict(prior=score(1, 6, 1, 7, 1, 1),
                support=score(1, 1, 7, 1, 1, 1),
                raw_graph=score(1, 1, 8, 6, 5, 2),
                graph=score(1, 7, 6, 2, 7, 1)), np.array([1, 1, 0, 1, 1, 1, 1], bool)


class Diagnosis(unittest.TestCase):
    def test_coverage_uses_exact_floor_and_inclusive_radius(self):
        cells = np.array([[-1., 0., 0.], [1., 20., 20.]])
        level = np.array([-1, -1, 1, 0])
        pos = np.array([[3., 4.], [3., 4.001], [0., 0.], [0., 0.]])
        np.testing.assert_array_equal(d.nearby(cells, level, pos), [True, False, False, False])
        pos[0, 0] = np.nan
        with self.assertRaises(ValueError):
            d.nearby(cells, level, pos)

    def test_failures_are_disjoint_and_hit_outside_cells_is_counted(self):
        scores, covered = outcomes()
        result = defaultdict(lambda: defaultdict(Counter))
        d.tally(scores, covered, {'all': np.ones(7, bool)}, result)
        rows = result['all']
        self.assertEqual([rows[k]['graph_failure'] for k in d.REASONS], [1, 1, 1, 1, 1])
        self.assertEqual(rows['no_cell']['raw_graph'], 1)
        self.assertEqual(rows['raw_miss']['graph'], 1)
        self.assertEqual(rows['all']['prior_gain'], 1)
        self.assertEqual(rows['all']['prior_loss'], 2)
        self.assertEqual(rows['all']['graph'], 2)

    def test_different_floor_or_missing_mask_is_not_paired(self):
        for j, k, value in [(0, 0, 1.), (1, 1, 1.)]:
            scores, covered = outcomes()
            scores['support'][j, k] = value
            with self.assertRaises(ValueError):
                d.classify(scores, covered)

    def test_aggregate_matches_frozen_results_in_all_groups(self):
        report = d.read('diagnosis')
        self.assertEqual(report['source'], d.version())
        self.assertEqual(set(report['modes']), set(d.MODES))
        for mode, data in report['modes'].items():
            ref = d.read('results-'+mode)
            d.validate(data, ref, mode)
            wrong = copy.deepcopy(data)
            wrong['groups']['all']['raw_hit']['graph_failure'] += 1
            with self.assertRaises(ValueError):
                d.validate(wrong, ref, mode)


if __name__ == '__main__':
    unittest.main()
