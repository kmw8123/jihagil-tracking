"""Synthetic endpoint tests. No recorded walks or held-out files required."""
import unittest
import numpy as np
from route_transfer.coverage import Coverage, GROUPS, classify


ORIGIN = np.array([60., 10.])


def marks(*points):
    # Tuples are (east, floor), scalars use floor 0.
    rows = []
    for i, point in enumerate(points):
        east, floor = point if isinstance(point, tuple) else (point, 0)
        rows.append((i, ORIGIN[0], ORIGIN[1] + east / 55660., floor))
    return np.array(rows)


def train(*walks):
    return [{'mark': marks(*walk)} for walk in walks]


class RouteCoverage(unittest.TestCase):
    def names(self, masks):
        self.assertEqual(set(masks), set(GROUPS))
        for vector in masks.values():
            self.assertEqual(vector.ndim, 1)
            self.assertEqual(vector.dtype, np.bool_)
        mask = np.stack([masks[group] for group in GROUPS])
        np.testing.assert_array_equal(mask.sum(axis=0), np.ones(mask.shape[1]))
        return [GROUPS[i] for i in mask.argmax(axis=0)]

    def test_partition_and_reverse(self):
        rows = train([0, 10, 20, 30], [40, 30], [40, 50], [60, 70], [(70, 1)])
        y = marks(0, 10, 30, 50, 70, (70, 1), (80, 2))
        expected = ['adjacent', 'skipped', 'linked', 'disconnected', 'vertical', 'unseen']
        self.assertEqual(self.names(classify(rows, y, ORIGIN)), expected)
        index = Coverage(reversed(rows), ORIGIN)
        self.assertEqual(self.names(index.classify(y[::-1])), expected[::-1])

    def test_known_priority_and_no_cross_level_bridge(self):
        rows = train([0, 10, 20, (20, 1), (30, 1), 30], [20, 0])
        labels = self.names(classify(rows, marks(0, 20, (20, 1), 30, 20), ORIGIN))
        self.assertEqual(labels, ['adjacent', 'adjacent', 'vertical', 'disconnected'])

    def test_no_evaluation_updates_or_nearby_joins(self):
        index = Coverage(train([0, 10], [10.02, 30]), ORIGIN)
        for y in (marks(0, 30), marks(30, 0)):
            self.assertEqual(self.names(index.classify(y)), ['disconnected'])
        for _ in range(2):
            self.assertEqual(self.names(index.classify(marks(0, 25))), ['unseen'])
        y = marks(10, 0)
        y[1, 2] += 1.e-8
        self.assertEqual(self.names(index.classify(y)), ['adjacent'])

    def test_hop_distance_and_detour_limits(self):
        cases = [([0, 15, 30, 45, 60], 'skipped'),   # Four edges at 60° latitude.
                 ([0, 10, 20, 30, 40, 50], 'disconnected'),
                 ([0, 50, 90], 'disconnected'),
                 ([0, 20, 5], 'disconnected')]
        for path, expected in cases:
            with self.subTest(path=path):
                y = marks(path[0], path[-1])
                split = train(*zip(path, path[1:]))
                self.assertEqual(self.names(classify(train(path), y, ORIGIN)), [expected])
                linked = 'linked' if expected == 'skipped' else expected
                self.assertEqual(self.names(classify(split, y, ORIGIN)), [linked])

    def test_shorter_path_replaces_oversized_detour(self):
        index = Coverage(train([0, 60], [60, 30], [0, 20], [30, 20]), ORIGIN)
        self.assertEqual(self.names(index.classify(marks(0, 30))), ['linked'])

    def test_repeats_do_not_imply_skipped_stops(self):
        index = Coverage(train([0, 10, 10, 20]), ORIGIN)
        self.assertEqual(self.names(index.classify(marks(0, 20))), ['linked'])
        self.assertEqual(self.names(index.classify(marks(0, 0))), ['disconnected'])
        self.assertEqual(self.names(index.classify(marks(10, 10))), ['adjacent'])

    def test_empty_reference_and_unknown_start(self):
        self.assertEqual(self.names(classify([], marks(0, 10), ORIGIN)), ['unseen'])
        self.assertEqual(self.names(classify([], marks(0), ORIGIN)), [])
        self.assertEqual(self.names(classify(train([0]), marks(3, 0), ORIGIN)), ['unseen'])

    def test_invalid_position_or_origin(self):
        with self.assertRaises(ValueError):
            Coverage([], [0.])
        with self.assertRaises(ValueError):
            Coverage(train([0, np.nan]), ORIGIN)
        with self.assertRaises(ValueError):
            Coverage([], ORIGIN).classify(np.zeros((2, 3)))
