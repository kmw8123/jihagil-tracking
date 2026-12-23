"""Synthetic EN geometry and aggregate-only checks. No local map or trajectories needed."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from station_passages import Passage, PassageMap
from station_passages.assets import _validate
from station_passages.check import HERE, NAMES, hashes


def line(a, b, *points, level=0, **kw):
    return Passage(a, b, level, level, [(*p, 0.) for p in points], **kw)


class Passages(unittest.TestCase):
    def test_partial_arc_and_bend(self):
        graph = PassageMap([line(1, 2, (0, 0), (0, 4), (5, 4))])
        self.assertEqual(graph.check([0, 1, 0], [0, 3, 0], 2).distance_m, 2.)
        out = graph.check([0, 1, 0], [4, 4, 0], 5)
        self.assertEqual((out.possible, out.distance_m), (False, 7.))
        self.assertTrue(graph.check([4, 4, 0], [0, 1, 0], 7).possible)

    def test_parallel_same_corridor_only_via_declared_turn(self):
        lines = [line(1, 2, (0, 0), (6, 0)), line(3, 4, (6, .4), (0, .4))]
        a, b = (1, 0, 0), (1, .4, 0)
        self.assertIsNone(PassageMap(lines).check(a, b, 100).possible)
        graph = PassageMap(lines+[line(2, 3, (6, 0), (6, .4))])
        self.assertFalse(graph.check(a, b, 1).possible)
        self.assertAlmostEqual(graph.check(a, b, 10.4).distance_m, 10.4)
        self.assertEqual(graph.check([1, .2, 0], b, 20, tolerance_m=.3).reason, 'ambiguous')

    def test_projected_crossing_and_repeated_coordinate_not_an_edge(self):
        graph = PassageMap([line(1, 2, (-3, 0), (3, 0)), line(3, 4, (0, -3), (0, 3)),
                            line(5, 6, (3, 0), (4, 0))])
        for end in ((4, 0, 0), (0, 2, 0)):
            self.assertEqual(graph.check((-2, 0, 0), end, 100).reason, 'unlinked')
        self.assertEqual(graph.check((-2, 0, 0), (0, 0, 0), 5).reason, 'ambiguous')

    def test_required_gate_and_registered_via(self):
        graph = PassageMap([line(1, 2, (0, 0), (2, 0), (2, 4), via_ids=(3,)),
                            line(3, 4, (2, 0), (3, 0), kind='gate'),
                            line(4, 5, (3, 0), (4, 0))])
        out = graph.check((2, 2, 0), (4, 0, 0), 4)
        self.assertEqual((out.possible, out.distance_m, out.gates), (True, 4., 1))
        self.assertEqual(graph.check((2.5, 0, 0), (2.5, 0, 0), 0).gates, 0)

    def test_vertical_lift_cost_and_unauthorized_level(self):
        lines = [line(1, 2, (0, 0), (3, 0)), Passage(3, 4, -2, -2, [(3, 0, -7), (0, 0, -7)])]
        a, b = (0, 0, 0), (0, 0, -2)
        self.assertIsNone(PassageMap(lines).check(a, b, 20).possible)
        graph = PassageMap(lines+[Passage(2, 3, 0, -2, [(3, 0, 0), (3, 0, -7)], 'elevator')])
        self.assertFalse(graph.check(a, b, 12.999).possible)
        self.assertEqual(graph.check(a, b, 13).transitions, 1)
        self.assertEqual(graph.check(a, (3, 0, -1), 50).reason, 'unmapped_level')

    def test_directed_connector_cost_no_midair_transfer(self):
        graph = PassageMap([Passage(1, 2, 0, -1, [(0, 0, 0), (3, 0, -4), (3, 2, -4)],
                                    'escalator', False)])
        self.assertEqual(graph.check([0, 0, 0], [3, 2, -1], 7).distance_m, 7.)
        self.assertEqual(graph.check([3, 2, -1], [0, 0, 0], 30).reason, 'unlinked')
        self.assertEqual(graph.check([0, 0, 0], [3, 0, -1], 20).reason, 'off_network')

    def test_no_same_floor_shortcut_or_reverse_directed_walk(self):
        graph = PassageMap([Passage(1, 2, 0, -1, [(0, 0, 0), (0, 0, -2)], 'stairs'),
                            Passage(2, 3, -1, 0, [(0, 0, -2), (3, 0, 0)], 'stairs'),
                            line(1, 3, (0, 0), (3, 0), both=False)])
        self.assertEqual(graph.check((2, 0, 0), (1, 0, 0), 20).reason, 'unlinked')
        self.assertTrue(graph.check((1, 0, 0), (2, 0, 0), 1).possible)

    def test_uncertainty_does_not_rewrite_input_or_hide_residual(self):
        graph = PassageMap([line(1, 2, (0, 0), (5, 0))])
        a = [1, .1, 0]
        b = [3, .2, 0]
        self.assertEqual(graph.check(a, b, 10).reason, 'off_network')
        out = graph.check(a, b, 2.2, tolerance_m=.25)
        self.assertFalse(out.possible)
        self.assertAlmostEqual(out.distance_m, 2.3)
        self.assertEqual(a, [1, .1, 0])
        self.assertEqual(b, [3, .2, 0])

    def test_invalid_graph_or_fix(self):
        for edge in [Passage(1, 2, 0, 1, [(0, 0, 0), (3, 4, 5)]),
                     line(1, 2, (0, 0), (0, 0)), line(1, 2, (0, 0), (3, 0), kind='join')]:
            with self.assertRaises(ValueError):
                PassageMap([edge])
        with self.assertRaises(ValueError):
            PassageMap([line(1, 2, (0, 0), (1, 0)), line(2, 3, (2, 0), (3, 0))])
        graph = PassageMap([line(1, 2, (0, 0), (3, 0))])
        for invalid in [None, [0, 0, .5], [0, float('nan'), 0], [0, 0, True]]:
            self.assertEqual(graph.check(invalid, [0, 0, 0], 1).reason, 'invalid_fix')
        for invalid in [-1., float('inf'), True]:
            with self.assertRaises(ValueError):
                graph.check([0, 0, 0], [1, 0, 0], invalid)

    def test_registered_landing_offset_is_not_a_free_link(self):
        graph = PassageMap([line(1, 2, (0, 0), (2, 0)),
                            Passage(3, 2, 0, 0, [(2, 0, .04), (2, 0, 0)], 'join'),
                            Passage(3, 4, 0, 1, [(2, 0, .04), (2, 0, 4)], 'elevator')])
        out = graph.check([1, 0, 0], [2, 0, 1], 4.99)
        self.assertFalse(out.possible)
        self.assertAlmostEqual(out.distance_m, 5.)

    def test_one_way_gate_cannot_be_reversed_or_replaced_by_a_gap(self):
        roads = [line(1, 2, (0, 0), (2, 0)), line(3, 4, (3, 0), (5, 0))]
        graph = PassageMap(roads+[line(2, 3, (2, 0), (3, 0), kind='gate', both=False)])
        a, b = [1, 0, 0], [4, 0, 0]
        self.assertEqual(graph.check(a, b, 3).gates, 1)
        self.assertIsNone(graph.check(b, a, 100).possible)
        self.assertIsNone(PassageMap(roads).check(a, b, 100).possible)

    def test_edited_app_source_fails_closed(self):
        root = HERE.resolve()
        with self.assertRaises(ValueError):
            _validate(root, {'pc.mjs': '0'*64})
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('unexpected file read')):
            with self.assertRaises(ValueError):
                _validate(root, {'../forbidden': '0'*64})


class Aggregate(unittest.TestCase):
    def test_three_stations(self):
        report = json.loads((HERE/'report.json').read_text(encoding='utf8'))
        src = report['source']['python']
        self.assertEqual(hashes(HERE, tuple(src)), src)
        self.assertEqual(set(report['sites']), set(NAMES))
        checks = known = 0
        for name, n, gates in zip(NAMES, (69, 118, 173), (36, 5, 7)):
            site = report['sites'][name]
            self.assertEqual(site['nodes'], n)
            self.assertEqual(site['groups']['gate']['both_on_walk'], gates)
            self.assertEqual(site['groups']['gate']['lines'], gates)
            self.assertNotIn('registered', site['wrong_level_zero_budget'])
            checks += sum(site['wrong_level_zero_budget'].values())
            for kind, row in site['groups'].items():
                if kind != 'join':
                    self.assertEqual(row['registered']+row.get('ambiguous', 0), row['lines'])
                    self.assertEqual(row['shorter_budget_blocked'], row['registered'])
                    known += row['registered']
        self.assertEqual((checks, known), (131204, 1735))

    def test_post_replacement_gates_and_counterexamples(self):
        site = json.loads((HERE/'report.json').read_text(encoding='utf8'))['sites']['gangnam']
        pc = site['pc']
        self.assertTrue(all(len(v)==64 for v in pc['files'].values()))
        stats = pc['stats']
        self.assertEqual((stats['entries']['cases'],stats['transfers']['cases']), (96,16))
        self.assertEqual((stats['lanes'],stats['fences'],stats['active_gates']), (36,22,72))
        self.assertEqual(stats['fully_attached_lanes'], 36)
        self.assertEqual(stats['unambiguous_approaches'], 144)
        self.assertEqual(stats['excluded_walk'], 122)
        self.assertEqual(stats['controls'], dict(centre=72,bypass_rejected=144,
                                                reverse_zone_rejected=72))
        gate = site['groups']['gate']
        self.assertEqual(gate['no_bypass_including_other_levels'], 72)
        self.assertEqual((gate['registered'],gate['ambiguous']), (34,2))
        self.assertEqual(gate['gate_removed_unlinked']+gate['gate_removed_ambiguous'], 72)


if __name__ == '__main__':
    unittest.main()
