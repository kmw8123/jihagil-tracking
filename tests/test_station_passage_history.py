"""Causal geometry tests with synthetic lines only, plus anonymized map counts."""
import json
import unittest

from station_passages import Passage, PassageMap
from station_passages.check import HERE, hashes
from station_passages.history import PassageHistory


def line(a, b, *points, **kw):
    return Passage(a, b, 0, 0, [(*p, 0.) for p in points], **kw)


def simple(*extras, both=True):
    return PassageMap([line(1,2,(0,0),(2,0)),line(2,3,(2,0),(4,0),kind='gate',both=both),
                       line(3,4,(4,0),(7,0)),*extras])


def replay(graph, points, budget=.55):
    h = PassageHistory(graph)
    return [h.tick(None if x is None else (x,0,0),budget) for x in points]


class HistoryTests(unittest.TestCase):
    def test_ambiguous_landing_pruned_by_incoming_path(self):
        graph = simple(line(5,6,(2,-2),(2,2)),line(7,8,(4,-1),(4,1)))
        self.assertEqual(graph.check([2,0,0],[4,0,0],2).reason,'ambiguous')
        result = replay(graph,[1.5,2,2.5,3,3.5,4,4.5])
        self.assertEqual(result[1].locations,1)
        self.assertEqual(result[-2].status,'crossed')
        self.assertEqual(result[-1].status,'crossed')
        self.assertNotIn('crossed',[x.status for x in result[:-2]])

    def test_skip_mouth_and_unobserved_middle_if_full_connection(self):
        self.assertEqual(replay(simple(),[1.8,4.2],2.5)[-1].status,'crossed')
        self.assertEqual(replay(simple(),[1.8,4.2],2.3)[-1].status,'unknown')

    def test_no_completion_from_inside_reverse_or_interrupted_track(self):
        for points in ([3,3.5,4,4.5],[2,2.5,3,2.5,2,1.5],
                       [2,2.5,3,None,3.5,4,4.5],[2,2.5,3,999,3.5,4]):
            self.assertNotIn('crossed',[x.status for x in replay(simple(),points)])
        self.assertEqual(replay(simple(both=False),[4,3.5])[-1].reason,'disconnected_or_short')

    def test_tied_corridors_are_not_disambiguated_without_evidence(self):
        graph = simple(line(5,6,(2,0),(4,0),kind='gate'))
        result = replay(graph,[2,2.5,3,3.5,4])
        self.assertEqual(result[-1].hypotheses,2)
        self.assertEqual(result[-1].status,'unknown')

    def test_longer_bypass_or_multiple_crossings_still_count(self):
        graph = simple(line(2,3,(2,0),(3,.1),(4,0)))
        self.assertEqual(replay(graph,[2,4],2.005)[-1].status,'crossed')
        self.assertEqual(replay(graph,[2,4],2.02)[-1].status,'unknown')
        self.assertEqual(replay(simple(),[2,4],6.)[-1].status,'unknown')
        self.assertEqual(replay(simple(),[2,4,2],2.)[-1].reason,'multiple_crossings')

    def test_parallel_line_no_jump_at_nearby_fix(self):
        graph = simple(line(7,8,(0,.1),(7,.1)))
        h=PassageHistory(graph)
        h.tick([2,0,0],.5)
        self.assertEqual(h.tick([2.1,.1,0],.5).reason,'disconnected_or_short')
        self.assertEqual(h.tick([2.2,.1,0],.5).reason,'start')
        broad=PassageHistory(graph,tolerance_m=.12)
        broad.tick([.5,.01,0],1.)
        self.assertEqual(broad.tick([1,.02,0],1.).status,'unknown')

    def test_no_level_change_without_connector(self):
        graph=simple(Passage(10,11,-1,-1,[(0,0,-4),(7,0,-4)]))
        h=PassageHistory(graph)
        h.tick([2,0,0],0.)
        self.assertEqual(h.tick([2,0,-1],20.).status,'unknown')

    def test_prefix_independent_of_future_input(self):
        graph=simple()
        first=[1.6,2.1,2.6,3.1]
        self.assertEqual(replay(graph,first+[3.6,4.1])[:4],replay(graph,first+[2.6,2.1])[:4])
        h=PassageHistory(graph)
        for bad in [-1,True,float('nan')]:
            with self.assertRaises(ValueError):
                h.tick([2,0,0],bad)


class HistoryReportTests(unittest.TestCase):
    def test_all_directions_and_counterfactuals(self):
        report=json.loads((HERE/'history.json').read_text(encoding='utf8'))
        self.assertEqual(report['source'],hashes(HERE,tuple(report['source'])))
        self.assertEqual(report['lanes'],36)
        for profile in ('mouths','regular'):
            row=report['simulation'][profile]
            self.assertEqual(row['all']['cases'],72)
            self.assertEqual(row['previously_ambiguous']['cases'],4)
            self.assertEqual(row['previously_unique']['cases'],68)
            for key,value in row['all'].items():
                self.assertEqual(value,row['previously_ambiguous'][key]+row['previously_unique'][key])
            for key in ('wrong_confirmation','other_gate_hypothesis',
                        'deleted_gate_crossed','deleted_graph_continuous'):
                self.assertEqual(row['all'][key],0)


if __name__=='__main__':
    unittest.main()
