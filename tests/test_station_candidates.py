"""Synthetic graph regressions and reproducible aggregate checks only."""
import json
import unittest
from math import dist

from station_candidates import audit
from station_candidates.local import Local
from station_passages.graph import Passage


def span(a,b,x,y,kind='walk',level=0,end=None):
    return Passage(a,b,level,level if end is None else end,[x,y],kind)


def graph(lines):
    return Local(lines,[[True,True] for p in lines if p.kind=='walk'])


class CandidateTests(unittest.TestCase):
    def test_verified_direction_only_and_malformed_masks(self):
        line = span('a','b',(0,0,0),(5,0,0))
        for mask,sign in [([True,False],1),([False,True],-1)]:
            m = Local([line],[mask])
            p = (2,0,0)
            self.assertEqual(m.propose(p,(sign,0),1).choices[0].end,(2+sign,0,0))
            self.assertFalse(m.propose(p,(-sign,0),1).choices)
        for masks in ([],[[0,1]],[[True,True],[True,False]]):
            with self.assertRaises(ValueError):
                Local([line],masks)

    def test_intersection_is_not_a_junction_and_parallel_path_never_selected(self):
        m = graph([span('a','b',(0,0,0),(6,0,0)),span('c','d',(3,-1,0),(3,1,0)),
                   span('x','y',(0,.2,0),(6,.2,0)),span('p','q',(0,0,4),(6,0,4),level=1)])
        self.assertEqual(m.propose((3,0,0),(1,0),1).status,'ambiguous')
        self.assertEqual(m.propose((2,.1,0),(1,0),1).status,'unsupported')
        options = m.propose((2,0,0),(2,.2),3).choices
        self.assertEqual([x.end for x in options],[(4,0,0)])

    def test_gate_and_lift_are_terminals(self):
        for kind in ('gate','stairs','elevator','escalator','grade'):
            level = 0 if kind=='gate' else -1
            m = graph([span('a','b',(0,0,0),(1,0,0)),
                       span('b','c',(1,0,0),(2,0,0),kind,end=level),
                       span('c','d',(2,0,0),(3,0,0),level=level),
                       span('b','e',(1,0,0),(1.6,.1,0))])
            result=m.propose((.5,0,0),(2,0),4)
            self.assertEqual([x.end for x in result.choices],[(1,0,0)])

    def test_cost_not_chord_and_path_retained(self):
        m=graph([span('a','b',(0,0,0),(1,0,0)),span('b','c',(1,0,0),(2,1,.25))])
        r=m.propose((0,0,0),(2,1),2.3,(1,0))
        first=r.choices[0]
        self.assertEqual(len(first.via),3)
        self.assertAlmostEqual(first.length,2.3)
        self.assertLess(dist(first.via[0],first.via[-1]),first.length)
        self.assertNotEqual(first.end,(2,1,0))

    def test_steep_turn_and_lost_heading(self):
        m=graph([span('a','b',(0,0,0),(1,1,0)),span('b','c',(1,1,0),(2,0,0))])
        self.assertEqual(m.propose((0,0,0),(2,0),3,(-1,0)).status,'turn')
        choices=m.propose((0,0,0),(2,0),3).choices
        self.assertEqual(len(choices),1)
        self.assertLess(dist(choices[0].end,(1,1,0)),1e-10)
        for v in [None,(0,0),(float('nan'),0),(1,True)]:
            self.assertFalse(m.propose((0,0,0),v,1).choices)
        for k in [-1,13,float('nan')]:
            with self.assertRaises(ValueError):
                m.propose((0,0,0),(1,0),k)

    def test_real_app_aggregate(self):
        d=json.loads(audit.OUT.read_text('utf8'))
        self.assertEqual(d['source'],audit.version())
        for s,checks,accepted,ambiguous in [('gangnam',1749,1342,407),('ddp',212,212,0)]:
            x=d['sites'][s]
            r=x['tests']
            self.assertEqual(x['plain_walks'],x['one']+x['both']+x['neither'])
            self.assertEqual(r['locations'],checks)
            self.assertEqual(r['proposed'],accepted)
            self.assertEqual(r.get('ambiguous',0),ambiguous)
            self.assertEqual(r['directions'],x['approaches']+2*x['both']+x['one'])
            self.assertEqual(r['reproduced'],r['proposed'])
            self.assertEqual(r['reproduced']+ambiguous,checks)
            self.assertEqual(x['boundaries']['gate_attempts'],2*x['boundaries']['gate_midpoints'])
        for group,n in [('one',492),('neither',1582)]:
            rows=d['gangnam_failed_directions'][group].values()
            self.assertEqual(sum(x['n'] for x in rows),n)
            for row in rows:
                self.assertLessEqual(row['inset'],row['inset_tests'])
                self.assertLessEqual(row['finer'],row['n'])


if __name__=='__main__':
    unittest.main()
