"""Causal direction, continuity and boundary checks with synthetic graphs."""
import unittest
from station_candidates.local import Local
from station_passages.graph import Passage
from passage_cursor.motion import Cursor
from passage_cursor import read,HERE,digest


def edge(a,b,x,y,kind='walk',height=0):
    return Passage(a,b,0,-1 if kind=='stairs' else 0,
                   [(*x,height),(*y,height)],kind)


def graph(*lines):
    return Local(lines,[[True,True] for line in lines if line.kind=='walk'])


class History(unittest.TestCase):
    def test_crossing_keeps_identity(self):
        local=graph(edge('a','b',(0,0),(5,0)),edge('c','d',(2,-2),(2,2)))
        m=Cursor(local,(1,0,0))
        self.assertTrue(m.step((1,0),1))
        self.assertEqual(m.point,(2,0,0))
        self.assertTrue(m.step((1,0),1))
        self.assertEqual(m.point,(3,0,0))
        self.assertFalse(m.step((0,1),1))
        self.assertFalse(m.step((1,0),1))
        cold=Cursor(local,(2,0,0))
        self.assertFalse(cold.step((1,0),1))
        self.assertEqual(cold.stop,'ambiguous')
        reset=Cursor(local,(1,0,0),False,True)
        self.assertTrue(reset.step((1,0),1))
        self.assertIsNone(reset.step((1,0),1))

    def test_share_only_until_divergence(self):
        local=graph(edge('a','b',(0,0),(5,0)),edge('c','d',(1,0),(4,0)))
        m=Cursor(local,(2,0,0))
        self.assertTrue(m.step((1,0),1))
        self.assertEqual(len(m.states),2)
        self.assertFalse(m.step((2,0),2))
        self.assertEqual(m.stop,'disagree')
        self.assertFalse(Cursor(local,(2,0,0),True,False).step((1,0),1))

    def test_height_and_one_way(self):
        local=graph(edge(1,2,(0,0),(5,0)),edge(3,4,(0,0),(5,0),height=.01))
        self.assertFalse(Cursor(local,(1,0,0)).step((1,0),1))
        local=Local([edge(1,2,(0,0),(5,0))],[[True,False]])
        self.assertFalse(Cursor(local,(1,0,0)).step((-1,0),1))
        self.assertFalse(Cursor(local,(1,0,-1)).step((1,0),1))
        c=Cursor(local,(1,0,0))
        self.assertAlmostEqual(c.step((2,0),.5).cost,.5)
        with self.assertRaises(ValueError):
            c.step((1,0),13.)

    def test_facility_boundary_survives_next_tick(self):
        for kind in ('gate','stairs'):
            local=graph(edge('a','b',(0,0),(1,0)),edge('b','c',(1,0),(2,0),kind),
                        edge('b','d',(1,0),(4,0)))
            m=Cursor(local,(.5,0,0))
            self.assertTrue(m.step((1,0),1))
            self.assertEqual(m.point,(1,0,0))
            self.assertFalse(m.step((1,0),1))
            self.assertEqual(m.stop,'boundary')

    def test_aggregate(self):
        report=read('replay')
        self.assertEqual(report['unique'],355)
        for k,v in report['source'].items():
            self.assertEqual(digest(HERE/k),v)
        for site,n in [('gangnam',1298),('ddp',190)]:
            item=report['sites'][site]
            self.assertEqual(item['prefix'],n)
            for part,methods in item['groups'].items():
                initial=methods['old']
                for arm,m in methods.items():
                    self.assertEqual(m['scores']['n'],sum(m['terminal'].values()))
                    self.assertEqual(m['retained']+m['lost_complete'],initial['terminal'].get('complete',0))
                    self.assertEqual(m['retained']+m['new_complete'],m['terminal'].get('complete',0))
                    for k in ('3','5'):
                        v=m['scores'][k]
                        self.assertEqual(v['raw'],initial['scores'][k]['mapped'])
                        self.assertEqual(v['mapped'],v['raw']+v['gain']-v['loss'])


if __name__=='__main__':
    unittest.main()
