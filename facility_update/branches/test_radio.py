import unittest,numpy as np
from .run import p,HERE
from .radio_guard import receive

class Radio(unittest.TestCase):
    def test_just_outside(self):
        e=[(0.,1j,1,-56.)]
        self.assertIsNotNone(receive(e,[2.5])[0])
        self.assertEqual(receive(e,[2.51,3.]),[None,None])
        self.assertEqual(receive(e,[3.01]),[None])
        self.assertEqual(receive([],[]),[])

    def test_repeated(self):
        events=[(0,1j,1,-51.),(1.,2j,1,-46.),(1.,5j,1,-62.),(2.,1j,0,-50.)]
        t=np.arange(0.,3.,.5)
        out=receive(events,t)
        self.assertEqual(receive(events[:3],t[:4]),out[:4])
        self.assertIsNone(out[3])
        self.assertIsNone(out[5])
        self.assertRaises(ValueError,receive,list(reversed(events)),t)
        self.assertRaises(ValueError,receive,events,[.2,.1])

    def test_report(self):
        d=p.read(HERE/'age.json')
        for f,v in d['source'].items():self.assertEqual(p.sha(HERE/f),v)
        self.assertTrue(d['post_hoc'])
        self.assertFalse(d['field_verified'])
        g=d['counts']['all']
        self.assertEqual(sum(v['points'] for v in g.values()),607)
        self.assertEqual(sum(v['display'] for v in g.values()),123)
        self.assertEqual((g['fresh']['points'],g['fresh']['hit5'],g['fresh']['useful']),(136,57,10))

    def test_seeds(self):
        d=p.read(HERE/'seeds.json')
        for f,v in d['source'].items():self.assertEqual(p.sha(HERE/f),v)
        self.assertFalse(d['field_verified'])
        self.assertEqual(set(d['scores']),set(map(str,range(9147,9152))))
        self.assertEqual(len(set(d['prediction'].values())),5)
        for seed,g in d['scores'].items():
            for k,v in g['all'].items():
                self.assertEqual(v,sum(g[s][k] for s in p.src.EVAL))
            for v in g.values():
                self.assertEqual(v['gain'],v['current']-v['control'])
                self.assertEqual(v['gain'],v['gained']-v['lost'])
                self.assertLessEqual(v['walks_up']+v['walks_down'],9)
        primary=d['scores']['9147']['all']
        self.assertEqual((primary['control'],primary['current']),(146,150))

if __name__=='__main__':unittest.main()
