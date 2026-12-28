import unittest
import numpy as np
from . import bearing
from .test_fit import read

class Bearing(unittest.TestCase):
    def setUp(self):
        self.y=np.array([[0,0,0,0],[2,4/111320,0,0],[4,4/111320,4/111320,0],
                         [6,4/111320,8/111320,-1]])
        self.d=np.array([[1,0,0,0,1]]*4+[[0,1,0,0,1]]*8,float)
    def test_clockwise_and_cover(self):
        ok,r=bearing.evaluate(self.y,self.d,self.d)
        self.assertTrue(ok)
        self.assertEqual(len(r),2)
        self.assertEqual(r[-1][1],(0,0))
        # A missing bearing keeps all later points in the denominator.
        q=self.d.copy()
        q[:4,4]=0
        ok,r=bearing.evaluate(self.y,q,q)
        self.assertFalse(ok)
        scored=bearing.score(r)['all']
        self.assertEqual((scored['n'],scored['unavailable']),(2,2))
    def test_no_correction_from_held_reference(self):
        q=self.d.copy()
        q[4:8,1]*=-1
        _,rows=bearing.evaluate(self.y,self.d,q)
        self.assertEqual(rows[0][2],(8,8))
        self.assertEqual(rows[1][2],(8,0))
        self.assertEqual(bearing.score(rows)['all']['continuous']['lost5'],2)
        p=self.y.copy()
        p[-1,2]+=2/111320
        self.assertEqual(bearing.evaluate(p,self.d,q)[1][0],rows[0])
    def test_aggregate(self):
        q=read('bearing.json')
        self.assertEqual(q['model'],read('fit.json')['model'])
        self.assertEqual(q['source'],read('validation.json')['source'])
        self.assertFalse(q['floorScored'] or q['fieldVerified'])
        s=q['pooled']
        self.assertEqual((s['all']['n'],s['all']['unavailable']),(424,8))
        self.assertEqual(s['all']['n'],sum(d['all']['n'] for d in q['years'].values()))
        for d in s.values():
            for k in ('continuous','interval'):
                self.assertEqual(d['candidate'][k]['hit5']-d['prior'][k]['hit5'],
                                 d[k]['gained5']-d[k]['lost5'])
