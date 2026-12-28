import unittest
import numpy as np
from .score import count, collect, runs

def frames(signs):
    return [[.5*(i+1),'moving' if s else 'stopped',.5 if s else 0.,0.,True,
              s,[.5*s,0.,0.,0.]] for i,s in enumerate(signs)]


class Diagnostics(unittest.TestCase):
    def test_single_sign_and_repeated(self):
        rows=frames([1,1,0,1,0,-1,-1,1])
        self.assertEqual(runs(rows),[[1,0,3],[-1,5,6],[1,7,7]])
        a=count([(1,0.,rows),(-1,0.,frames([1,0,1]))])
        self.assertEqual(a['summary']['right'],1)
        self.assertEqual(a['summary']['extraReversals'],1)
        self.assertEqual(a['summary']['noPair'],1)
        self.assertEqual(a['ticks']['between']['ticks'],1)
        self.assertEqual(a['ticks']['pulse']['pathM'],4.)
        self.assertEqual(a['ticks']['pulse']['medianMovingMps'],1.)

    def test_exact_boundary(self):
        labels=np.array([[0,0,0,0],[1,1,0,0],[2,1,0,-3],[2.5,2,0,-3.]])
        q=collect(frames([1,-1,-1,1,0]),labels)
        self.assertEqual([len(q[k]) for k in ('net','vertical','flat')],[1,1,2])
        self.assertEqual(count(q['net'])['summary']['wrong'],1)
        self.assertEqual(count(q['vertical'])['summary']['downRight'],1)
        self.assertEqual(count(q['vertical'])['medianMetres'],[0.,1.,1.,1.])

    def test_no_motion_reset(self):
        f=frames([0,0])
        f[0][1]='missing'
        f[0][4]=False
        f[0][6]=None
        a=count([(0,0.,f)])
        self.assertEqual(a['summary']['noPair'],1)
        self.assertEqual(a['ticks']['all']['missing'],1)
        self.assertEqual(a['ticks']['all']['stopped'],1)
        self.assertEqual(a['ticks']['all']['axisValid'],1)
