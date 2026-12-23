import unittest
import numpy as np
from walk_graph import switches,read


class SwitchHistory(unittest.TestCase):
    def test_leave_and_return(self):
        y=np.array([[0.,0.,0.,1],[1.5,0.,0.,2],[2.,0.,0.,2],[3.,0.,0.,2]])
        f=np.array([1.,1.,2.,1.,1.,2.,2.,1.])
        s=switches.summarize(np.arange(8)*.5,f,y)
        self.assertEqual(s['new_old'],1)
        self.assertEqual(s['new_reached_then_left'],1)
        self.assertEqual(s['same_persisted'],1)
        self.assertEqual(s['same_correct'],1)
        self.assertEqual(s['changes'],4)
        self.assertEqual(s['tail'],1)

    def test_incorrect_floor_and_missing(self):
        y=np.array([[0,0,0,1],[.5,0,0,1],[1.,0,0,2]])
        t=np.arange(3)*.5
        x=switches.summarize(t,np.array([1.,3.,3.]),y)
        self.assertEqual(x['same_departed'],1)
        self.assertEqual(x['new_different'],1)
        with self.assertRaises(ValueError):
            switches.summarize(t,np.array([1.,np.nan,3.]),y)

    def test_results(self):
        x=read('switches')
        self.assertEqual(x['source'],switches.version())
        for mode in switches.MODES:
            switches.validate(x['results'][mode],mode)
        for case in ('timed','full'):
            self.assertEqual(read('level-'+case)['samples']['transitions'],x['results']['phone']['changes'])
