import unittest
from unittest.mock import patch
import numpy as np
from walk_graph import pressure,read


class PressureGroups(unittest.TestCase):
    def follow(self,until,first):
        t=np.arange(2*until+1)*.5
        points=np.array([[0.,0.,0.,1.],[1.,0.,0.,2.]])
        shown=np.c_[np.zeros((len(t),2)),np.where(t>=first,2,1)]
        with patch.object(pressure.sw.e.ev,'evaluate',return_value=np.array([[2.,0.,1.]])):
            return pressure.categorize(t,shown,points,None)

    def test_last_eligible_tick(self):
        r=self.follow(13,11)
        self.assertEqual(r['old_seen10'],1)
        self.assertEqual(r['old_up'],1)
        self.assertEqual(r['old_no_switch'],1)
        self.assertEqual(r['old_xy_within5'],1)

    def test_short_is_unknown(self):
        self.assertEqual(self.follow(10,12)['old_short'],1)
        self.assertEqual(self.follow(12,11.5)['old_absent10'],1)

    def test_counts(self):
        x=read('pressure')
        self.assertEqual(x['source'],pressure.version())
        for k in pressure.sw.MODES:
            rows=x['results'][k]
            pressure.validate(k,rows)
            rows['none2022']['old']+=1
            with self.assertRaises(ValueError):
                pressure.validate(k,rows)
