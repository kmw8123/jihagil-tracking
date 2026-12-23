import unittest
import numpy as np
from pressure_pair import policy,read,verify


class Selection(unittest.TestCase):
    def test_time(self):
        p=np.array([[-1.,1000.],[.01,1010.]])
        self.assertTrue(policy.available(0.,p))
        self.assertFalse(policy.available(0.,p[1:]))
        self.assertFalse(policy.available(-2.,p))
        self.assertFalse(policy.available(8.,p))
        with self.assertRaises(ValueError):
            policy.available(0.,p[::-1])

    def test_invalid_samples(self):
        p=np.array([[0.,np.nan],[.1,0.],[.2,-1.],[4.,1000.]])
        self.assertFalse(policy.available(1.,p))
        self.assertTrue(policy.available(4.,p))
        self.assertFalse(policy.available(10.,np.empty((0,2))))

    def test_baseline_reports(self):
        verify.inputs()
        verify.comparisons()

    def test_reject_inflation(self):
        values=read('results')['groups']['all']
        values['scores']['masked']['pass5']+=1
        with self.assertRaises(ValueError):
            verify.score(values['scores']['masked'],'all')

    def test_reject_unpaired(self):
        d=read('comparison')['groups']['all']
        d['paired']['full']['floor']['loss']+=1
        with self.assertRaises(ValueError):
            verify.pair(d['paired']['full'],d['scores']['masked'],d['scores']['full'])

    def test_reports(self):
        verify.verify()
