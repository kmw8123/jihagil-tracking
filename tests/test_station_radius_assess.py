"""Aggregate checks, support classes, and strict denominators."""
import unittest
import numpy as np
from station_radius import assess,verify,read


class Assessment(unittest.TestCase):
    def test_breakdown(self):
        truth=np.array([[0.,0.,0.]]*6)
        original=np.array([[0.,0.,0.]]*6)
        original[2,1]=6.
        changed=np.array([[np.nan]*3,[0.,3.,4.],[0.,3.,0.],[2.,0.,0.],[0.,0.,7.],[0.,0.,0.]])
        options=np.zeros((6,3))
        table=assess.diagnose(truth,original,changed,np.array([0,2,9,10,29,30]),options,
                              np.array([0.,.8,1.,.6,.5,1.]),np.array([0]))
        self.assertEqual(table['all']['after'],dict(missing=1,wrong_zone=1,far=1,hit=3,near=2))
        self.assertEqual([table[k]['n'] for k in ('too_few','few','some','many')],[1,2,2,1])
        self.assertEqual(table['all']['gained'],1)
        self.assertEqual(table['all']['lost'],3)
        verify.validate_table(table,dict(n=6,zone=6,missing=0,**{'3m':5,'5m':5}))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            assess.statuses(np.ones((2,3)),np.zeros((1,3)))
        with self.assertRaises(ValueError):
            assess.statuses(np.ones((2,3)),np.full((2,3),np.inf))

    def test_verified(self):
        verify.verify()

    def test_tamper(self):
        ref=read('../aihub71420/station_metrics')['stations']['gangnam']['studies']['day']['region_experiment']
        t=read('gangnam-comparison')['studies']['day']['table']
        t['all']['after']['missing']+=1
        with self.assertRaises(ValueError):
            verify.validate_table(t,ref['test'])
        d=read('gangnam-day')
        d['choice']='not_a_checkpoint'
        with self.assertRaises(ValueError):
            verify.validate_choice(d,ref)
