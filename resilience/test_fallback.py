import unittest
from pathlib import Path
import json
import numpy as np
from .fallback import choose
from .fusion import estimate
from multifloor_heading.test_track import simulate

class Test(unittest.TestCase):
    def test_stale_or_unmatched(self):
        a=np.ones((6,3));b=np.zeros_like(a);b[2,1]=np.nan
        t=np.arange(6,dtype=float)
        c,w=choose(a,b,times=t,radio_times=t-[0,.7,0,.2,-.1,np.nan])
        np.testing.assert_array_equal(w,[True,False,False,True,False,False])
        np.testing.assert_equal(c,np.where(w[:,None],b,a))
    def test_no_radio(self):
        _,d,_=simulate(8.)
        g=dict(origin=np.array([0.,0.]),levels=np.array([0.,1.]),height=4.,
                 xyz=np.array([[i,0,0] for i in range(-30,31)]))
        normal,_=estimate(d,g)
        n=len(d['t'])
        survey=dict(quality=np.zeros(n),t=d['t'],points=np.array([[0.,0.,0.],[5.,7.,1.]]),
                    pressure=True,logit=np.zeros((n,2)))
        p,m=estimate(d,g,survey)
        np.testing.assert_equal(normal,p)
        self.assertFalse(m.any())
        survey['quality'][3:7]=1
        p,m=estimate(d,g,survey)
        self.assertEqual(m.sum(),4)
        np.testing.assert_equal(normal[~m],p[~m])
    def test_evidence(self):
        root=Path(__file__).resolve().parents[1]
        years=json.loads((root/'resilience/overlap.json').read_text())
        for year,counts in years.items():
            runs=json.loads((root/'multifloor_heading'/(year+'_regression.json')).read_text())['sessions']
            self.assertEqual(len(runs),len(counts['records']))
            for report,summary in zip(runs,counts['records']):
                if summary['shared']==0:
                    self.assertEqual(report['radio']['no_fix'],report['radio']['references'])
if __name__=='__main__':unittest.main()
