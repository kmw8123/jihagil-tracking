import unittest
import numpy as np
from checks.test_tracking import synthetic
from tracking.motion import encode
from .track import channels,locate
from .radio import correct

def simulate(sec,with_pressure=True):
    g=dict(origin=np.array([0.,0.]),levels=np.array([0.,1.]),height=4.,
           xyz=np.array([[i,0,0] for i in range(-30,31)]))
    raw=synthetic(sec)
    if not with_pressure:raw['PRES']=np.empty((0,2))
    t=raw["ACCE"][:,0]
    a=np.c_[t,t*0,t*0,-.70*np.ones(len(t))]
    o=encode(raw,0)
    d=channels(raw,o,np.zeros(4),g,a)
    r=locate(d,g,count=128)
    m=d['t']
    radio=np.c_[m,m*0,m*0,m*0+.9]
    return correct(d,r,radio,with_pressure),d,r

class Test(unittest.TestCase):
    def test_no_leakage(self):
        for pressure in (True,False):
            short,s,r=simulate(6,pressure)
            long,v,p=simulate(11,pressure)
            np.testing.assert_allclose(r,p[:len(r)],atol=1.e-8)
            for k,a in short.items():
                np.testing.assert_allclose(a,long[k][:len(a)],atol=1.e-8)
    def test_rf_loss(self):
        results,data,p=simulate(6)
        radio=np.full((len(p),4),np.nan)
        radio[:,3]=0
        out=correct(data,p,radio,True)
        for key in ('transport','blend'):
            np.testing.assert_array_equal(out[key],p)
        self.assertTrue(np.isnan(out['radio_current']).all())
    def test_no_false_vertical_switch(self):
        _,d,p=simulate(6)
        radio=np.full((len(p),4),1.)
        for key,est in correct(d,p,radio,True).items():
            if key!='radio_current':np.testing.assert_array_equal(est[:,2],p[:,2])

class Posterior(unittest.TestCase):
    def test_future_radio_hidden(self):
        from .posterior import decode
        rng=np.random.default_rng(43)
        xyz=np.array([[0,0,0],[1,0,0],[15,1,1],[35,2,1]],float)
        signal=rng.normal(size=(105,4))
        def run(k):
            t=np.arange(k)
            return decode(signal[:k],xyz,t%5!=0,True,t//60,t*.65,np.ones(k),np.ones(k))
        a=run(63);b=run(105)
        for name,p in a.items():
            np.testing.assert_allclose(p,b[name][:len(p)],equal_nan=True,atol=1.e-9)
            self.assertTrue(np.isnan(p[::5]).all())
    def test_summary_consistency(self):
        import json
        from pathlib import Path
        parent=Path(__file__).parent
        result=json.loads((parent/'radio_development.json').read_text())
        baseline=json.loads((parent/'development.json').read_text())
        self.assertEqual(baseline['results']['all']['inertial']['references'],514)
        for k,m in result['all'].items():
            self.assertEqual(m['references'],431)
            self.assertEqual(sum(r[k]['joint'] for r in result['venues'].values()),m['joint'])
        self.assertEqual(baseline['radio_subset']['inertial']['references'],431)

if __name__=='__main__':unittest.main()
