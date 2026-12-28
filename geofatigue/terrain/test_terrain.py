import unittest
import numpy as np
from . import fit,fetch
from .. import manifest as m

class Trainer(unittest.TestCase):
    def test_participant_quarantine(self):
        r=m.Entry(m.partition()['test'][0],'stairs',1,42,55,55,())
        for group in ('train','validation','test'):
            with self.assertRaises(ValueError):fetch.allow(r,group)
        with self.assertRaises(ValueError):fit.dataset('test')

    def test_causal_units_and_gaps(self):
        t=np.arange(0,20,.01)
        x=np.stack([1+np.cos(t),np.sin(t)**2,abs(np.cos(2*t))],axis=1)
        p=900+.2*np.cos(t/5)
        u,v=fit.features(t,x,p,15)
        self.assertEqual((u.size,v.size),(39,10))
        x[t>15]=p[t>15]=np.nan
        r,s=fit.features(t,x,100*p,15)
        np.testing.assert_array_equal(u,r)
        np.testing.assert_allclose(v,s,atol=1e-7)
        mask=(t<5)|(t>6)
        self.assertEqual(fit.features(t[mask],x[mask],p[mask],15),(None,None))
        self.assertIsNone(fit.features(t,x,p*0,15)[1])
        self.assertIsNone(fit.features(t,x,np.full_like(t,np.nan),15)[1])

    def test_balance_and_absences(self):
        rows=[('a',0)]*5+[('b',0),('c',1),('c',2)]
        w=fit.balance(rows)
        self.assertAlmostEqual(w[:5].sum(),w[5])
        self.assertAlmostEqual(w[:6].sum(),w[6])
        s=fit.metric(rows,[0]*5+[3,1,2])
        self.assertEqual(s['hits'],7)
        self.assertEqual(s['missing'],1)
        self.assertAlmostEqual(s['balanced'],2.5/3)

    def test_fallback(self):
        class Constant:
            def __init__(self,y):self.y=y
            def predict(self,x):return np.full(len(x),self.y)
        models={'joint':Constant(0),'pressure':Constant(1),'inertial':Constant(2)}
        rows=[('a',0,*x) for x in [([1],[2]),([1],None),(None,[2]),(None,None)]]
        self.assertEqual(fit.predict(rows,models,'joint').tolist(),[0,2,3,3])
        self.assertEqual(fit.predict(rows,models,'pressure').tolist(),[1,3,1,3])
