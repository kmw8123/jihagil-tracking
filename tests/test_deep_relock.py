import unittest
import numpy as np
from deep_relock import evaluate,model,verify


class TestRelock(unittest.TestCase):
    def test_audit(self):
        verify.verify()

    def test_gap_floor_and_cap(self):
        b=np.zeros((31,3))
        b[:,0]=np.arange(31)*.3
        b[13]=np.nan
        b[19:,2]=1.
        w=dict(v=np.full(31,.3+0j))
        c=b[::2,0]+30j
        out=model.apply(w,b,c,np.ones(len(c)))
        self.assertGreater(out['sustained'][12,1],0.)
        for x in out.values():
            np.testing.assert_array_equal(x[:,2],b[:,2])
            np.testing.assert_array_equal(x[0],b[0])
            evaluate.ev.motion(b,x)

    def test_causal(self):
        n=122
        w=dict(v=np.full(n,.4+0j),t=np.arange(n)*.5,valid=np.ones(n,bool),mag=np.ones((n,3)),
               source=np.ones(n,int),age=np.zeros(n),time=np.arange(n)*.5,db=np.full(n,-56.),
               kind=np.zeros(n,int))
        b=np.zeros((n,3))
        b[:,0]=np.cumsum(w['v'].real)
        keys=[np.array([1]),np.array([],int)]
        r=model.describe(w,keys)
        r.update(edge=np.arange(n//2),good=np.ones(n//2,bool),z=b[::2,0]+.2j,level=b[::2,2])
        full=model.predict(w,b,(keys,r))
        half=model.predict({k:v[:65] for k,v in w.items()},b[:65],(keys,r))
        for k,x in half.items():
            np.testing.assert_allclose(x,full[k][:65],rtol=0.,atol=1.e-6)
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            model.decode(dict(w,mark=[]),b,(keys,r))

    def test_stale_and_chord(self):
        y=np.array([[0.,0.,0.,0.],[6.,0.,.00015,0.],[14.,0.,.00030,0.]])
        t=np.arange(.5,16.,.5)
        b=np.zeros((len(t),3))
        b[t>=8.,0]=16.
        c,_,_=evaluate.details(t,b,y,np.array([0.,0.]),np.array([.5,13.]))
        self.assertEqual((c['later'],c['neither'],c['stale'],c['repeated']),(1,1,1,1))
        verify.partition(c)
        b[t>=7.,2]=1.
        c,_,_=evaluate.details(t,b,y,np.array([0.,0.]),np.array([]))
        self.assertEqual(c['later'],0)
