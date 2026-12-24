"""Causal, coordinate, availability and degeneracy checks on generated observations."""
from copy import deepcopy
import unittest
import numpy as np
from corridor_posterior import audit,field,fit,infer,verify,read


def query(n=65):
    rng=np.random.default_rng(659)
    v=rng.random(n)*np.exp(1j*rng.normal(0,.08,n))
    base=np.c_[v.cumsum().real,v.cumsum().imag,np.zeros(n)]
    z=v.cumsum()[::2,None]+rng.normal(0,1,((n+1)//2,8))+1j*rng.normal(0,1,((n+1)//2,8))
    return dict(base=base,v=v,z=z,score=rng.uniform(.1,.9,z.shape),reference=base[:,2].copy())


class TestGrid(unittest.TestCase):
    def test_reports(self):
        self.assertTrue(verify.verify())

    def test_coverage_classes(self):
        a=query(42)
        a['score'][:]=0.
        a['z'][:]=30j
        a['v'][:]=0j
        a['t']=np.arange(42)*.5
        def case():
            good,start=audit.ranges(a)
            return audit.coverage(a,good,start,np.cumsum(a['v']),40,0j)
        self.assertEqual(case()['unavailable'],1)
        for j,k,tag in ((4,0,'older'),(16,0,'recent'),(20,1,'other'),(20,0,'best')):
            a['score'][j,0]=.99
            a['score'][j,k]=.95
            a['z'][j,k]=2j
            self.assertEqual(case()[tag],1)
        a['reference'][40]=-2
        self.assertEqual(case()['no_input'],1)

    def test_velocity_and_frame(self):
        d=query()
        t=np.arange(len(d['v']))
        x,z,ok=field.features(d,t)
        # A rigid rotation and translation leaves the learned features invariant.
        q=deepcopy(d)
        q['v']*=1j
        q['z']=1j*q['z']+7-2j
        q['base'][:,:2]=np.c_[7-d['base'][:,1],-2+d['base'][:,0]]
        q['reference']+=10
        q['base'][:,2]+=10
        other,pts,available=field.features(q,t)
        np.testing.assert_array_equal(ok,available)
        np.testing.assert_allclose(other,x,atol=1.e-5)
        np.testing.assert_allclose(pts,1j*z+7-2j,atol=1.e-8)

    def test_scores_do_not_use_future(self):
        d=query()
        model=read('weights')['model']
        full=infer.predict(d,model)
        for n in (1,2,21,38,59):
            out=infer.predict(field.stream(d,n),model)
            for key in out:
                np.testing.assert_array_equal(out[key],full[key][:n])

    def test_reset_across_floor_and_bad_velocity(self):
        d=query()
        d['base'][22:,2]=d['reference'][22:]=1
        d['v'][41]=np.nan
        x,z,ok=field.features(d,[22,41,42])
        self.assertFalse(ok[1].any())
        self.assertFalse(ok[:,5:8].any())
        q=deepcopy(d)
        q['z'][:11]+=500j
        u,p,m=field.features(q,[22])
        np.testing.assert_allclose(x[0],u[0])
        np.testing.assert_allclose(z[0],p[0])
        self.assertTrue(m[0,0])

    def test_absence_and_leak_barrier(self):
        d=query()
        for bad in ('mark','origin','truth','target'):
            with self.assertRaises(ValueError):
                field.features(d|{bad:[]},[3])
        d['z'][:]=np.nan
        d['score'][:]=0
        d['base'][19:21]=np.nan
        d['base'][25:,2]=d['reference'][25:]=1
        out=infer.predict(d,read('weights')['model'])
        for a in out.values():
            np.testing.assert_allclose(a,d['base'],atol=1.e-8,equal_nan=True)

    def test_direct_shift_and_gate(self):
        d=query(17)
        d['base'][:]=0.
        d['v'][:]=0j
        n=len(d['score'])
        p=(np.full(n,20j),np.full(n,.9),np.full(n,.42))
        for name,start in (('direct',1),('gentle',2),('persistent',4)):
            b=infer.adjust(d,p,name)
            self.assertEqual(np.count_nonzero(b[:start]),0)
            self.assertGreater(b[start,1],0)
            self.assertLessEqual(abs(np.diff(b[:,1])).max(),1.500001)
        with self.assertRaises(ValueError):
            infer.adjust(d,p,'invalid')

    def test_targets(self):
        d=fit.utility(np.array([0,3.,3.1,5.,5.01,40.]))
        self.assertAlmostEqual(d[0],1.)
        self.assertGreater(d[1]-d[2],.24)
        self.assertGreater(d[3]-d[4],.59)
        self.assertTrue((np.diff(d)<0).all())
