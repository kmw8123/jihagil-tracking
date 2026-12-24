import unittest
import numpy as np
from trust_motion import policy,features as ft,fit,replay,verify


class TrustTests(unittest.TestCase):
    def setUp(self):
        i=np.arange(155)
        self.a=np.column_stack([i*.45,np.zeros(len(i)),(i>=121).astype(float)])
        self.raw=self.a.copy()
        self.raw[:,1]+=5.
        self.v=np.full(len(i),.45+0j)
        self.q=np.tile([.80,.2,.01,.5,.55,3.],(len(i),1))

    def test_gate_prefix_and_speed(self):
        m=fit.load()
        args=self.a,self.v,self.raw,self.q
        full=replay.predict(m,*args)
        for n in [1,7,11,45,121,125]:
            early=replay.predict(m,*(v[:n] for v in args))
            for k in policy.ARMS:
                np.testing.assert_array_equal(early[k],full[k][:n])
        for row in full.values():
            self.assertLess(np.max(abs(np.diff(ft.xy(row)))),1.500001)
            np.testing.assert_array_equal(row[:,2],self.a[:,2])
            np.testing.assert_array_equal(row[0],self.a[0])

    def test_no_evidence_no_change(self):
        q=np.zeros_like(self.q)
        b=ft.proposal(self.a,self.v,self.raw,q)
        np.testing.assert_allclose(b,self.a,atol=1.e-9)
        for arm in ('soft','stable'):
            out=policy.apply(self.a,self.raw,np.zeros(len(self.a)),arm)
            np.testing.assert_array_equal(out,self.a)

    def test_hold_and_release(self):
        scores=np.ones(len(self.a))
        scores[50:]=-1.
        out=policy.apply(self.a,self.raw,scores,'stable')
        self.assertAlmostEqual(out[36,1],5.)
        self.assertAlmostEqual(out[91,1],0.)
        self.assertLess(np.max(abs(np.diff(ft.xy(out)))),1.500001)

    def test_missing_unchanged(self):
        self.a[22:31]=np.nan
        out=replay.predict(fit.load(),self.a,self.v,self.raw,self.q)
        for r in out.values():
            np.testing.assert_array_equal(np.isfinite(r),np.isfinite(self.a))

    def test_foreign_floor_query(self):
        self.raw[:,2]+=1.
        b=ft.proposal(self.a,self.v,self.raw,self.q)
        np.testing.assert_array_equal(self.a,b)
        with self.assertRaises(ValueError):
            ft.features(self.a,self.raw,self.v,self.raw,self.q)

    def test_frame_invariance(self):
        b=ft.proposal(self.a,self.v,self.raw,self.q)
        x=ft.features(self.a,b,self.v,self.raw,self.q)
        def rotate(a):
            return np.column_stack([100.-a[:,1],a[:,0]+10.,a[:,2]])
        y=ft.features(rotate(self.a),rotate(b),self.v*1j,rotate(self.raw),self.q)
        np.testing.assert_allclose(x,y,rtol=1.e-5,atol=1.e-6)

    def test_label_cost(self):
        v=fit.utility(np.array([0.,3.,3.01,5.,5.01,80.]))
        self.assertAlmostEqual(v[0],1.)
        self.assertGreater(v[1]-v[2],.24)
        self.assertGreater(v[3]-v[4],.64)

    def test_aggregate(self):
        verify.verify()
