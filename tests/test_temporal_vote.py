import unittest
import numpy as np
from temporal_vote import network as net,frames,controller as ctl,fit,verify


class TemporalTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(97)
        n=82
        i=np.arange(n)
        b=np.column_stack([i*.5,i*.05,np.zeros(n)])
        v=np.full(n,.5+.05j)
        z=frames.field.coords(b)[::2,None]+np.arange(8)[None,:]*1j
        q=self.rng.uniform(.04,.95,z.shape)
        self.d=dict(base=b,v=v,reference=b[:,2].copy(),z=z,score=q)

    def test_gradient(self):
        x=self.rng.normal(size=(5,16,28))
        y=self.rng.normal(size=(5,3))
        wt=self.rng.random((5,3))
        params=[(a.astype(float),b.astype(float)) for a,b in net.init('time',self.rng)]
        _,layers=net.forward(x,params)
        gradients=net.gradient(params,layers,y,wt)
        def loss():
            r=net.forward(x,params)[0]-y
            return .5*(r*r*wt).sum()
        for layer,g in zip(params,gradients,strict=True):
            for p,d in zip(layer,g,strict=True):
                original=p.flat[0]
                p.flat[0]=original+1.e-5
                plus=loss()
                p.flat[0]=original-1.e-5
                minus=loss()
                p.flat[0]=original
                self.assertAlmostEqual((plus-minus)/2.e-5,d.flat[0],places=6)

    def test_history(self):
        x=self.rng.normal(size=(6,16,28)).astype('f4')
        z=x.copy()
        z[:,1:]=0.
        for k in net.SPECS:
            model=net.init(k,self.rng)
            same=np.allclose(net.predict(k,model,x),net.predict(k,model,z))
            self.assertEqual(same,k=='now')

    def test_prefix(self):
        self.d['base'][38:46]=np.nan
        self.d['v'][55]=np.nan
        self.d['reference'][65:]=1.
        models=fit.load()
        views=ctl.replay(self.d,models)
        for n in (1,2,8,28,39,44,55,68):
            half=ctl.replay(frames.field.stream(self.d,n),models)
            for k,r in views.items():
                np.testing.assert_allclose(r[:n],half[k],rtol=0.,atol=1.e-7,equal_nan=True)
                np.testing.assert_array_equal(r[:,2],self.d['base'][:,2])
                np.testing.assert_array_equal(np.isfinite(r),np.isfinite(self.d['base']))

    def test_reset(self):
        self.d['base'][30:,2]=1.
        self.d['reference'][30:]=1.
        ticks=np.array([30,31,32,39,48])
        x,z,ok=next(frames.batches(self.d,ticks))
        self.assertEqual(np.count_nonzero(x[0,:,1:]),0)
        self.d['z'][:15]+=15.+23j
        self.d['score'][:15]=1.
        y,t,active=next(frames.batches(self.d,ticks))
        np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(z[ok],t[ok])
        np.testing.assert_array_equal(active,ok)

    def test_horizontal_frame(self):
        ix=np.arange(0,80)
        def create():
            return np.concatenate([x for x,_,_ in frames.batches(self.d,ix)])
        old=create()
        a=self.d['base']
        self.d['base']=np.column_stack((-a[:,1]+7.,a[:,0]+16.,a[:,2]))
        self.d['z']=self.d['z']*1j+(7.+16j)
        self.d['v']*=1j
        np.testing.assert_allclose(old,create(),atol=1.e-6,rtol=0.)

    def test_no_candidates(self):
        self.d['score'][:]=np.nan
        views=ctl.replay(self.d,fit.load())
        for r in views.values():
            np.testing.assert_array_equal(r,self.d['base'])

    def test_no_foreign_labels(self):
        self.d['mark']=np.zeros((1,4))
        with self.assertRaises(ValueError):
            next(frames.batches(self.d,np.arange(10)))

    def test_thresholds_and_speed(self):
        b=self.d['base']
        z=frames.field.coords(b)[::2]+12j
        q=np.full(len(z),.25)
        p=ctl.apply(self.d,(z,q))
        self.assertGreater(p[31,1],b[31,1]+7.)
        np.testing.assert_array_equal(p[0],b[0])
        self.assertLessEqual(abs(np.diff(frames.field.coords(p))).max(),1.500001)
        np.testing.assert_array_equal(ctl.apply(self.d,(z,q),True),b)

    def test_portable(self):
        for k,m in fit.load().items():
            raw=net.pack(m)
            verify.layers(k,raw)
            raw[0][1][3]=float('nan')
            with self.assertRaises(ValueError):
                net.unpack(k,raw)

    def test_handover(self):
        from temporal_vote import landing
        a=self.d['base'].copy()
        a[17:,2]=1.
        q=a.copy()
        q[17:,1]+=4.
        adjusted=landing.protect(a,q)
        np.testing.assert_allclose(adjusted[:30],a[:30],rtol=0.,atol=1.e-8)
        np.testing.assert_allclose(adjusted[41:],q[41:],rtol=0.,atol=1.e-8)
        np.testing.assert_allclose(adjusted[:38],landing.protect(a[:38],q[:38]))
        broken=q.copy()
        broken[35,2]=0.
        with self.assertRaises(ValueError):
            landing.protect(a,broken)

    def test_missing_handover(self):
        from temporal_vote import landing
        a=self.d['base'].copy()
        a[23:25,:]=np.nan
        b=a.copy()
        b[25:,1]+=12.
        r=landing.protect(a,b)
        np.testing.assert_array_equal(np.isfinite(a),np.isfinite(r))
        np.testing.assert_allclose(r[25:37],a[25:37],atol=1.e-8,rtol=0.)

    def test_coverage(self):
        verify.attribution()

    def test_aggregate(self):
        verify.verify()
        verify.integrated()
        verify.handover()
