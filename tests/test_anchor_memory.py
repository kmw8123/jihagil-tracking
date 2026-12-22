import unittest
import numpy as np
from anchor_memory import base,audit,control,features as f,train,predict,bound,retention,blend


def stream(n=163):
    v=np.full(n,.5+.2j)
    s=np.c_[np.arange(n)*.5,np.arange(n)*.2,np.zeros(n)]
    i=np.arange(0,n,2)
    z=base.xy(s)[i,None]+np.arange(12)[None,:]*6.
    r={k:np.ones(z.shape,'f4') for k in ('mag','direction','wifi','ble','score','instant')}
    r.update(z=z,ticks=i,fresh=i%6==0)
    r['score'][:,0]=12.
    return s,v,r


class MotionAudit(unittest.TestCase):
    def test_error_source(self):
        self.assertEqual(audit.cause(2.,0j),'return')
        self.assertEqual(audit.cause(1j,8j),'length')
        self.assertEqual(audit.cause(-4j,4j),'direction')
        self.assertEqual(audit.cause(4.,5j),'direction')

    def test_tags(self):
        s,v,r=stream()
        i=np.array([32,50,100])
        target=base.xy(s)[i].copy()
        target[1]+=50j
        a=base.tags(s,s,v,target,i,np.array([0,0,1]))
        np.testing.assert_array_equal(a,['hit','neither','floor'])

    def test_advance_correctly(self):
        s,v,r=stream()
        state=f.prepare(s,v,r)
        j=np.array([60])
        z,ok,x=f.candidates(state,r,j)
        np.testing.assert_allclose(z,base.xy(s)[120])
        self.assertTrue(ok.all())
        self.assertTrue(np.isfinite(x).all())

    def test_clock(self):
        s,v,r=stream()
        r['ticks'][4]+=1
        with self.assertRaises(ValueError):
            f.prepare(s,v,r)

    def test_hidden_turn(self):
        s,v,r=stream()
        s[119,2]=1
        state=f.prepare(s,v,r)
        self.assertFalse(f.candidates(state,r,np.array([60]))[1].any())

    def test_first_frames(self):
        s,v,r=stream()
        state=f.prepare(s,v,r)
        z,ok,x=f.candidates(state,r,np.arange(4))
        self.assertFalse(ok[:2].any())
        self.assertEqual(ok[2:].sum(),4)
        self.assertTrue(np.isfinite(x).all())

    def test_no_future(self):
        s,v,r=stream()
        state=f.prepare(s,v,r)
        j=np.array([0,5,41,62])
        z,ok,x=f.candidates(state,r,j)
        v[125:]=50.
        s[125:]=100.
        r['z'][63:]+=50.
        r['score'][63:]=1000.
        for a,b in zip((z,ok,x),f.candidates(f.prepare(s,v,r),r,j),strict=True):
            np.testing.assert_array_equal(a,b)

    def test_missing_packets(self):
        s,v,r=stream()
        r['score'][:]=0.
        state=f.prepare(s,v,r)
        z,ok,x=f.candidates(state,r,np.array([60]))
        self.assertFalse(ok[:,9:].any())
        self.assertTrue(np.isfinite(x).all())

    def test_training_missing_positions(self):
        s,v,r=stream()
        # A distinct alternative is required because training discards sub-0.75 m changes.
        r['z']+=3.
        s[10,:]=np.nan
        q=f.surrogate(s,v,r)
        self.assertTrue(np.isnan(q[10]).all())
        self.assertTrue(np.isfinite(q[11:]).all())
        end=np.array([0,9,21,70,150])
        point=base.xy(s)[end]
        y=np.c_[end*.5,np.zeros((5,3))]
        y[0,0]=-.5
        rows,meta=train.examples(s,v,r,y,point,np.arange(len(v))*.5)
        self.assertEqual(meta['marks'],4)
        self.assertGreater(meta['rows'],0)
        self.assertTrue(all(np.isfinite(x).all() for a in rows for x in a))


class Screens(unittest.TestCase):
    def sample(self):
        s,v,r=stream()
        r['z']+=8.
        class P:
            def predict(self,x):
                return np.full(len(x),.95)
        a=predict.run(s,v,r,{'gain':P(),'quality':P()})
        return s,v,a

    def test_replay(self):
        s,v,a=self.sample()
        x,d=control.choose(s,v,a)
        self.assertTrue(d['accept'].any())
        self.assertFalse(d['accept'][1::2].any())
        for y in x.values():
            np.testing.assert_array_equal(s[:,2],y[:,2])
            self.assertLessEqual(np.max(abs(np.diff(base.xy(y)))),1.50001)

    def test_prefix(self):
        s,v,a=self.sample()
        x,d=control.choose(s,v,a)
        for n in (50,71):
            r={k:u[:(n+1)//2] for k,u in a.items()}
            u,t=control.choose(s[:n],v[:n],r)
            base.evaluation.prefix(x,d,u,t,n)

    def test_disable(self):
        s,v,a=self.sample()
        a['gain'][:]=-1.
        views,d=control.choose(s,v,a)
        self.assertFalse(d['accept'].any())
        for x in views.values():
            np.testing.assert_allclose(x,s,atol=1.e-7)

    def test_switch(self):
        s,v,a=self.sample()
        s[115:,2]+=1
        z,ok,g,q=control.expand(s,v,a)
        self.assertFalse(ok[115].any())
        self.assertFalse(control.choose(s,v,a)[1]['accept'][116])


    def evidence(self,s,active=True):
        b=base.xy(s)[:,None]
        return dict(z=b,score=np.ones(b.shape),valid=np.full(b.shape,active))

    def test_mixed_cadence(self):
        s,v,a=self.sample()
        x,d=retention.choose(s,v,a,self.evidence(s,False))
        self.assertTrue(d['guard'].any())
        self.assertFalse(d['guard'][1::2].any())
        np.testing.assert_allclose(x['guard'],x['hold'])
        self.assertGreater(np.max(abs(x['guard'][1::2]-x['faded'][1::2])),1.)
        np.testing.assert_allclose(x['confirm'],s)
        for y in x.values():
            self.assertLessEqual(abs(np.diff(base.xy(y))).max(),1.50001)

    def test_veto(self):
        s,v,a=self.sample()
        views,d=retention.choose(s,v,a,self.evidence(s))
        self.assertTrue(d['hold'].any())
        self.assertFalse(d['guard'].any())
        np.testing.assert_allclose(views['guard'],s)

    def test_no_revival(self):
        s,v,a=self.sample()
        _,d=control.choose(s,v,a)
        i=np.flatnonzero(d['once'])[0]
        old=self.evidence(s,False)
        old['valid'][i+2]=True
        _,t,_=retention.evidence(s,v,d,old)
        self.assertTrue(t['guard'][i,0])
        self.assertTrue(t['hold'][i+4,2])
        self.assertFalse(t['guard'][i+4,2])

    def test_expire_on_level_change(self):
        s,v,a=self.sample()
        _,d=control.choose(s,v,a)
        s[121:,2]=1.
        _,t,_=retention.evidence(s,v,d,self.evidence(s,False))
        self.assertFalse(t['hold'][122,1:].any())

    def test_restrict_support(self):
        s,v,r=stream()
        _,_,a=self.sample()
        _,d=control.choose(s,v,a)
        z=base.xy(s)[120]
        def coverage():
            return bound.inspect(s,v,r,d,z,120)
        self.assertEqual(coverage()['two_bins'],1)
        r['fresh'][:]=False
        r['fresh'][54:60]=True
        self.assertEqual(coverage()['two_bins'],0)
        r['score'][:61]=0.
        self.assertEqual(coverage()['any'],0)


    def test_blend_weight(self):
        s,v,a=self.sample()
        z,q=blend.consensus(s,v,a)
        self.assertTrue((q>=0).all() and (q<=1.000001).all())
        self.assertGreater(q.max(),.99)
        views,d=blend.choose(s,v,a,self.evidence(s))
        for y in views.values():
            self.assertLessEqual(abs(np.diff(base.xy(y))).max(),1.50001)
        # Duplicate candidates from the same decision may not add extra votes.
        a2={k:np.repeat(x,2,axis=1) for k,x in a.items()}
        z2,q2=blend.consensus(s,v,a2)
        np.testing.assert_allclose(z,z2)
        np.testing.assert_allclose(q,q2)

    def test_blend_reset(self):
        s,v,a=self.sample()
        s[101:,2]=1
        a['ok'][51:]=False
        z,q=blend.consensus(s,v,a)
        self.assertFalse(q[101:].any())
        np.testing.assert_allclose(z[101:],base.xy(s)[101:])

    def test_blend_veto(self):
        s,v,a=self.sample()
        a['gain'][:]=-.11
        views,d=blend.choose(s,v,a,self.evidence(s))
        for y in views.values():
            np.testing.assert_allclose(y,s)


if __name__=='__main__':
    unittest.main()
