import unittest
import numpy as np
from reception_path import coast as c,fit,replay,score,read


def example():
    n=97
    rng=np.random.default_rng(714021)
    v=rng.normal(.2,.08,n)+1j*rng.normal(0,.08,n)
    z=np.cumsum(v)*(.6-.38j)+np.sin(np.arange(n)/8)
    a=np.column_stack((z.real,z.imag,np.zeros(n)))
    r=np.zeros(n,bool)
    r[27]=True
    return a,v,r,np.array(read('mixture')['beta'])


class Receivers(unittest.TestCase):
    def test_mask(self):
        t=np.array([1.,25.,31.,32.])
        w=dict(time=t,kind=np.array([0,0,0,1]),source=np.arange(4),age=t*0,db=t-80,
               t=t,mag=t,valid=t>0,selected=np.array([1,0,1,0],bool),other=None)
        for mode,n in zip(('none','sparse','full'),(0,2,4)):
            z=replay.sensors(w,mode)
            self.assertEqual(len(z['source']),n)
            self.assertNotIn('other',z)
        for flag in (1,3):
            z=w['selected'].copy()
            z[flag]=True
            with self.assertRaises(ValueError):
                replay.sensors(dict(w,selected=z),'sparse')
        with self.assertRaises(ValueError):
            replay.sensors(dict(w,mark=None),'full')

    def test_clock(self):
        z=np.zeros((85,2),bool)
        z[[1,4],[0,1]]=True
        a=score.coverage(z)
        self.assertTrue(a['silent'][0] and a['wifi'][1] and a['mixed'][4] and a['beacon'][11])
        self.assertTrue(a['recent'][13] and a['older'][14] and a['older'][63] and a['silent'][64])
        np.testing.assert_array_equal(a['recent'],a['mixed']|a['beacon']|a['wifi'])
        np.testing.assert_array_equal(sum(a[k].astype(int) for k in ('recent','older','silent')),1)

    def test_no_test_sets(self):
        for site,i in [('2017',0),('2025',-1),('2018',15)]:
            with self.assertRaises((ValueError,AssertionError,RuntimeError)):
                replay.path(site,i)


class Motion(unittest.TestCase):
    def test_causal(self):
        a,v,r,b=example()
        x=c.run(a,v,r,b)
        for i in (1,2,5,25,27,28,29,39,67,90):
            np.testing.assert_allclose(x[:i],c.run(a[:i],v[:i],r[:i],b),atol=1.e-10)

    def test_transform(self):
        a,v,r,b=example()
        def z(x):
            return x[:,0]+1j*x[:,1]
        h=np.exp(.43j)
        transform=lambda x:x.conj()*h+16.-7j
        u=transform(z(a))
        other=np.c_[u.real,u.imag,a[:,2]]
        np.testing.assert_allclose(transform(z(c.run(a,v,r,b))),z(c.run(other,v.conj()*h,r,b)),atol=1.e-8)

    def test_floor_and_rx(self):
        for when in (27,48):
            a,v,r,b=example()
            a[48:,2]=1.
            data=c.design(a,v,r)
            a[:when,0]-=9.
            v[:when]+=1j
            second=c.design(a,v,r)
            for x,y in zip(data,second):
                np.testing.assert_allclose(x[when:],y[when:],atol=1.e-9)
            self.assertEqual(data[-1][when],0)
            self.assertFalse(data[1][when:when+4].any())

    def test_gap(self):
        a,v,r,b=example()
        a[34:37]=np.nan
        y=c.run(a,v,r,b)
        np.testing.assert_array_equal(np.isfinite(a),np.isfinite(y))
        np.testing.assert_allclose(c.run(a[37:],v[37:],r[37:],b),y[37:],atol=1.e-8)
        a[34,1]=0
        with self.assertRaises(ValueError):
            c.run(a,v,r,b)

    def test_limits(self):
        a,v,r,b=example()
        v*=9
        x,offset,_=c.design(a,v,r)
        np.testing.assert_allclose(c.weights(x,b).sum(1),1.)
        self.assertLessEqual(abs(c.offset(x,offset,b)).max(),5.+1.e-8)
        z=c.run(a,v,r,b)
        self.assertLessEqual(np.linalg.norm(np.diff(z[:,:2],axis=0),axis=1).max(),1.500001)
        np.testing.assert_array_equal(z[:,2],a[:,2])
        np.testing.assert_array_equal(z[0],a[0])
        np.testing.assert_allclose(c.run(a,v,np.ones(len(a),bool),b),a,atol=1.e-10)

    def test_derivative(self):
        s,v,r,b=example()
        x,a,_=c.design(s,v,r)
        y=np.linspace(0.,6.,len(x))*(1.+.2j)
        d=np.random.default_rng(32).normal(size=b.size)
        cost,g=fit.objective(b.ravel(),x,a,y)
        fn=lambda scale:fit.objective(b.ravel()+d*scale,x,a,y)[0]
        self.assertAlmostEqual(g@d,(fn(1.e-5)-fn(-1.e-5))/2.e-5,places=6)

    def test_vote_separation(self):
        from reception_path.consensus import votes
        z=np.zeros(12,complex)
        q=np.ones(12)
        self.assertTrue(votes(z,q)[1][-1])
        # Two of four votes per window suffice for the raw group calculation.
        # proposals() enforces a complete 12-sample same-floor history.
        self.assertFalse(votes(z,q)[1][:9].any())
        from reception_path.consensus import proposals
        a=np.zeros((23,3))
        _,_,ok,_=proposals(a,np.zeros(23,complex),np.zeros((12,8),complex),np.ones((12,8)))
        self.assertFalse(ok[:-1].any())
        self.assertTrue(ok[-1])
        q[:3]=0.
        self.assertFalse(votes(z,q)[1].any())
        z[::2]=10.
        q[:]=1.
        self.assertFalse(votes(z,q)[1].any())

    def test_rejoin(self):
        from reception_path.consensus import predict
        a,v,r,b=example()
        z=np.broadcast_to(v.cumsum()[::2,None]+11.,((len(a)+1)//2,8))
        q=np.ones(z.shape)
        a[36:,2]=2.
        view,votes,requests=predict(a,v,z,q)
        self.assertGreater(requests,0)
        self.assertEqual(votes,len(z)-22)
        self.assertTrue(np.allclose(a[:22],view[:22]))
        np.testing.assert_array_equal(a[:,2],view[:,2])
        self.assertLessEqual(np.linalg.norm(np.diff(view[:,:2],axis=0),axis=1).max(),1.500001)
        for n in (1,22,24,32,37,45,68,79):
            k=(n+1)//2
            prefix=predict(a[:n],v[:n],z[:k],q[:k])[0]
            np.testing.assert_allclose(prefix,view[:n],atol=1.e-9)

    def test_reports(self):
        from reception_path.verify import verify
        verify()
