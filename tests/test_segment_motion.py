import unittest
import numpy as np
from segment_motion import features as ft,network as net,guard,fit,compare,read,verify


def make(n=80):
    rng=np.random.default_rng(41)
    v=.51+.15j+rng.normal(size=n)*.02
    u=v.cumsum()
    s=np.column_stack((u.real,u.imag,np.zeros(n)))
    view=s.copy()
    view[:,1]+=np.sin(np.arange(n)*.5)
    z=u[::2,None]+rng.normal(size=((n+1)//2,8))*(1+.4j)
    q=rng.uniform(.1,.75,size=z.shape).astype('f4')
    return s,view,v,z,q


def turn(a,step,offset=0j):
    z=ft.point(a)*step+offset
    return np.column_stack((z.real,z.imag,a[:,2]))


class Features(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=fit.load()[0]

    def test_prefix(self):
        s,y,v,z,q=make()
        allframes=ft.features(s,y,v,z,q,True)
        for t in (1,2,3,18,23,44,79):
            k=(t+1)//2
            small=ft.features(s[:t],y[:t],v[:t],z[:k],q[:k],True)
            np.testing.assert_allclose(allframes[0][:t],small[0],atol=1.e-10)
            np.testing.assert_allclose(net.offset(self.p,allframes)[:t],net.offset(self.p,small),atol=1.e-10)

    def test_rotation_translation(self):
        s,y,v,z,q=make()
        base=ft.features(s,y,v,z,q,True)
        h=np.exp(.69j)
        b=27.-10.j
        change=ft.features(turn(s,h,b),turn(y,h,b),v*h,z*h+b,q,True)
        np.testing.assert_allclose(change[0],base[0],atol=1.e-9)
        np.testing.assert_allclose(net.offset(self.p,base)*h,net.offset(self.p,change),atol=1.e-8)

    def test_reflect(self):
        s,y,v,z,q=make()
        actual=ft.features(s,y,v,z,q,True)
        s[:,1]*=-1
        y[:,1]*=-1
        reflected=ft.features(s,y,v.conj(),z.conj(),q,True)
        np.testing.assert_allclose(actual[0]*actual[1],reflected[0],atol=1.e-9)
        np.testing.assert_allclose(net.offset(self.p,actual).conj(),net.offset(self.p,reflected),atol=1.e-9)

    def test_old_floor_not_used(self):
        s,y,v,z,q=make()
        s[33:,2]=y[33:,2]=1.
        a=ft.features(s,y,v,z,q,True)
        self.assertFalse(a[3][33:35].any())
        v[:33]+=5.
        y[:33,:2]+=15.
        z[:17]+=12.+9j
        b=ft.features(s,y,v,z,q,True)
        np.testing.assert_allclose(a[0][33:],b[0][33:],atol=1.e-9)

    def test_missing_and_bounds(self):
        s,y,v,z,q=make()
        s[5:7]=y[5:7]=np.nan
        s[21,2]=1.
        v[27]=np.nan
        a=ft.features(s,y,v,z,q,True)
        self.assertFalse(a[3][[5,6,7,8,21,22,23,27,28,29]].any())
        new=ft.apply(y,np.full(len(s),20.+1j),a[4],1.)
        np.testing.assert_array_equal(np.isnan(y),np.isnan(new))
        idx=np.flatnonzero(np.isfinite(new[:,0]))
        self.assertLessEqual(np.max(abs(np.diff(ft.point(new)[idx]))/np.diff(idx)),1.5000001)

    def test_no_motion(self):
        s,y,v,z,q=make()
        s[:]=y[:]=0.
        v[:]=0.
        frame=ft.features(s,y,v,z,q,True)
        np.testing.assert_array_equal(net.offset(self.p,frame),np.zeros(len(v)))

    def test_bad_shape(self):
        s,y,v,z,q=make()
        with self.assertRaises(ValueError):
            ft.features(s,y,v,z[:,:5],q,True)
        with self.assertRaises(ValueError):
            ft.state(s,y,v[:-1])

    def test_consistency(self):
        s=np.zeros((20,3))
        y=s.copy()
        v=np.full(20,.75+0j)
        start=np.zeros(20,int)
        start[13:]=13
        valid=np.ones(len(v),bool)
        out,count=guard.consistent(s,y,v,valid,start)
        self.assertGreater(count,0)
        self.assertAlmostEqual(out[5,0],.18)
        self.assertEqual(out[13,0],0.)
        v[::2]*=-1.
        out,count=guard.consistent(s,y,v,valid,start)
        self.assertEqual(count,0)


class Fit(unittest.TestCase):
    def test_segment(self):
        step=np.array([1.,1.,1.j,1.j])
        np.testing.assert_array_equal(compare.integrate(step,np.array([1,3])),[2.,2.j])
        with self.assertRaises(ValueError):
            compare.integrate(step,np.array([-1,0]))
        out=compare.decompose(np.array([1.,2.,.1]),np.array([2.,-2.,2.]))
        np.testing.assert_allclose(out[:2],[[1.,1.,0.,1.],[4.,0.,4.,1.]])
        self.assertEqual(out[-1,-1],0)

    def test_grad(self):
        x=np.random.default_rng(7).normal(size=(16,6))
        p=net.init(x)
        y=np.column_stack((x[:,0]*3.,x[:,1]*5.))
        _,g=net.grad(p,x,y)
        for name in g:
            key=(0,)*g[name].ndim
            h=p[name][key]
            def value(delta):
                p[name][key]=h+delta
                return net.grad(p,x,y)[0]
            numeric=(value(1.e-5)-value(-1.e-5))/2.e-5
            p[name][key]=h
            self.assertAlmostEqual(numeric,g[name][key],places=7)

    def test_no_site_mixing(self):
        x,y=fit.subset([(str(i),np.full((1,8),i),np.full((1,2),i)) for i in range(5)],'3')
        self.assertEqual(len(x),4)
        self.assertFalse((x==3).any() or (y==3).any())
        self.assertEqual(fit.best([dict(p3=5,p5=8)]*4),0.)

    def test_model_invalid(self):
        a=read('model')
        a['params']['scale'][2]=-1
        with self.assertRaises(ValueError):
            net.decode(a)

    def test_report(self):
        verify.verify()

    def test_bad_result(self):
        r=read('results-research')['scores']['previous']
        r['pass5']+=1
        with self.assertRaises(ValueError):
            verify.score(r,691)
