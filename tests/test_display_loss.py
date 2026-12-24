"""Check the actual derivatives including display saturation and missing fixes."""
import unittest
import numpy as np
from display_loss import network as net,screen
from magnetic_path.fit import motion


def trace():
    rng=np.random.default_rng(382)
    n=34
    t=np.arange(n)*.5
    row=np.repeat(np.arange(n),3)
    x=rng.normal(size=(len(row),net.WIDTH)).astype('f4')
    vec=2.*rng.normal(size=len(row))+2j*rng.normal(size=len(row))
    base=np.column_stack([t,.3*np.sin(t),t>12])
    base[16]=np.nan
    reset=np.isin(np.arange(n),[0,16,17,25])
    mark=np.array([4,8,14,18,24,28,33])
    return dict(x=x,vec=vec,t=t,row=row,base=base,reset=reset,mark=mark,same=mark!=8,
                truth=t[mark]+np.array([2.,3.,4.,5.,3.,6.,1.])+1.5j)


class ScreenTest(unittest.TestCase):
    def test_gradient(self):
        rng=np.random.default_rng(876)
        z=(np.cumsum(rng.normal(size=68)+1j*rng.normal(size=68)))
        z[19]=complex(float('nan'),0.)
        q=np.isin(np.arange(len(z)),[0,19,20,32,45])
        u=3.*(rng.normal(size=len(z))+1j*rng.normal(size=len(z)))
        g=rng.normal(size=len(z))+1j*rng.normal(size=len(z))
        def value(u):
            return float(np.nansum((screen.scan(z,q,u)[0]*g.conjugate()).real))
        x,tape=screen.scan(z,q,u,tape=True)
        self.assertTrue(any(abs(a)>r for i,l,a,c,r in tape))
        self.assertTrue(any(abs(c)>screen.ADJUST for i,l,a,c,r in tape))
        deriv=screen.backward(tape,g)
        for _ in range(5):
            v=rng.normal(size=len(z))+1j*rng.normal(size=len(z))
            num=(value(u+1.e-6*v)-value(u-1.e-6*v))/2.e-6
            self.assertAlmostEqual(num,np.vdot(deriv,v).real,places=5)

    def test_complete_network_gradient(self):
        w=trace()
        p=net.init()
        p['intercept'][:]=.2
        rng=np.random.default_rng(947)
        value,g=net.gradient(p,w)
        self.assertTrue(np.isfinite(value))
        for k in net.NAMES:
            v=rng.normal(size=p[k].shape)
            def perturb(h):
                y=net.infer(p|{k:p[k]+h*v},w)
                return net.objective(y[:,0]+1j*y[:,1],net.unpack(w),w)[0]
            numeric=(perturb(1.e-6)-perturb(-1.e-6))/2.e-6
            self.assertAlmostEqual(numeric,np.sum(g[k]*v),places=6,msg=k)

    def test_missing_recovery(self):
        w=trace()
        x=net.infer(net.init(),w)
        motion(w['base'],x)
        self.assertTrue(np.isnan(x[16]).all())
        np.testing.assert_array_equal(x[17],w['base'][17])
        np.testing.assert_array_equal(x[25],w['base'][25])

    def test_no_labels_required(self):
        w=trace()
        p=net.init()
        x=net.infer(p,w)
        for k in ('mark','same','truth'):
            del w[k]
        np.testing.assert_array_equal(x,net.infer(p,w))
        w['x'][w['row']>=21]=200.
        np.testing.assert_array_equal(x[:21],net.infer(p,w)[:21])

    def test_missing_candidates_fallback(self):
        w=trace()
        for k in ('row','vec','x'):
            w[k]=w[k][:0]
        np.testing.assert_equal(net.infer(net.init(),w),w['base'])

    def test_no_same_floor(self):
        w=trace()
        w['same'][:]=False
        p=net.init()
        p['head']*=0.
        value,g=net.gradient(p,w)
        self.assertTrue(value>=0 and np.isfinite(value))
        self.assertTrue(all(np.isfinite(v).all() for v in g.values()))
