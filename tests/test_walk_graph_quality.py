"""Calibration excludes future frames and absolute coordinates from model features."""
import unittest
import numpy as np
from walk_graph import quality as q,train


def data(n=80):
    rng=np.random.default_rng(2841)
    v=rng.uniform(-.6,.6,n)+1j*rng.uniform(-.4,.4,n)
    t=np.arange(n)/2.
    levels=np.where(t<15,1.,0.)
    b=np.c_[v.cumsum().real,v.cumsum().imag,levels]
    graph=b.copy()
    graph[:,0]+=9.
    near=b.copy()
    near[:,1]+=6.
    return dict(t=t,v=v,base=b,raw_graph=graph,raw_near=near,
                x_graph=rng.random((n,6)),x_near=rng.random((n,6)),fresh=t%3==0.)


class Quality(unittest.TestCase):
    def test_causal_and_no_absolute_coordinate(self):
        a=data()
        b={k:v.copy() for k,v in a.items()}
        for k in ('base','raw_graph','raw_near'):
            b[k][:,:2]+=[31.,-12.]
        b['t']+=87
        full=q.features(a,{})
        np.testing.assert_allclose(q.features(b,{})['signal'],full['signal'],atol=1.e-6)
        half=q.features({k:v[:40] for k,v in a.items()},{})
        for key,f in half.items():
            np.testing.assert_allclose(f,full[key][:40],atol=1.e-6)
        d=full['signal'].shape[1]
        self.assertEqual(full['drawing'].shape[1],d+30)
        self.assertTrue((full['drawing'][:,d:]==0).all())

    def test_reset_after_gap(self):
        a=data()
        for k in ('base','raw_graph','raw_near'):
            a[k][49]=np.nan
        x=q.features(a,{})
        y=q.features({k:v[50:] for k,v in a.items()},{})
        np.testing.assert_allclose(x['drawing'][50:],y['drawing'],atol=1.e-6)
        out=q.display(a,np.ones((80,2)))
        self.assertTrue(np.isnan(out[49]).all())
        self.assertTrue(np.isfinite(out[50:]).all())

    def test_reject_changed_level_or_time(self):
        for k in ('t','raw_near','v','x_graph','fresh'):
            a=data()
            if k=='fresh':
                a[k]=a[k].astype(int)
            elif k=='raw_near':
                a[k][0,2]+=1
            else:
                a[k][13]=np.nan
            with self.assertRaises(ValueError):
                q.features(a,{})

    def test_low_score_preserves_original(self):
        a=data()
        pred=np.zeros((80,2))
        np.testing.assert_allclose(a['base'],q.display(a,pred),atol=1.e-7)
        with self.assertRaises(ValueError):
            q.display(a,pred-1.)

    def test_rate_limit_and_start(self):
        a=data()
        for k in ('base','raw_graph','raw_near'):
            a[k][35:,1]+=70.
        p=np.ones((80,2))
        for cautious in (True,False):
            out=q.display(a,p,cautious)
            np.testing.assert_array_equal(out[0],a['base'][0])
            np.testing.assert_array_equal(out[:,2],a['base'][:,2])
            self.assertLessEqual(abs(np.diff(q.xy(out))).max(),1.500001)

    def test_marker_probability_bins(self):
        q0=np.array([[0.,.1],[.2,.4],[.6,1.]])
        y=np.array([[0,0],[0,1],[1,1]])
        result=train.grade(q0,y,q0*0.)
        self.assertEqual(result['5']['bins'][-1]['correct'],1)
        self.assertEqual(result['3']['correct'],1)
        self.assertAlmostEqual(result['5']['mse'],.37/3.,places=6)
        with self.assertRaises(ValueError):
            train.grade(q0[:,::-1],y,q0*0.)
