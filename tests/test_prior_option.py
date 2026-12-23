"""Synthetic candidate regression and repository-only consistency."""
import unittest
import numpy as np
from prior_option import verify, read
from prior_option import evaluate as e
from prior_option.features import evidence
from history_rank.estimator import evidence as original


def inputs(n=80):
    r=np.random.default_rng(111)
    v=.7+.01j*r.normal(size=n)
    x=v.cumsum()
    s=np.c_[x.real,x.imag,np.zeros(n)]
    s[36:,2]=1
    p=s.copy()
    p[:,0]+=1.
    y=s.copy()
    y[:,0]+=.15
    z=x[::2,None]+r.uniform(-1.,1.,((n+1)//2,8))
    q=r.uniform(.2,.8,z.shape)
    return dict(t=np.arange(n)*.5,v=v,s=s,z=z,score=q),y,p


class SmallModel:
    def predict(self,x):
        return np.tanh(x[:,0]-.5)


class Candidates(unittest.TestCase):
    def test_matches_original(self):
        a,y,p=inputs()
        args=a['s'],y,a['v'],a['z'],a['score'],True,np.arange(len(y))
        for old,new in zip(original(*args),evidence(*args,p),strict=True):
            np.testing.assert_array_equal(old,new[:,:-1])

    def test_bad_candidate(self):
        a,y,p=inputs()
        p[1,0]=np.nan
        p[2,2]=1
        p[3,0]+=101.
        p[4,:]=y[4,:]
        options,x,valid=evidence(a['s'],y,a['v'],a['z'],a['score'],False,np.arange(len(y)),p)
        self.assertTrue(np.isfinite(x).all() and np.isfinite(options).all())
        self.assertFalse(valid[[0,1,2,3,4,36],-1].any())
        self.assertTrue(valid[[5,35,37],-1].all())

    def test_future_not_used(self):
        a,y,p=inputs()
        models=(SmallModel(),SmallModel())
        out,_=e.paths(models,'research',a,y,p)
        p[31:,0]+=15.
        y[31:,0]-=50.
        a['score'][16:]=0.
        a['v'][31:]*=-1.
        altered,_=e.paths(models,'research',a,y,p)
        for key in e.CASES:
            np.testing.assert_array_equal(altered[key][:31],out[key][:31])

    def test_reject_unexpected_fields(self):
        a,y,p=inputs()
        with self.assertRaises(ValueError):
            e.paths((), 'phone',a|{'mark':y}, y,p)


class Reports(unittest.TestCase):
    def test_offline(self):
        verify.verify()

    def test_changed_train(self):
        data=read('training')
        data['total']['phone']['extra']+=1
        with self.assertRaises(ValueError):
            verify.fit(data)

    def test_changed_score(self):
        doc=read('metrics')
        doc['modes']['research']['paired']['both']['5']['loss']+=1
        with self.assertRaises(ValueError):
            verify.verify(doc)
