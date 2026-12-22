"""Self-contained guards against look-ahead and mixed floor or training data."""
import json
import unittest
import numpy as np
from .fingerprint import query,series,features
from .train import HERE,load,checksum,KEYS,expand
from .predict import prediction,rank
from .control import goal
from . import train,predict,validate


def fixture():
    t=np.arange(1,125)*.5
    rng=np.random.default_rng(218)
    v=.4+rng.normal(0.,.05,len(t))+1j*rng.uniform(-.1,.1,len(t))
    pos=v.cumsum()
    field=rng.normal(27.,7.,(len(t),3))
    mag=np.ones(len(t),bool)
    packets=rng.uniform(0.,35.,(len(t),12)).astype('f4')
    prior=np.c_[pos.real,pos.imag,t>=47.]
    d=dict(t=t,v=v,active=v,prior=prior,take=np.zeros(len(t),bool))
    s=series(v,field,mag,packets)
    survey=dict(z=pos,w=np.ones(len(t)),floor=prior[:,2].copy(),**s)
    return d,(field,mag,packets),survey


class TestPassage(unittest.TestCase):
    def test_remove_future(self):
        d,obs,survey=fixture()
        net=load(HERE/'dense.npz')
        def apply(i):
            s=series(d['v'][:i],*(x[:i] for x in obs))
            p=rank(survey,net,s,d['prior'][:i],d['v'][:i],d['take'][:i])
            a={k:v[:i] for k,v in d.items()}
            return goal(a,d['v'][:i].cumsum(),p)
        all_=apply(len(d['t']))
        for n in (1,14,50,71,94,111):
            np.testing.assert_allclose(all_[:n],apply(n),rtol=0.,atol=1.e-5)

    def test_no_sensors(self):
        d,obs,survey=fixture()
        s=series(d['v'],obs[0],obs[1]&False,obs[2]*0.)
        p=rank(survey,load(HERE/'near.npz'),s,d['prior'],d['v'],d['take'])
        self.assertFalse(p['w'].any())
        np.testing.assert_array_equal(d['v'],goal(d,d['v'],p))

    def test_only_this_level(self):
        d,obs,survey=fixture()
        s=series(d['v'],*obs)
        level=d['prior'][:,2].copy()
        level[:4]=np.nan
        level[6]=3
        q=query(survey,s,level)
        self.assertFalse(q['mask'][:4].any() or q['mask'][6].any())
        i=np.searchsorted(survey['z'].real,q['z'].real)
        self.assertTrue(((survey['floor'][i]==level[:,None])|~q['mask']).all())

    def test_reset(self):
        d,obs,survey=fixture()
        s=series(d['v'],*obs)
        q=rank(survey,load(HERE/'near.npz'),s,d['prior'],d['v'],d['take'])
        base=survey['z']+.2
        d['take'][44]=True
        z=goal(d,base,q)
        for j in (0,44,93):np.testing.assert_array_equal(z[j:j+4],base[j:j+4])
        self.assertLessEqual(abs(z-base).max(),.45*6.)

    def test_training_anchor(self):
        t=np.arange(1,101)*.5
        v=np.full(len(t),.5+0j)
        d=dict(t=t,v=v,prior=np.c_[t,0.*t,0.*t],origin=np.zeros(2))
        y=np.array([[0.,0.,0.,0.],[50.,0.,50./111320.,0.]])
        a,n=expand(d,y,v)
        self.assertEqual(n,1)
        self.assertTrue(a['dense'].all())
        np.testing.assert_allclose(a['z'],t)
        d['prior'][50,2]=1.
        self.assertEqual(expand(d,y,v)[1],0)
        d['prior'][50,2]=0.
        y[1,-1]=1.
        self.assertEqual(expand(d,y,v)[1],0)
        y[1,-1]=0.
        self.assertEqual(expand(d,y,-v)[1],0)

    def test_no_test_jobs(self):
        for key in KEYS:
            with self.assertRaises(ValueError):prediction(('2018','test',0),'full',key)

    def test_invalid_observation(self):
        d,obs,survey=fixture()
        obs[-1][0,2]=-3.
        with self.assertRaises(ValueError):series(d['v'],*obs)

    def test_artifacts(self):
        def read(name):
            return json.loads((HERE/(name+'.json')).read_text('utf8'))
        for name,module in [('train',train),('prediction',predict),('validation',validate)]:
            self.assertEqual(module.lock(),read(name+'_lock'))
        for k in KEYS:
            self.assertEqual(read('training')['training'][k]['hash'],checksum(HERE/f'{k}.npz'))
        self.assertEqual(read('prediction')['none']['radio'],0)
        for m,n in zip(('full','sparse','none'),(625,560,536)):
            result=read('validation')[m]['scores']['all']
            self.assertEqual(result['prior']['pass5'],n)
            for v in result.values():
                self.assertEqual(v['references'],691)
                self.assertEqual(v['jumps_over_3m'],0)
