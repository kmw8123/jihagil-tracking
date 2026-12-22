"""Offline tests for the local signal map, learned scores and causal display."""
import json
import unittest
import numpy as np
from . import prepare,survey,texture,train,validate
from .prepare import HERE,checksum,load


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def fixtures():
    rng=np.random.default_rng(61)
    n=109
    x=rng.uniform(-7.,7.,(58,2))
    pts=np.c_[x,np.arange(len(x))%2]
    a=texture.Atlas(dict(pts=pts,wifi=survey.unit(rng.random((58,8))).astype('f4'),
        mag=rng.normal(15,8,(58,3)),dev=rng.random((58,3)),
        nr=rng.random(58)*10,nm=rng.random(58)*20))
    obs=dict(wifi=survey.unit(rng.random((n,8))).astype('f4'),field=rng.normal(25,5,(n,3)),
        mag=np.ones(n,bool),radio=np.ones(n,bool))
    d=dict(prior=np.c_[rng.normal(size=(n,2)),np.arange(n)>=40],
        delta=rng.normal(size=n)+1j*rng.normal(size=n),
        pts=pts,p=rng.random((n,len(pts)))/len(pts),take=np.zeros(n,bool))
    raw=rng.normal(size=n)+1j*rng.normal(size=n)
    nets={k:load(HERE/f'{k}.npz') for k in ('direct','augmented')}
    return a,obs,d,raw,nets


class LocalSignal(unittest.TestCase):
    def test_source_eligibility(self):
        a=dict(source=np.array([1,2,3,1,1]),kind=np.array([0,1,0,0,0]),db=np.array([-40]*5))
        b=dict(source=np.array([1,2,4]),kind=np.array([0,1,0]),db=np.array([-50]*3))
        np.testing.assert_array_equal(survey.slots([a,b]),[1])
        self.assertFalse(len(survey.slots([a])))

    def test_history(self):
        x=np.zeros((10,5))
        x[2,:2]=32.
        before,ok=survey.encode(x)
        np.testing.assert_array_equal(np.flatnonzero(ok),np.arange(2,6))
        self.assertEqual(before[1].sum(),0.)
        x[6:,2:]=33.
        np.testing.assert_allclose(survey.encode(x)[0][:6],before[:6])
        with self.assertRaises(ValueError):survey.encode(-x)

    def test_no_future_or_wrong_floor(self):
        a,o,d,raw,n=fixtures()
        s=texture.query(d,o,a)
        for j in (0,4,32,40,44,60,99):
            i=np.array([j])
            start=max(40 if j>=40 else 0,j-24)
            cut=slice(start,j+1)
            sub={k:v if k=='pts' else v[cut] for k,v in d.items()}
            obs={k:v[cut] for k,v in o.items()}
            q=texture.query(sub,obs,a)
            x=texture.features(s,a,i,raw[i])[1]
            u=texture.features(q,a,i-start,raw[i])[1]
            np.testing.assert_allclose(x,u,atol=3.e-5,rtol=0.)

    def test_streamed_features(self):
        a,o,d,raw,n=fixtures()
        z=validate.corrections(d,raw,o,a,n)
        i=np.array([0,8,40,41,91,102])
        r=validate.corrections(d,raw,o,a,n,i)
        for k,val in r.items():np.testing.assert_allclose(z[k][i],val,atol=1.e-5,rtol=0.)
        d['take'][10:21]=True
        d['prior'][55,:2]=np.nan
        b=validate.corrections(d,raw,o,a,n)
        for v in b.values():
            self.assertTrue(np.isfinite(v).all())
            self.assertFalse(v[10:21].any())
            self.assertEqual(v[55],0.)

    def test_translation(self):
        a,o,d,raw,n=fixtures()
        first=validate.corrections(d,raw,o,a,n)
        shift=151.-360.j
        offset=np.array([shift.real,shift.imag,0.])
        d['prior']+=offset
        d['pts']=d['pts']+offset
        b=texture.Atlas(dict(a.data,pts=a.data['pts']+offset))
        second=validate.corrections(d,raw+shift,o,b,n)
        for k in n:np.testing.assert_allclose(first[k],second[k],atol=1.e-5)

    def test_missing(self):
        a,o,d,raw,n=fixtures()
        o={k:np.zeros_like(v) for k,v in o.items()}
        d['p'][:]=0.
        b=validate.corrections(d,raw,o,a,n)
        self.assertTrue(np.isfinite(b['direct']).all())
        with self.assertRaises(ValueError):texture.query(d,dict(o,field=o['field'][1:]),a)
        with self.assertRaises(ValueError):prepare.cache(('2018','test',0))
        with self.assertRaises(ValueError):survey.atlas_file('2017',-1)

    def test_splits_and_assets(self):
        for name,fn in [('base',prepare.lock),('atlas',survey.lock),('train',train.lock),
                        ('validation',validate.lock)]:
            self.assertEqual(read(name+'_lock'),fn())
        for yr,folds in read('atlas').items():
            self.assertEqual(len(folds),5)
            self.assertEqual(folds[0]['train'],survey.N[yr])
            self.assertEqual(sum(d['excluded'] for d in folds),survey.N[yr])
            for row in folds:
                self.assertEqual(row['train']+row['excluded'],survey.N[yr])
                self.assertLessEqual(row['columns'],512)
        marks=sum(r['marks'] for r in read('examples').values())
        for k,model in read('training').items():
            file=HERE/(k+'.npz')
            self.assertEqual(model['rows'],marks*(2 if k=='augmented' else 1))
            self.assertEqual(model['sha256'],checksum(file))
            w=load(file)
            self.assertEqual(set(w),{'kernel','weight','bias','std','mean'})
            self.assertTrue(all(v.dtype.kind=='f' and np.isfinite(v).all() for v in w.values()))

    def test_score(self):
        report=read('validation')
        for yr,s in report['scores'].items():
            for v in s.values():
                self.assertEqual(v['pass5']+v['loss']-v['gain'],s['prior']['pass5'])
                self.assertEqual(v['floor_count'],s['prior']['floor_count'])
                self.assertEqual(v['references'],s['prior']['references'])
                self.assertEqual(v['jumps_over_3m'],0)
        self.assertEqual(report['scores']['all']['prior']['pass5'],614)
