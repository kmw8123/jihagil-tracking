"""Offline tests for clock alignment, bounded corrections and aggregate comparisons."""
import json
import unittest
import numpy as np
from .fit import HERE,signature,integrate,observations
from .validate import lock
from .accord import lock as accord_lock
from .model import apply,rescale,input_rows


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


class Stride(unittest.TestCase):
    def test_causal_missing_and_available_pressure(self):
        w=read('training')['coefficients']
        rng=np.random.default_rng(131)
        v=.5*np.exp(1j*np.arange(72)*.1)
        for pressure in (np.full(73,np.nan),np.linspace(1010.,1011.5,73)):
            o=dict(p=pressure,valid=np.ones(72,bool),X=rng.normal(0.,.1,(72,88)),turn=np.zeros(72))
            a=apply(o,v,w)
            self.assertTrue(np.isfinite(a).all())
            for n in (1,5,18,51):
                short={k:b[:n+int(k=='p')] for k,b in o.items()}
                np.testing.assert_allclose(apply(short,v[:n],w),a[:n],atol=1e-10,rtol=0.)
            bad=dict(o,valid=np.zeros(72,bool))
            np.testing.assert_array_equal(apply(bad,v,w),v)

    def test_correction_constraints(self):
        v=np.array([0j,1j,-1.,1+1j])
        x=np.array([[400.],[-40.],[.2],[30.]])
        np.testing.assert_allclose(rescale(v,x,[1.]),[0j,.30j,-1.2,1.35+1.35j])
        with self.assertRaises(ValueError):rescale(v,x,[np.nan])
        with self.assertRaises(ValueError):rescale(v,x,[0.,1.])
        np.testing.assert_array_equal(integrate(v,[0,2,2,4]),[1j,0j,1j])

    def test_only_development(self):
        for job in [('2022','test',0),('2017','validation',0),('2018','train',22)]:
            with self.assertRaises(ValueError):observations(job,{})

    def test_training_and_validation(self):
        self.assertEqual(signature(),read('training_lock'))
        self.assertEqual(lock(),read('validation_lock'))
        tr=read('training')
        self.assertEqual(sum(q['traces'] for q in tr['sites'].values()),311)
        self.assertEqual(len(tr['coefficients']),tr['width'])
        self.assertEqual(tr['width'],int(min(tr['training_cv_unclipped'],
            key=lambda n:tr['training_cv_unclipped'][n]['loss'])))
        r=read('validation')
        self.assertEqual(r['scores']['all']['prior']['pass5'],579)
        for k,q in r['scores']['all'].items():
            self.assertEqual(q['references'],691)
            self.assertEqual(q['floor_count'],675)
            self.assertEqual(q['jumps_over_3m'],0)
            self.assertEqual(q['pass5'],579+q['gain']-q['loss'])
            self.assertEqual(q['changes_joint'],r['by_group']['change'][k]['pass5'])
        groups=r['displacements']['all']
        for k,n in [('all',691),('change',98),('flat',593),('change_without_pressure',32)]:
            self.assertEqual(groups[k]['raw']['count'],n)
            self.assertEqual(groups[k]['corrected']['count'],n)

    def test_accord(self):
        r=read('accord')
        self.assertEqual(r['hashes'],accord_lock())
        self.assertEqual(r['records']['vio02']['android']['blocks_z_span_ge_1_5m']['n'],7)
        for path in r['records'].values():
            for result in path.values():self.assertEqual(len(result['models_m']),2)

    def test_continuity(self):
        from .guard import strength,apply_guard
        x=np.array([[.8,.8],[.8,.8],[.4,.4],[.8,.8],[.8,-.8],[.8,-.8],[.8,-.8],[.8,-.8]])
        np.testing.assert_array_equal(strength(x,[4,.2,.5]),[0,0,0,.5,0,0,0,.5])
        np.testing.assert_array_equal(strength(x,[4,.5,1.]),[0,0,0,0,0,0,0,1])
        cfg={k:q['config'] for k,q in read('guard').items()}
        w=read('training')['coefficients']
        v=np.full(65,.5+0j)
        o=dict(p=np.linspace(1010.,1013.,66),valid=np.ones(65,bool),
               X=np.zeros((65,88)),turn=np.zeros(65))
        a=apply_guard(o,v,w,cfg)
        self.assertTrue((a!=v).any())
        for n in (1,4,9,21,51):
            short={k:b[:n+int(k=='p')] for k,b in o.items()}
            np.testing.assert_allclose(apply_guard(short,v[:n],w,cfg),a[:n],atol=1e-10,rtol=0.)
        np.testing.assert_array_equal(apply_guard(dict(o,p=np.full(66,np.nan)),v,w,cfg),v)

    def test_continuity_selection(self):
        from .guard import lock as train_lock
        from .guard_validate import lock as development_lock
        self.assertEqual(train_lock(),read('guard_lock'))
        self.assertEqual(development_lock(),read('guard_validate_lock'))
        for q in read('guard').values():
            controls=q['options']
            self.assertEqual(len(controls),19)
            self.assertEqual(q['config'],min((r for r in controls if r['valid']),key=lambda r:r['loss'])['config'])
            for r in controls:
                same=all(r['stable'][k]<=controls[0]['stable'][k]*1.01 for k in ('vector_mae','chord_mae'))
                change=r['transition']['vector_mae']<=controls[0]['transition']['vector_mae']
                self.assertEqual(r['valid'],same and change)
        report=read('guard_validation')
        old=read('validation')
        for site,group in report['scores'].items():
            self.assertEqual(group['prior'],old['scores'][site]['prior'])
            self.assertEqual(group['guard']['floor_count'],group['prior']['floor_count'])
            self.assertEqual(group['guard']['pass5'],group['prior']['pass5']+group['guard']['gain']-group['guard']['loss'])
        no_p=report['displacements']['all']['change_without_pressure']
        self.assertEqual(no_p['raw'],no_p['corrected'])

    def test_bounded_replay(self):
        from .stream import StrideStream,load_config
        from .guard import apply_guard
        w,cfg=load_config()
        rng=np.random.default_rng(28)
        n=170
        v=rng.uniform(.2,.8,n)*np.exp(1j*rng.normal(size=n))
        t=np.arange(n+1)
        for baseline in (np.nan,1013.):
            p=baseline+.8*np.sin(t*.05)
            p[57:101]=np.nan
            o=dict(p=p,valid=rng.random(n)>.05,X=rng.normal(size=(n,88)),turn=rng.normal(size=n))
            expected=apply_guard(o,v,w,cfg)
            stream=StrideStream(p[0])
            with self.assertRaises(ValueError):stream.advance(np.zeros(83),0.,True,1010.,.5)
            self.assertFalse(stream.frames)
            actual=[stream.advance(*frame) for frame in zip(o['X'],o['turn'],o['valid'],p[1:],v)]
            np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0.)
            self.assertLessEqual(len(stream.frames),40)
