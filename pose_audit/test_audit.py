"""Offline tests. No original tracking records are required."""
import json
import unittest
import numpy as np
from .signals import features,G,bands,DIMENSIONS
from .train import HERE,record,lock as train_lock
from .validate import matched,replay,lock as validate_lock


def read(stem):
    return json.loads((HERE/(stem+'.json')).read_text('utf8'))


class PoseAudit(unittest.TestCase):
    def test_static_and_rotation(self):
        t=(np.arange(400)+.5)/50
        z=np.zeros_like(t)
        a=np.c_[t,z,z,z+G]
        w=np.c_[t,z,z,z+np.pi/2]
        np.testing.assert_allclose(features(a,w,[8.],0.)[0],[0.,90.,0.],atol=1e-6)
        # A 90 degree orientation change, with a constant 2 m/s² gravity norm difference.
        a[:,3]+=2.
        a[200:,1:]=np.array([G+2.,0.,0.])
        np.testing.assert_allclose(features(a,w,[8.],0.)[0],[90.,90.,2.],atol=1e-6)

    def test_prefix_and_missing(self):
        t=np.arange(500)/50
        rng=np.random.default_rng(911)
        a=np.c_[t,rng.normal(size=(len(t),3))+[0.,0.,G]]
        w=np.c_[t,rng.normal(size=(len(t),3))]
        np.testing.assert_array_equal(features(a,w,[8.],0.),features(a[t<=8.],w[t<=8.],[8.],0.))
        self.assertTrue(np.isnan(features(a,w,[7.99],0.)).all())
        self.assertTrue(np.isnan(features(a,w[t<7.],[8.],0.)).all())
        self.assertTrue(np.isnan(features(a,w[:0],[8.],0.)).all())

    def test_unavailable_and_bounds(self):
        g=bands(np.array([np.nan,1.,2.,3.,4.,5.]),[2.,4.])
        self.assertEqual([int(x.sum()) for x in g.values()],[1,2,2,1])
        np.testing.assert_array_equal(sum(x.astype(int) for x in g.values()),np.ones(6))
        for job in [('2020','test',0),('2021','validation',1),('2025','validation',2)]:
            with self.assertRaises(ValueError):record(job,'validation')
            with self.assertRaises(ValueError):replay(job)
        with self.assertRaises(ValueError):record(('2020','validation',0),'train')

    def test_paired_weighting(self):
        s=np.array([[6.,1,0],[3.,0,0],[4.,1,0],[3.,1,0],[8.,0,0],[4.,0,0]])
        group=bands(np.array([4.,3.,1.,4.,1.,np.nan]),[2.,4.])
        p=matched(s,['a','a','a','b','b','a'],group)
        self.assertEqual(p['pairs'],2)
        self.assertEqual(p['upper_n'],2)
        self.assertEqual(p['rest_n'],3)
        self.assertEqual(p['xy5']['delta_pp'],0.)
        self.assertEqual(p['joint5']['delta_pp'],25.)

    def test_frozen_development(self):
        self.assertEqual(train_lock(),read('train_lock'))
        self.assertEqual(validate_lock(),read('validation_lock'))
        training=read('thresholds')['training'].values()
        self.assertEqual(sum(n['records'] for n in training),311)
        self.assertEqual(sum(n['markers'] for n in training),4032)
        self.assertEqual(sum(n['valid'] for n in training),3934)
        report=read('validation')
        self.assertEqual(sum(n['records'] for n in report['validation'].values()),63)
        combined=report['cohorts']['all']
        self.assertEqual(combined['n'],691)
        self.assertEqual(combined['xy5'],588)
        self.assertEqual(combined['pass5'],581)
        for k in DIMENSIONS:
            group=report['diagnostics'][k]
            for key in ('n','xy5','floor','pass5','pass3','missed_xy_only'):
                for cohort,total in report['cohorts'].items():
                    self.assertEqual(sum(q.get(key,0) for q in group['groups'][cohort].values()),total[key])
            matched_stats=group['matched']
            for key in ('xy5','joint5'):
                p=matched_stats[key]
                self.assertEqual(matched_stats['pairs'],p['better']+p['worse']+p['tied'])
