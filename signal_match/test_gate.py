import unittest
import json
import numpy as np
from .gate import folds,signature
from .confidence import alternatives,features,objective
from .followup import HERE,streak,signature as followup
from .train import checksum


class GateTest(unittest.TestCase):
    def test_keep_reverse_routes_together(self):
        y = np.arange(20).reshape(-1,4)
        a = folds([y,2*y,3*y,4*y,y[::-1]])
        self.assertEqual(a[0],a[-1])
        self.assertEqual(len(set(a)),4)

    def test_target_prefers_close_and_stays_in_range(self):
        v = objective(np.array([0.,3.,3.01,5.,5.01,100.]))
        self.assertTrue((np.diff(v)<0).all())
        self.assertEqual(v[0],1.)
        self.assertGreater(v[3]-v[4],.55)

    def test_prediction_does_not_change_with_future_data(self):
        n = 128
        rng = np.random.default_rng(456)
        pts = np.c_[rng.random((45,2))*35,rng.integers(0,2,45)]
        p = rng.random((n,45))**12
        p /= p.sum(1)[:,None]
        a = np.column_stack([np.arange(n)*.4,np.zeros(n),np.arange(n)>35])
        a[49:52]=np.nan
        def run(i):
            d = dict(t=np.arange(1,i+1)/2.,v=np.full(i,.4+0j),prior=a[:i],
                     ref=np.array(0j),start=np.zeros(4))
            with np.load(HERE/'gate.npz',allow_pickle=False) as f:w=dict(f)
            return features(d,pts,p[:i]),alternatives(d,pts,p[:i],w)
        full,r = run(n)
        short,s = run(73)
        for x,y in zip(full,short):np.testing.assert_allclose(x[:73],y,atol=1e-6)
        for k in r:
            np.testing.assert_allclose(r[k][:73],s[k],equal_nan=True)
            np.testing.assert_array_equal(r[k][:,2],a[:,2])

    def test_censored_streaks_counted(self):
        s = np.zeros((6,3));s[:,0]=[6,7,6,5,9,10]
        r = streak([((None,None,dict(pred=s),None,None),np.arange(6.)*8)])['pred']
        self.assertEqual((r['runs'],r['at_least_3'],r['unclosed'],r['observed_recovery_s']),(2,1,1,24.))

    def test_model_hashes(self):
        def read(k):return json.loads((HERE/(k+'.json')).read_text())
        self.assertEqual(signature(),read('gate_lock'))
        self.assertEqual(followup(),read('followup_lock'))
        self.assertEqual(checksum(HERE/'gate.npz'),read('gate_fit')['sha256'])
        z = read('followup')
        self.assertEqual(sum(b['references'] for b in [z[y]['all']['prior'] for y in ('2018','previous')]),691)
        for k,a in z['all']['all'].items():
            self.assertEqual(a['pass5'],a['gain']-a['loss']+z['all']['all']['prior']['pass5'])
            self.assertEqual(a['references'],691)
            self.assertEqual(a['jumps_over_3m'],0)

    def test_missing_fixes_not_published(self):
        from .align import votes
        p=np.array([[0.,0.,0.],[1.,1.,0.]])
        path=np.zeros((16,3))
        path[8:11]=np.nan
        prob=np.c_[np.linspace(.2,.7,16),np.linspace(.8,.3,16)]
        with np.errstate(invalid='raise',divide='raise'):
            delta,w=votes(path,np.ones(16,complex),p,prob)
        np.testing.assert_array_equal(w[8:15],0.)
        np.testing.assert_array_equal(delta[8:11],0.)

    def test_reproduction_and_no_rf_control(self):
        from .without import signature as radio_free
        def read(k):return json.loads((HERE/(k+'.json')).read_text())
        for k,h in read('numerics')['required_unchanged'].items():
            self.assertEqual(checksum(HERE/k),h)
        self.assertEqual(radio_free(),read('without_lock'))
        a=read('without')['all']['all']
        b=read('followup')['all']['all']['plain']
        for k,v in a.items():
            self.assertEqual(v['floor_count'],b['floor_count'])
            self.assertEqual(v['references'],691)
        self.assertEqual(a['prior']['pass5'],b['pass5'])
        self.assertEqual(max(read('prefix')['max_changes'].values()),0.)
