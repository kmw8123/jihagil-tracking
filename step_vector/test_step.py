"""Numerical, deployment and leakage tests on generated sensor streams."""
import unittest
import json
import numpy as np
from .model import HERE,model,predict,replace
from .run import lock
from .train import objective

class Checks(unittest.TestCase):
    def test_prefix(self):
        t=np.arange(1,81)*.5
        a=np.arange(.01,t[-1]+.001,.02)
        az=.1*np.sin(a)
        attitude=np.c_[a,a*0,a*0,np.sin(az/2)]
        rng=np.random.default_rng(3746)
        X=rng.normal(0.,.25,(len(t),88))
        turn=rng.normal(0.,.12,len(t))
        def estimate(n):
            d=dict(old=np.ones(n),turn=turn[:n])
            obs=dict(t=t[:n],X=X[:n],valid=np.ones(n,bool))
            return predict(obs,d,attitude[a<=t[n-1]])
        out=estimate(len(t))
        for i in (1,3,20,54):np.testing.assert_allclose(estimate(i),out[:i],atol=1e-6)

    def test_no_rotation(self):
        t=np.arange(1,41)*.5
        o=dict(t=t,X=np.zeros((len(t),88)),valid=t>0)
        d=dict(old=1+.2*np.sin(t),turn=t*0,gyro=np.exp(1j*t))
        v=predict(o,d,np.empty((0,4)))
        for name in ('base','angle','speed','both'):
            q=replace(d,v,name)
            np.testing.assert_allclose(q['old'],d['old'])
            np.testing.assert_allclose(q['gyro'],d['gyro'])
        with self.assertRaises(ValueError):replace(d,v,'other')

    def test_signed_vector_derivative(self):
        p={k:v.copy() for k,v in model().items()}
        t=np.arange(10)*.5
        args=(np.zeros((len(t),len(p['mu'])),'f'),np.exp(1j*t),np.ones(len(t)),
              np.ones(len(t)),np.array([10]),np.array([1+1j]),np.array([5.]),np.ones(1))
        g,_=objective(*args,p)
        self.assertTrue(np.isfinite(g['c']).all())
        self.assertGreater(np.linalg.norm(g['c']),0.)

    def test_report(self):
        self.assertEqual(lock(),json.loads((HERE/'lock.json').read_text()))
        r=json.loads((HERE/'validation.json').read_text())
        for tag in ('previous','2018','assisted'):
            for k,q in r[tag]['all'].items():
                self.assertEqual(q['pass5'],r[tag]['all']['base']['pass5']+q['joint_gain']-q['joint_loss'])
                self.assertEqual(q['references'],q['pass5']+q['wrong_xy_only']+q['wrong_floor_only']+
                                 q['wrong_both']+q['missing'])
                self.assertEqual(q['jumps_over_3m'],0)
