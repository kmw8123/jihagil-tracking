"""Small synthetic fixtures and audit checks. Runs without any private cache."""
import unittest
import json
from carry_ipin.model import (np,model,history,candidates,windows,context,_sample,
                             combine,ARMS,design)
from carry_ipin.experiment import files,fit,examples,integrate,hashes,HERE,hashlib
from carry_ipin.evaluate import metrics


def fixture():
    t=np.arange(.5,16.501,.5)
    s=np.arange(0,16.501,.01)
    a=np.column_stack((s,np.sin(s*10)*1.9,np.cos(s*12),9.8+np.sin(s*9)))
    g=np.column_stack((s,np.cos(s*2),np.cos(s*4),np.sin(s*10)))
    v=.48*np.exp(1j*t)
    return a,g,t,v


class Offline(unittest.TestCase):
    def test_source_axis_and_scale(self):
        a,g,t,v=fixture()
        x,ok=windows(a,g,t,0.)
        self.assertFalse(ok[0])
        self.assertTrue(ok[1:].all())
        imu=np.column_stack((a,g[:,1:]))
        np.testing.assert_allclose(x,model.inputs(imu,t[1:]),atol=1e-6)
        out,used=candidates(a,g,t,v,0.)
        np.testing.assert_array_equal(out[0],v[0]*np.ones(4))
        np.testing.assert_array_equal(used,ok)
        for j,name in enumerate(model.NAMES,1):
            np.testing.assert_allclose(2*abs(out[ok,j]),model.distance(imu,t[ok],name),atol=1e-6)
        integer=np.flatnonzero(t==np.floor(t))
        np.testing.assert_allclose(2*abs(out[integer,3]),history.distance(imu,t[integer]),atol=1e-6)
        ratio=out[ok]/v[ok,None]
        self.assertTrue((ratio.real>=0).all())
        self.assertLess(abs(ratio.imag).max(),1e-8)

    def test_cutoff(self):
        a,g,t,v=fixture()
        # Tied receipts use the last sample at the current instant, never a later one.
        u,valid=_sample(np.array([[0.,1,2,3],[.01,4,5,6],[.01,7,8,9],[.011,2,2,2]]),
                        np.array([.01,.1]))
        np.testing.assert_array_equal(valid,[True,False])
        np.testing.assert_array_equal(u[0],[7,8,9])
        full,mask=candidates(a,g,t,v,0.)
        j=21
        truncated,seen=candidates(a[a[:,0]<=t[j-1]],g[g[:,0]<=t[j-1]],t[:j],v[:j],0.)
        np.testing.assert_allclose(truncated,full[:j],atol=2e-6)
        np.testing.assert_array_equal(seen,mask[:j])
        np.testing.assert_allclose(design(full,mask)[0][:j],design(truncated,seen)[0],atol=2e-6)

    def test_missing_history_reset(self):
        a,g,t,v=fixture()
        v[8]=0.
        g=g[(g[:,0]<6)|(g[:,0]>7)]
        x,good=windows(a,g,t,0.)
        self.assertFalse(good[(t>=6.5)&(t<=8.5)].any())
        xc=context(x,good)
        k=np.flatnonzero(t[good]==9.)[0]
        np.testing.assert_allclose(xc[k],history.contextual(x[k:k+1])[0])
        out,ok=candidates(a,g,t,v,0.)
        self.assertFalse(ok[8])
        weights={name:np.full(8,.3) for name in ARMS[4:]}
        pred=combine(out,ok,weights)
        np.testing.assert_array_equal(pred[~ok],np.repeat(v[~ok,None],len(ARMS),axis=1))
        empty,ok=candidates(a,np.empty((0,4)),t,v,0.)
        self.assertFalse(ok.any())
        np.testing.assert_array_equal(empty,np.repeat(v[:,None],4,axis=1))
        with self.assertRaises(ValueError):
            candidates(a,g,t[1:],v[1:],0.)

    def test_train_only(self):
        for invalid in ('test','public','heldout','anything'):
            with self.assertRaises(ValueError):
                files('2018',invalid,0)
        with self.assertRaises(ValueError):
            files('2022','validation',24)
        out=np.ones((60,4),complex)*.5
        ref=np.array([0j,11j,11j+10,13j+10])
        row=(out,np.ones(60,bool),ref,np.array([0,20,40,60]),np.full(3,10.),
             np.array([True,False,True]),np.zeros(3))
        batch=examples(row)
        self.assertEqual(batch.shape,(1,11))
        self.assertEqual(batch[0,9],11.)
        coefs=fit(batch,'base_scale')
        self.assertGreater(coefs[4],1.)
        self.assertEqual(coefs[1:4],[0.]*3)
        # Correct radius, opposite bearing. Error is 20m, not 0m.
        steps=integrate(out[:,0],row[3])
        score=metrics(np.tile(steps[1:2,None],(1,len(ARMS))),np.array([-10.+0j]))
        self.assertEqual(score['methods']['A']['mean_m'],20.)
        self.assertEqual(score['methods']['A']['radial_mae_m'],0.)

    def test_decomposition(self):
        from carry_ipin.explain import parts
        a=parts(np.array([3.+4j,-2.+0j]),np.array([-4.+3j,2.+0j]))
        self.assertAlmostEqual(a['radial_mse'],0.)
        self.assertAlmostEqual(a['total_mse'],33.)
        self.assertAlmostEqual(a['bearing_term_mse'],33.)
        self.assertEqual(a['angle_n'],1)
        self.assertAlmostEqual(a['mean_angle_deg'],90.)

    def test_frozen_aggregates(self):
        lock=json.loads((HERE/'fit.json').read_text(encoding='utf8'))
        self.assertEqual(lock['sources'],hashes())
        self.assertEqual(sum(x['records'] for x in lock['counts'].values()),311)
        for values in lock['weights'].values():
            m=np.reshape(values,(2,4))
            self.assertTrue((m>=-1e-8).all())
            self.assertTrue(((m.sum(1)>=.599999)&(m.sum(1)<=1.450001)).all())
        result=json.loads((HERE/'validation.json').read_text(encoding='utf8'))
        for key,path in [('fit_sha256','fit.json'),('evaluation_sha256','evaluate.py')]:
            self.assertEqual(result[key],hashlib.sha256((HERE/path).read_bytes()).hexdigest())
        self.assertEqual(result['pooled']['records'],63)
        self.assertEqual(result['pooled']['cumulative']['markers'],691)
        self.assertEqual(result['pooled']['adjacent']['markers'],691)
        for k in ARMS:
            h=sum(v['cumulative']['methods'][k]['hit5'] for v in result['years'].values())
            self.assertEqual(h,result['pooled']['cumulative']['methods'][k]['hit5'])


if __name__=='__main__':
    unittest.main()
