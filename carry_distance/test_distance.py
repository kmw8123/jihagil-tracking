"""Run offline with python -B -m unittest -v carry_distance.test_distance."""
from . import train,model,metrics,sources
import json,hashlib,unittest,itertools
import numpy as np


class TestDistance(unittest.TestCase):
    def test_loss_gradient_and_padding(self):
        err=np.random.default_rng(3).normal(size=(2,30))
        valid=np.ones_like(err,bool)
        valid[1,16:]=False
        for method in model.NAMES:
            _,grad=train.objective(err,valid,method)
            self.assertFalse(grad[~valid].any())
            for i,j in [(0,0),(0,22),(1,2),(1,12),(1,19)]:
                delta=np.zeros_like(err)
                delta[i,j]=1e-6
                numerical=(train.objective(err+delta,valid,method)[0]-
                           train.objective(err-delta,valid,method)[0])/2e-6
                self.assertAlmostEqual(float(grad[i,j]),float(numerical),places=7)
        err=np.ones((1,30))
        self.assertAlmostEqual(train.objective(err,np.ones((1,30),bool),'multi_scale')[0],2.5)

    def test_splits_and_record_boundaries(self):
        with self.assertRaises(ValueError):sources.wudataset('forbidden')
        rows=[('','','',np.full(22,1.)),('','','',np.full(21,2.))]
        rows=[(a,b,np.zeros((len(y),4)),y) for a,b,c,y in rows]
        _,y,mask=train.pack(rows,np.zeros(4),np.ones(4))
        np.testing.assert_array_equal(mask.sum(1),[22,21])
        self.assertEqual(y[1,0],2.)
        stats=metrics.decompose([r[-1] for r in rows],30)
        self.assertEqual(stats['n'],0)
        stats=metrics.decompose([r[-1] for r in rows],10)
        self.assertEqual(stats['n'],4)
        self.assertEqual(stats['mae'],15.)

    def test_session_permutation_formula(self):
        x=np.array([-2.,1.,3.,0.,1.,1.])
        out=metrics.decompose([x],2)
        sampled=np.array([sum(p)**2 for p in itertools.permutations(x,2)])
        self.assertAlmostEqual(out['shuffled_rmse']**2,sampled.mean())
        self.assertAlmostEqual(out['recording_bias_mse']+out['temporal_mse'],out['rmse']**2)
        out=metrics.decompose([np.ones(60),-np.ones(60)],30)
        self.assertEqual(out['bias'],0.)
        self.assertEqual(out['recording_bias_mse'],900.)
        self.assertEqual(out['temporal_mse'],0.)

    def test_causal_inference(self):
        t=np.arange(501)/100
        a=np.random.default_rng(4).normal(size=(len(t),6))
        a[:,2]+=9.80665
        u=np.c_[t,a]
        for arm in model.NAMES:
            expected=model.distance(u,np.arange(1.,6.),arm)
            self.assertTrue(((expected>=0)&(expected<=4)).all())
            got=model.distance(u[:301],np.arange(1.,4.),arm)
            np.testing.assert_allclose(expected[:3],got,atol=1e-5)
        with self.assertRaises(ValueError):model.distance(u,[.9])
        with self.assertRaises(ValueError):model.distance(u[(t<1.)|(t>1.5)],[2.])

    def test_endpoint_reference(self):
        t=np.arange(301)/100
        x=np.r_[np.linspace(0,1,51),np.linspace(.98,0,50),np.zeros(200)]
        y=sources.target(t,np.c_[x,x*0],np.array([1.,2.,3.]))
        np.testing.assert_allclose(y,[2.,0.,0.])
        with self.assertRaises(ValueError):sources.target(t,np.full((len(t),2),np.nan),np.array([1.]))

    def test_lock(self):
        for name,sha in json.loads((model.HERE/'lock.json').read_text()).items():
            self.assertEqual(hashlib.sha256((model.HERE/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),sha)
        r=json.loads((model.HERE/'results.json').read_text())
        self.assertEqual(r['shared_people']+r['shared_aligned_blocks'],0)
        self.assertNotIn('pocket_running',r['ox_transfer'])
        for scope in ('wu_development','ox_transfer'):
            for values in r[scope].values():
                for k in ('1','10','30'):
                    a,b=[values[n]['ensemble'][k]['n'] for n in model.NAMES]
                    self.assertEqual(a,b)


if __name__=='__main__':unittest.main()
