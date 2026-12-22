import json, unittest
from unittest.mock import patch
import numpy as np
from checks.test_tracking import synthetic
from indoor24.prepare import transform
from indoor24.ingest import HERE as BASE
from compass.benchmark import digest,score
from compass.features import observe, HERE
from compass.locate import estimate
from compass.train import loss
from tracking.score import checksum

def build(sec):
    o=transform(dict(**synthetic(sec),labels=np.zeros((1,3))))
    t=np.arange(0,sec,.02)
    a=np.c_[t,t*0,t*0,np.sin(.12*t)]
    return o,a

class Test(unittest.TestCase):
    def test_known_azimuth(self):
        o,a=build(4.)
        o['turn'][:]=0
        a[:,1:]=0
        np.testing.assert_allclose(observe(a,o)[1],1j,atol=1e-6)
        a[:,3]=-np.sqrt(.5)
        np.testing.assert_allclose(observe(a,o)[1],1.,atol=1e-6)
    def test_late_readings_and_no_compass(self):
        o,a=build(6.);u,b=build(14.)
        net=dict(np.load(HERE/'velocity.npz'));base=dict(np.load(BASE/'speed.npz'))
        def run(z,r):
            return estimate(z,r,[0.,0.],{'floor':1,'site':'fake'},net,base)
        with patch('compass.locate.field',return_value=(np.zeros((40,40)),-10-10j)):
            p=run(o,a);q=run(u,b)
            for key,v in p.items():
                np.testing.assert_allclose(v,q[key][:len(v)],atol=1.e-6)
            self.assertFalse(np.isfinite(run(o,a[:0])['relative8']).any())
    def test_unknown_and_time(self):
        o=dict(t=np.array([.5,1.,1.5]),valid=np.array([True,False,True]),
               y=np.array([[0.,0.,0.],[.4,0.,0.],[.5,0.,0.],[1.,0.,0.],[2.1,0.,0.]]))
        e=score(o,{'model':np.zeros(3,complex)})['model']
        np.testing.assert_equal(e,[np.inf,0,np.inf,np.inf])
    def test_gradient(self):
        rng=np.random.default_rng(44);x=rng.normal(size=(19,4))
        p=dict(W=rng.normal(size=(4,6)),b=rng.normal(size=6),
             V=rng.normal(size=(6,2)),c=np.array([1.,0.]))
        n=np.array([11,8]);d=np.array([3-5j,1+6j]);u=np.exp(1j*rng.normal(size=19))
        def value():
            v=np.tanh(x@p['W']+p['b'])@p['V']+p['c']
            err=(np.add.reduceat((v[:,0]+1j*v[:,1])*u,[0,11])-2*d)/n
            return .09*(np.sqrt(1+(abs(err)/.3)**2)-1).mean()
        grad=loss(p,x,u,n,d,True)
        for key,w in p.items():
            for ind in np.ndindex(w.shape):
                w[ind]+=1.e-5;a=value()
                w[ind]-=2.e-5;b=value()
                w[ind]+=1.e-5
                self.assertAlmostEqual(grad[key][ind],(a-b)/2.e-5,places=6)
    def test_lock(self):
        self.assertEqual(digest(),json.loads((HERE/'lock.json').read_text()))
        if (HERE/'test.json').exists():
            data=json.loads((HERE/'test.json').read_text())
            self.assertEqual(data['lock_sha256'],checksum(HERE/'lock.json'))
            self.assertEqual(data['selected'],digest()['selected'])
            for k,v in data['all'].items():
                self.assertEqual(v['n'],18106)
                self.assertEqual(v['n'],sum(data[part][k]['n'] for part in ['0_10','10_30','30_60','60_plus']))
if __name__=='__main__':unittest.main()
