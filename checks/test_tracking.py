"""Offline invariants for the complete localization experiment."""
import unittest, json, hashlib
import numpy as np
from scipy.sparse import csr_matrix
from tracking.motion import encode
from tracking.attitude import propagate
from tracking.evaluate import evaluate,metrics
from tracking.filter import filter_path
from tracking.train import forward
from tracking.source import ROOT
from recovery.beam import state,locate

def synthetic(end=16):
    u=np.arange(0,end,.02)
    a=np.c_[u,np.sin(u*12),u*0+2,9.5+np.cos(u*12)]
    g=np.c_[u,np.sin(u)*.03,u*0,.06*np.cos(u)]
    return dict(ACCE=a,GYRO=g,PRES=np.c_[u[::10],1010-.003*u[::10]],GNSS=np.empty((0,4)))

class Test(unittest.TestCase):
    def test_weak_grad(self):
        rng=np.random.default_rng(990)
        x=rng.normal(size=(20,5))
        A=csr_matrix(rng.normal(size=(3,20))+1j*rng.normal(size=(3,20)))
        data=x,A,np.array([4.,5.,3.]),np.array([5.,10.,6.])
        p=dict(W=rng.normal(size=(5,3)),b=rng.normal(size=3),v=rng.normal(size=3),c=np.array(.3))
        def loss():
            h=np.tanh(x@p['W']+p['b'])
            s=3/(1+np.exp(-h@p['v']-p['c']))
            z=(abs(A@s)-data[2])/data[3]
            return (.17**2*(np.sqrt(1+(z/.17)**2)-1)).mean()
        _,grad=forward(p,data,True)
        for key,w in p.items():
            index=(0,)*w.ndim
            e=1.e-6
            w[index]+=e;high=loss()
            w[index]-=2*e;low=loss()
            w[index]+=e
            self.assertAlmostEqual((high-low)/(2*e),grad[key][index],places=7)
    def test_no_future(self):
        geo=dict(origin=np.array([0.,0.]),levels=np.array([0.,1.]),height=4.,
                 xyz=np.array([[i,0,0] for i in range(-30,31)]))
        start=np.zeros(4)
        model=dict(np.load(ROOT/'models/ipin2025/speed.npz'))
        def compute(end):
            raw=synthetic(end)
            o=encode(raw,0)
            p=filter_path(raw,o,start,geo,model,enhanced=True,attitude=True,sigma=3.)[0]
            s=state(raw,start,o,geo,model,None)
            q=locate(s,geo)
            return p,q,o['X'],propagate(raw,0,o['t'])
        for a,b in zip(compute(6),compute(15)):
            np.testing.assert_allclose(a,b[:len(a)],atol=1.e-9)
    def test_metric(self):
        y=np.array([[0,0,0,0],[1,0,0,0],[2,0,0,1],[3,0,0,1],[4,0,0,1],[9,0,0,1]])
        path=np.array([[3,4,0],[0,0,0],[np.nan,0,1],[3,4.001,1]])
        e=evaluate(np.arange(1,5),path,y,np.zeros(2))
        self.assertEqual(metrics(e)['joint'],1)
        self.assertEqual(metrics(e)['references'],5)
        self.assertEqual(metrics(e)['no_fix'],2)
    def test_references(self):
        from tracking.score import checksum
        for p in (ROOT/'models').glob('ipin*/lock.json'):
            info=json.loads(p.read_text())
            for key,value in info.get('code_weights_protocol',info.get('hashes')).items():
                self.assertEqual(checksum(ROOT/key),value,key)
            split=json.loads((p.parent/'splits.json').read_text())['splits']
            ids=[row['source_id'] for k in split.values() for row in k]
            self.assertEqual(len(set(ids)),len(ids))
            self.assertTrue(set(row['sha256'] for row in split['train']).isdisjoint(row['sha256'] for row in split['validation']))
            if (p.parent/'test.json').exists():
                self.assertEqual(json.loads((p.parent/'test.json').read_text())['lock'],checksum(p))

if __name__=='__main__':unittest.main()
