"""Offline assertions for missing, duplicated, noisy and stale satellite updates."""
import unittest
import json
from unittest.mock import patch
import numpy as np
from motion_bank.test_bank import fixture
from .model import features,predict,LIMIT
from .train import HERE,checksum,labels,signature,load
from .validate import lock,dest


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


class TestReception(unittest.TestCase):
    def setUp(self):
        d,_,_,index=fixture()
        gps=np.c_[d['prior'][:,:2],np.full(len(d['t']),10.)]
        gps[::3]=np.nan
        self.args=d['t'],gps,d['v'],0j,d['prior'][:,2],index

    def test_missing_and_radius(self):
        t,gps,v,a,b,r=self.args
        w=load(HERE/'trust.npz')
        gps[:,2]=55.
        out,i,e=predict(t,gps,v,a,b,r,w)
        self.assertFalse(len(i))
        self.assertFalse(len(e))
        self.assertFalse(np.isfinite(out).any())

    def test_threshold(self):
        t,gps,v,a,b,r=self.args
        gps[3:]=np.nan
        gps[0]=[1.,1.,12.]
        with patch('fix_trust.model.infer',return_value=np.log1p([3.,17.,LIMIT+1])):
            out,i,err=predict(*self.args,None)
        np.testing.assert_array_equal(i,[0,1,2])
        np.testing.assert_allclose(out[:2,2],[12.,17.])
        self.assertFalse(np.isfinite(out[2:]).any())

    def test_past_only(self):
        w=load(HERE/'trust.npz')
        t,x,v,a,l,index=self.args
        full,_,_=predict(*self.args,w)
        for n in (3,54,78,101):
            r,_,_=predict(t[:n],x[:n],v[:n],a,l[:n],index,w)
            np.testing.assert_array_equal(full[:n],r)

    def test_time_weights(self):
        t=np.array([.5,1.,1.5,2.,2.5,3.])
        y=np.c_[[0.,2.,2.8],np.zeros((3,3))]
        d=dict(t=t,origin=np.zeros(2))
        valid,err,w=labels(d,y,np.zeros((6,3)),np.arange(6),t-.1,np.arange(6))
        np.testing.assert_array_equal(valid,[False,True,True,True,True,False])
        np.testing.assert_allclose(w,[1/3,1/3,1/3,1])
        np.testing.assert_array_equal(err,np.zeros(4))

    def test_files(self):
        self.assertEqual(signature(),read('train_lock'))
        self.assertEqual(lock(),read('validation_lock'))
        r=read('training')
        self.assertEqual(r['weights'],checksum(HERE/'trust.npz'))
        self.assertEqual(r['examples'],sum(v['pairs'] for v in r['sites'].values()))
        with self.assertRaises(ValueError):dest(('2018','test',0))

    def test_comparisons(self):
        v=read('validation')
        s=v['quality']['all']
        self.assertEqual(sum(s['gate'].values()),s['pairs'])
        for key in ('field','combined'):
            scores=v[key]['scores']['all']
            self.assertEqual(len({x['floor_count'] for x in scores.values()}),1)
            for k in ('prior','off'):
                p=v[key]['paired'][k]
                self.assertEqual(sum(p.values()),691)
                self.assertEqual(p['both']+p['gained'],scores['learned']['pass5'])
                self.assertEqual(p['both']+p['lost'],scores[k]['pass5'])
