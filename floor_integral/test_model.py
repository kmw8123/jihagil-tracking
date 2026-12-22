"""Offline model invariants, input separation, and comparisons of frozen counts."""
import json
import unittest
import numpy as np
from .model import HERE,decode,rates,features
from .run import strip,freeze,proposals

class Check(unittest.TestCase):
    def test_multiple_and_signed(self):
        val=np.ones(45,bool)
        r=np.c_[np.ones(45)*.04,np.zeros(45)]
        out=decode(r,val,4,np.arange(6))
        self.assertEqual(out[-1],2)
        self.assertEqual(np.sum(np.diff(out)!=0),2)
        self.assertEqual(decode(r[:,::-1],val,1,np.arange(6))[-1],3)
        self.assertEqual(decode(r,val,0,[0,3,4])[-1],0)
        with self.assertRaises(ValueError):decode(r,val,1,[0,3,4])

    def test_aborted(self):
        r=np.c_[np.zeros(50),np.zeros(50)]
        r[:10,0]=.04
        r[10:20,1]=.04
        r[35:45,0]=.04
        self.assertTrue(np.all(decode(r,np.ones(50,bool),1,[0,1,2])==1))
        r[:,1]=0.
        r[10:14,0]=.04
        keep=np.ones(50,bool)
        keep[9]=False
        self.assertTrue(np.all(decode(r,keep,1,[0,1,2])==1))

    def sample(self):
        rng=np.random.default_rng(941)
        return dict(t=np.arange(90)*.5,turn=rng.normal(0,.1,90),valid=np.arange(90)!=23,
                    X=rng.normal(size=(90,88)),p=np.ones(91)*1000)

    def test_prefix(self):
        o=self.sample()
        q=rates(o)
        self.assertTrue((q>=0.).all())
        self.assertTrue((q[23]==0).all())
        for k in (1,6,14,27,65):
            sub={f:v[:k+(f=='p')] for f,v in o.items()}
            np.testing.assert_allclose(q[:k],rates(sub),atol=2e-6)

    def test_pressure_blind_and_cache_independent(self):
        o=self.sample()
        d={k:o['t'] for k in ('ref','t','valid','gps','turn','az','gyro')}
        m,s=strip(o,d)
        orig=rates(o)
        o['X'][:,86:]=np.nan
        o['p'][:]=-500.
        q,v=strip(o,dict(d,old=np.ones(90)*1e8,floor=np.ones(90)*3,new=np.full(90,np.nan)))
        np.testing.assert_array_equal(features(m),features(q))
        np.testing.assert_array_equal(orig,rates(o))
        np.testing.assert_array_equal(s['old'],v['old'])
        self.assertNotIn('floor',v)
        self.assertFalse(np.isfinite(q['p']).any())
        start=np.array([0.,0.,0.,1.])
        g={'levels':np.arange(4)}
        for k,x in proposals(m,start,g).items():
            np.testing.assert_array_equal(x,proposals(q,start,g)[k])

    def test_report(self):
        self.assertEqual(json.loads((HERE/'lock.json').read_text()),freeze())
        a=json.loads((HERE/'validation.json').read_text())
        self.assertEqual(a['all']['records'],48)
        self.assertEqual(a['natural']['records'],12)
        for key,row in a.items():
            for field in ('references','floor_count','pass5','pass3','missing'):
                if key=='all':
                    for k in ('integral','v3','linear'):
                        self.assertEqual(sum(a[q][k][field] for q in ('masked','natural')),row[k][field])
            total=row['integral']
            self.assertEqual(row['v3']['pass5']+row['paired_vs_v3']['joint_gain']-
                             row['paired_vs_v3']['joint_loss'],total['pass5'])
            self.assertEqual(sum(total[k] for k in ('pass5','wrong_xy_only','wrong_floor_only',
                              'wrong_both','missing')),total['references'])

    def test_unavailable_delta(self):
        from .confirm import report
        y=np.array([[0.,1.,1.,0.],[.3,1.,1.,1.],[1.5,1.,1.,1.],[4.,1.,1.,1.]])
        t=np.array([.5,1.,1.5])
        a=report(t,y,dict(origin=np.array([1.,1.])),dict(mock=np.eye(3)))['mock']
        np.testing.assert_array_equal(a[:,-1],[1,1,1])
        self.assertEqual(int(a[:,-2].sum()),0)
        np.testing.assert_array_equal(np.isfinite(a[:,0]),[False,True,False])

    def test_links(self):
        from .confirm import reconcile
        a=np.zeros(55)
        b=a.copy()
        b[28:]=1
        x=np.zeros((55,2))
        x[:,0]=np.minimum(5.,np.maximum(0.,(np.arange(55)-17)*.5))
        links={(0,1):[(0j,5+0j,10.)]}
        np.testing.assert_array_equal(reconcile(a,b,x,[0,1],{}),a)
        np.testing.assert_array_equal(reconcile(a,b,x,[0,1],links),b)
        np.testing.assert_array_equal(reconcile(a,b,x+100,[0,1],links),a)
        a[34:]=1
        for k in (17,27,29,40):
            np.testing.assert_array_equal(reconcile(a[:k],b[:k],x[:k],[0,1],links),b[:k])

    def test_transfer(self):
        from .transfer import manifest
        self.assertEqual(json.loads((HERE/'lock_2018.json').read_text()),manifest())
        row=json.loads((HERE/'transfer_2018.json').read_text())
        for model in ('v3','hybrid','integral','measured'):
            for field in ('references','floor_count','pass5','pass3','missing','exact_delta'):
                self.assertEqual(row['all'][model][field],sum(row[k][model][field] for k in ('first60','later')))
        self.assertEqual(row['all']['measured']['references'],177)
        self.assertEqual(row['all']['measured']['pass5'],57)
        self.assertEqual(row['all']['measured']['floor_count'],177)
