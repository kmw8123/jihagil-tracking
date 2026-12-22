import json
import unittest
import numpy as np
from .extract import parse,target,HERE,YEARS
from .features import build
from .align import votes,shift
from .score import signature,lock,check
from .train import file,MODES,checksum
from .tree import infer


class SignalTests(unittest.TestCase):
    def test_public_schemas_and_drop_ids(self):
        for yr in YEARS:
            c = b'' if yr=='2018' else b'2447;'
            blob = b'MAGN;0.13;542.13;1;2;3;0\nWIFI;0.2;542.11;abc;ignore;'+c+b'-66;\n'
            q = parse(blob,yr)
            np.testing.assert_array_equal(q['MAGN'],[[.13,542.13,1,2,3]])
            np.testing.assert_array_equal(q['WIFI'],[[.2,542.11,0 if yr=='2018' else 2447,-66]])
            self.assertFalse(len(q['BLE4']))

    def test_split_guard(self):
        with self.assertRaises(ValueError):target(('2022','test',0))
        with self.assertRaises(ValueError):target(('2021','validation',0))
        with self.assertRaises(ValueError):target(('2025','train',-1))

    def test_causal_features(self):
        u = np.arange(1,1001)/50.
        t = np.arange(.5,20.1,.5)
        a = np.c_[u, np.sin(u),np.cos(u),np.full_like(u,9.8)]
        raw = dict(MAGN=np.c_[u,u+4000,20+u,np.sin(u)*12,30-np.cos(u)],
                   WIFI=np.array([[4.,4003.,2412.,-45.],[9.5,4009.,2452.,-80.],[10.1,4001.,2412.,-12.]]),
                   BLE4=np.array([[3.,-40.],[9.7,-75.],[10.0001,-17.]]))
        b = build(t,a,raw)
        short = build(t[:20],a[u<=10.],{k:v[v[:,0]<=10.] for k,v in raw.items()})
        for k in MODES:
            for e,f in zip(b[k],short[k]):np.testing.assert_allclose(e[:20],f,atol=1.e-8)

    def test_missing_and_rotation(self):
        t = np.arange(.5,12.,.5)
        z = np.arange(1,601)/50.
        a = np.c_[z,np.zeros((len(z),2)),9.8+np.cos(z)]
        aux = dict(MAGN=np.c_[z,z+100,20+z,z*2,z-10],WIFI=np.empty((0,4)),BLE4=np.empty((0,2)))
        x,_ = build(t,a,aux)['field']
        aux['MAGN'][:,2:4] = aux['MAGN'][:,[3,2]]*[1.,-1.]
        y,_ = build(t,a,aux)['field']
        np.testing.assert_allclose(x,y,atol=1e-5)
        aux['MAGN'] = np.empty((0,5))
        for _,ready in build(t,a,aux).values():self.assertFalse(ready.any())

    def test_no_stale_votes_on_floor_change(self):
        p = np.array([[0,0,0],[1,0,0],[2,0,1]],float)
        a = np.zeros((40,3));a[20:,2] = 1
        probs = np.zeros((40,3))
        probs[:,0] = np.linspace(.2,.8,40)
        probs[:,1] = 1.-probs[:,0]
        delta,w = votes(a,np.zeros(40,complex),p,probs)
        self.assertTrue(w[19]>.9)
        self.assertTrue((w[20:]==0.).all())
        r,q = votes(a[:20],np.zeros(20,complex),p,probs[:20])
        np.testing.assert_allclose(delta[:20],r)
        np.testing.assert_allclose(w[:20],q)

    def test_repeated_scan_and_speed_limit(self):
        t = np.arange(.5,20.5,.5)
        p = np.array([[44.,0.,0.]])
        a = np.zeros((len(t),3))
        delta,w = votes(a,np.zeros(len(t),complex),p,np.ones((len(t),1)))
        self.assertFalse(w.any())
        a[21] = np.nan
        out = shift(a,delta,np.ones(len(t)),t,0.,0j)
        self.assertTrue(np.isnan(out[21]).all())
        self.assertLessEqual(np.nanmax(abs(np.diff(out[:,0]))),1.50001)

    def test_weights_and_results(self):
        self.assertEqual(lock(),json.loads((HERE/'training_lock.json').read_text()))
        self.assertEqual(signature(),json.loads((HERE/'validation_lock.json').read_text()))
        models = json.loads((HERE/'training.json').read_text())['models']
        for yr in YEARS:
            for k in MODES:
                path = file(yr,k)
                self.assertEqual(checksum(path),models[yr][k]['sha256'])
                with np.load(path,allow_pickle=False) as data:
                    w = dict(data)
                pred = infer(w,np.zeros((2,int(w['mask']))))
                np.testing.assert_allclose(pred.sum(1),1.)
        stats = json.loads((HERE/'validation.json').read_text())
        check(stats)
        for group in stats.values():
            scores = group['all']
            for k,v in scores.items():
                self.assertEqual(v['gain']-v['loss'],v['pass5']-scores['prior']['pass5'])
                if k!='plain':
                    self.assertEqual(v['floor_count'],scores['prior']['floor_count'])
                    self.assertEqual(v['missing'],scores['prior']['missing'])
