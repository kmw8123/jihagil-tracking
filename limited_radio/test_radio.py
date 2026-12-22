"""Offline checks for reception routing, causality and matched outcomes."""
import json
import unittest
import numpy as np
from .learn import HERE,ROOT,filename,load,checksum,lock as training_lock
from .model import modalities,renewed,combine,dispatch
from .online_check import lock as stream_lock
from .validate import lock as validation_lock,predict


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


class Modes(unittest.TestCase):
    def test_independent_average(self):
        # History rows with Wi-Fi only do not dilute the BLE-only expert.
        x=np.zeros((18,17))
        x[:,0]=17
        x[:13,1]=100.
        x[13:15,8]=[52.,32.]
        x[:,9:]=1.e4
        wifi,ble,b=modalities(x,1)
        np.testing.assert_array_equal(wifi,np.arange(18)<13)
        self.assertEqual(int(ble.sum()),2)
        self.assertEqual(b[13,-1],52.)
        self.assertEqual(b[14,-1],42.)
        self.assertFalse(b[:,1].any() or b[:,9].any())
        for n in (4,13,14,18):
            for a,z in zip(modalities(x[:n],1),(wifi,ble,b)):
                np.testing.assert_allclose(a,z[:n])

    def test_wifi_gaps(self):
        obs=np.r_[np.ones(8,bool),np.zeros(11,bool),True,np.zeros(12,bool),np.ones(19,bool)]
        boost=renewed(obs)
        np.testing.assert_array_equal(np.flatnonzero(boost),np.arange(32,44))
        for n in (18,23,32,34,41):
            np.testing.assert_array_equal(renewed(obs[:n]),boost[:n])

    def test_exclusive_experts(self):
        p=np.eye(4)
        cell=np.zeros((4,3))
        cases=(cell,p),(cell,p),(cell,p)
        wifi=np.array([True,True,False,False])
        ble=np.array([True,False,True,False])
        selector=dispatch(*cases,wifi,ble)['specialist']
        np.testing.assert_array_equal(selector,[1,1,2,0])
        q=combine(*cases,selector)[1]
        np.testing.assert_array_equal(q.sum(1),np.ones(4))
        np.testing.assert_array_equal(np.argmax(q,axis=1),[0,1,10,7])
        np.testing.assert_array_equal(dispatch(*cases[:2],None,wifi,ble)['specialist'],[1,1,0,0])
        with self.assertRaises(ValueError):combine(*cases[:2],None,selector)

    def test_partitions_and_weights(self):
        with self.assertRaises(ValueError):filename('2019')
        with self.assertRaises(ValueError):predict(('2022','test',0))
        with self.assertRaises(ValueError):predict(('2017','validation',0))
        self.assertEqual(read('training_lock'),training_lock())
        self.assertEqual(read('validation_lock'),validation_lock())
        for year,meta in read('training').items():
            self.assertEqual(meta['hash'],checksum(filename(year)))
            model=load(filename(year))
            self.assertEqual(meta['cells'],model['shape'][1])
            self.assertTrue(all(a.dtype.kind in 'biuf' and np.isfinite(a).all() for a in model.values()))

    def test_online(self):
        r=read('online')
        self.assertEqual(r['hashes'],stream_lock())
        for cases in r['cases'].values():
            for m in cases.values():
                self.assertEqual(m['ticks'],sum(m['counts']))
                self.assertLess(m['max_abs'],1.e-5)
        self.assertGreater(r['cases']['2022']['specialist']['counts'][2],0)

    def test_paired_replays(self):
        report=read('validation')
        ref=json.loads((ROOT/'walking_signal/radio.json').read_text('utf8'))
        self.assertEqual(report['scores'].keys(),ref['scores'].keys())
        for case,rows in report['scores'].items():
            prev=ref['scores'][case]['all']['switch']
            prior=rows['all']['prior']
            for field in ('pass5','pass3','floor_count','median_m','p90_m'):
                self.assertEqual(prior[field],prev[field])
            for tag,r in rows['all'].items():
                self.assertEqual(r['references'],691)
                self.assertEqual(r['floor_count'],prior['floor_count'])
                self.assertEqual(r['pass5']-prior['pass5'],r['gain']-r['loss'])
                if case.endswith(('_wifi','_none','_sparse')) and tag=='specialist':
                    self.assertEqual(r,prior)
