"""Offline regression checks. Only artificial callbacks and frozen aggregate reports."""
import json
import unittest
import numpy as np
from signal_match.features import build
from slot_signal.features import dictionary
from .features import stripped,split_keys,paired_context,quality
from .fit import HERE,external,signature
from .validate import blend,lock,inputs as online,CASES
from .coverage import overlap,signature as coverage_signature
from .stream import lock as stream_lock
from .summary_stream import lock as summary_lock


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def synthetic():
    t = np.arange(.5,20.,.5)
    a = dict(time=np.array([.1,.4,.8,1.2,1.6,7.2,10.1,10.2,10.8]),
             source=np.array([1,2,0,0,0,1,2,1,0]),kind=np.array([0,0,1,1,1,0,0,0,1]),
             db=np.full(9,-61.),age=np.zeros(9))
    w,b = [a['time'][a['kind']==k] for k in (0,1)]
    aux = dict(WIFI=np.c_[w,0*w,0*w+2412,0*w-61],BLE4=np.c_[b,0*b-61],MAGN=np.empty((0,5)))
    return t,a,aux


class WifiTest(unittest.TestCase):
    def test_remove_all_ble_even_from_rolling_denominator(self):
        t,_,aux = synthetic()
        aux['BLE4'] = np.c_[t,0*t-61]
        acc = np.empty((0,4))
        mixed = build(t,acc,aux)
        pure = build(t,acc,dict(aux,BLE4=np.empty((0,2))))
        x,ready = stripped(mixed)
        y,valid = pure['combined']
        k = pure['field'][0].shape[1]
        n = (y.shape[1]-k)//2
        np.testing.assert_allclose(x,np.c_[y[:,:k+n-6],y[:,k+n:-6]])
        np.testing.assert_array_equal(ready,valid)
        self.assertTrue(np.any(mixed['combined'][1]&~ready))
        self.assertFalse(ready[-1])

    def test_separate_transmitters(self):
        t,a,_ = synthetic()
        keys = dictionary([a]*3)
        wk = split_keys([a]*3,keys)
        self.assertEqual(set(wk),{1,2})
        r,ok,rw,valid = paired_context(a,t,keys,wk)
        np.testing.assert_array_equal(rw,np.c_[r[:,:len(wk)],r[:,len(keys):len(keys)+len(wk)]])
        self.assertTrue(np.all(~valid|ok))
        self.assertFalse(valid[-1])

    def test_causality(self):
        t,a,aux = synthetic()
        keys = dictionary([a]*3)
        wk = split_keys([a]*3,keys)
        full = paired_context(a,t,keys,wk)
        z = quality(t,a,aux,keys,full[-1])[0]
        self.assertTrue((z[~full[-1]] == 0.).all())
        self.assertTrue(np.all((z>=0.)&(z<=1.)))
        self.assertTrue((z>0.).any())
        for i in (1,4,8,18,35):
            part = paired_context(a,t[:i],keys,wk)
            for original,short in zip(full,part):
                np.testing.assert_array_equal(original[:i],short)
            np.testing.assert_array_equal(z[:i],quality(t[:i],a,aux,keys,part[-1])[0])

    def test_variation_and_interpolation(self):
        self.assertEqual(overlap(np.array([3.,1.]),np.array([30.,10.])),0.)
        self.assertEqual(overlap(np.array([0.,1.]),np.array([1.,0.])),1.)
        u,v = np.eye(2),np.eye(2)[::-1]
        np.testing.assert_allclose(blend(u,v,[0.,1.]),[[1.,0.],[1.,0.]])
        with self.assertRaises(ValueError):blend(u,v,[.7,np.nan])

    def test_unapproved_split_rejected(self):
        with self.assertRaises(ValueError):online(('2022','test',0),None)
        with self.assertRaises(ValueError):external('2022','../../')
        with self.assertRaises(ValueError):external('2018','full')

    def test_live_parity(self):
        for key,signature_fn in [('stream',stream_lock),('summary_stream',summary_lock)]:
            self.assertEqual(read(key+'_lock'),signature_fn())
            streamed = read(key)
            self.assertEqual(sum(v['ticks'] for v in streamed.values()),35585)
            for yr,r in streamed.items():
                self.assertLessEqual(r['max_error'],1e-5)
                self.assertEqual(r['ticks'],read('coverage')[yr]['validation']['ticks'])
                self.assertEqual(r['records'],read('coverage')[yr]['validation']['records'])

    def test_frozen_signatures_and_aggregates(self):
        self.assertEqual(read('training_lock'),signature())
        self.assertEqual(read('validation_lock'),lock())
        self.assertEqual(read('coverage_lock'),coverage_signature())
        scores = read('validation')['scores']
        self.assertEqual(scores['all']['prior']['pass5'],595)
        self.assertEqual([scores['all'][k]['pass5'] for k in CASES],[595,591,601,597,599,600])
        self.assertEqual([scores['all'][k]['pass3'] for k in CASES],[500,499,501,496,497,499])
        for site in ('2018','2019','2020'):
            for k in CASES:
                self.assertEqual(scores[site][k],scores[site]['prior'])
        for yr in ('2022','2025'):
            train = read('training')[yr]
            hold = read('validation')['packets'][yr]
            cover = read('coverage')[yr]
            for part,row in (('train',train),('validation',hold)):
                self.assertEqual(cover[part]['ticks'],row['ticks'])
                self.assertEqual(cover[part]['records'],row['records'])
            self.assertEqual(cover['validation']['wifi_ready'],hold['wifi_ready'])
            self.assertEqual(cover['validation']['full_ready'],hold['original_ready'])
            self.assertEqual(cover['validation']['needs_ble'],hold['original_ready']-hold['wifi_ready'])
            self.assertTrue(0 <= hold['wifi_weight'] <= 1)
        for k in CASES:
            s = scores['all'][k]
            self.assertEqual(s['floor_count'],675)
            self.assertEqual(s['references'],691)
            self.assertEqual(s['pass5'],595+s['gain']-s['loss'])
            self.assertEqual(s['pass5'],sum(scores[year][k]['pass5'] for year in
                          ('2018','2019','2020','2022','2025')))


if __name__=='__main__':unittest.main()
