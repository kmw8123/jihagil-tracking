"""Synthetic packet and frozen aggregate tests. Requires no data cache."""
from pathlib import Path
import json
import unittest
import numpy as np
from .run import HERE,CASES,mask,lock,one


def sample():
    t = np.array([.25,.25,6.,30.,30.25,31.,35.,60.25,60.5,90.3])
    b = np.array([.25,10.,21.,34.,61.])
    raw = dict(WIFI=np.c_[t,t,t,t], BLE4=np.c_[b,b], MAGN=np.zeros((0,5)))
    reg = dict(time=np.r_[t,b],kind=np.r_[np.zeros(len(t)),np.ones(len(b))])
    return raw,reg


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


class BudgetTest(unittest.TestCase):
    def test_scan_boundaries_and_duplicates(self):
        a,b = sample()
        o,r = mask(a,b,0.,'sparse')
        np.testing.assert_array_equal(o['WIFI'][:,0],[.25,.25,30.25,60.25,90.3])
        np.testing.assert_array_equal(r['time'],o['WIFI'][:,0])
        self.assertFalse(len(o['BLE4']))
        self.assertFalse(r['kind'].any())

    def test_separate_ble(self):
        a,b = sample()
        for case in ('sparse','sparse_ble','wifi','wifi_nofloor','none'):
            o,r = mask(a,b,0.,case)
            for k,name in enumerate(('WIFI','BLE4')):
                np.testing.assert_array_equal(o[name][:,0],r['time'][r['kind']==k])
            self.assertEqual(len(o['BLE4']),len(a['BLE4']) if case=='sparse_ble' else 0)
        o,r = mask(a,b,0.,'anonymous')
        self.assertFalse(len(r['time']))
        for k in a:
            np.testing.assert_array_equal(o[k],a[k])

    def test_prefix_independence(self):
        a,b = sample()
        for k in CASES:
            obs,reg = mask(a,b,0.,k)
            for end in (0.,.3,12.,30.,35.,63.):
                aa = {key:z[z[:,0]<=end] for key,z in a.items()}
                bb = {key:z[b['time']<=end] for key,z in b.items()}
                u,v = mask(aa,bb,0.,k)
                for key in obs:
                    np.testing.assert_array_equal(u[key],obs[key][obs[key][:,0]<=end])
                for key in reg:
                    np.testing.assert_array_equal(v[key],reg[key][reg['time']<=end])

    def test_partition(self):
        with self.assertRaises(ValueError):one(('2022','test',0))
        with self.assertRaises(ValueError):mask(*sample(),0.,'invalid')

    def test_frozen_reception(self):
        self.assertEqual(read('validation_lock'),lock())
        r = read('validation')
        counts = r['reception']['all']
        for case in CASES:
            k = counts[case]
            self.assertEqual(k['ticks'],56533)
            self.assertEqual(k['mag_gap'],counts['prior']['mag_gap'])
            self.assertLessEqual(k['gyro'],k['mag_gap'])
            self.assertEqual(sum(r['reception'][yr][case]['registered'] for yr in
                             ('2018','2019','2020','2022','2025')),k['registered'])
        for k in ('wifi','wifi_nofloor','sparse','none'):
            self.assertEqual(counts[k]['ble_packets'],0)
        for k in ('none','anonymous'):
            self.assertEqual(counts[k]['registered'],0)
            self.assertEqual(counts[k]['gyro'],0)
        self.assertEqual(counts['none']['current_radio'],0)
        self.assertEqual(counts['sparse']['wifi_callbacks'],counts['sparse_ble']['wifi_callbacks'])
        self.assertEqual(counts['sparse_ble']['ble_packets'],counts['prior']['ble_packets'])

    def test_frozen_scores(self):
        r = read('validation')['scores']
        self.assertEqual(r['all']['prior']['pass5'],614)
        self.assertEqual(r['all']['prior']['pass3'],516)
        for group,scores in r.items():
            if group in ('2018','2019','2020'):
                self.assertEqual(scores['prior'],scores['wifi'])
                self.assertEqual(scores['sparse'],scores['sparse_ble'])
            for k,row in scores.items():
                ref = 'prior' if k in ('prior','wifi') else 'no_floor_radio'
                self.assertEqual(row['floor_count'],scores[ref]['floor_count'])
                self.assertEqual(row['pass5']+row['wrong_xy_only'],row['floor_count'])
                self.assertEqual(row['pass5'],scores['prior']['pass5']+row['gain']-row['loss'])
                self.assertEqual(row['jumps_over_3m'],0)
                if group=='all':
                    self.assertEqual(row['references'],691)
                    self.assertEqual(row['level_changes'],98)


if __name__=='__main__':unittest.main()
