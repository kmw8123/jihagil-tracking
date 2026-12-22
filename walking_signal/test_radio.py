"""Regression checks for the absence of raw radio signals and online transitions."""
import json
import unittest
from xml.etree import ElementTree
import numpy as np
from .radio import HERE,withhold,lock,fallback
from .switch_check import lock as online_lock
from .chart import chart


class TestRadio(unittest.TestCase):
    def test_no_scans(self):
        x=np.array([[.5,1,0,-60],[.5,2,0,-80],[4.,1,0,-50],[30.1,1,0,-60],[31.,1,0,-60]])
        raw=dict(WIFI=x,BLE4=x[:,[0,3]])
        all_off=withhold(raw,0.,'none')
        self.assertFalse(len(all_off['WIFI']) or len(all_off['BLE4']))
        np.testing.assert_array_equal(withhold(raw,0.,'sparse')['WIFI'],x[[0,1,4]])
        np.testing.assert_array_equal(withhold(raw,0.,'cycle')['WIFI'],x[:3])
        self.assertEqual(len(raw['WIFI']),5)

    def test_fallback_is_exclusive(self):
        a=np.arange(8.).reshape(4,2)
        b=np.arange(12.).reshape(4,3)
        on=np.array([True,False,True,False])
        dummy=lambda n:np.zeros((n,3))
        z,p=fallback((dummy(2),a),(dummy(3),b),on)
        self.assertEqual(z.shape,(5,3))
        np.testing.assert_array_equal(p[on,:2],a[on])
        np.testing.assert_array_equal(p[~on,2:],b[~on])
        self.assertFalse(p[on,2:].any() or p[~on,:2].any())

    def test_validated_inputs(self):
        def read(key):return json.loads((HERE/(key+'.json')).read_text('utf8'))
        self.assertEqual(lock(),read('radio_lock'))
        self.assertEqual(online_lock(),read('switch_check')['hashes'])
        for r in read('switch_check')['cases'].values():
            self.assertGreater(r['changes'],0)
            self.assertLess(r['max_m'],1.e-5)
        s=read('radio')
        c=s['counts']
        self.assertEqual(c['none']['with_radio'],0)
        self.assertGreater(c['full']['wifi_times'],c['sparse']['wifi_times'])
        self.assertEqual(c['sparse']['ble_rows'],0)
        for key,results in s['scores'].items():
            v=results['all']['switch']
            self.assertEqual(v['references'],691)
            self.assertEqual(v['floor_count'],669)
            self.assertEqual(v['jumps_over_3m'],0)

    def test_report_chart(self):
        svg=(HERE/'result.svg').read_text('utf8')
        self.assertEqual(svg,chart())
        self.assertTrue(ElementTree.fromstring(svg).tag.endswith('svg'))
