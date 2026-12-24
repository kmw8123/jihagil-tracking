"""Synthetic geometry, causal checks and published counts. No source recordings."""
import json
import unittest

import numpy as np

from carry_cap import study as m
from carry_cap.records import Walk


def example(dataset,t,x,valid=None):
    t = np.asarray(t,float)
    xy = np.c_[x,np.zeros_like(t)]
    stream = np.c_[t,np.zeros((len(t),3))]
    ok = np.ones(len(t),bool) if valid is None else valid
    return Walk(dataset,'example',0,t,xy,ok,stream.copy(),stream.copy())


def score(x):
    xy = np.c_[x,np.zeros(len(x))]
    ok = np.isfinite(xy[:,0])
    xy[~ok,:] = np.nan
    row = m.distances(xy,ok[:-1] & ok[1:],np.zeros(len(x)-1,bool))
    return m.summarize([row])


class CarryCapTest(unittest.TestCase):
    def test_exact_limit_and_strict_thresholds(self):
        clean = score(1.5*np.arange(13.))
        self.assertEqual(clean['optical']['over'],0)
        self.assertEqual(clean['display']['lag_ticks'],0)
        fast = score(2.*np.arange(13.))
        self.assertEqual(fast['optical']['longest_over'],12)
        d = fast['display']
        self.assertEqual((d['n'],d['max_m'],d['outside_3m'],d['outside_5m']),(12,6.,6,2))

    def test_turning_and_catching_up(self):
        xy = np.array([[0,0],[3,4],[.9,1.2],[.9,1.2]])
        p = m.follow(xy)
        np.testing.assert_allclose(p[1:],[ [.9,1.2] ]*3)
        m.verify_display(xy,p)
        stopped = score([0.,2.,4.,4.])
        self.assertEqual(stopped['display']['lag_ticks'],2)
        np.testing.assert_array_equal(m.follow(xy[:2]),p[:2])

    def test_gap_bound_spans_missing_ticks(self):
        x = score([np.nan,0.,np.nan,4.,4.])
        self.assertEqual(x['optical']['n'],1)
        self.assertEqual(x['display']['n'],2)
        self.assertEqual(x['display']['max_m'],1.)
        with self.assertRaises(ValueError):
            m.follow(np.array([[0.,np.nan]]))

    def test_tyrex_interior_dropout(self):
        t = np.arange(61)/60.
        valid = np.ones(len(t),bool)
        valid[15] = False
        w = example('Tyrex',t,t,valid)
        xy,eligible,_ = w.grid()
        np.testing.assert_array_equal(eligible,[False,True])
        np.testing.assert_array_equal(xy[:,0],[0.,.5,1.])
        self.assertTrue(np.isnan(w.grid(.25)[0][0]).all())

    def test_wu_no_future_or_stale_point(self):
        w = example('WU',[0.,.48,.501,.979,1.001],[0.,1.,2.,3.,4.])
        xy,eligible,_ = w.grid()
        self.assertEqual(xy[1,0],1.)
        self.assertTrue(np.isnan(xy[2]).all())
        np.testing.assert_array_equal(eligible,[True,False])

    def test_duplicate_coordinates_or_sensors_rejected_across_modes(self):
        a = example('WU',[0.,.5,1.],[0.,1.,2.])
        seen = m.Unique()
        seen.add(a)
        a.mode = 'other'
        a.person = 99
        a.acc[:,1] += 1.
        with self.assertRaises(ValueError):
            seen.add(a)
        a.acc[:,1] -= 1.
        a.xy[:,0] += 2.
        with self.assertRaises(ValueError):
            seen.add(a)

    def test_estimate_without_pairs_keeps_denominator(self):
        xy = np.array([[0.,0.],[2.,0.],[2.,0.]])
        row = m.distances(xy,np.ones(2,bool),np.zeros(2,bool),np.array([1.]))
        r = m.summarize([row])
        self.assertEqual(r['optical']['n'],2)
        self.assertEqual(r['imu']['missing'],1)
        self.assertEqual(r['imu']['optical_over']['bias_m'],-1.)

    def test_published_aggregate(self):
        doc = json.loads(m.OUTPUT.read_text('utf8'))
        m.verify(doc)
        q = doc['groups']['Tyrex']['modes']['pocket_running']['primary']
        self.assertEqual((q['optical']['over'],q['optical']['n']),(1,230))
        self.assertEqual(q['display']['outside_3m'],0)
        q['optical']['n'] -= 1
        with self.assertRaises(ValueError):
            m.verify(doc)
        doc = json.loads(m.OUTPUT.read_text('utf8'))
        doc['source']['study.py'] = ''
        with self.assertRaises(ValueError):
            m.verify(doc)


if __name__=='__main__':
    unittest.main()
