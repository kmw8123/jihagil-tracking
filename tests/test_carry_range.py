"""Synthetic paths and saved controls only. No measured data required."""
import json
import unittest
import numpy as np

from carry_range import study as s


def path(d,v,ok=None):
    d = np.asarray(d,complex)
    p = np.r_[0j,d.cumsum()]
    mask = np.ones(len(d),bool) if ok is None else ok
    return s.prepare(p,mask,{k:np.asarray(v,complex) for k in s.reference.BASE if k!='still'})


class RangeTest(unittest.TestCase):
    def test_inclusive_boundaries(self):
        d = np.ones(10)
        row = s.group([path(d,d)])
        s.verify_group(row)
        r = row['endpoint']
        self.assertEqual([r[k]['n'] for k in s.BANDS],[3,2,5,7,10])
        self.assertEqual(r['all']['methods']['still']['pass5'],5)
        self.assertEqual(r['over5']['methods']['corrected']['better'],5)
        self.assertEqual(r['over3']['methods']['corrected']['net_pct'],0)

    def test_signed_radial_and_transverse(self):
        for heading in [1,-1,1j,-1j,np.exp(.7j)]:
            actual = np.full(4,heading*5)
            predicted = np.full(4,heading*(2-4j))
            r = s.metric(actual,predicted,True)
            self.assertEqual((r['along'],r['absolute_along'],r['across']),(-3,3,4))
            self.assertEqual((r['mae'],r['better'],r['worse']),(5,0,0))
        with self.assertRaises(ValueError):
            s.metric(np.array([3]),np.array([4]),True)

    def test_return_path_can_hide_motion(self):
        d = np.r_[np.ones(5),-np.ones(5)]
        row = s.group([path(d,d)])
        s.verify_group(row)
        r = row['window']['moving']
        self.assertEqual(r['average_net_m'],0)
        self.assertEqual(r['average_path_m'],10)
        self.assertIsNone(r['methods']['still']['net_pct'])
        self.assertEqual(r['methods']['corrected']['path_estimate_pct'],100)
        self.assertEqual(r['methods']['still']['path_estimate_pct'],0)
        self.assertEqual(row['window']['moving_over3']['n'],0)

    def test_missing_reference_does_not_reset_prediction(self):
        p = np.arange(26,dtype=complex)
        p[5] = np.nan
        ok = np.isfinite(np.diff(p))
        a = s.prepare(p,ok,{k:np.full(25,.5) for k in s.reference.BASE if k!='still'})
        row = s.group([a])
        s.verify_group(row)
        self.assertEqual(a['endpoint']['corrected'][-1],12.5)
        self.assertEqual(row['excluded'],1)
        w = row['window']
        self.assertEqual((w['missing'],w['moving']['n'],w['tail_ticks']),(1,1,5))
        self.assertEqual(w['moving']['methods']['corrected']['path_error_pct'],50)
        with self.assertRaises(ValueError):
            s.prepare(p,~ok,{k:np.full(25,.5) for k in s.reference.BASE if k!='still'})

    def test_motion_cutoff_and_zero_intervals(self):
        r = s.group([path(np.full(10,.25),np.zeros(10)),path(np.zeros(10),np.zeros(10))])
        s.verify_group(r)
        self.assertEqual(r['window']['moving']['n'],1)
        self.assertEqual(r['window']['slower'],1)
        self.assertEqual(r['endpoint']['over3'],dict(n=0,records=0))
        r['window']['tail_ticks'] = 1
        with self.assertRaises(ValueError):
            s.verify_group(r)

    def test_saved_frozen_controls(self):
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        s.verify(doc)
        self.assertEqual(doc['pooled']['endpoint']['all']['n'],16833)
        doc['pooled']['endpoint']['over3']['n'] += 1
        with self.assertRaises(ValueError):
            s.verify(doc)
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        doc['source']['study.py'] = ''
        with self.assertRaises(ValueError):
            s.verify(doc)

    def test_no_pocket_extrapolation_and_range_coverage(self):
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        for modes in doc['groups'].values():
            for name,g in modes.items():
                if name.startswith('pocket_'):
                    self.assertEqual(g['endpoint']['over5']['n'],0)
        a = doc['pooled']['endpoint']
        self.assertEqual((a['over5']['n'],a['over5']['records']),(76,4))
        self.assertEqual((a['over3']['n'],a['over3']['records']),(4142,40))
        self.assertEqual(a['over5']['methods']['magnetic']['pass5'],29)
        self.assertEqual(a['over5']['methods']['magnetic']['worse'],46)
        self.assertGreater(a['over5']['methods']['magnetic']['mae'],a['over5']['average_net_m'])

    def test_reported_normalizations_are_ratios_of_sums(self):
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        rows = [doc['pooled']]+[g for modes in doc['groups'].values() for g in modes.values()]
        for g in rows:
            for row in [*g['endpoint'].values(),g['window']['moving'],g['window']['moving_over3']]:
                if not row['n']:
                    continue
                methods = row['methods']
                for v in methods.values():
                    self.assertAlmostEqual(v['mae'],v['net_pct']*row['average_net_m']/100.,delta=.00003)
                    if 'along' in v:
                        self.assertLessEqual(abs(v['along']),v['absolute_along'])
                        self.assertLessEqual(np.hypot(v['absolute_along'],v['across']),v['mae']+.00002)
                    if 'path_error_pct' in v:
                        self.assertAlmostEqual(v['mae'],v['path_error_pct']*row['average_path_m']/100.,
                                               delta=.00003)
                        self.assertEqual(methods['corrected']['path_estimate_pct'],
                                         methods['magnetic']['path_estimate_pct'])


if __name__=='__main__':
    unittest.main()
