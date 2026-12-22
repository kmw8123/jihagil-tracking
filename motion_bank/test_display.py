"""Regression, spectrum coverage and bounded online tests."""
import json
import unittest
import numpy as np
from .model import NAMES
from .test_bank import fixture
from .physical import Follow
from .coverage import allow,signature as coverage_sig
from .registered import Registered
from .outage import remove_fixes
from .outage_score import lock as outage_lock
from .display import signature as display_sig
from .steady import signature as steady_sig
from .prepare import HERE,ROOT,checksum,load


def read(name):
    return json.loads((HERE/f'{name}.json').read_text('utf8'))


class DisplayCheck(unittest.TestCase):
    def test_coverage(self):
        survey=np.array([[1.,0.,0.],[2.,0.,1.],[51.,0.,0.]])
        q=np.array([[1.,0.,0.],[26.,0.,0.],[0.,0.,1.],[45.,0.,0.],[10.,0.,2.]])
        np.testing.assert_array_equal(allow(q,survey,survey[:2]),[1,0,1,0,0])
        np.testing.assert_array_equal(allow(q,survey,survey[:0]),np.zeros(len(q),bool))
        with self.assertRaises(ValueError):allow(q,survey,survey+10.)

    def test_missing_tick_and_unregistered_floor(self):
        d,_,_,index=fixture()
        w=load(ROOT/'signal_match/ipin2018_combined.npz')
        n=len(w['classes'])
        points=np.c_[np.arange(n,dtype=float),np.zeros(n),np.ones(n)]
        x=Registered(catalog=np.vstack([points,[0.,0.,0.]]),index=index,model=(w,points),
                     rank=load(HERE/'rank.npz'),ref=0j,t0=0.)
        f=np.zeros(w['keep'].shape)
        for i in range(10):
            out=x.step(d['t'][i],d['prior'][i],d['v'][i],f,True)
            self.assertFalse(x.covered)
            np.testing.assert_allclose(out,d['prior'][i])
        with self.assertRaises(ValueError):x.step(9.,d['prior'][0],0j,f,True)

    def test_fresh_sustained_move(self):
        x=Follow(0j,True)
        for _ in range(3):self.assertEqual(x.step(0j,20j,0j,0.,True)['guarded'],0j)
        self.assertEqual(x.step(0j,20j,0j,0.,True)['guarded'],1.5j)
        self.assertLess(x.step(0j,20j,0j,-1.,True)['guarded'].imag,1.5)

    def test_gnss_ablated(self):
        a=dict(gps=np.ones((20,3)),floor=np.arange(20))
        b=remove_fixes(a)
        self.assertFalse(np.isfinite(b['gps']).any())
        self.assertTrue(np.isfinite(a['gps']).all())
        np.testing.assert_array_equal(a['floor'],b['floor'])

    def test_hashes(self):
        for name,fn in [('coverage_lock',coverage_sig),('outage_score_lock',outage_lock),
                        ('steady_lock',steady_sig),('display_lock',display_sig)]:
            self.assertEqual(read(name),fn())
        report=read('online_check')
        for k,h in report['hashes'].items():self.assertEqual(checksum(HERE/k),h)
        self.assertEqual(report['ticks'],sum(a['ticks'] for q in report['cases'].values() for a in q.values()))
        for group in report['cases'].values():
            for c in group.values():self.assertLess(max(c['max_delta_m'].values()),1e-5)

    def test_merged_metrics(self):
        detail=read('paired')['all']
        a=detail['remove_gps']
        self.assertEqual(sum(a.values()),691)
        for mode,change in [('normal','lost'),('denied','gained')]:
            for radio in ['field','combined']:
                r=read('steady_'+mode+'_'+radio)
                for name,score in r['scores']['all']['all'].items():
                    self.assertEqual(score['jumps_over_3m'],0)
                    self.assertEqual(score['pass5'],score['floor_count']-score['wrong_xy_only'])
                    self.assertEqual(score['references'],691)
                if radio=='combined':
                    self.assertEqual(r['scores']['all']['all']['control']['pass5'],a['both']+a[change])
        cover=read('coverage')['all']
        self.assertEqual(cover['missing_guard']['references'],691)
        for k in ('missing_raw','missing_guard','full'):
            self.assertEqual(cover[k]['gain']-cover[k]['loss'],cover[k]['pass5']-cover['prior']['pass5'])

    def test_missing_band_stream(self):
        report=read('registered_check')
        for k,h in report['hashes'].items():
            self.assertEqual(checksum(HERE/k),h)
        cases=report['results']
        self.assertEqual(set(cases),set(read('online_check')['cases']))
        self.assertEqual(sum(c['ticks'] for c in cases.values()),1200)
        disabled=sum(c['disabled'] for c in cases.values())
        self.assertGreater(disabled,0)
        self.assertLess(disabled,1200)
        for c in cases.values():
            self.assertLess(c['max_delta_m'],1e-5)

    def test_venue_figure(self):
        from .chart import chart
        from xml.etree import ElementTree
        svg=(HERE/'venues.svg').read_text('utf8')
        self.assertEqual(svg,chart())
        self.assertEqual(ElementTree.fromstring(svg).tag,'{http://www.w3.org/2000/svg}svg')
