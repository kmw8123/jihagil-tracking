"""Offline API and accounting checks. No survey cache required."""
import json
import unittest
import numpy as np

from .data import job,omitted,HERE,YEARS
from .model import span
from .learn import train


def example():
    t=.5*np.arange(1,81)
    v=np.ones(len(t),complex)*.5
    return dict(t=t,gyro=v,direct=v,p=np.full(len(t),1000.),valid=np.ones(len(t),bool),
                prior=np.zeros((len(t),3)),legacy=v,absolute=2*v,relative=2*v,external_step=abs(v))


class BlindSpans(unittest.TestCase):
    def test_guard(self):
        for yr,j in [('2017',0),('2018',-1),('2025',72),('2022','train')]:
            with self.assertRaises(ValueError):
                job(yr,j)
        for yr,n in YEARS.items():
            self.assertEqual(job(yr,n-1)[1],'train')

    def test_all_paths_are_built_before_scoring(self):
        d=example()
        a=span(d,0.,40.,10.+2j,50.+2j,0)
        for v in a['paths'].values():
            np.testing.assert_allclose(v,10.+2j+d['t'])
        for use in a['gates'].values():
            np.testing.assert_array_equal(use,(d['t']>10.)&(d['t']<30.))

    def test_hidden_xy_floor_and_timestamp(self):
        d=example()
        def one(t,z,f):
            return next(omitted(d,np.array([0.,t,40.]),np.array([0j,z,40.+0j]),np.array([0,f,0])))
        baseline=one(20.,20.+0j,0)
        changed=one(20.,70.+3j,1)
        for k in baseline:
            if k.startswith('err_'):
                self.assertAlmostEqual(baseline[k],0.)
                self.assertAlmostEqual(changed[k],abs(50.+3j))
            elif k not in ('good_floor','away'):self.assertEqual(baseline[k],changed[k])
        self.assertFalse(changed['good_floor'])
        # Time chooses the last generated tick and cannot create a new point.
        self.assertAlmostEqual(one(20.49,20.49+0j,0)['err_cross'],.49)

    def test_unknown_floors_and_rejection(self):
        d=example()
        self.assertEqual(list(omitted(d,np.array([0.,20.,40.]),np.array([0j,20j,40j]),
                                      np.array([0,1,1]))),[])
        d['p'][40:]-=1.
        r=span(d,0.,40.,0j,40.+0j,0)
        self.assertFalse(r['gates']['strict'].any())
        self.assertFalse(r['gates']['cross'].any())
        self.assertTrue(r['gates']['legacy'].any())

    def test_reference_cannot_change_new_gates(self):
        d=example()
        a=span(d,0.,40.,0j,40.+0j,0)
        d['legacy']*=1j
        d['prior'][:]=np.nan
        b=span(d,0.,40.,0j,40.+0j,0)
        for k in ('strict','relaxed','cross','agree','tight','extended'):
            np.testing.assert_array_equal(a['gates'][k],b['gates'][k])
        self.assertFalse(b['gates']['legacy'].any())

    def test_omitted_site_not_used_in_training(self):
        pair=(np.arange(8).reshape(4,2)/10,np.ones(4,complex),1.8,2.)
        x,_=train({'a':[pair],'b':[pair]},'b')
        y,_=train({'b':[object()],'a':[pair]},'b')
        for k in x:np.testing.assert_array_equal(x[k],y[k])

    def test_aggregate_counts(self):
        report=json.loads((HERE/'scores.json').read_text('utf8'))
        m=report['omitted']
        c=report['adjacent']['all']
        self.assertEqual((c['walks'],c['adjacent'],c['triples']),(311,4032,3721))
        self.assertEqual((c['legacy_spans'],c['legacy_weak']),(552,2561))
        self.assertEqual((m['interior']['n'],m['interior']['floor']),(1143,1059))
        self.assertEqual(m['legacy']['legacy']['hit5'],512)
        self.assertEqual((m['cross']['cross']['hit5'],m['cross']['n']),(413,483))
        for group in m.values():
            for score in group.values():
                if not isinstance(score,dict) or not score:continue
                self.assertLessEqual(score['hit2'],score['hit3'])
                self.assertLessEqual(score['hit3'],score['hit5'])
                self.assertLessEqual(score['hit5'],group['floor'])
            self.assertLessEqual(group['floor'],group['n'])
        for role in ('strict','relaxed','legacy','tight','cross','agree','extended'):
            self.assertEqual(c[role+'_weak'],sum(report['adjacent'][yr][role+'_weak'] for yr in YEARS))
            self.assertLessEqual(c[role+'_short_weak'],c[role+'_weak'])

    def test_robustness(self):
        baseline=json.loads((HERE/'scores.json').read_text('utf8'))['omitted']
        robust=json.loads((HERE/'robustness.json').read_text('utf8'))
        for tag in ('cross','tight','combined','legacy'):
            key='legacy' if tag=='legacy' else 'cross'
            rows=[robust['all'][tag+'_'+s] for s in ('short','long')]
            self.assertEqual(sum(r['n'] for r in rows),baseline[tag]['n'])
            self.assertEqual(sum(r[key]['hit5'] for r in rows),baseline[tag][key]['hit5'])
            for s,r in zip(('short','long'),rows):
                self.assertEqual(r['n'],sum(robust[yr][tag+'_'+s]['n'] for yr in YEARS))
                self.assertLessEqual(r['at_least_5m_away']['n'],r['n'])


if __name__=='__main__':
    unittest.main()
