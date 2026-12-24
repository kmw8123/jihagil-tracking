"""Synthetic streams plus the anonymous public aggregate only."""
import unittest
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
from baseline_shift.stats import freeze,grade,validate,CATEGORIES


def sample(n,base=None,points=None,velocity=None):
    t=np.arange(n)*.5
    if base is None:
        base=np.zeros((n,3))
    if velocity is None:
        velocity=np.zeros(n,complex)
    if points is None:
        points=np.full((n,11),np.nan,dtype=complex)
    dist=abs(points-(base[:,0]+1j*base[:,1])[:,None])
    row,col=np.where((dist>.2)&(dist<=26.)&np.isfinite(base).all(1)[:,None])
    live=np.isfinite(base).all(1)
    reset=~(live[:-1]&live[1:]&(base[:-1,2]==base[1:,2]))
    begin=np.maximum.accumulate(np.where(np.r_[True,reset],np.arange(n),0))
    return freeze(t,velocity,dict(base=base,points=points,row=row,col=col,begin=begin))


class BaselineShift(unittest.TestCase):
    def test_disjoint_distance_bands_bad_floor_and_missing(self):
        x=np.zeros((8,3))
        x[:,0]=[3.,5.,8.,15.,15.01,25.,np.nan,1.]
        x[5,2]=2.
        r=sample(len(x),x)
        times=np.r_[-.1,r.t,r.t[-1]+1.]
        out=grade(r,times,np.zeros(len(times)),np.zeros(len(times),complex))
        self.assertEqual([out[k] for k in CATEGORIES],[2,1,1,1,1,1,3])
        self.assertEqual((out['pass3'],out['pass5'],out['same_wrong']),(2,3,3))

    def test_only_joint_points_pairing_and_preceding_displacement(self):
        p=np.full((6,11),np.nan,dtype=complex)
        p[0,0]=12.  # seed excluded from joint
        p[1,1]=9.
        p[2,3]=14.
        p[3,1]=32.
        p[4,1]=26.
        p[5,1]=.2
        v=np.zeros(6,dtype=complex)
        v[2]=2.
        d=sample(6,points=p,velocity=v)
        out=grade(d,d.t,np.zeros(6),np.array([12.,9.,14.,32.,26.,5.1]))
        self.assertEqual((out['same_wrong'],out['any_candidate'],out['eligible'],out['paired']),
                         (6,5,3,1))
        self.assertEqual((out['grid'],out['align'],out['extra']),(1,4,4))
        self.assertEqual((out['near_eligible'],out['mid_eligible'],out['far_eligible']),(0,2,1))
        self.assertEqual((out['paired_grid'],out['paired_align']),(1,0))

    def test_repeated_errors_use_adjacent_markers_only(self):
        s=sample(170)
        y=np.array([1.,13.,14.,26.,56.,87.])
        # Add a last tick to cover the last annotation.
        d=sample(len(s.t)+5)
        out=grade(d,y,np.zeros(6),np.array([6.,8.,1.,9.,-10.,-9.]))
        self.assertEqual((out['linked_12'],out['linked_30']),(3,4))
        self.assertEqual((out['after_miss_12'],out['repeat_12'],out['new_error_12']),(2,1,1))
        self.assertEqual((out['after_miss_30'],out['repeat_30'],out['parallel_30']),(3,2,1))

    def test_floor_return_breaks_trajectory_and_evidence(self):
        base=np.zeros((7,3))
        base[3,2]=1.
        p=np.full((7,11),np.nan,dtype=complex)
        p[:,1]=10.
        r=sample(7,base,p)
        out=grade(r,np.array([.5,2.]),np.zeros(2),np.array([10.,10.]))
        self.assertEqual((out['eligible'],out['paired'],out['linked_30']),(2,1,0))

    def test_future_invalid_and_rate_mismatch(self):
        p=np.full((5,11),np.nan,dtype=complex)
        p[:,3]=15.
        a=sample(5,points=p)
        p[-2:,3]=2.
        b=sample(5,points=p)
        for x,y in zip(a,b,strict=True):
            np.testing.assert_array_equal(x[:3],y[:3])
        with self.assertRaises(ValueError):
            grade(a,np.array([.5,.1]),np.zeros(2),np.ones(2))
        with self.assertRaises(ValueError):
            sample(3,velocity=np.array([0.,np.nan,0.]))

    def test_anonymous_summary(self):
        root=Path(__file__).resolve().parents[1]/'baseline_shift'
        doc=json.loads((root/'aggregate.json').read_text('utf8'))
        for name,value in doc['source'].items():
            self.assertFalse(Path(name).is_absolute())
            self.assertEqual(sha256((root/name).read_bytes()).hexdigest(),value)
        self.assertEqual(doc['prefix_checks'],20)
        for mode,x,y in [('research_research',3718,658),('phone_none',1532,584)]:
            group=doc['comparisons'][mode]
            for label,n,m,h in [('train',311,4032,x),('development',63,691,y)]:
                totals=group[label]['all']
                by_site=group[label]['sites']
                self.assertEqual((totals['walks'],totals['marks'],totals['pass5']),(n,m,h))
                self.assertEqual(set(by_site),set('2018 2019 2020 2022 2025'.split()))
                for part in [totals,*by_site.values(),group[label]['without_2022']]:
                    validate(part)
                for k,v in totals.items():
                    self.assertEqual(v,sum(site[k] for site in by_site.values()))
                    self.assertEqual(v,by_site['2022'][k]+group[label]['without_2022'][k])
            for k,rates in group['percent_all_marks'].items():
                mixed=sum(s['marks']/691*group['train']['sites'][site][k]/group['train']['sites'][site]['marks']
                          for site,s in group['development']['sites'].items())
                self.assertAlmostEqual(rates['train_at_development_weights'],100*mixed,delta=.00051)


if __name__=='__main__':
    unittest.main()
