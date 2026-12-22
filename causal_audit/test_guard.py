"""Independent reset and offline numerical tests."""
import json
from pathlib import Path
import unittest
import numpy as np
from .isolated import isolated
from walking_signal.local import local


def read(name):
    return json.loads((Path(__file__).parent/(name+'.json')).read_text('utf8'))


def example():
    # Two near-equal peaks 6 m apart on the upper level. The only difference
    # between the two runs is the distribution BEFORE the level transition.
    pts=np.c_[[3.,30.,31.,32.,0.,6.,60.],np.zeros(7),[0.,0.,0.,0.,1.,1.,1.]]
    state=dict(prior=np.c_[np.full(15,3.),np.full(15,8.),np.r_[np.zeros(6),np.ones(9)]],
               v=np.zeros(15,complex))
    p=np.zeros((15,7))
    p[:6,0]=1.
    p[6:,4:7]=[.499,.500,.001]
    p[-1,4:7]=[.500,.499,.001]
    q=p.copy()
    q[:6,:4]=[0.,.3,.4,.3]
    return state,pts,p,q


class Reset(unittest.TestCase):
    def test_cross_floor_isolation(self):
        d,pts,p,q=example()
        a,b=[local(d,pts,r) for r in (p,q)]
        self.assertGreater(abs(a[-1]-b[-1]),1.)
        pa,pb=[isolated(d,pts,r) for r in (p,q)]
        np.testing.assert_allclose(pa[6:],pb[6:])
        after={k:x[6:] for k,x in d.items()}
        np.testing.assert_allclose(pa[6:],isolated(after,pts,p[6:]))

    def test_zero_mass_seeds(self):
        d,pts,p,_=example()
        d={k:x[6:] for k,x in d.items()}
        p=p[6:].copy()
        p[:,5]+=p[:,6]
        p[:,6]=0.
        moved=pts.copy()
        moved[0,0]=300.
        self.assertGreater(abs(local(d,pts,p)[-1]-local(d,moved,p)[-1]),1.)
        np.testing.assert_allclose(isolated(d,pts,p),isolated(d,moved,p))

    def test_same_score_different_frames(self):
        r=read('reset')
        for k in ('positive','reset'):
            self.assertEqual(r['paired'][k]['gained'],0)
            self.assertEqual(r['paired'][k]['lost'],0)
            self.assertEqual(r['changes'][k]['ticks'],56533)
            self.assertGreater(r['changes'][k]['display_over_m'],0)
            self.assertGreater(r['changes'][k]['max_display_m'],1.)
            self.assertEqual(r['scores']['all'][k]['pass5'],579)
        from .reset import signature
        self.assertEqual(r['hashes'],signature())

    def test_prefix_report(self):
        groups=read('prefix')
        self.assertEqual(sum(v['validation_records'] for v in groups.values()),63)
        self.assertEqual(sum(v['train_records'] for v in groups.values()),311)
        self.assertFalse(groups['2022']['pressure'])
        for v in groups.values():
            self.assertEqual(len(v['prefixes']),2)
            for cut in v['prefixes']:
                for key,val in cut.items():
                    if key.endswith('_max'):self.assertLess(val,1.e-6)
