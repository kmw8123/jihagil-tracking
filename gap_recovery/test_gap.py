"""Offline timing, geometry and report consistency tests."""
import unittest
import json
import numpy as np
from .model import KEYS,direction,positions,reliability
from .run import HERE,ROOT,lock


def track(n=112):
    # Straight motion along a corridor. One transient position error, two floors.
    v = np.full(n,.5+.1j)
    z = np.cumsum(v)
    level = np.zeros(n)
    level[n//2:] = 1
    prior = np.c_[z.real,z.imag,level]
    z[26:28] += 8j
    mag = np.ones(n,bool)
    radio = np.zeros(n,bool)
    radio[9:13] = True
    take = np.zeros(n,bool)
    take[35:39] = True
    return dict(z=z,prior=prior,pts=prior.copy(),p=np.eye(n),active=v,radio=radio,
                mag=mag,take=take)


def truncate(d,start,end):
    return {k:(v if k=='pts' else v[start:end]) for k,v in d.items()}


class GapTest(unittest.TestCase):
    def test_prefix(self):
        d = track()
        full,m = positions(d)
        for end in (1,5,12,27,37,46,60,74,98):
            z,part = positions(truncate(d,0,end))
            for key in KEYS:
                np.testing.assert_allclose(z[key],full[key][:end],rtol=0.,atol=1.e-9)
            for k,v in part.items():
                np.testing.assert_allclose(v,m[k][:end],atol=1.e-9)

    def test_innovation_and_reset(self):
        d = track()
        y,_ = positions(d)
        expected = np.cumsum(d['active'])
        err = abs(y['heading']-expected)
        self.assertLess(err[26],3.)
        np.testing.assert_allclose(err[56:],0.,atol=1.e-8)
        for k in KEYS:
            np.testing.assert_array_equal(y[k][d['take']],d['z'][d['take']])
            np.testing.assert_array_equal(y[k][d['radio']],d['z'][d['radio']])
        shifted = track()
        shifted['z'][:56] += 90j
        q,_ = positions(shifted)
        np.testing.assert_allclose(q['heading'][56:],y['heading'][56:],atol=1.e-8)

    def test_support_uses_only_active_floor(self):
        pts = np.array([[0.,0.,1.],[0.,0.,2.]])
        p = np.array([[0.,1.],[.5,.5]])
        q = reliability(pts,p,np.ones(2),np.zeros(2,complex))
        np.testing.assert_allclose(q,[0.,.5])
        with self.assertRaises(ValueError):reliability(pts,-p,np.ones(2),np.zeros(2,complex))

    def test_bearing(self):
        v = np.cumsum(np.ones(90)*.65)
        start = np.zeros(90,int)
        bias = direction(v*np.exp(.4j),v,np.ones(90),start)
        self.assertTrue(.18 < bias[-1] < .2)
        np.testing.assert_allclose(direction(-v,v,np.ones(90),start),0.)
        np.testing.assert_allclose(direction(v,v,np.ones(90),start),0.)

    def test_invalid_state(self):
        d = track()
        d['prior'][20] = np.nan
        d['z'][20] = np.nan
        outputs,meta = positions(d)
        self.assertFalse(meta['can_update'][20:23].any())
        for z in outputs.values():
            self.assertTrue(np.isnan(z[20]))
            self.assertTrue(np.isfinite(z[21:]).all())

    def test_totals(self):
        self.assertEqual(lock(),json.loads((HERE/'validation_lock.json').read_text('utf8')))
        a = json.loads((HERE/'validation.json').read_text('utf8'))
        for mode,score in [('full',618),('sparse',550),('none',532)]:
            r = a[mode]
            s = r['scores']['all']
            self.assertEqual(s['prior']['pass5'],score)
            for k in KEYS:
                row = r['targets'][k]
                self.assertEqual(s[k]['floor_count'],s['prior']['floor_count'])
                self.assertEqual(s[k]['jumps_over_3m'],0)
                self.assertEqual(row['pass5']-row['display_lost']+row['display_gained'],s[k]['pass5'])
                self.assertEqual(row['pass5'],r['targets']['prior']['pass5']+row['target_gain']-row['target_loss'])
                self.assertEqual(row['references'],691)
            g = r['groups']
            for groups in [('low_support','high_support'),('same','change'),
                           ('current_radio','after_radio','older_radio','no_prior_radio')]:
                self.assertEqual(sum(g.get(k,{}).get('n',0) for k in groups),691)


if __name__=='__main__':unittest.main()
