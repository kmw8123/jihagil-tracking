"""Offline checks for temporal voting, display dynamics and the frozen comparison."""
import json
import unittest
import numpy as np
from .dense import dense
from .glide import Glide
from .realtime import chosen,lock as stream_lock
from .display import lock as display_lock
from .follow import HERE,lock as follow_lock


def read(n):
    return json.loads((HERE/(n+'.json')).read_text('utf8'))


class CheckControl(unittest.TestCase):
    def test_only_current_floor(self):
        p=np.array([[.8,.2,0.],[.9,.1,0.],[0.,.1,.9]])
        a=dict(prior=np.array([[2.,1.,0.],[0.,1.,0.],[7.,1.,1.]]),v=np.zeros(3,complex))
        cells=np.array([[1.,1.,0.],[8.,1.,0.],[5.,1.,1.]])
        open_,guard=dense(a,cells,p)
        self.assertAlmostEqual(open_[-1],5.+1j)
        self.assertAlmostEqual(guard[-1],7.+1j)
        np.testing.assert_allclose(dense(a,cells,np.zeros_like(p))[0],[2.+1j,1j,7.+1j])

    def test_single_scan_is_not_confirmation(self):
        pts=np.array([[3.,0.,1.],[2.,0.,1.],[1.,0.,1.]])
        p=np.tile([1.,0.,0.],(90,1))
        d=dict(prior=np.tile([5.,0.,1.],(90,1)),v=np.zeros(90,complex))
        raw,guard=dense(d,pts,p)
        np.testing.assert_allclose(raw,3.)
        np.testing.assert_allclose(guard,5.)

    def test_no_future(self):
        rng=np.random.default_rng(2542)
        n=133
        p=rng.random((n,7))
        pts=np.c_[rng.random((7,2)),np.zeros(7)]
        d=dict(prior=np.c_[rng.random((n,2)),np.zeros(n)],v=rng.random(n)*(.5+.3j))
        actual=dense(d,pts,p)
        for k in [1,50,61,80,130]:
            part={f:a[max(0,k-61):k] for f,a in d.items()}
            for z,q in zip(dense(part,pts,p[max(0,k-61):k]),actual):
                self.assertAlmostEqual(q[k-1],z[-1],places=7)

    def test_bounded(self):
        for mode in ('cap','single','adaptive'):
            view=Glide(0.,0j,mode)
            self.assertTrue(np.isnan(view.advance(.5,0.,np.nan,0j)).all())
            self.assertAlmostEqual(view.advance(1.,1.,2.,40.)[0],1.5,places=12)
            with self.assertRaises(ValueError):view.advance(2.,1.,2.,40.)

    def test_summary(self):
        self.assertEqual(read('follow_lock'),follow_lock())
        self.assertEqual(read('display_lock'),display_lock())
        self.assertEqual(read('live_lock'),stream_lock())
        r=read('display')
        s=r['scores']['all']
        candidates=[k for k,v in r['motion'].items() if k!='prior' and v['ratio']<=1.25
                  and v['reverse_pct']<=2. and s[k]['jumps_over_3m']==0]
        self.assertIsNone(r['selected'])
        self.assertEqual(candidates,[])
        self.assertEqual(chosen(),'step_align')
        follow=read('follow')
        s0=follow['scores']['all']
        self.assertEqual(chosen(),max(s0,key=lambda k:(s0[k]['pass5'],s0[k]['pass3'],-s0[k]['p90_m'])))
        for v in s.values():
            self.assertEqual(v['pass5']+v['wrong_xy_only']+v['wrong_both']+v['wrong_floor_only']+v['missing'],691)
            self.assertEqual(v['floor_count'],675)
            self.assertEqual(v['pass5']-v['gain']+v['loss'],579)
        for site,x in read('realtime').items():
            self.assertLessEqual(x['max_abs_delta'],1.e-5)
            for k in ('pass5','pass3','changes_joint','floor_count','p90_m'):
                self.assertEqual(x[k],follow['scores'][site][chosen()][k])

    def test_export(self):
        from survey_align.export import HERE as place,release,checksum
        manifest=json.loads((place/'release.json').read_text('utf8'))
        for yr,data in manifest.items():
            weights=release(yr)
            self.assertNotIn('points',weights)
            self.assertEqual(checksum(place/f'grid_{yr}.npz'),data['sha256'])
            self.assertEqual(weights['shape'][1],data['cells'])
            self.assertEqual(len(weights['start']),data['trees'])
