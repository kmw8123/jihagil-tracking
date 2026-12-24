"""Synthetic and published-aggregate checks, no private data required."""
from hashlib import sha256
import json
import unittest
import numpy as np
from yaw_rebase.model import Atlas,clock,limit,parameters,positions,vector
from yaw_rebase.diagnostic import evaluate,fit_motion,match,max_rotation,scale_along,summary
from yaw_rebase.run import HERE,ROOT
from yaw_rebase.ceiling import single_scale,similarity,bounds


class YawRebase(unittest.TestCase):
    def test_turn_retroactively_updates_target_only(self):
        v=np.full(10,.75+0j)
        h=np.ones(len(v),complex)
        h[5:]=1j
        p=positions(v,h,{})
        self.assertAlmostEqual(p['forward'][-1],3.75+3.75j)
        self.assertAlmostEqual(p['rebase'][-1],7.5j)
        self.assertGreater(abs(np.diff(p['rebase'])).max(),5.)
        self.assertLessEqual(abs(np.diff(p['limited'])).max(),1.500001)
        q=positions(v[:5],h[:5],{})
        for k,r in q.items():
            np.testing.assert_array_equal(p[k][:5],r)
        np.testing.assert_allclose(p['limited'],limit(p['rebase']))

    def test_invalid_path(self):
        for bad in (np.array([]),np.array([1.,2.]),np.array([np.inf])):
            with self.assertRaises(ValueError):
                positions(np.ones(1),bad,{})
        with self.assertRaises(ValueError):
            limit(np.array([0.,1.]),0.)
        with self.assertRaises(ValueError):
            vector(np.array([.5]),np.zeros(4),{'GNSS':np.zeros((0,4))},{})
        with self.assertRaises(ValueError):
            positions(np.ones(4),np.ones(4),{'bad':dict(scale=1.,degrees_per_minute=90.)})

    def test_centres_and_angular_ceiling(self):
        p=np.array([0.,1.,1.,10.,10.,10.],complex)
        y=np.array([1j,8.,-1j,-10.-.4j,-10.+.4j,10j])
        self.assertEqual(max_rotation(p,y,2.),4)
        self.assertEqual(max_rotation(np.zeros(2),np.array([0.,5.]),5.),2)
        self.assertEqual(max_rotation(np.array([2j]),np.array([-7]),5.),1)
        np.testing.assert_array_equal(scale_along(np.array([1j,0.,-2]),np.array([3j,1.,1.])),[3.,0.,0.])
        # Every coarse scan of the circle must be dominated by the analytic bound.
        rng=np.random.default_rng(2)
        for _ in range(10):
            p=rng.normal(size=16)+1j*rng.normal(size=16)
            y=rng.normal(size=16)+1j*rng.normal(size=16)
            arc=np.exp(1j*np.linspace(-np.pi,np.pi,721))
            low=int(np.max((abs(p*arc[:,None]-y)<=.9).sum(1)))
            self.assertGreaterEqual(max_rotation(p,y,.9),low)

    def test_exact_synthetic_warp(self):
        t=np.arange(360)
        v=.54*np.exp(.04j*t)
        ix=np.arange(39,len(t),40)
        drift=-7.
        target=np.cumsum(v*np.exp(1j*np.deg2rad(drift)*clock(v)))[ix]
        solved,cal,_=fit_motion(v,ix,target*1j)
        self.assertAlmostEqual(cal[1],drift)
        np.testing.assert_allclose(solved['linear'],target*1j,atol=1.e-9)
        warped,_,_=fit_motion(v,ix,target*1.12j)
        np.testing.assert_allclose(warped['linear_scale'],target*1.12j,atol=1.e-9)
        self.assertGreater(abs(warped['static_scale']-target*1.12j).max(),.1)
        b=bounds(v,np.ones(len(v),complex),ix,target*1.12j)
        self.assertEqual(b['rotation_scale_drift'],len(ix))

    def test_annulus_ceiling(self):
        p=np.array([10.,10.,0.,0.])
        y=np.array([13j,15j,0.,3.])
        self.assertEqual(similarity(p,y,2.),3)
        self.assertEqual(single_scale(p,y,2.),1)
        self.assertEqual(single_scale(p,abs(y),2.),3)
        self.assertEqual(similarity(np.zeros(2),np.array([2.,4.]),2),1)
        self.assertEqual(similarity(np.array([10.]),np.array([2.]),5),0)
        rng=np.random.default_rng(419)
        for _ in range(12):
            p=rng.normal(size=12)+1j*rng.normal(size=12)
            y=rng.normal(size=12)+1j*rng.normal(size=12)
            g=rng.uniform(.75,1.3,1024)*np.exp(1j*rng.uniform(-np.pi,np.pi,1024))
            lower=int(np.max((abs(g[:,None]*p-y)<=.86).sum(1)))
            self.assertGreaterEqual(similarity(p,y,.86),lower)
            self.assertEqual(similarity(p,y,.86,1.,1.),max_rotation(p,y,.86))

    def test_offset_and_length_are_separate(self):
        v=np.ones(160,complex)*.5
        ix=np.array([19,89,159])
        obs=np.array([10.,45.,80.])*1.15j
        heading=np.full(len(v),1j)
        paths=positions(v,heading,{'x':dict(scale=1.15,degrees_per_minute=0)})
        stats=summary([evaluate(v,heading,ix,obs,paths)])
        self.assertEqual(stats['online']['x_scale']['cumulative_rmse'],0.)
        self.assertEqual(stats['online']['forward']['pass5'],1)
        self.assertEqual(stats['ceiling']['free_scale_5'],3)
        self.assertEqual(stats['ceiling']['free_rotation_5'],1)
        self.assertEqual(stats['diagnostics']['angular_sq']['mean'],0.)

    def test_own_session_removed(self):
        a=('2022','train',0)
        b=('2022','train',1)
        rows={a:(1.,10.),b:(1.2,-5.)}
        q=parameters(rows,None,a)
        self.assertEqual((q['walks'],q['scale'],q['degrees_per_minute']),(1,1.2,-5.))
        track=np.array([[0.,0.,0.,0.],[1.,.0002,0.,0.]])
        atlas=Atlas({a:track})
        v=np.full(160,.5+0j)
        np.testing.assert_array_equal(atlas.offset(a,track[0],v),1.)
        self.assertAlmostEqual(atlas.offset(b,track[0],v)[-1],1j)
        with self.assertRaises(ValueError):
            Atlas({('2022','validation',0):track})

    def test_at_or_before_only(self):
        np.testing.assert_array_equal(match(np.arange(.5,3.,.5),np.array([0.,.99,1.,2.8])),[0,1,4])
        with self.assertRaises(ValueError):
            match(np.array([.5,1.]),np.array([0.,.6,.7]))

    def test_ledger(self):
        docs={}
        for file in ('training','frozen','aggregate','ceiling'):
            d=json.loads((HERE/(file+'.json')).read_text('utf8'))
            docs[file]=d
            for name,value in d['source'].items():
                self.assertEqual(sha256((ROOT/name).read_bytes()).hexdigest(),value)
        self.assertEqual(docs['training']['models']['missing']['walks'],4)
        self.assertEqual(docs['frozen']['prediction_prefix_checks'],126)
        for part,expected,n in [('training',(4,307),4032),('development',(1,62),691)]:
            q=docs['aggregate'][part]
            self.assertEqual(tuple(q[k]['walks'] for k in ('natural','masked')),expected)
            self.assertEqual(sum(d['marks'] for d in q.values()),n)
            for name,record in q.items():
                c=docs['ceiling'][part][name]
                self.assertEqual(c['fixed_rotation'],record['ceiling']['single_rotation_5'])
                self.assertLessEqual(c['rotation_scale'],c['rotation_scale_drift'])
                self.assertLessEqual(c['rotation_scale_drift'],record['marks'])
                online=record['online']
                self.assertEqual(online['limited']['over_cap'],0)
                self.assertGreaterEqual(record['ceiling']['free_rotation_5'],online['rebase']['pass5'])
                self.assertGreaterEqual(record['ceiling']['free_scale_5'],online['rebase']['pass5'])
                for r in online.values():
                    self.assertEqual(online['forward']['pass5']+r['gain']-r['loss'],r['pass5'])
                    self.assertLessEqual(r['pass3'],r['pass5'])
        natural=docs['aggregate']['development']['natural']
        self.assertEqual((natural['marks'],natural['online']['forward']['pass5']),(9,0))


if __name__=='__main__':
    unittest.main()
