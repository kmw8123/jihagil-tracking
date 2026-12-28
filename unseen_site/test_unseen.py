import unittest, json
import numpy as np
from . import static_map as maps
from . import source as src
from . import run,metrics,model

class TestColdStart(unittest.TestCase):
    def test_known_start_and_clock(self):
        y=np.array([[0,0,0,1],[.50,0,0,1],[1.1,0,0,1],[2,0,0,2],[3,0,0,1],
                    [4,0,0,2],[5,0,0,1]],float)
        a=metrics.score(np.array([.5,1.25,2.,3.,4.,5.]),np.array([
            [5,0,1],[0,0,1],[3,0,1],[6,0,1],[9,0,1],[np.nan,0,1]]),y)
        r=metrics.stats([a])
        self.assertEqual([r[k] for k in ('points','hit5','hit3','xy_only','floor_only','both','missing')],
                         [6,1,0,1,1,1,2])
    def test_disjoint(self):
        self.assertFalse(src.TRAIN.keys()&src.VAL.keys() or src.EVAL.keys()&(src.TRAIN.keys()|src.VAL.keys()))
        self.assertNotIn('2020',src.TRAIN)
        with self.assertRaises(ValueError):list(src.files({'2017':25}))
    def test_new_signal_required(self):
        e=[(1.2,3j,1,-58),(2.1,5j,1,-60)]
        a=maps.observe(e,[1,1.5,2,2.5])
        self.assertEqual(a[:3],maps.observe(e[:1],[1,1.5,2]))
        self.assertIsNone(a[0]);self.assertIsNone(a[2])
        self.assertAlmostEqual(a[1][0],3j)
    def test_features_past_only(self):
        rng=np.random.default_rng(128)
        t=np.arange(-2,10.01,.02)
        a=np.c_[t,rng.normal(size=(len(t),3))+[0,0,9.81]]
        g=np.c_[t,rng.normal(0,.05,(len(t),3))]
        p=np.c_[t,np.full(len(t),1010.)]
        q=np.c_[t,np.zeros((len(t),3))]
        r=dict(ACCE=a,GYRO=g,PRES=p,GNSS=np.empty((0,4)))
        f=lambda:src.features(r,q,None,np.array([0.,1.,2.,-1.]))
        u=f()
        for v in (a,g,p,q):v[t>5,1:]+=3.
        b=f()
        n=np.sum(u['t']<=5)
        for key in ('phase','turn','x','energy'):
            np.testing.assert_allclose(u[key][:n],b[key][:n])
        np.testing.assert_allclose(model.predict(u,None,.25)[:n],model.predict(b,None,.25)[:n])
    def test_no_pressure(self):
        np.testing.assert_array_equal(model.floors(np.full(11,np.nan),-2,4),np.full(10,-2))
    def test_floor_image_registration(self):
        # Identical relative point, two floor-specific image centers and widths.
        a=np.ones((6,6));b=np.ones((6,12))
        a[3,3]=.4;b[3,6]=.9
        layers={-1:a,0:b}
        d=(layers,{-1:(0j,1,6,6),0:(10j,1,12,6)}, {})
        self.assertEqual(float(maps.wall(d,np.array([0j]),-1)[0]),.4)
        self.assertEqual(float(maps.wall(d,np.array([10j]),0)[0]),.9)
    def test_opportunity_attribution(self):
        q=run.read(src.HERE/'opportunities.json')['all']
        self.assertEqual(q['xy_only'],119)
        self.assertEqual(sum(q[a] for a in ('available_now','history_only','outside','unavailable')),119)
    def test_locked(self):
        self.assertEqual(run.signature(),run.read(src.HERE/'freeze_v3.json'))
        net={k:np.array(v['data'],dtype=v['dtype']) for k,v in run.read(src.HERE/'weights.json').items()}
        self.assertEqual(run.fit.digest(net),run.read(src.HERE/'fit.json')['model_hash'])
    def test_report(self):
        r=run.read(src.HERE/'report.json')
        self.assertTrue(all(distance>1 for distance in r['min_distance_km'].values()))
        for arm in run.ARMS:
            v=r['scores'][arm]
            self.assertEqual(v['all']['points'],607)
            for key in ('points','hit5','missing','transition','floor','hit3'):
                self.assertEqual(v['all'][key],sum(v[s][key] for s in src.EVAL))
        h=run.read(src.HERE/'historical.json')['external']['all']
        self.assertEqual([h[k] for k in ['hit5','xy_only','level_only','both','missing']],[452,119,30,4,2])
