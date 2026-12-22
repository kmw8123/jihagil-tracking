import unittest
from types import SimpleNamespace
import numpy as np

from axis_walk import particles, terrain, combine, decision, live


class PlanTests(unittest.TestCase):
    def test_metric_frame(self):
        # The y axis of a raster points down. The site coordinates point up.
        image=np.zeros((4,terrain.SIDE,terrain.SIDE))
        image[2,206,210]=.76
        result=terrain.at(image,2,np.array([1.+1j,1.-1j,1.-300j]))
        np.testing.assert_array_equal(result,[.76,0.,0.])

    def test_peaks_remain_separate(self):
        points=np.array([-20.,21.,.1],complex)
        scores=np.array([.55,.35,.10])
        p,w=particles.peaks(points,scores)
        np.testing.assert_allclose(p,points,atol=.01)
        self.assertGreater(w[0],w[1])
        self.assertGreater(w[1],w[2])

    def test_plan_no_invalid_examples(self):
        with self.assertRaises(ValueError):
            terrain.fit(np.zeros((4,4)),np.ones(4))
        with self.assertRaises(ValueError):
            terrain.features(np.eye(2),np.eye(2),0.)

    def test_image_context(self):
        a=np.full((128,128),255,np.uint8)
        a[63:66]=0
        f=terrain.features(a,255-a,3.)
        self.assertEqual(f.shape,(terrain.SIDE,terrain.SIDE,21))
        self.assertTrue(np.isfinite(f).all())
        self.assertGreater(f[214,208,0],f[208,208,0])

    def test_training_displacement(self):
        z=np.arange(50)+1j
        f=np.arange(50)%4
        data=np.zeros((4,terrain.SIDE,terrain.SIDE,1))
        data[:,206,208::2]=1.
        x,y=terrain.pairs((z,f),data)
        self.assertEqual(float(y.sum()),50.)
        self.assertTrue((x[:50]==1.).all())
        self.assertLess(x[50:].mean(),.2)


class CoreTests(unittest.TestCase):
    def test_approach_uses_pressure_and_real_fixes(self):
        null=[np.nan,np.nan,np.nan]
        s=particles.CoreHistory()
        self.assertIsNone(s.tick(1,1002.,1j,null))
        self.assertIsNone(s.tick(1,1003.,3j,null))
        self.assertEqual(s.tick(2,1000.,7j,null),(3j,False))
        for p in (2.,3.,48.):
            self.assertIsNone(s.tick(2,999.,8j,[p,2.,10.]))
        self.assertEqual(s.tick(1,1000.,9j,[150.,0.,90.]),(3+2j,True))

    def test_expiry_carry_and_missing(self):
        s=particles.CoreHistory()
        s.tick(0,1000.,2j,[1.,1.,8.])
        for _ in range(55):
            s.tick(0,np.nan,4j,[np.nan]*3)
        self.assertEqual(s.tick(1,np.nan,9j,[np.nan]*3),(9j,False))


class TrackTests(unittest.TestCase):
    @staticmethod
    def model(seed=1):
        geo=SimpleNamespace(angle=np.exp(.45j),centre=15j,cores=np.array([15j,15j+25.]))
        return live.Tracker(geo,15j,None,np.array([1.,0.,0.,0.,0.]),'cloud',np.zeros(13),seed)

    @staticmethod
    def frame(j):
        return [(j*.5,15.,float(j>=16)),np.inf,.5,.5,0.,1.,.9,0.,1000.,
                [np.nan]*3,0j,0.,np.zeros(12,complex),np.zeros(12)]

    def test_reproducible_and_prefix(self):
        a,b=self.model(),self.model()
        long=np.array([a.tick(*self.frame(j))[0] for j in range(70)])
        short=np.array([b.tick(*self.frame(j))[0] for j in range(25)])
        np.testing.assert_array_equal(short,long[:25])
        np.testing.assert_array_equal(long[:,2],np.arange(70)>=16)
        self.assertTrue((np.linalg.norm(np.diff(long[:,:2],axis=0),axis=1)<=1.5000001).all())
        self.assertAlmostEqual(a.state.w.sum(),1.)
        self.assertTrue(np.isfinite(long).all())

    def test_reject_hidden_or_invalid_inputs(self):
        for j,value in ((1,-1.),(1,np.nan),(4,np.nan),(6,-1.),(7,1.01),(11,-3.),
                        (12,np.ones(12)),(13,np.ones(12))):
            inputs=self.frame(4)
            inputs[j]=value
            with self.assertRaises(ValueError):
                self.model().tick(*inputs)

    def test_score_reset(self):
        s=combine.Support()
        for j in range(10):
            x=s.tick([j,0.,0.],[j],[.7,.12],1.,np.inf,0.,0.)
        self.assertEqual(x[8],0.)
        self.assertEqual(x[9],0.)
        y=s.tick([15,2.,1.],[10],[.3,.10],0j,0.,0.,0.)
        # Evidence decays once per tick, including the first crossed tick.
        self.assertAlmostEqual(y[6],.96)
        self.assertEqual(y[8],0.)

    def test_train(self):
        rng=np.random.default_rng(5)
        a=rng.uniform(size=(200,13))
        target=a[:,6]-a[:,1]
        w=combine.fit(a,target)
        self.assertGreater(w[6],.3)
        self.assertLess(w[1],-.3)
        with self.assertRaises(ValueError):
            combine.fit(a[1:],target)

    def test_selection(self):
        r={m:dict(scores={k:dict(pass5=5,pass3=3,p90_m=9.) for k in decision.NAMES},
                  screens={k:dict(reverse_4=10) for k in decision.NAMES})
           for m in decision.PRIMARY}
        self.assertEqual(decision.choose(r)['view'],'prior')
        r['none']['scores']['trained']['pass5']=8
        self.assertEqual(decision.choose(r)['view'],'trained')
        r['full']['scores']['trained']['pass5']=4
        self.assertEqual(decision.choose(r)['view'],'prior')
