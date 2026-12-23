"""Public-aggregate and causal training/online checks. No private paths or downloads."""
import unittest
import numpy as np
from radius_trail import display,history,train,verify,read


def trajectory(n=205):
    rng=np.random.default_rng(711)
    t=np.arange(n)*.5
    v=rng.uniform(.3,.7,n)*np.exp(1j*.016*t)
    x=v.cumsum()
    base=np.c_[x.real,x.imag,(t>=46)&(t<57)]
    z=x[:,None]+np.arange(2,10)[None,:]
    q=np.broadcast_to(np.linspace(.87,.10,8),z.shape).copy()
    return dict(t=t,base=base,v=v,z=z,q=q)


class Record:
    def __init__(self):
        self.x=[]

    def predict(self,x):
        self.x.append(x.copy())
        return np.where(x[:,16]>1.,.64,.08)


class Training(unittest.TestCase):
    def test_marker_weight(self):
        a=trajectory(36)
        a['q'][2:8,1:]=0.
        y=np.zeros((4,4))
        y[:,0]=[0.,1.,10.,13.05]
        y[-1,3]=1.
        z=np.array([0j,0j,9j,13j])
        x,score,w,total=train.samples(a,y,z)
        self.assertEqual(total['valid'],2)
        # t=10s has only three of the four historical seeds (the last looks back 12s).
        self.assertEqual(len(x),2+1+8+3)
        self.assertAlmostEqual(w.sum(),2.)
        np.testing.assert_allclose(w[:2],.5)
        np.testing.assert_allclose(score[[0,2],1],0.)
        self.assertEqual(x.shape[1],51)

    def test_real_mark_only(self):
        a=trajectory()
        y=np.zeros((2,4))
        y[1,0]=3.8
        z=np.array([0j,6j])
        first=train.samples(a,y,z)
        a['base'][8:,:2]=901.
        a['z'][8:]=300j
        last=train.samples(a,y,z)
        for x,y in zip(first[:3],last[:3]):
            np.testing.assert_array_equal(x,y)

    def test_step_utility(self):
        y=train.utility(np.array([0.,4.999,5.,5.001,20.,100.]))
        self.assertTrue((np.diff(y)<0).all())
        self.assertGreater(y[2]-y[3],.59)
        self.assertAlmostEqual(y[0],1.)


class Streaming(unittest.TestCase):
    def test_every_feature_and_decision(self):
        a=trajectory()
        n=len(a['t'])
        view,ranks,_=display.rerank(a,[Record(),Record()])
        m=Record()
        control=display.Tracker([m,Record()])
        seq=[control.tick(*frame) for frame in
             zip(a['t'],a['base'],a['v'],a['z'],a['q'],strict=True)]
        _,ok,x=history.features(history.tracks(a),np.arange(n))
        np.testing.assert_array_equal(np.vstack(m.x),x[ok])
        np.testing.assert_array_equal([k for _,k in seq],ranks['learned'])
        np.testing.assert_allclose([p for p,_ in seq],
                                   view['learned'][:,0]+1j*view['learned'][:,1],rtol=0.,atol=1.e-8)
        self.assertEqual(len(control.frames),61)
        self.assertEqual(x[77,0,-8],60.)
        self.assertEqual(x[92,0,-8],0.)

    def test_invalid_update_does_not_advance_clock(self):
        c=display.Tracker([Record(),Record()])
        base=np.zeros(3)
        z=np.zeros(8,complex)
        q=np.ones(8)
        c.tick(0.,base,0j,z,q)
        for args in [(1.,base,0j,z,q),(.5,base,np.nan,z,q),(.5,base,0j,z,-q),
                     (.5,base,0j,z[:7],q),(.5,base,0j,z+np.nan,q)]:
            with self.assertRaises(ValueError):
                c.tick(*args)
        self.assertEqual(c.last,0.)
        self.assertEqual(len(c.frames),1)
        self.assertEqual(c.tick(.5,base,0j,z,q),(0j,0))

    def test_plain_comparator(self):
        a=trajectory(40)
        a['q'][:]=0.
        a['base'][10:15,0]-=2.
        views,ranks,_=display.rerank(a,[Record(),Record()])
        for k,ids in ranks.items():
            self.assertFalse(ids.any())
            np.testing.assert_array_equal(views[k],views['smooth_only'])
        np.testing.assert_array_equal(views['prior'],a['base'])


class Aggregate(unittest.TestCase):
    def test_signed_counts(self):
        verify.verify()

    def test_duplicated_folds(self):
        f=read('folds-phone')
        f['sites']['2018'][0]['query']['walks']+=1
        with self.assertRaises(ValueError):
            verify.fitted('phone',f,read('fit-phone'))

    def test_fake_improvement(self):
        a=read('results-phone')
        a['values']['learned']['subsets']['multi']['hit']+=1
        with self.assertRaises(ValueError):
            verify.report('phone',a,read('follow-phone'))

    def test_candidate_counts(self):
        a=read('results-research')
        a['bounds']['past_only']+=1
        with self.assertRaises(ValueError):
            verify.report('research',a,read('follow-research'))


if __name__=='__main__':
    unittest.main()
