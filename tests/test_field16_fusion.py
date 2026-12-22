import unittest
import numpy as np
from field16 import fusion
from uah_trial.compare import profile


class Fusion(unittest.TestCase):
    def setUp(self):
        n = 51
        self.view = np.c_[.5*np.arange(n),np.zeros((n,2))]
        self.motion = np.full(n,.5+0j)
        self.signal = self.view[:,0,None]+np.array([7j,6.5j,7.25j])
        self.prob = np.full(self.signal.shape,.9)
        self.cost = np.zeros_like(self.prob)
        self.age = np.full(n,np.inf)

    def test_unavailable_field(self):
        y = fusion.render(self.view,self.age,self.motion,self.signal,0.*self.prob,self.cost)
        np.testing.assert_array_equal(self.view,y)

    def test_require_multiple_recent_observations(self):
        y = fusion.render(self.view,self.age,self.motion,self.signal,self.prob,self.cost)
        np.testing.assert_array_equal(y[:2],self.view[:2])
        self.assertGreater(y[-1,1],4.)
        profile(y)
        self.view[42:,2] = 1
        changed = fusion.render(self.view,self.age,self.motion,self.signal,self.prob,self.cost)
        self.assertLess(changed[42,1],y[42,1])
        np.testing.assert_array_equal(y[:42],changed[:42])

    def test_small_cluster_near_prior_can_outvote_far_one(self):
        hypotheses = np.array([1j,1.5j,42j,42.5j,43j])
        z,p = fusion.vote(hypotheses,np.full(5,.7),np.zeros(5),0j,6.)
        self.assertLess(abs(z),2.)
        self.assertGreater(p,0.)

    def test_missing_age(self):
        self.age[-1] = np.nan
        with self.assertRaises(ValueError):
            fusion.render(self.view,self.age,self.motion,self.signal,self.prob,self.cost)


if __name__=='__main__':
    unittest.main()
