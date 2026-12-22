import unittest
import numpy as np

from uah_trial.compare import profile
from field16 import stable, model, sequence


class Stable(unittest.TestCase):
    def inputs(self,n=180):
        v = np.full(n,.5+0j)
        base = np.zeros((n,3))
        base[:,0] = v.real.cumsum()
        anchor = v.cumsum()+3j
        return base,np.full(n,45.),v,anchor,np.full(n,.95)

    def test_zero_support_and_isolated_outlier(self):
        base,age,v,p,weight = self.inputs()
        weight[:] = 0.
        weight[10] = 1.
        got = stable.render(base,age,v,(p,weight))
        np.testing.assert_array_equal(got,base)

    def test_persistent_recovery_and_prefix(self):
        base,age,v,p,weight = self.inputs()
        weight[70:] = 0.
        got = stable.render(base,age,v,(p,weight))
        self.assertGreater(got[30,1],2.)
        np.testing.assert_array_equal(got[160:],base[160:])
        profile(got)
        short = stable.render(base[:50],age[:50],v[:50],(p[:50],weight[:50]))
        np.testing.assert_array_equal(got[:50],short)

    def test_floor_change_clears_confirmation(self):
        s = stable.State()
        for i in range(10):
            s.step(np.zeros(3),20.,0j,1j,.95)
        self.assertIsNotNone(s.fix)
        s.step(np.array([0.,0.,1.]),20.,0j,1j,.95)
        self.assertIsNone(s.fix)

    def test_paired_query_cannot_see_twins(self):
        # All candidates in the same recording are also too close in time.
        t = np.arange(15)
        trail = sequence.Trail(t,np.zeros((15,11,3)),np.ones((15,11),complex),np.ones(15))
        q = model.Reference(trail,np.ones(15,complex),np.zeros(15))
        h = model.Reference(trail,np.ones(15,complex),np.ones(15))
        pairs = {(1,3):(q,q),(1,4):(q,q),(2,3):(h,h),(2,4):(h,h)}
        with self.assertRaisesRegex(ValueError,'overlaps'):
            model.fit(pairs,False)


if __name__=='__main__':
    unittest.main()
