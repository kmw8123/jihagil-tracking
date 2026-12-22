import unittest
import numpy as np
from field16 import memory
from uah_trial.compare import profile


class Memory(unittest.TestCase):
    def setUp(self):
        self.n = n = 161
        self.v = np.full(n,.65+0j)
        self.level = np.zeros(n)
        self.positions = np.cumsum(self.v)[:,None]+np.array([4.j,4.1j,3.9j,30j])
        self.p = np.broadcast_to([.9,.85,.8,.4],(n,4)).copy()
        self.cost = np.zeros_like(self.p)

    def test_consensus_and_reset(self):
        self.level[70:] = 1
        peaks = memory.clusters(self.positions,self.p,self.cost)
        pos,strength = memory.consensus(*peaks,self.level,self.v)
        self.assertEqual(strength[0],0)
        self.assertEqual(strength[70],0)
        self.assertTrue(np.all(strength[40:68]>.7))
        self.assertTrue(np.all(abs(pos[40:68].imag-4.)<.2))
        old = np.c_[np.cumsum(self.v.real),np.zeros(len(self.v)),self.level]
        out = memory.render(old,np.zeros(len(old)),self.v,pos,strength)
        profile(out)
        self.assertGreater(out[68,1],1.)
        np.testing.assert_array_equal(out[:,2],self.level)

    def test_pause_does_not_manufacture_evidence(self):
        peaks = memory.clusters(self.positions,self.p,self.cost)
        _,score = memory.consensus(*peaks,self.level,self.v*0.)
        self.assertFalse(score.any())

    def test_no_input_and_prefix(self):
        self.p[:40] = 0.
        z,p = memory.clusters(self.positions,self.p,self.cost)
        long = memory.consensus(z,p,self.level,self.v)
        self.assertFalse(long[1][:40].any())
        for k in (1,37,109,135):
            small = memory.consensus(z[:k],p[:k],self.level[:k],self.v[:k])
            np.testing.assert_allclose(small[1],long[1][:k],atol=1e-9)

    def test_reject_missing_data(self):
        self.p[-3,1] = np.nan
        with self.assertRaises(ValueError):
            memory.clusters(self.positions,self.p,self.cost)


if __name__=='__main__':
    unittest.main()
