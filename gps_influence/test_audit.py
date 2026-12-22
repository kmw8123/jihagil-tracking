import unittest
import numpy as np
from .audit import used, recent
from recovery.refresh import deduplicate


class Reports(unittest.TestCase):
    def test_deduplicate_and_usage(self):
        t=np.arange(.5,5.,.5)
        g=np.array([[.1,0,0,18],[.2,0,0,5],[.3,0,0,5],[1.,0,0,25],
                    [2.,0,0,51],[3.5,0,0,50],[9.,0,0,1.]])
        gps=deduplicate(g,t,0.)
        np.testing.assert_array_equal(gps[:,0],[.3,1.,2.,3.5])
        rank,pf=used(t,gps)
        np.testing.assert_array_equal(rank,[True,True,False,True])
        np.testing.assert_array_equal(pf,[True,False,False,True])

    def test_eligible_by_previous_tick(self):
        t=np.array([.5,1.,1.5])
        q=np.array([.3,.85,1.])
        out=recent(t,q,np.zeros((3,2)),np.array([.4,.8]),
                   np.array([[3.,4.],[0.,0.]]),np.array([1.,2.]))
        self.assertTrue(np.isinf(out[0]).all())
        np.testing.assert_allclose(out[1:],[[.45,5.,1.],[.2,0.,2.]])

    def test_no_report(self):
        x=recent(np.array([.5]),np.array([.5]),np.zeros((1,2)),np.empty(0),
                 np.empty((0,2)),np.empty(0))
        self.assertTrue(np.isinf(x).all())


if __name__=="__main__":
    unittest.main()
