import unittest
import numpy as np
from screen_shift import audit as a, verify, read


class Geometry(unittest.TestCase):
    def test_clock_before_label(self):
        k,lag=a.aligned(np.array([.5,1.,1.5,2.]),np.array([[0.],[.99],[1.5],[2.]]))
        np.testing.assert_array_equal(k,[0,2,3])
        np.testing.assert_allclose(lag,[.49,0,0])
        with self.assertRaises(ValueError):
            a.aligned(np.array([.5,1.,1.5]),np.array([[0.],[.49],[1.9]]))

    def test_same_level_and_exact_radius(self):
        points=np.array([[3.,4.,1.],[0.,0.,2.]])
        np.testing.assert_array_equal(a.near(points,np.array([0j,0j,-.01j]),np.array([1.,0.,1.])),
                                      [True,False,False])

    def test_orientation(self):
        def path(items):
            return np.array([[i,x,0.,1.] for i,x in enumerate(items)],float)
        index=a.edges([path([1,2,3])])
        flags=a.categories(index,path([1,2,1,3,4]))
        for i,k in enumerate(('forward','reverse_only','endpoints_only','unseen_endpoint')):
            np.testing.assert_array_equal(flags[k],np.arange(4)==i)
        self.assertTrue(a.categories(index,path([3,2,1]))['route_seen'].all())


class Aggregates(unittest.TestCase):
    def test_report(self):
        verify.verify()

    def test_shifted_clock(self):
        q=read('report')
        q['sets']['train']['max_lag_s']=.8
        with self.assertRaises(ValueError):
            verify.verify(q)

    def test_impossible_gain(self):
        q=read('report')
        q['sets']['validation']['modes']['research']['all']['screen_to_view_gain']+=1
        with self.assertRaises(ValueError):
            verify.verify(q)

    def test_excess_options(self):
        q=read('alternative')
        q['training']['phone']['new_options']=q['training']['phone']['unreachable']+1
        with self.assertRaises(ValueError):
            verify.alternative(read('report'),q)
