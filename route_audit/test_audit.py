"""Synthetic geometry and accounting checks. No device or map data needed."""
from unittest import TestCase

from .audit import rays, chord_support, split_error, segments, summarize, contrast, METHODS
from scipy.spatial import cKDTree
import numpy as np


class AuditTests(TestCase):
    def test_straight_junction_and_parallel(self):
        a = np.arange(-15., 15.1, .25)
        u = np.column_stack((a, np.zeros_like(a)))
        c = np.zeros(2)
        self.assertEqual(rays(cKDTree(u), c, 6.), 2)
        self.assertEqual(rays(cKDTree(np.vstack([u,u[:, ::-1]])), c, 6.), 4)
        self.assertEqual(rays(cKDTree(u[:0]), c, 6.), 0)
        gap, parallel = chord_support(cKDTree(u), u[0], u[-1])
        self.assertFalse(parallel)
        self.assertLess(gap, .2)
        tree = cKDTree(np.vstack((u, u + [0, 4.])))
        self.assertTrue(chord_support(tree,u[0],u[-1])[1])
        self.assertIsNone(chord_support(cKDTree(u),u[0],u[4])[0])

    def test_split_error(self):
        self.assertAlmostEqual(split_error(10+0j,12+0j)[2],2.)
        self.assertAlmostEqual(split_error(10+0j,-10j)[3],np.sqrt(200))
        self.assertAlmostEqual(split_error(10+0j,-10j)[0],90.)
        self.assertLess(split_error(2+3j,2+3j)[4],1.e-10)

    def test_end_inclusive(self):
        state=dict(old=np.arange(1.,5.), az=np.ones(4), gyro=np.ones(4), valid=np.array([1,0,1,1]))
        v, s, ok=segments(state, np.arange(.5,2.1,.5), np.array([[0.],[1.],[2.]]))
        np.testing.assert_allclose(v, [1.5,3.5])
        np.testing.assert_allclose(s, [1.5,3.5])
        np.testing.assert_array_equal(ok, [False,True])

    def test_same_record_pairing(self):
        def row(i, tag, err):
            return dict(stream=i,tags={tag},errors={k:(err,True) for k in METHODS}, estimates={},
                        length=10.,dt=8.,coverage=.1,previous=7.,predicted_support=1.,local_error=3.)
        rows=[row(0,"x",6.),row(0,"y",1.),row(1,"y",9.)]
        self.assertEqual(contrast(rows,"x","y")["records"],1)
        self.assertEqual(contrast(rows,"x","y")["mean_difference_pp"],100.)
        out=summarize(rows)
        self.assertEqual(out["fail_both_supported"],2)
        self.assertEqual(out["trained"]["joint5"],1)
