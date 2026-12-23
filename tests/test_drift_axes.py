"""Projection geometry, display causality and aggregate regression."""
import unittest
import numpy as np
from drift_axes import read
from drift_axes.audit import projection,components,axis_summary,recent
from drift_axes.verify import verify


class TestDriftAxes(unittest.TestCase):
    def test_geometry(self):
        z=np.array([-8+2j,10-1j,-3-9j,4+4j,8+7j])
        axis=np.full(5,2j)
        e=z*1j
        rotated,labels=projection(e,axis)
        np.testing.assert_allclose(rotated,z)
        np.testing.assert_array_equal(labels,[-1,1,2,0,1])
        s=axis_summary(dict(error=e),np.ones(5,bool),axis)
        self.assertEqual([s[k] for k in ('parallel_only5','side_only5','both5','neither5')],[2,1,1,1])
        with self.assertRaises(ValueError):
            projection(e,axis*0)

    def test_causal(self):
        v=np.ones(29,complex)
        level=np.r_[np.zeros(14),np.ones(15)]
        a=recent(v,level,12)
        self.assertEqual(list(np.where(a['reliable'])[0]),[12,13,26,27,28])
        v[13:]=100j
        for key,b in recent(v,level,12).items():
            np.testing.assert_array_equal(b[:13],a[key][:13])
        v[::2]=-1
        v[1::2]=1
        self.assertFalse(recent(v,level,12)['usable'].any())

    def test_components(self):
        d=components(np.array([19j,23j]),np.array([5j,15j,25j]),np.array([11j,7j]))
        np.testing.assert_allclose(d['inherited'],[0,4j])
        np.testing.assert_allclose(d['carry'],[1j,1j])
        np.testing.assert_allclose(d['correction'],[3j,-3j])
        np.testing.assert_allclose(d['cumulative'],[1j,-2j])

    def test_aggregate(self):
        doc=read('aggregate')
        verify(doc)
        doc['modes']['research']['multi']['outside']['axes']['recent']['ahead']+=1
        with self.assertRaises(ValueError):
            verify(doc)
