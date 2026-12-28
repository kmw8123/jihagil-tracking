"""Synthetic checks for the AS4 diagnostic. No sensor or survey files required."""
from unittest import TestCase
from . import grade as g
import numpy as np


class GradeTests(TestCase):
    def test_reverse_and_repeat_have_the_same_endpoints(self):
        a=np.array([[0.,0.,0.],[2.,0.,1.],[1.,0.,2.],[0.,0.,0.],[2.,0.,1.]])
        q=[(0,1,'up'),(1,0,'down'),(1,2,'up'),(3,4,'up'),(0,3,'landing')]
        got=g.partition(a,q)
        self.assertEqual(got['later'],q[1:4])
        self.assertEqual(got['other_edges'],[q[2]])
        self.assertEqual(got['landing'],[q[4]])

    def test_first_geometry_fixed_and_internal_profile(self):
        xyz=np.array([[0.,0.,0.],[2.,0.,1.],[3.,0.,2.],[6.,0.,3.],
                      [10.,0.,4.],[11.,0.,5.],[15.,0.,6.]])
        r,sets,info=g.geometry(xyz,[(0,3,'up'),(3,6,'up')])
        self.assertEqual(r,2.)
        self.assertEqual(len(sets['other_edges']),1)
        self.assertEqual(info['profile']['both_outer_larger'],2)
        self.assertEqual(info['later']['ratio'],[3.,3.,3.])
        self.assertEqual(info['later']['projection_error_m']['mean'],3.)

    def test_time_bins_start_at_zero_and_gaps_are_missing(self):
        times=np.array([0,10,500,501,1500,1501],int)
        values=np.array([1000.,1001.,1002.,0.,990.,1020.])
        med=g.medians(times,values,1500)
        np.testing.assert_allclose(med,[1001.,np.nan,990.],equal_nan=True)
        when=np.array([-1,0,499,500,999,1000,1500,1501])
        result=g.lookup(med,when,1500)
        np.testing.assert_allclose(result,[np.nan,np.nan,np.nan,1001.,1001.,np.nan,990.,np.nan],
                                   equal_nan=True)

    def test_same_shift_is_applied_to_both_marks(self):
        ms=np.array([0,1500,2500,3500])
        y=np.arange(1000.,1007.)
        q=[(1,2,'up')]
        self.assertAlmostEqual(g.estimate(y,ms,q,1)[0],8434.5*np.log(1004./1006.))
        self.assertAlmostEqual(g.estimate(y,ms,q,-1)[0],8434.5*np.log(1000./1002.))
        for offset in (-2,2):
            self.assertTrue(np.isnan(g.estimate(y,ms,q,offset)[0]))

    def test_direction_zero_and_missing_have_distinct_denominators(self):
        x=np.array([2.,-2.,0.,np.nan])
        s=g.summarize(np.full(4,4.),np.full(4,2.),x,2.,False)
        self.assertEqual((s['total'],s['observed'],s['missing']),(4,3,1))
        self.assertEqual((s['ratio_count'],s['zero_height']),(2,1))
        self.assertEqual((s['direction_match'],s['within3']),(1,2))
        self.assertEqual(s['height_abs_m']['mean'],2.)
        self.assertEqual(s['ratio_abs']['mean'],0.)
        self.assertEqual(s['projection_abs_m']['maximum'],4.)

    def test_empty_barometer_and_landing(self):
        q=g.summarize(np.ones(3),np.zeros(3),np.full(3,np.nan),2.,True)
        self.assertEqual(q['missing'],3)
        self.assertIsNone(q['height_abs_m'])
        self.assertNotIn('ratio_abs',q)
        self.assertIsNone(q['implied_run_m'])
        a=g.summarize(np.ones(3),np.zeros(3),np.array([-.4,.5,np.nan]),2.,True)
        self.assertEqual(a['over_04m'],1)
        self.assertEqual(a['implied_run_m']['maximum'],1.)
