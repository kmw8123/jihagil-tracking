"""Synthetic regression and public aggregate checks only."""
import json
import unittest
import numpy as np

from floor_reflow import replay as rp, study


class Reflow(unittest.TestCase):
    def test_mapping_mask(self):
        x = np.array([[2.,4.,1.],[np.nan]*3])
        y = rp.with_level(x,np.array([2.,np.nan]))
        self.assertEqual(x[0,2],1.)
        self.assertEqual(y[0,2],2.)
        np.testing.assert_array_equal(x[:,:2],y[:,:2])
        for f in (np.array([1.]),np.array([2.,3.]),np.array([np.inf,np.nan])):
            with self.assertRaises(ValueError):
                rp.with_level(x,f)

    def test_switch_and_prefix(self):
        pts = np.array([[0,0,0],[0,1,0],[1,8,0],[1,9,0]])
        atlas = rp.wp.transition.Map(dict(points=pts,seen=np.ones(4),
                   links=np.array([[0,1],[2,3]]),count=np.ones(2)),dict(points=pts,centres=pts))
        base = np.zeros((50,3))
        base[17,:] = np.nan
        a = dict(base=base,v=np.zeros(len(base),complex))
        fresh = np.ones(len(base),bool)
        p = np.full((len(base),4),.25)
        same = base[:,2].copy()
        f = same.copy()
        f[20:] = 1.
        old = rp.screen(atlas,a,[p,p],fresh,same)
        new = rp.screen(atlas,a,[p,p],fresh,f)
        np.testing.assert_array_equal(new[:20],old[:20])
        np.testing.assert_array_equal(new[:,2],f)
        self.assertTrue(np.isnan(new[17]).all())
        self.assertGreater(new[-1,0],old[-1,0]+4.)
        self.assertTrue((np.abs(np.diff(new[20:,0]))<=1.50001).all())
        with self.assertRaises(ValueError):
            rp.screen(atlas,a,[p],fresh,f)

    def test_tradeoffs(self):
        e = np.array([[3.,1,0],[5.,1,1],[8.,1,1],[0.,0,0],[np.inf,0,0]])
        errors = {k:e.copy() for k in rp.ARMS}
        errors['trace_features'][:3,0] = [7.,5.,3.]
        info = study.summary(errors,np.ones(5,bool))
        self.assertEqual(info['missing'],1)
        self.assertEqual(info['scores']['trace_features'],dict(floor=3,joint3=1,joint5=2,horizontal5=3))
        self.assertEqual(info['changes']['trace--trace_features']['joint5'],dict(gain=1,loss=1))
        errors['trace_graph'][0,1] = 0.
        with self.assertRaises(AssertionError):
            study.summary(errors,np.ones(5,bool))

    def test_ledger(self):
        study.verify(json.loads(study.OUT.read_text('utf8')))


if __name__=='__main__':
    unittest.main()
