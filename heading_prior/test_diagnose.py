"""Synthetic cases only. No building or sensor data needed."""
import sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from heading_prior import diagnose as d
import numpy as np

class PriorTests(unittest.TestCase):
    def setUp(self):
        self.obs=dict(t=np.arange(.5,8.1,.5),valid=np.ones(16,bool),turn=np.zeros(16),
            X=np.zeros((16,86)),y=np.array([[0.,1.,2.],[1.,1.,4.],[3.,1.,8.],
                                          [5.,1.,12.],[8.,1.,18.]]))
        self.meta=dict(site='dummy',floor='F1')

    def simulate(self):
        with patch.object(d,'speed',return_value=np.full(16,1.)),patch.object(
                d.localize,'field',return_value=(np.zeros((100,100)),0j)):
            return d.oracle(self.obs,self.meta,{},2)

    def test_threshold_and_reversal(self):
        y=np.array([[0.,1.,1.],[1.,2.,2.],[3.,-2.,1.]])
        self.assertEqual(d.first_mark(y),2)
        self.assertIsNone(d.first_mark(y[:2]))
        self.assertEqual(d.fix_rotation(1+0j,-3+0j),-1+0j)
        self.assertIsNone(d.fix_rotation(0j,3+0j))

    def test_rotation_only_no_reset_or_scale(self):
        self.assertEqual(d.first_mark(self.obs['y']),2)
        e,status,rad=self.simulate()
        self.assertEqual(status,'valid_heading')
        self.assertEqual(rad,3.)
        np.testing.assert_allclose(e['bearing'],[5.,8.])
        np.testing.assert_allclose(e['bearing_map_stride'],[5.,8.])
        np.testing.assert_allclose(e[d.BOUND],e['bearing'])

    def test_missing_heading_or_later_fix(self):
        self.obs['valid'][5]=False
        errors,status,_=self.simulate()
        self.assertEqual(status,'missing_heading_sample')
        self.assertTrue(all(np.isinf(a).all() for a in errors.values()))
        self.obs['valid'][5]=True
        self.obs['valid'][9]=False
        errors,_,_=self.simulate()
        self.assertTrue(np.isinf(errors['bearing'][0]))
        self.assertTrue(np.isfinite(errors['bearing'][1]))

    def test_no_future(self):
        e,_,_=self.simulate()
        self.obs['y'][-1,1:]=[123.,456.]
        self.obs['turn'][10:]=np.pi
        p,_,_=self.simulate()
        for k in e:self.assertAlmostEqual(e[k][0],p[k][0],places=10)

    def test_score_interval(self):
        e=d.stats(np.array([3.,5.,6.,np.inf]))
        self.assertEqual((e['n'],e['within3'],e['within5'],e['missing']),(4,1,2,1))

if __name__=='__main__':unittest.main()
