"""Train-only proxy checks. Raw records are never required by these tests."""
import unittest
import numpy as np
from future_risk import held as h


class HeldDisplays(unittest.TestCase):
    def test_folds_disjoint(self):
        for site in h.SITES:
            others = h.training_sites(site)
            self.assertNotIn(site,others)
            self.assertEqual(set(others),set(h.SITES)-{site})
        with self.assertRaises(ValueError):
            h.training_sites('unknown')
        for i in (-1,h.sv.rt.p.N[h.SITES[0]]):
            with self.assertRaises(ValueError):
                h.path(h.SITES[0],i)

    def test_modes_have_distinct_thresholds_and_require_confirmation(self):
        class Predictor:
            def predict(self,x):
                return np.full(len(x),.17)
        for mode in h.MODES:
            view = np.zeros((6,3))
            feeds = dict(v=np.zeros(len(view),complex))
            for key,value in dict(view=view,s=view+[4,0,0],q=np.zeros((3,8)),
                                  z=np.zeros((3,8),complex)).items():
                feeds[mode+'_'+key] = value
            y,n = h.screen(Predictor(),feeds,mode)
            np.testing.assert_array_equal(y[:2],view[:2])
            self.assertEqual(n,4 if mode=='phone' else 0)
            np.testing.assert_array_equal(y[:,2],view[:,2])

    def test_real_mark_time_only(self):
        w = dict(mark=np.array([[0,0,0,0],[.7,0,0,0],[1.,0,0,1],[1.7,0,0,0]]),
                 z=np.array([0,3,0,5]))
        scores = h.score(w,np.arange(4)*.5,np.zeros((4,3)))
        self.assertEqual(scores,dict(marks=3,floor=2,pass3=1,pass5=2))

    def test_fixed_aggregates(self):
        d = h.read('held')
        self.assertEqual(d['source'],h.version())
        self.assertEqual((d['walks'],d['ticks']),(311,139021))
        self.assertEqual(sum(x['fit_rows'] for x in d['sites'].values()),4*294559)
        for site,x in d['sites'].items():
            self.assertEqual(x['fit_sites'],list(h.training_sites(site)))
            self.assertEqual(x['walks'],h.sv.rt.p.N[site])
        for mode in h.MODES:
            self.assertEqual(d['total'][mode]['marks'],4032)
            for key,v in d['total'][mode].items():
                self.assertEqual(v,sum(x['scores'][mode][key] for x in d['sites'].values()))


if __name__=='__main__':
    unittest.main()
