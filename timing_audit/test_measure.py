"""Offline, generated data only. No archives or trained models needed."""
import unittest
from unittest.mock import patch
import numpy as np
from .measure import brackets, elapsed, success, counts
from signal_match.align import votes
from signal_match.confidence import alternatives
from signal_match.features import build


class Timing(unittest.TestCase):
    def test_no_future_and_expiry(self):
        t = np.array([1., 2.])
        q = np.array([.9, 1., 1.5009, 1.502, 1.99, 2., 3.])
        truth = np.zeros((len(q), 2))
        levels = np.ones(len(q))
        v = np.array([[3., 4., 1.], [0., 0., 1.]])
        np.testing.assert_array_equal(success(t,v,q,truth,levels),
                                      [False, True, True, False, False, True, False])
        v[1,2] = np.nan
        self.assertFalse(success(t,v,q,truth,levels)[5])
        self.assertTrue(np.isinf(elapsed(t,q)[0]))
        self.assertTrue(np.isinf(elapsed([],q)).all())
        with self.assertRaises(ValueError):
            elapsed(t[::-1],q)

    def test_raw_tie_and_order(self):
        blob = (b"POSI;0;1;\nACCE;1.98;1;\nPOSI;2;2;\nGYRO;2;1;\n"
                b"ACCE;3.99;1;\nPOSI;4;3;\nGYRO;3.99;1;\n")
        b = brackets(blob, [0.,2.,4.], [2.,3.5])
        np.testing.assert_allclose(b, [[.02,0.,0.,1.,1.],[.01,-.01,1.,0.,0.]])
        with self.assertRaises(ValueError):
            brackets(blob,[0.,2.,5.],[2.,3.5])

    def test_comparison(self):
        n = counts(np.array([True,False,True]),np.array([True,True,False]))
        self.assertEqual(n, {"n":3,"prior":2,"greedy":2,"gained":1,"lost":1})


class SignalAbsence(unittest.TestCase):
    def setUp(self):
        self.d = dict(t=np.arange(.5,15.1,.5), prior=np.zeros((30,3)),
                      v=np.zeros(30,complex), ref=np.array(0j), start=np.zeros(4))
        self.pts = np.array([[4.,0.,0.]])
        self.p = np.zeros((30,1))

    def test_held_wifi_is_not_a_new_scan(self):
        # Signal freshness uses a six second receipt window. The marker at 7 s has expired.
        empty = np.empty((0,4))
        aux = dict(MAGN=np.empty((0,5)), WIFI=np.array([[.5,0.,2412.,-55.]]),
                   BLE4=np.empty((0,2)))
        f = build(self.d["t"],empty,aux)
        self.assertFalse(f["field"][1].any())
        self.assertEqual(f["combined"][1].sum(),13)
        self.assertFalse(f["combined"][1][13])
        aux["WIFI"] = empty
        self.assertFalse(build(self.d["t"],empty,aux)["combined"][1].any())

    def test_no_new_fix_from_missing_prior_or_no_aux(self):
        # Give every move a high candidate score. Signal and track guards must still work.
        self.d["prior"][4:6] = np.nan
        with patch("signal_match.confidence.infer",return_value=np.tile(np.arange(5),30)):
            out = alternatives(self.d,self.pts,self.p,{})["greedy"]
            np.testing.assert_allclose(out,self.d["prior"],equal_nan=True)
            self.p[::4] = np.arange(8)[:,None]*.01+.75
            out = alternatives(self.d,self.pts,self.p,{})["greedy"]
            self.assertTrue(np.isnan(out[4:6]).all())

    def test_two_past_votes_can_support_an_empty_current_frame(self):
        self.p[0,0] = .7
        self.p[4,0] = .9
        delta,weight = votes(self.d["prior"],self.d["v"],self.pts,self.p)
        self.assertEqual(self.p[8,0],0.)
        self.assertGreater(weight[8],0.)
        self.assertAlmostEqual(delta[8],4.)
        self.assertEqual(weight[20],0.)
        self.d["prior"][6:,2] = 1.
        self.assertFalse(votes(self.d["prior"],self.d["v"],self.pts,self.p)[1][6:].any())


if __name__ == "__main__":
    unittest.main()
