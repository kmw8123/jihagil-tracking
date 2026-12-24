"""Synthetic and ledger tests only. No development replay."""
import json
import unittest
import numpy as np

from carry_horizon import model as m, study as s


class HorizonTests(unittest.TestCase):
    def test_rotated_prefix_and_rest(self):
        n = 80
        hd = np.exp(1j*np.linspace(-3,4,n))
        v = hd*np.linspace(0,1.5,n)
        inp = np.random.default_rng(3).normal(size=(n,120))
        b = m.basis(v,hd,inp)
        beta = np.linspace(-1,2,b.shape[1])
        y = m.corrected(v,b,beta)
        self.assertEqual(y[0],0j)
        self.assertLessEqual(abs(y).max(),1.500000001)
        self.assertTrue((abs(y-v)<=.25*abs(v)+1.e-10).all())
        short = m.basis(1j*v[:40],1j*hd[:40],inp[:40])
        np.testing.assert_allclose(1j*y[:40],m.corrected(1j*v[:40],short,beta),atol=1.e-10)
        np.testing.assert_allclose(m.corrected(v,b,[-.5]),.75*v)
        bad = inp.copy()
        bad[10,0] = np.nan
        with self.assertRaises(ValueError):
            m.basis(v,hd,bad)

    def test_valid_covered_windows(self):
        ok = np.ones(79,bool)
        ok[20] = False
        left,right,lost = m.intervals(ok,10,10)
        np.testing.assert_array_equal(left,[0,40])
        np.testing.assert_array_equal(right,[20,60])
        self.assertEqual(lost,1)
        left,right,lost = m.intervals(ok,10,1)
        self.assertTrue(((left>20)|(right<=20)).all())
        self.assertEqual(lost,10)
        with self.assertRaises(ValueError):
            m.intervals(ok,10,0)

    def test_vector_and_distance_not_interchangeable(self):
        steps = np.r_[np.full(20,.25),np.full(20,-.25)]
        z = np.r_[0.,steps.cumsum()]
        positions = {k:z.copy() for k in s.METHODS}
        positions['still'][:] = 0.
        positions['magnetic'] *= -1.
        ok = np.ones(40,bool)
        a = s.summarize([s.score(z,ok,positions,10,10)],True)
        self.assertEqual(a['n'],2)
        self.assertEqual(a['scores']['still']['pass5'],2)
        self.assertEqual(a['scores']['magnetic']['mae'],10.)
        self.assertEqual(a['scores']['proposed']['gain5'],2)
        b = s.summarize([s.score(z,ok,positions,20,20)],False)
        self.assertEqual(b['scores']['still']['mae'],0.)
        self.assertEqual(b['mean_path'],10.)
        self.assertEqual(s.summarize([s.score(z,ok,positions,20,20)],True)['n'],0)

    def test_no_reset_across_gap(self):
        z = np.arange(42,dtype=float)
        pos = {k:z.copy() for k in s.METHODS}
        pos['still'][:] = 0.
        pos['proposed'][5:] += 3.
        z[8] = np.nan
        ok = np.isfinite(np.diff(z))
        error,_,lost = s.score(z,ok,pos)
        self.assertEqual(lost,1)
        self.assertEqual(error['proposed'][-1],3.)
        window,_,lost = s.score(z,ok,pos,10,10)
        self.assertEqual(lost,1)
        self.assertEqual(window['proposed'][-1],0.)

    def test_huber_fit_and_balance(self):
        x = np.full((101,1),4j)
        y = np.r_[np.full(100,.8j),-.8j]
        beta = m.robust(x,y,[1]*100+[2])
        self.assertAlmostEqual(beta[0],0.)
        self.assertGreater(m.robust(x,y,[1]*101)[0],.1)

    def test_frozen_results(self):
        s.verify(json.loads(s.OUT.read_text('utf8')))
        self.assertEqual(json.loads(m.WEIGHTS.read_text('utf8'))['source'],m.source())


if __name__=='__main__':
    unittest.main()
