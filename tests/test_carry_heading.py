"""Test synthetic inertial signals and saved model controls. No recorded sensor reads."""
import json
import unittest

import numpy as np
from carry_heading import training as tr,model as m,experiment as e
from carry_vector import experiment as cv


def turning(omega=.4):
    t = np.arange(601)/100.
    z = np.zeros(len(t))
    return np.c_[t,z,z,z+9.81],np.c_[t,z,z,z+omega]


class HeadingTest(unittest.TestCase):
    def test_constant_yaw_and_reference(self):
        a,g = turning()
        first = 2
        out = m.sensors(a,g,first)
        axis,_ = cv.relative(cv.project(a,g,6),first-1)
        np.testing.assert_allclose(out['whole']['axis'],axis,atol=1.e-9)
        for k,s in out.items():
            times = (np.arange(len(s['axis']))+.5)/s['hz']
            np.testing.assert_allclose(s['axis'],np.exp(.4j*(times-1.5)),rtol=0.,atol=1.e-9)

    def test_half_second_prefix_and_speed_limit(self):
        a,g = turning()
        doc = json.loads(tr.WEIGHTS.read_text('utf8'))
        g[451:,1] = 2.
        a[451:,2] = 6.
        full = m.sensors(a,g,2)
        short = m.sensors(a[:451],g[:451],2)
        for k,s in short.items():
            weights = doc['models'][k]
            first,later = m.infer(s,weights),m.infer(full[k],weights)
            for field,v in first.items():
                np.testing.assert_allclose(v,later[field][:len(v)],atol=1.e-9)
            self.assertTrue((abs(first['raw'])<=3./s['hz']+1.e-10).all())
            np.testing.assert_allclose(abs(first['raw']),abs(first['corrected']),atol=1.e-9)
            np.testing.assert_allclose(abs(first['axis']),1.,atol=1.e-9)

    def test_rotation_invariant_target_and_correct_sign(self):
        n = 100
        x = np.sin(np.arange(n)*.4)[:,None]
        u = np.exp(1j*np.arange(n)*.01)
        d = u*np.exp(.2j*x[:,0])
        ok = np.ones(n,bool)
        p,y = m.pair_rows(u,x,d,ok,1,2)
        q,z = m.pair_rows(1j*u,x,-d,ok,1,2)
        np.testing.assert_array_equal(p,q)
        np.testing.assert_allclose(y,z,atol=1.e-12)
        beta = m.regression(p,y,np.ones(len(y)))['beta']
        self.assertGreater(beta[0],.15)
        self.assertLess(beta[0],.2)

    def test_discard_initial_and_invalid_pairs(self):
        x = np.arange(8)[:,None]
        ok = np.zeros(8,bool)
        ok[[0,1,3,7]] = True
        u = np.ones(8,complex)
        p,y = m.pair_rows(u,x,u,ok,2,2)
        np.testing.assert_array_equal(p,[[4]])
        np.testing.assert_array_equal(y,[0.])
        with self.assertRaises(ValueError):
            m.regression(p[:0],y[:0],np.ones(0))

    def test_invalid_channel_and_launch(self):
        a,g = turning()
        for first in (1,7):
            with self.assertRaises(ValueError):
                m.sensors(a,g,first)
        with self.assertRaises(ValueError):
            m.sensors(a,np.vstack([g[:300],g[320:]]),2)
        g[25,1] = np.nan
        with self.assertRaises(ValueError):
            m.sensors(a,g,2)

    def test_stationary_periods_and_intervals(self):
        d = np.ones(10,complex)
        d[4] = 0.
        ok = np.ones(len(d),bool)
        ok[8] = False
        views = dict(vectors={'x':1j*d},angles={'raw':np.full(len(d),1j)})
        r = e.intervals(d,ok,1,views)
        self.assertEqual(r['windows']['1']['n'],9)
        self.assertEqual(r['windows']['1']['moving'],8)
        self.assertEqual(r['windows']['3']['excluded'],1)
        np.testing.assert_allclose(r['course']['raw']['angle'],90.)
        np.testing.assert_allclose(r['course']['raw']['change'],0.)

    def test_payload_and_replay(self):
        weights = json.loads(tr.WEIGHTS.read_text('utf8'))
        self.assertEqual(tr.source(),weights['source'])
        self.assertEqual(weights['counts']['known_launch'],72)
        for k in tr.CLOCKS:
            net = weights['models'][k]
            self.assertEqual(np.asarray(net['distance']['w']).shape,(120,16))
            self.assertEqual(np.asarray(net['direction']['beta']).shape,(22,))
        doc = json.loads(e.OUTPUT.read_text('utf8'))
        e.verify(doc)
        arm = doc['groups']['Tyrex']['pocket_running']['whole']['windows']['1']['arms']
        self.assertEqual(arm['prior']['vector']['mae'],.42649)
        arm['prior']['angle']['mae'] = 0.
        with self.assertRaises(ValueError):
            e.verify(doc)
        doc = json.loads(e.OUTPUT.read_text('utf8'))
        doc['source']['weights.json'] = ''
        with self.assertRaises(ValueError):
            e.verify(doc)

    def test_constant_yaw_bias_and_zero_mean_rotation(self):
        from carry_heading.diagnostic import components
        truth = np.ones(2,complex)
        constant = components(np.full(2,1j),truth)
        varied = components(np.exp(1j*np.array([np.pi/3,-np.pi/3])),truth)
        np.testing.assert_allclose(constant,[2,90,90,0,2,2],atol=1.e-8)
        np.testing.assert_allclose(varied,[2,60,0,1,0,1],atol=1.e-8)

    def test_saved_decomposition(self):
        from carry_heading import diagnostic
        doc = json.loads(diagnostic.FILE.read_text('utf8'))
        diagnostic.check(doc)
        doc['groups']['Tyrex']['pocket_running']['half']['corrected']['spread'] += .1
        with self.assertRaises(ValueError):
            diagnostic.check(doc)


if __name__=='__main__':
    unittest.main()
