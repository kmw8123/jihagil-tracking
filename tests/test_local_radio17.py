"""Synthetic examples and saved anonymous metrics. No recorded sensors."""
import json
import unittest
import numpy as np
from local_radio17 import model as m,study as s,smooth


def sample(n=70):
    t = np.arange(1,n+1)/2.
    obs = dict(t=t,v=.4*np.exp(.06j*t),mag=np.c_[30+t,-10+.2*t,10+.4*t],valid=np.ones(n,bool),
               time=t[::3],age=t[::3]*0.,db=-45.-t[::3],kind=np.zeros(len(t[::3]),int),
               source=np.arange(len(t[::3]))%3)
    return obs,np.zeros((len(t),3))


class TestLocal(unittest.TestCase):
    def test_positive_kernel_and_weight_formula(self):
        rng = np.random.default_rng(1024)
        q = rng.normal(size=(12,4)),rng.normal(size=(12,3))
        a = m.kernel(q,q)
        for k in m.ARMS:
            np.testing.assert_allclose(a[k].diagonal(),1.)
            self.assertGreater(np.linalg.eigvalsh(a[k]).min(),-1.e-8)
        changed = m.kernel(q,(q[0],q[1]+20))
        np.testing.assert_array_equal(a['radio'],changed['radio'])
        self.assertFalse(np.allclose(a['fused'],changed['fused']))
        z = np.arange(12)%4+1j
        fit = m.ridge(q,z)
        self.assertEqual(len(fit['z']),4)
        for k in m.ARMS:
            expected = np.exp(-.5*(abs(z[:,None]-fit['z'])/3.)**2)
            np.testing.assert_allclose((a[k]+.4*np.eye(12))@fit['weights'][k],expected)

    def test_prior_and_translation(self):
        p = np.array([1j,-1j])
        b = np.array([0j])
        q = np.array([[1.,.5]])
        center = m.centroid(q,p,b)
        np.testing.assert_allclose(center,(7./9.)*1j)
        np.testing.assert_allclose(m.centroid(q,p+2j,b+2j),center)
        np.testing.assert_allclose(m.centroid(q,1j*p,1j*b),1j*center)
        self.assertTrue(np.isnan(m.centroid(q,p,b+100.)[0]))
        self.assertTrue(np.isnan(m.centroid(-q,p,b)[0]))
        self.assertTrue(np.isnan(m.centroid(np.ones_like(q),p*7.,b)[0]))

    def test_no_future_and_no_markers(self):
        w,b = sample()
        keys = [np.arange(3),np.zeros(0,int)]
        x = m.features(w,b[:,2],keys,np.arange(len(b)))
        p = m.inputs(w,41)
        short = m.features(p,b[:41,2],keys,np.arange(41))
        for a,r in zip(x,short,strict=True):
            np.testing.assert_array_equal(a[:41],r)
        net = m.ridge(short,np.arange(41)%5+1j)
        atlas = keys,{0:net}
        a = m.estimate(w,b,atlas)
        r = m.estimate(p,b[:41],atlas)
        for k in m.ARMS:
            np.testing.assert_allclose(a[k][:41],r[k],equal_nan=True)
        with self.assertRaises(ValueError):
            m.inputs(dict(w,mark=np.zeros((10,4))),41)
        with self.assertRaises(ValueError):
            m.estimate(dict(w,z=np.zeros(70)),b,atlas)

    def test_protection_and_caps(self):
        _,base = sample()
        base[10:,2] = 1
        base[39] = np.nan
        candidate = np.full(len(base),20.+0j)
        out,_ = m.display(base,candidate)
        np.testing.assert_array_equal(out[:2],base[:2])
        self.assertEqual(out[3,0],3.)
        self.assertEqual(out[9,0],4.)
        np.testing.assert_array_equal(out[13:22],base[13:22])
        # A 4 m offset takes two valid steps to unwind around a one-tick gap.
        self.assertTrue(np.isnan(out[39]).all())
        self.assertEqual(out[40,0],1.)
        np.testing.assert_array_equal(out[41:52],base[41:52])
        s.validate_display(base,out)
        candidate[0::2] *= -1
        static,taken = m.display(base,candidate)
        self.assertEqual(taken,0)
        np.testing.assert_array_equal(static,base)

    def test_pair_counts(self):
        a = np.array([[3.,1,1],[6.,1,0],[2.,0,1],[np.inf,0,0]])
        b = np.array([[4.,1,1],[2.,1,0],[2.,0,1],[np.inf,0,0]])
        r = s.summary(a,b)
        self.assertEqual([r[k] for k in ('references','gain5','loss5','gain3','loss3','missing')],
                         [4,1,0,1,1,1])
        b[0,1] = 0
        with self.assertRaises(ValueError):
            s.summary(a,b)

    def test_followup_causal_and_gap(self):
        base = np.zeros((21,3))
        base[8] = np.nan
        base[14:,2] = 1.
        fused = base.copy()
        fused[1:,0] = 4.
        for arm in smooth.ARMS:
            r = smooth.stabilize(base,fused,arm)
            s.validate_display(base,r)
            self.assertAlmostEqual(r[1,0],.8 if arm=='ema' else .25)
            self.assertTrue(np.isnan(r[8]).all())
            np.testing.assert_array_equal(r[:11],smooth.stabilize(base[:11],fused[:11],arm))
            self.assertAlmostEqual(r[9,0],max(r[7,0]-3.,0.))
            self.assertAlmostEqual(r[14,0],max(r[13,0]-1.5,0.))
        b = base[:3]
        f = fused[:3].copy()
        f[-1,0] = -4.
        np.testing.assert_array_equal(smooth.stabilize(b,f,'damped')[:,0],[0.,.25,.25])

    def test_followup_saved(self):
        doc = json.loads(smooth.OUTPUT.read_text('utf8'))
        smooth.verify(doc)
        doc['groups']['all']['damped']['gain3'] += 1
        with self.assertRaises(ValueError):
            smooth.verify(doc)

    def test_saved_sources(self):
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        s.verify(doc)
        doc['routes'][0]['fused']['loss3'] += 1
        with self.assertRaises(ValueError):
            s.verify(doc)
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        doc['source']['model.py'] = ''
        with self.assertRaises(ValueError):
            s.verify(doc)

    def test_route_weighted_tradeoff(self):
        doc = json.loads(smooth.OUTPUT.read_text('utf8'))
        route = doc['routes']
        def rates(k):
            return [round(100*np.mean([g[a][k]/g[a]['references'] for g in route]),2)
                    for a in ('protected','fused')]
        self.assertEqual(rates('pass3'),[65.18,66.12])
        self.assertEqual(rates('pass5'),[82.46,82.35])
        names = ('protected','radio','fused','ema','damped')
        self.assertEqual([doc['activity'][a]['direct'] for a in names],[79,732,594,269,130])
        self.assertEqual([doc['groups']['all'][a]['pass5'] for a in names],[477,478,483,480,477])
        self.assertEqual([doc['groups']['all'][a]['pass3'] for a in names],[353,350,375,361,360])
