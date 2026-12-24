"""Synthetic examples and saved origins only. Never load local measurements."""
import json
import unittest
import numpy as np
from level_online import fit,model as m,study as s,steady


class Radio:
    classes_ = np.arange(2)

    def predict_proba(self,x):
        return np.tile([.3,.7],(len(x),1))


def sample():
    t = np.arange(1,33)/2.
    clock = np.arange(321)/20.
    zeros = clock*0.
    d = np.c_[clock,zeros,zeros,zeros+9.81]
    raw = dict(ACCE=d,GYRO=np.c_[clock,zeros,zeros,.2*(clock>8.)],
               PRES=np.c_[clock,1000*np.exp(-.25*clock/8434.5)])
    obs = dict(t=t,time=np.repeat([2.,6.,13.],3),age=np.zeros(9),db=np.full(9,-50.),
               kind=np.zeros(9),source=np.tile([0,1,2],3))
    net = dict(keys=np.arange(3),levels=np.arange(2),matrix=np.array([[.95,.05],[.05,.95]]),
               classifier=Radio())
    profile = net['levels'],np.array([0.,4.]),1
    return obs,raw,net,profile


class TestOnline(unittest.TestCase):
    def test_half_prefix(self):
        obs,raw,net,profile = sample()
        base = np.zeros((len(obs['t']),3))
        w = dict(obs,start=np.zeros(4))
        weights = fit.load()
        a = s.expand(base,w,raw,net,profile,weights)
        b = s.expand(base[:16],w,raw,net,profile,weights)
        for key in fit.BRANCHES:
            np.testing.assert_array_equal(a[key][:16],b[key])
        early,_ = m.features(obs,raw,0,net,profile)
        raw['ACCE'][161:,2] += 1.
        raw['PRES'][161:,1] += 1.
        later,_ = m.features(obs,raw,0,net,profile)
        for key in fit.BRANCHES:
            np.testing.assert_array_equal(early[key][:16],later[key][:16])
            self.assertFalse(np.array_equal(early[key],later[key]))

    def test_absent_channels(self):
        obs,raw,net,profile = sample()
        raw['PRES'] = np.empty((0,2))
        raw['GYRO'] = np.empty((0,4))
        x,live = m.features(obs,raw,0,net,profile)
        self.assertFalse(live[:3].any())
        self.assertTrue(live[3])
        self.assertFalse(live[24])
        self.assertTrue(live[25])
        a,b = x['online'],x['no_motion']
        np.testing.assert_array_equal(a[:,:,:b.shape[2]],b)
        self.assertEqual(a.shape[2]-b.shape[2],39)
        self.assertTrue(np.isfinite(a).all())
        with self.assertRaises(ValueError):
            m.features(dict(obs,mark=np.ones(4)),raw,0,net,profile)

    def test_apply_no_retroactive_change_or_fill(self):
        base = np.zeros((6,3))
        base[-1] = np.nan
        values = np.array([[.2,.9],[.9,.2],[.7,.7],[.1,.9],[.1,.9],[.1,.9]])
        live = np.ones(6,bool)
        live[4] = False
        result = m.apply(base,values,live,np.arange(2))
        np.testing.assert_array_equal(result[:,2],[1.,0.,0.,1.,0.,np.nan])
        np.testing.assert_array_equal(result[:,:2],base[:,:2])
        values[3,0] = np.nan
        with self.assertRaises(ValueError):
            m.apply(base,values,live,np.arange(2))

    def test_sample_mass_and_endpoint_cutoff(self):
        x = np.arange(24).reshape(4,3,2)
        t = np.arange(1,5)/2.
        y = np.zeros((3,4))
        y[:,0] = [0.,.9,1.7]
        y[-1,3] = 2
        a,b,c = fit.rows_for({'online':x},np.arange(3),t,y)
        np.testing.assert_array_equal(a['online'],x[[0,2]].reshape(-1,2))
        np.testing.assert_array_equal(c[b],[1.,3.])
        self.assertEqual(c[b].sum(),c[~b].sum())

    def test_numerical_export(self):
        x = np.arange(100,dtype=float)[:,None]
        u = fit.export(x,x[:,0]>40,np.ones(len(x)))
        q = m.predict(x,u)
        self.assertLess(q[0],.1)
        self.assertGreater(q[-1],.9)
        with self.assertRaises(ValueError):
            m.predict(np.ones((3,2)),u)
        weights = fit.load()
        for row in weights.values():
            self.assertEqual(len(row['trees']),64)
            self.assertLessEqual(max(len(tree[0]) for tree in row['trees']),15)

    def test_saved_comparison(self):
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        s.verify(doc)
        doc['groups']['all']['online']['floor']['loss'] += 1
        with self.assertRaises(ValueError):
            s.verify(doc)
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        doc['source']['weights.json'] = ''
        with self.assertRaises(ValueError):
            s.verify(doc)

    def test_post_display_delay_and_gap(self):
        a = np.zeros((10,3))
        a[:,2] = [0,1,0,1,1,1,1,0,0,0]
        a[8] = np.nan
        other = np.zeros_like(a)
        np.testing.assert_array_equal(steady.hold(a,other,'twice')[:,2],
                                      [0,0,0,0,1,1,1,1,np.nan,0])
        np.testing.assert_array_equal(steady.hold(a,other,'four')[:,2],
                                      [0,0,0,0,0,0,1,1,np.nan,0])
        other[4,2] = 1
        np.testing.assert_array_equal(steady.hold(a,other,'consensus')[:,2],
                                      [0,0,0,0,1,1,1,0,np.nan,0])

    def test_post_display_controls(self):
        doc = json.loads(steady.OUTPUT.read_text('utf8'))
        steady.verify(doc)
        doc['grades']['consensus']['groups']['all']['floor']['gain'] += 1
        with self.assertRaises(ValueError):
            steady.verify(doc)
