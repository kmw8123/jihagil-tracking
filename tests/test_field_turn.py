"""Sensor geometry and development-only split checks."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from field_turn.inertial import prefix,sense,N
from field_turn.pattern import spatial,encode,signed,turn,query,stack,pick
from field_turn.collect import path


def fixture(rotating=True,omega=0.,seconds=18):
    t=np.arange(1,2*seconds+1)*.5
    s=np.arange(1,seconds*50+1)/50
    rate=np.array([1.1,-1.4,.9])*float(rotating)
    u=np.repeat(rate[None],len(s),axis=0)
    r=Rotation.from_rotvec((s-s[0])[:,None]*rate[None])
    gravity=r.inv().apply([0.,0.,9.81])
    b=r.inv().apply(np.c_[30.*np.cos(omega*s),30.*np.sin(omega*s),np.full(len(s),12.)])
    # Slightly earlier receipt avoids synthetic floating-point boundary mismatches.
    return t,np.c_[s-1.e-8,gravity],np.c_[s-1.e-8,u],np.c_[s-1.e-8,10.+s,b]


def sample(d,f=None):
    n=len(d['mag'])
    return spatial(np.full(n,.5+0j),np.ones(n) if f is None else f,d)


class Compensation(unittest.TestCase):
    def test_rotation_sequence(self):
        g=np.random.default_rng(2).normal(size=(173,3))
        m=Rotation.from_rotvec(g*.1).as_matrix()
        y=np.eye(3)
        out=prefix(m)
        for i,x in enumerate(m):
            y=y@x
            np.testing.assert_allclose(y,out[i],atol=1.e-11)

    def test_phone_turn_stationary_field(self):
        x=sense(*fixture())
        self.assertTrue(x['usable'].all())
        z=sample(x)
        np.testing.assert_allclose(z['phase'][-1],1.,atol=2.e-5)
        np.testing.assert_allclose(x['mag'][:,1],12.,atol=.001)

    def test_body_rotation_does_not_hide_true_turn(self):
        z=sample(sense(*fixture(True,.3)))
        p=sample(sense(*fixture(False,.3)))
        np.testing.assert_allclose(z['phase'],p['phase'],atol=1.e-5)
        np.testing.assert_allclose(z['phase'][-1],np.exp(1j*.3*np.arange(15)),atol=1.e-5)
        self.assertGreater(abs(z['phase'][-1,5]-1.),1.)

    def test_mirror_inverts_signed_angle(self):
        x=sense(*fixture(True,.3))
        a=sample(x)
        b=sample(pick(x,slice(None,None,-1)))
        np.testing.assert_allclose(b['phase'][-1],a['phase'][-1].conj(),atol=1.e-5)

    def test_vertical_field_is_not_a_compass(self):
        t,a,g,b=fixture(False)
        b[:,2:]=[0.,0.,40.]
        d=sense(t,a,g,b)
        self.assertFalse(d['usable'].any())
        self.assertTrue(d['valid'].all())
        self.assertFalse(sample(d)['enabled'].any())

    def test_gap_and_new_floor_do_not_connect(self):
        t,a,g,b=fixture()
        d=sense(t,a,g[(g[:,0]<10.)|(g[:,0]>11.)],b)
        x=sample(d)
        self.assertFalse(d['usable'][21])
        self.assertFalse(x['enabled'][-1,9])
        d=sense(t,a,g,b)
        self.assertFalse(sample(d,np.where(t<15,1.,2.))['enabled'][-1,5])

    def test_missing_field_and_stillness(self):
        t,a,g,b=fixture()
        self.assertFalse(sample(sense(t,a,g,b[:0]))['ready'].any())
        self.assertFalse(spatial(np.zeros(len(t),complex),np.ones(len(t)),sense(t,a,g,b))['ready'].any())

    def test_causal_prefix(self):
        t,a,g,b=fixture(True,.35)
        whole=encode(sample(sense(t,a,g,b)))
        for n in (1,8,17,31):
            d=sense(t[:n],*(s[s[:,0]<=t[n-1]] for s in (a,g,b)))
            short=encode(sample(d))
            for k in whole:
                np.testing.assert_allclose(short[k],whole[k][:n],atol=1.e-6)

    def test_candidate_labels_do_not_change_features(self):
        q=encode(sample(sense(*fixture(True,.35))))
        ref=dict(q,z=np.arange(len(q['floor']))+1j,mirror=np.zeros(len(q['floor'])),weight=np.ones(len(q['floor'])))
        z,ok,x=query(q,ref,True)
        z2,ok2,x2=query(q,dict(ref,z=ref['z']+10.+25j),True)
        self.assertTrue(ok.any())
        np.testing.assert_array_equal(ok,ok2)
        np.testing.assert_array_equal(x,x2)
        np.testing.assert_allclose(z2[ok],z[ok]+10.+25j)

    def test_invalid_split(self):
        with self.assertRaises(ValueError):
            path(('2022','test',0))
        with self.assertRaises(ValueError):
            path(('2019','train',70))
