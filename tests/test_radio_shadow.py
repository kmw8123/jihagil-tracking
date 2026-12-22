import unittest
import numpy as np
from radio_shadow import features as f, train, streams, policy
from radio_shadow.survey import Survey


class Shadow(unittest.TestCase):
    def setUp(self):
        t=np.arange(90)
        self.s=np.column_stack([t*.45,np.zeros(len(t)),np.ones(len(t))])
        self.aux=self.s.copy()
        self.v=np.full(len(t),.60+0j)
        self.t=t

    def raw(self):
        return f.candidates(self.s,self.aux,self.v,self.t,Survey([]))

    def test_shift_uses_only_increments_after_anchor(self):
        a=self.raw()
        lag=f.NAMES.index('imu16')
        self.assertFalse(a['ok'][:32,lag].any())
        np.testing.assert_allclose(a['delta'][32:,lag],32*(.60-.45))
        self.v[32]+=3j
        c=self.raw()['delta'][:,lag]
        self.assertAlmostEqual(c[32].imag,3.)
        self.assertAlmostEqual(c[64].imag,0.)

    def test_unknown_level_blocks_history(self):
        self.aux[45:48,2]=0
        self.aux[48:,0]+=4.
        self.s[55:,2]=2.
        a=self.raw()
        self.assertFalse(a['ok'][45:48,f.NAMES.index('masked')].any())
        self.assertFalse(a['ok'][48:,f.NAMES.index('coast')].any())
        self.assertFalse(a['ok'][55].any())
        self.assertFalse(a['ok'][55:87,f.NAMES.index('imu16')].any())

    def test_motion_is_independent_of_masked_tracker(self):
        a=self.raw()
        self.aux[:,0]-=10.
        self.aux[22:24]=np.nan
        c=self.raw()
        m=f.mask(a,'motion')
        np.testing.assert_array_equal(m,f.mask(c,'motion'))
        np.testing.assert_array_equal(a['data']['motion'][m],c['data']['motion'][m])

    def test_rotation_translation_and_future_invariance(self):
        a=self.raw()
        def rot(s):
            return np.column_stack([-s[:,1]+13,s[:,0]-11,s[:,2]])
        self.s=rot(self.s)
        self.aux=rot(self.aux)
        self.v*=1j
        self.v[64:]=1.-.3j
        c=self.raw()
        np.testing.assert_allclose(c['delta'][:64],1j*a['delta'][:64],atol=1.e-6)
        for k in f.CORE:
            np.testing.assert_allclose(c['data'][k][:64],a['data'][k][:64],atol=.00011)

    def test_consecutive_confirmation_and_velocity_limit(self):
        p=self.s[:,0]+8.+0j
        d={'rule_accept':np.zeros(90,bool),'rule_point':p}
        for arm in f.COLUMNS:
            d[arm+'_point']=p
            d[arm+'_value']=np.zeros(90)
            d[arm+'_value'][4:7]=.8
            d[arm+'_value'][21]=.9
        self.s[6:,2]=0.
        out,h=policy.choose(self.s,self.v,d)
        np.testing.assert_array_equal(np.flatnonzero(h['tracks']),[5])
        self.assertAlmostEqual(out['tracks'][5,0]-out['tracks'][4,0],1.5)
        self.assertLessEqual(abs(np.diff(f.xy(out['tracks']))).max(),1.500001)
        np.testing.assert_array_equal(out['tracks'][:,2],self.s[:,2])
        np.testing.assert_array_equal(out['tracks'][:5],self.s[:5])
        early,_=policy.choose(self.s[:20],self.v[:20],{k:a[:20] for k,a in d.items()})
        for k in out:
            np.testing.assert_array_equal(out[k][:20],early[k])

    def test_asymmetric_cost(self):
        np.testing.assert_allclose(train.target(np.array([6.,4.,2.]),np.array([[4.,3.],[6.,4.],[3.,5.]])),
                                   [[1.,1.2],[-1.5,0.],[0.,-.2]])

    def test_no_test_walk_or_misaligned_clock(self):
        with self.assertRaises(ValueError):
            streams.file(('2022','test',0))
        with self.assertRaises(ValueError):
            f.candidates(self.s,self.aux,self.v[:-1],self.t,Survey([]))
        with self.assertRaises(ValueError):
            f.candidates(self.s,self.aux,self.v,np.array([-1]),Survey([]))
