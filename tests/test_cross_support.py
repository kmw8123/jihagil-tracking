import unittest
import numpy as np
from collections import Counter
from cross_support import control,audit


def fixture(n=80):
    t=np.arange(n)
    s=np.c_[np.clip(t-18,0,8),np.zeros((n,2))]
    v=np.zeros(n,complex)
    def stream(z):
        return dict(valid=np.ones((n,2),bool),score=np.tile([.78,.2],(n,1)),
                    z=np.full((n,2),z,dtype=complex))
    return s,v,stream(0),stream(-10)


class Policy(unittest.TestCase):
    def test_confirmed(self):
        s,v,r,a=fixture()
        views,d=control.choose(s,v,r,a)
        self.assertTrue(d['trust'][26])
        self.assertFalse(d['trust'][19])
        self.assertLess(views['guard'][30,0],s[30,0])
        np.testing.assert_array_equal(views['baseline'],s)

    def test_veto(self):
        s,v,r,a=fixture()
        a['z'][26:]=8.
        views,d=control.choose(s,v,r,a)
        self.assertTrue(d['history'][27])
        self.assertFalse(d['clear'][27])
        self.assertFalse(d['trust'][27])
        self.assertGreater(views['guard'][36,0],views['repeat'][36,0])

    def test_no_past(self):
        s,v,r,a=fixture()
        s[:,0]=8.
        _,d=control.choose(s,v,r,a)
        self.assertTrue(d['now'].all())
        self.assertFalse(d['history'].any())
        self.assertFalse(d['trust'].any())

    def test_lag_boundaries(self):
        s,v,r,a=fixture(161)
        s[:,0]=8.
        s[0,0]=0.
        d=control.evidence(s,v,r,a)
        self.assertEqual(np.flatnonzero(d['history']).tolist(),list(range(10,121,2)))

    def test_changed_level_expires_old_votes(self):
        s,v,r,a=fixture()
        s[26:,2]=1
        _,d=control.choose(s,v,r,a)
        self.assertFalse(d['history'][26:].any())
        self.assertFalse(d['held'][26])

    def test_velocity_advances_anchor(self):
        s,v,r,a=fixture()
        s[:,0]=8.
        s[10,0]=5.
        v[11:21]=-.5
        d=control.evidence(s,v,r,a)
        self.assertTrue(d['history'][20])
        self.assertFalse(d['history'][19])

    def test_stale_or_hidden(self):
        s,v,r,a=fixture()
        r['valid'][:]=False
        r['valid'][26]=True
        _,d=control.choose(s,v,r,a)
        self.assertTrue(d['history'][26])
        self.assertFalse(d['held'][26])
        self.assertFalse(d['trust'].any())

    def test_causal(self):
        s,v,r,a=fixture()
        all_views,all_d=control.choose(s,v,r,a)
        for n in (1,11,21,26,33,61):
            cut=lambda y:{k:z[:n] for k,z in y.items()}
            views,d=control.choose(s[:n],v[:n],cut(r),cut(a))
            for long,short in [(all_views,views),(all_d,d)]:
                for name in long:
                    np.testing.assert_array_equal(short[name],long[name][:n])

    def test_speed_floor_and_validity(self):
        s,v,r,a=fixture()
        s[30:,2]=1
        for value in control.choose(s,v,r,a)[0].values():
            self.assertLessEqual(np.linalg.norm(np.diff(value[:,:2],axis=0),axis=1).max(),1.50001)
            np.testing.assert_array_equal(value[:,2],s[:,2])
        with self.assertRaises(ValueError):
            control.choose(s,v[:-1],r,a)
        a['score'][11,0]=np.nan
        with self.assertRaises(ValueError):
            control.choose(s,v,r,a)

    def test_no_marker_data_in_diagnostic_votes(self):
        s,v,r,a=fixture()
        views,d=control.choose(s,v,r,a)
        keep={k:x.copy() for k,x in d.items()}
        summary=Counter()
        audit.count(summary,{'baseline':np.zeros((1,7))},d,s,v,
                    np.array([33]),np.array([0j]),np.array([0.]))
        self.assertEqual(summary['cases'],1)
        self.assertEqual(summary['before_landmark_twice'],1)
        self.assertEqual(summary['current_alignment'],0)
        for key in d:
            np.testing.assert_array_equal(d[key],keep[key])


if __name__=='__main__':
    unittest.main()
