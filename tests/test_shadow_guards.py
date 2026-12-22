import unittest
import numpy as np
from radio_shadow import guard,phone,lag,display


class ShadowGuard(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(80)
        self.s=np.column_stack((self.t*.4,np.zeros(80),np.ones(80)))
        self.z=phone.xy(self.s)
        self.v=np.full(80,.4+0j)
        self.d=dict(full_landmark=self.z+6,full_quality=np.zeros(80),
                    full_route=self.z,full_score=np.zeros(80),
                    tracks_point=self.z+6,tracks_value=np.ones(80)*.6)

    def test_no_early_motion_after_transition(self):
        self.s[39:,2]=2.
        d=guard.evidence(self.s,self.v,self.d)
        ok=guard.accept(d)['veto']
        np.testing.assert_array_equal(np.flatnonzero(ok),np.r_[30:39,69:80])

    def test_evidence_is_transported_then_expires(self):
        self.d['full_score'][35]=.6
        self.d['full_quality'][44]=.6
        votes=guard.evidence(self.s,self.v,self.d)
        self.assertTrue(votes['route_veto'][43])
        self.assertFalse(votes['route_veto'][44])
        self.assertFalse(votes['landmark'][43])
        self.assertTrue(votes['landmark'][44])

    def test_wrong_floor_support_does_not_carry(self):
        self.s[40:,2]=2.
        self.d['full_score'][39]=1.
        votes=guard.evidence(self.s,self.v,self.d)
        self.assertFalse(votes['route_veto'][40])
        self.assertFalse(votes['stable'][40])
        self.assertFalse(guard.accept(votes)['veto'][40])

    def test_full_display_prefix(self):
        a,_=display.choose(self.s,self.v,self.d)
        views,_=display.choose(self.s[:48],self.v[:48],{k:x[:48] for k,x in self.d.items()})
        for k,x in views.items():
            np.testing.assert_array_equal(a[k][:48],x)
            self.assertLessEqual(abs(np.diff(phone.xy(x))).max(),1.500001)

    def test_diagnostic_axes(self):
        truth=np.array([0,10,20,30,31],complex)
        actual=np.array([3,26,30+7j,40])
        np.testing.assert_array_equal(lag.direction(truth,actual),['behind','ahead','side','short'])


class MagneticVotes(unittest.TestCase):
    def setUp(self):
        self.s=np.column_stack((np.arange(80)*.4,np.zeros(80),np.ones(80)))
        self.gps=self.s.copy()
        self.gps[:,0]+=np.arange(80).clip(0,6)
        self.r=dict(z=phone.xy(self.gps)[:,None],valid=np.ones((80,1),bool),
            multi=np.ones((80,1)),radio=np.zeros(80,bool))
        self.v=np.full(80,.4+0j)

    def test_reset_and_wait_for_next_vote(self):
        self.gps[42:,2]=2.
        self.s[42:,2]=2.
        d,w=phone.choose(self.gps,self.s,self.v,self.r)
        self.assertGreater(w['conservative'][41],.8)
        self.assertEqual(w['conservative'][42],0.)
        self.assertEqual(w['conservative'][43],0.)
        for path in d.values():
            np.testing.assert_array_equal(path[:,2],self.s[:,2])
            self.assertLessEqual(abs(np.diff(phone.xy(path))).max(),1.500001)

    def test_no_support_and_separate_first_estimate(self):
        self.r['valid'][:]=False
        self.gps[0,0]+=.001
        _,w=phone.choose(self.gps,self.s,self.v,self.r)
        self.assertFalse(w['conservative'].any())
        self.assertTrue(np.all(w['equal']==.5))

    def test_reject_radio_and_branch_disagreement(self):
        self.r['radio'][2]=True
        with self.assertRaises(ValueError):
            phone.choose(self.gps,self.s,self.v,self.r)
        self.r['radio'][2]=False
        self.s[7,2]=3.
        with self.assertRaises(ValueError):
            phone.choose(self.gps,self.s,self.v,self.r)

    def test_no_future_input(self):
        d,w=phone.choose(self.gps,self.s,self.v,self.r)
        self.r['valid'][17:]=False
        a,b=phone.choose(self.gps,self.s,self.v,self.r)
        for left,right in [(d,a),(w,b)]:
            for k,x in left.items():
                np.testing.assert_array_equal(x[:17],right[k][:17])
