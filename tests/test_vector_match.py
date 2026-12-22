import unittest
import numpy as np

from vector_match import sensors, arc, align, rank, learn, online, policy, carry, ease, settle


class Fields(unittest.TestCase):
    def test_tilt_and_yaw(self):
        # Horizontal magnetic field fixed in the room while the phone turns.
        angle=np.linspace(-np.pi,np.pi,21)
        field=np.c_[np.sin(angle),np.cos(angle),np.full(len(angle),-16.)]
        up=np.zeros_like(field)
        up[:,2]=1.
        np.testing.assert_allclose(sensors.stabilise(field,up,angle),np.ones(len(angle)))
        up[:]=[0.,1.,0.]
        np.testing.assert_array_equal(sensors.stabilise(field,up,angle),0.)

    def test_unsuitable_query(self):
        with self.assertRaisesRegex(ValueError,'label'):
            sensors.read(b'GYRO;0\nPOSI;1',None,None)

    def test_profile_rotational_invariance_and_prefix(self):
        h=np.arange(9)**2+1j
        p=np.arange(9)*.8j
        y=np.sin(p.imag)
        a=arc.profile(y,h,p)
        b=arc.profile(y,h*np.exp(.78j),p)
        np.testing.assert_allclose(a,b,atol=1.e-10)
        np.testing.assert_array_equal(arc.profile(y[:7],h[:7],p[:7]),a[:7])

    def test_reset_history(self):
        s=arc.Samples()
        for k in range(6):
            self.assertFalse(s.tick(0,k,1j,.8j))
        self.assertEqual(len(s.tick(0,6,1j,.8j)),1)
        self.assertFalse(s.tick(1,7,1j,.8j))
        self.assertFalse(s.tick(1,7,0j,.8j))
        self.assertIsNone(s.floor)
        with self.assertRaises(ValueError):
            s.tick(np.nan,0.,1.,.5)

    def test_link_across_block_is_impossible(self):
        state=np.array([0.,100.,0.,0.,0.])
        links=np.array([0,1,0,1,2])
        out=align.transition(state,links,np.zeros(5))
        np.testing.assert_array_equal(out[2:],0.)
        self.assertGreater(out[1],90.)

    def test_no_direction_for_scalar_emission(self):
        x=np.ones(16)
        ref=np.ones((3,16))
        ref[0,2:9:3]=-100.
        a=align.emission(x,ref,False)[0]
        self.assertEqual(a[0],a[1])
        b=align.emission(x,ref,True)[0]
        self.assertLess(b[0],b[1])


class History(unittest.TestCase):
    def test_advance_then_reset(self):
        est=rank.Track(True)
        for j in range(15):
            pos,w=est.tick(0,.6,np.array([j*.6+2j]),np.array([1.]))
        self.assertAlmostEqual(abs(pos-(14*.6+2j)),0.)
        self.assertGreater(w,.9)
        empty=np.zeros(0)
        p,w=est.tick(0,.6,empty,empty)
        self.assertAlmostEqual(abs(p-pos-.6),0.)
        self.assertGreater(w,0.)
        self.assertEqual(est.tick(1,.6,empty,empty),(0j,0.))
        self.assertEqual(est.tick(0,.6,empty,empty),(0j,0.))

    def test_consensus_expires(self):
        tracker=rank.Track()
        for _ in range(8):
            tracker.tick(0,0.,np.ones(1),np.ones(1))
        for _ in range(51):
            z,q=tracker.tick(0,0.,np.zeros(0),np.zeros(0))
        self.assertEqual((z,q),(0j,0.))
        with self.assertRaises(ValueError):
            tracker.tick(1,0.,np.ones(1),np.array([np.nan]))

    def test_preserve_control_and_limit_speed(self):
        for stale in (False,True):
            s=rank.Display(stale)
            previous=0.
            for j in range(65):
                x,y,f=s.tick((j*.5,0.,0.),0. if j<20 else np.inf,j*.5+12.,1.)
                if j<20:
                    self.assertEqual(x,j*.5)
                self.assertEqual((y,f),(0.,0.))
                self.assertLessEqual(abs(x-previous),1.5000001)
                previous=x
            self.assertGreater(x,j*.5)

    def test_tracker_without_bank(self):
        for method in policy.METHODS:
            state=online.Tracker({},1.,np.array([1.,0.,0.,0.,0.]),None,method)
            for j in range(17):
                point=(.5*j,.1*j,1.)
                self.assertEqual(tuple(state.tick(point,np.inf,.5,.5,0.,0.,18.,1j)),point)
            with self.assertRaises(ValueError):
                state.tick(point,np.nan,.5,.5,0.,0.,18.,1j)


class DisplayTests(unittest.TestCase):
    def test_softening(self):
        p=np.array([0.,.04,.36,1.])
        np.testing.assert_array_equal(carry.score(p,False),p)
        np.testing.assert_allclose(carry.score(p,True),[0.,.2,.6,1.])

    def test_follow_capture_and_release(self):
        for guarded in (True,False):
            state=carry.Follow(guarded)
            for j in range(80):
                point=state.tick((0.,0.,1.),np.inf,10j,1. if j<40 else 0.)
                if j==39:
                    self.assertAlmostEqual(point[1],10.,places=6)
            self.assertAlmostEqual(point[1],0.,places=6)

    def test_reacquire_and_speed(self):
        for k in settle.NAMES:
            state=settle.Adjust(k)
            old=0j
            for j in range(50):
                a=10. if j>1 else 0.
                x,y,level=state.tick((0.,0.,2.),(a,0.,2.),0j)
                self.assertLessEqual(abs(x+1j*y-old),1.500001)
                self.assertEqual(level,2.)
                old=x+1j*y
            self.assertAlmostEqual(x,a,places=5)
        for adaptive in (True,False):
            s=ease.Ease(adaptive)
            for j in range(30):
                self.assertEqual(s.tick((.5*j,0.,0.),.5),(.5*j,0.,0.))

    def test_stream_independent_of_other_wifi_schedules(self):
        def make(modes):
            return settle.Session({},1.,np.array([1.,0.,0.,0.,0.]),None,modes)
        a=make(['none'])
        b=make(['none','full'])
        for j in range(40):
            obs={'none':((j*.5,0.,0.),np.inf)}
            inputs=(0.,.5,.5,0.,0.,1.,1j)
            self.assertEqual(a.tick(*inputs,obs)['none'],b.tick(*inputs,
                obs|{'full':((j*.1,0.,0.),0.)})['none'])
        with self.assertRaises(ValueError):
            a.tick(*inputs,{})

    def test_veto_if_more_reversals(self):
        for package in (ease,settle):
            rows={k:dict(scores={m:dict(pass5=5,pass3=4,p90_m=9.) for m in ('prior',*package.NAMES)},
                    screens={m:dict(reverse_4=2) for m in ('prior',*package.NAMES)}) for k in policy.PRIMARY}
            name=package.NAMES[0]
            rows['none']['scores'][name]['pass5']=7
            self.assertEqual(package.choose(rows)['selected'],name)
            rows['none']['screens'][name]['reverse_4']=3
            self.assertEqual(package.choose(rows)['selected'],'prior')


class Splits(unittest.TestCase):
    def test_no_query_route_in_either_role(self):
        rows={((i,device),j):(np.array([[i,j]]),np.ones(1))
              for i in (1,2,4) for j in (1,2,4) for device in (3,4)}
        for fold in (1,2,4):
            a,b=learn.examples(rows,fold)
            self.assertFalse((a==fold).any())
            self.assertEqual(len(b),8)

    def test_revisit_guard(self):
        for start,end,before,after in learn.ranges(2000):
            self.assertTrue(before==0 or start-before>=180)
            self.assertTrue(after==2000 or after-end>=180)
            self.assertLessEqual(end-start,120)

    def test_choose_on_development_only(self):
        s={k:dict(scores={m:dict(pass5=5,pass3=3,p90_m=7.) for m in policy.METHODS},
                  screens={m:dict(reverse_1=1) for m in policy.METHODS}) for k in policy.PRIMARY}
        self.assertEqual(policy.choose(s)['selected'],'prior')
        s['none']['scores']['rotate']['pass5']=8
        self.assertEqual(policy.choose(s)['selected'],'rotate')
        s['full']['scores']['rotate']['pass5']=4
        self.assertEqual(policy.choose(s)['selected'],'prior')
