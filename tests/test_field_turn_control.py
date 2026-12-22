"""Additional regressions for late corrections, raw gyro timestamps and grouping."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from track_pool import follow
from field_turn import stream,gap,near,native,audit,running
from tests.test_field_turn import fixture


def sample(n=28):
    t=np.arange(n)
    w=dict(screen=np.c_[t*.5+8.,np.zeros(n),np.ones(n)],active=np.full(n,.5+0j),
           level=np.ones(n),take=np.zeros(n,bool))
    p=dict(z=np.c_[t*.5,t*.5+10.].astype(complex),route=np.tile([.85,.1],(n,1)),
           session=np.tile([.95,.25],(n,1)),level=np.ones(n))
    return w,p


class Motion(unittest.TestCase):
    def test_needs_two_past_matches(self):
        w,p=sample()
        gates=near.proposal(w,near.peaks(p))
        self.assertEqual(gates[2][:8].tolist(),[0,0,1,1,2,2,3,3])
        x,enabled=near.playback(w,gates,2,True)
        np.testing.assert_allclose(x[:4],w['screen'][:4])
        self.assertGreater(enabled,0)
        self.assertLessEqual(np.linalg.norm(np.diff(x[:,:2],axis=0),axis=1).max(),1.5)

    def test_ambiguous_alternative_is_not_followed(self):
        w,p=sample()
        for key in ('session','route'):
            p[key][:,1]=.80
        self.assertFalse(near.proposal(w,near.peaks(p))[1].any())

    def test_new_floor_starts_fresh(self):
        w,p=sample()
        w['level'][10:]=2
        p['level'][10:]=2
        w['screen'][10:,2]=2
        n=near.proposal(w,near.peaks(p))[2]
        self.assertEqual(n[10:15].tolist(),[0,0,1,1,2])

    def test_no_gap_and_reception_returns(self):
        w,p=sample()
        x=near.peaks(p)
        out,n=gap.supplement(w,np.zeros(len(w['screen']),bool),x)
        self.assertEqual(n,0)
        np.testing.assert_array_equal(out,w['screen'])
        after,n=gap.supplement(w,np.arange(len(out))<12,x)
        self.assertGreater(n,0)
        np.testing.assert_array_equal(after[-1],out[-1])
        self.assertLessEqual(np.linalg.norm(np.diff(after[:,:2],axis=0),axis=1).max(),1.500001)

    def test_single_stream_tie_and_unusable(self):
        w,p=sample()
        n=len(w['screen'])
        x=np.full((n,11),.1)
        x[:,0]=x[:,5]=.95
        valid=np.ones((n,10),bool)
        valid[7:12,0]=False
        valid[15,:]=False
        z=np.tile(np.arange(10),(n,1)).astype(complex)
        data=dict(route=x,session=x,usable=~w['take'],ok=valid,z=z,g=z*0)
        expected,events=follow.render(w,data,'single')
        view,accepted,active=map(np.asarray,zip(*stream.passed(w,data)))
        np.testing.assert_array_equal(view,expected)
        np.testing.assert_array_equal(accepted,events['accept'])
        np.testing.assert_array_equal(active,events['active'])

    def test_repeat_markers_count_once_per_group(self):
        r=audit.average([True,True,True,False],['a','a','a','b'])
        self.assertEqual((r['groups'],r['hits'],r['mean_pct']),(2,3,50.))
        self.assertEqual(r['perfect'],1)

    def test_filtered_gap_is_not_a_physical_gap(self):
        t=np.arange(1,81)*.5
        self.assertTrue(audit.mask(t,np.empty(0))[-1])
        self.assertFalse(audit.mask(t,t[::3]).any())


class Native(unittest.TestCase):
    def test_sensor_compensation(self):
        r=native.native(*fixture(True))
        np.testing.assert_allclose(r['horizontal'],np.tile([1.,0.,0.],(len(r['mag']),1)),atol=1.e-4)
        np.testing.assert_allclose(r['mag'][:,1],12.,atol=.001)

    def test_gyro_causal_irregular(self):
        rng=np.random.default_rng(743)
        times=np.r_[0.,rng.uniform(.002,.01,1200).cumsum()]
        stream=np.c_[times,rng.normal(size=(len(times),3))]
        tick=np.arange(0.,5.,.02)
        whole,_=native.frame(tick,stream)
        for last in [24,57,170]:
            r,_=native.frame(tick[:last+1],stream[times<=tick[last]])
            np.testing.assert_allclose(r,whole[:last+1],atol=1.e-9)

    def test_constant_gyro_and_reference_axes(self):
        t=np.arange(0.,4.,.5)
        samples=np.arange(-.01,4.1,.005)
        data=np.c_[samples,np.tile([0.,0.,np.pi/2],(len(samples),1))]
        for rate in running.RATES:
            r=running.rotations(data,t,rate)
            angle=running.angle(r[:-1],r[1:])
            np.testing.assert_allclose(angle,45.,atol=.0001)
            other=Rotation.from_rotvec([.3,.1,.5]).as_matrix()
            np.testing.assert_allclose(running.angle(r[:-1]@other,r[1:]@other),angle,atol=.0001)

    def test_missing_gyro(self):
        t,a,g,b=fixture()
        self.assertFalse(native.native(t,a,g[:0],b)['usable'].any())
        with self.assertRaises(ValueError):
            running.rotations(g[5:,:],np.arange(0.,3.,.5),'native')

class Switch(unittest.TestCase):
    def test_required_history_and_wakeup(self):
        from field_turn.radio import Availability
        tracker=Availability()
        usual=(0.,0.,1.)
        other=(30.,0.,1.)
        for i in range(24):
            self.assertEqual(tracker.step(usual,other,False),(usual,False))
        self.assertEqual(tracker.step(usual,other,True),((1.5,0.,1.),True))
        self.assertEqual(tracker.step(usual,other,True),(usual,False))
        with self.assertRaises(ValueError):
            tracker.step(usual,(3.,2.,0.),False)

    def test_prefix_and_unresolved_fix(self):
        from field_turn.radio import replay
        w,_=sample(90)
        s=w['screen']
        views=dict(baseline=s,power_pool=s+np.array([2.,0.,0.]),turn_pool=s+np.array([4.,0.,0.]))
        sig=np.full((90,4),np.nan)
        sig[40:47,3]=0.
        out,active=replay(sig,views)
        self.assertTrue(active[40])
        self.assertFalse(active[41])
        for n in (24,25,40,60):
            short,used=replay(sig[:n],{k:v[:n] for k,v in views.items()})
            np.testing.assert_array_equal(used,active[:n])
            for k in short:
                np.testing.assert_array_equal(short[k],out[k][:n])
