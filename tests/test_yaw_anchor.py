"""Replays use generated observations only. Report checks need no sensor files."""
import unittest
import numpy as np
from yaw_anchor import evaluate, freeze, motion, packets, pose, radio, switch, verify


def sample(n=40):
    w=dict(v=np.full(n,.6+.1j),begin=np.array(0j),level=np.array(0.),f=np.zeros(n),
           valid=np.ones(n,bool),gps=np.full(n,np.nan+0j),error=np.full(n,np.nan))
    w['gps'][::7]=18+8j
    w['error'][::7]=18.
    atlas={0:pose.Floor(np.arange(-12,35)+.5j)}
    full=dict(point=np.zeros((n,2),complex),trust=np.zeros((n,2)))
    full['point'][::5,0]=9+3j
    full['trust'][::5,0]=.88
    sparse={k:np.zeros_like(v) for k,v in full.items()}
    return w,atlas,full,sparse


class LocationTests(unittest.TestCase):
    def test_integrity(self):
        self.assertTrue(verify.verify())

    def test_detect_arrivals(self):
        t=.5*np.arange(1,31)
        a=switch.missing(t,[],[9.])
        np.testing.assert_array_equal(a,(t>=6)&(t<9))
        self.assertFalse(switch.missing(t,[1.],[]).any())
        np.testing.assert_array_equal(a[:15],switch.missing(t[:15],[],[]))
        with self.assertRaises(ValueError):
            switch.missing([1.,1.],[],[])

    def test_handoff(self):
        xy=np.c_[np.arange(20)*.1,np.zeros(20),np.arange(20)//8]
        src={'combined_joint':np.full(20,-27+2j)}
        active=np.arange(len(xy))>=11
        out=switch.handoff(xy,src,active,'research','replace')
        np.testing.assert_array_equal(out[:11],xy[:11])
        np.testing.assert_array_equal(out[:,2],xy[:,2])
        self.assertLess(out[11,0],xy[10,0])
        self.assertLessEqual(np.linalg.norm(np.diff(out[:,:2],axis=0),axis=1).max(),1.500001)
        self.assertIs(switch.handoff(xy,{},~np.ones(20,bool),'research','replace'),xy)

    def test_reversal_waits_for_one_tick(self):
        # Count changes between displayed frames. The initial seed is not a frame.
        z=np.array([0,1,0,-1,-2,-3],complex)
        m=np.ones(len(z),bool)
        out,brakes=motion.display(0j,z,m,z,'brake')
        np.testing.assert_array_equal(out[:4],[0.,1.,1.,-.5])
        self.assertEqual(brakes,1)
        totals=motion.stats(out,brakes,m,z)
        self.assertEqual((totals['direct'],totals['within_two']),(0,1))
        np.testing.assert_array_equal(out[:3],motion.display(0j,z[:3],m[:3],z[:3],'brake')[0])

    def test_baseline_unchanged_before_activation(self):
        z=np.array([1,0,-1,-2,-3],complex)
        m=np.zeros(len(z),bool)
        for arm in motion.ARMS:
            out,n=motion.display(0j,z,m,z*4,arm)
            np.testing.assert_array_equal(out,z)
            self.assertEqual(n,0)

    def test_trajectory_prefix(self):
        args=sample()
        all_steps=freeze.predict(*args,40)
        prefix=freeze.predict(*args,22)
        for k,methods in all_steps.items():
            for key,x in methods.items():
                np.testing.assert_allclose(x[:22],prefix[k][key],atol=1.e-10)
            self.assertLessEqual(abs(np.diff(np.r_[0j,methods['capped']])).max(),1.500001)

    def test_separate_sensors(self):
        w,m,a,b=sample()
        orig=pose.replay(w,m,a,b)
        no_rf=pose.replay(w,m,b,b)
        w['gps'][:]=np.nan
        no_gps=pose.replay(w,m,a,b)
        for k in ('map','gps','sparse'):
            np.testing.assert_array_equal(orig[k]['joint'],no_rf[k]['joint'])
        for k in ('map','radio'):
            np.testing.assert_array_equal(orig[k]['joint'],no_gps[k]['joint'])
        for copy in (no_gps,no_rf):
            self.assertGreater(abs(orig['combined']['joint']-copy['combined']['joint']).max(),.001)
        for arg in [dict(w,mark=[]),dict(w,AHRS=[]),dict(w,MAGN=[])]:
            with self.assertRaises(ValueError):
                pose.replay(arg,m,a,b)

    def test_packet_clock(self):
        data=packets.compress(np.array([
            [1,1,-55,2,0],[2,1,-55,2,0],[2,1,-58,5,0],[3,1,-55,2,1],
            [30.99,5,-66,5,0],[31,6,-68,5,0],[31,7,-48,2,0]]))
        np.testing.assert_array_equal(data['time'],[1,2,3,30.99,31,31])
        np.testing.assert_array_equal(packets.sparse(data,0)['time'],[1,31,31])

    def test_features_have_no_global_axes(self):
        a=np.array([[9.,0.,12.]])
        b=np.array([[[10.,0.,12.],[12.,9.,10.],[0.,0.,15.]]])
        sim=np.array([[.95,.62,.4]])
        z=np.array([[0j,2j,8+3j]])
        l=np.array([[1,1,2]])
        ids=np.array([[0,1,0]])
        first=radio.features(a,b,sim,z,l,sim,ids,0)
        second=radio.features(a[:,::-1],b[:,:,::-1],sim,1j*z+45-20j,9-l,sim,ids+5,0)
        self.assertEqual(first.shape,(1,3,24))
        np.testing.assert_allclose(first,second,atol=1.e-10)

    def test_unavailable_never_counted(self):
        truth=np.array([[0.,0.,0.,1.],[.4,0.,0.,1.],[1.,0.,0.,1.],
                        [2.,0.,0.,2.],[3.,0.,0.,2.]])
        e=evaluate.error(np.array([1.,2.]),np.array([5.+0j,2.+0j]),np.ones(2),truth,np.zeros(2))
        s=evaluate.scores([e])
        self.assertEqual([s[k] for k in ('points','pass5','pass3','wrong_floor','missing')],[4,1,0,1,2])
