"""Regression tests for map-conditioned arrival classification."""
import unittest
import numpy as np
from turn_arrival import imu,geometry,train,winding,replay,predict,outline,exterior,guard
from turn_arrival.storage import features,ref


def example(n=95):
    t=np.arange(n)
    x=np.zeros((n,86))
    x[:,7]=.7
    r=np.zeros(n)
    r[40:65]=np.pi/12.
    screen=np.column_stack((np.zeros((n,2)),np.ones(n)))
    return x,r,np.ones(n,bool),screen


def link(a=1,b=2,turn=1,origin=0j,dest=2j):
    return geometry.Link(origin,dest,a,b,40,10,turn)


class Input(unittest.TestCase):
    def test_no_label_channel(self):
        x,r,v,_=example()
        with self.assertRaises(ValueError):
            imu.describe(np.c_[x,r,r],r,v)

    def test_no_future(self):
        x,r,v,_=example()
        a=imu.describe(x,r,v)
        for n in (1,19,57,94):
            np.testing.assert_array_equal(imu.describe(x[:n],r[:n],v[:n]),a[:n])

    def test_constant_speed_turn(self):
        x,r,v,_=example()
        a=imu.describe(x,r,v)
        b=imu.describe(x,-r,v)
        np.testing.assert_allclose(a[:,4],-b[:,4])
        np.testing.assert_allclose(a[:,9],b[:,9])
        self.assertTrue((a[:,4]!=0).any())

    def test_reject_test_walk(self):
        job=('2022','test',0)
        for fn in (winding.path,predict.path):
            with self.assertRaises(ValueError):
                fn(job)
        with self.assertRaises(ValueError):
            features(job,np.arange(4))

    def test_prior_registration(self):
        t=np.arange(1,50)*.5
        y=np.array([[0.,0.,0.,1.],[4.34,0.,0.,2.],[9.,0.,0.,2.]])
        idx,d=ref(y,t)
        self.assertEqual(list(idx),[7])
        self.assertEqual(list(d),[1])

    def test_training_overlap(self):
        with self.assertRaises(ValueError):
            train.labels(50,[30,35],[1,-1])


class Gate(unittest.TestCase):
    def test_refractory_and_quiet(self):
        p=np.tile([0.,0.,1.],(100,1))
        p[40:47]=[0.,1.,0.]
        p[52:60]=[0.,1.,0.]
        r=imu.events(p,.5)
        self.assertEqual(np.flatnonzero(r).tolist(),[1,61])

    def test_single_tick(self):
        p=np.tile([0.,1.,0.],(30,1))
        p[4]=[1.,0.,0.]
        self.assertFalse(imu.events(p,.4).any())

    def test_unique_pair(self):
        p=np.zeros(100,int)
        p[20]=1
        stats=imu.counts(p,[19,24],[1,1])
        self.assertEqual((stats['matched'],stats['late'],stats['missed']),(1,1,1))

    def test_wrong_orientation(self):
        p=np.zeros(100,int)
        p[20]=-1
        self.assertEqual(imu.counts(p,[21],[1])['extra'],1)


class Map(unittest.TestCase):
    def test_known_winding(self):
        *_,s=example()
        bank=[link(turn=-1),link(b=0,turn=1)]
        self.assertEqual(geometry.lookup(bank,s,40,1,True).dest,0)
        self.assertEqual(geometry.lookup(bank,s,40,1,False).dest,2)

    def test_wrong_start(self):
        *_,s=example()
        self.assertIsNone(geometry.lookup([link(a=0)],s,40,1))
        self.assertIsNone(geometry.lookup([link(origin=50j)],s,40,1))

    def test_no_geometry(self):
        *_,s=example()
        self.assertIsNone(geometry.lookup([],s,40,1))
        self.assertIsNone(geometry.lookup([link()],s,1,1))

    def test_ambiguous_landing(self):
        *_,s=example()
        self.assertIsNone(geometry.lookup([link(),link(b=0)],s,40,1,True))

    def test_past_entry_corrects_far_display(self):
        *_,s=example()
        s[40,0]=40.
        self.assertEqual(geometry.lookup([link()],s,40,1).dest,2)

    def test_floor_and_speed(self):
        *_,s=example()
        v=np.full(len(s),.3j)
        out,n=geometry.render(s,v,{50:link(dest=45j)},'joint')
        self.assertEqual(n,1)
        np.testing.assert_array_equal(out[:50],s[:50])
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(out[:,:2],axis=0),axis=1)),1.500001)
        self.assertEqual(int((out[:,2]!=1).sum()),16)

    def test_pressure_branch(self):
        *_,s=example()
        p=np.zeros(len(s),int)
        p[45]=1
        out,_,_=replay.apply(dict(active=np.zeros(len(s))),s,[link()],p,p,True)
        np.testing.assert_array_equal(out['joint'],s)
        self.assertEqual(out['with_pressure'][45,2],2)

    def test_empty_events(self):
        *_,s=example()
        p=np.zeros(len(s),int)
        out,_,_=replay.apply(dict(active=np.zeros(len(s))),s,[link()],p,p,False)
        for item in out.values():
            np.testing.assert_array_equal(item,s)


class Outside(unittest.TestCase):
    def test_map_calibration(self):
        q=np.array([[0.,0.],[2.,4.],[7.,5.],[9.,8.],[8.,-1.],[-1.,7.]])
        pixel=q[:,::-1]*10+[14,8]
        transform,scale,err=outline.register(q,pixel[::-1])
        np.testing.assert_allclose(np.c_[q,np.ones(len(q))]@transform,pixel,atol=1.e-7)
        self.assertLess(err,1.e-6)
        self.assertAlmostEqual(scale,10.)
        with self.assertRaises(ValueError):
            outline.register(q[:-1],pixel)

    def test_ignore_old_and_bad_gps(self):
        t=np.arange(1,14)*.5
        ref=np.array([[1.,0.,0.,3.],[5.,0.,0.,20.]])
        _,ok=exterior.locate(t,ref,np.zeros(2))
        self.assertFalse(ok[0])
        self.assertTrue(ok[1])
        self.assertFalse(ok[7:].any())

    def test_outline(self):
        p=outline.Outline(np.r_[np.eye(2),np.zeros((1,2))],np.array([-2,-2,5,5]),1.)
        np.testing.assert_array_equal(p.outside(np.array([0j,6.+2j,-3j])),[-2,1,1])

    def test_ambiguous_and_inside(self):
        p=outline.Outline(np.r_[np.eye(2),np.zeros((1,2))],np.array([0,0,5,5]),1.)
        anchors=np.array([-1.+1j,-1.-1j]),np.array([1.,2.])
        s=np.c_[[-2.,1.],[0.,1.],[0.,0.]]
        gps=np.full(2,1j),np.zeros(2,bool)
        m=exterior.measure(p,anchors,s,np.zeros(2),gps)
        self.assertFalse(m['ok'].any())

    def test_require_consensus_and_release(self):
        s=np.zeros((10,3))
        m=dict(ok=np.arange(10)<3,level=np.ones(10),point=np.full(10,9j),idx=np.zeros(10))
        v,on=exterior.render(s,m,'joint')
        self.assertEqual(np.flatnonzero(on).tolist(),[2])
        self.assertEqual(np.flatnonzero(v[:,2]).tolist(),[2,3,4,5,6,7])
        self.assertEqual(v[2,1],1.5)
        np.testing.assert_array_equal(v[-1],s[-1])

    def test_preserve_agreeing_floor(self):
        s=np.zeros((12,3))
        m=dict(ok=np.ones(12,bool),level=np.zeros(12),point=np.full(12,9j),idx=np.zeros(12))
        np.testing.assert_array_equal(guard.gated(s,m,6),s)
        m['level'][5:9]=1
        shifted=guard.gated(s,m,6)
        self.assertEqual(np.flatnonzero(shifted[:,2]).tolist(),[5,6,7,8])
        self.assertEqual(shifted[9,1],4.5)

    def test_short_exterior_dead_reckoning(self):
        p=outline.Outline(np.r_[np.eye(2),np.zeros((1,2))],np.array([-5,-5,24,0]),1.)
        anc=(np.array([4j,20.+4j]),np.array([0.,1.]))
        s=np.zeros((80,3))
        s[:,1]=4
        v=np.full(80,.5+0j)
        gps=(np.zeros(80,complex),np.zeros(80,bool))
        a=guard.alternatives(p,anc,s,v,gps)
        self.assertEqual(a['propagated'][40,2],1.)
        self.assertEqual(a['guarded'][40,2],0.)
        np.testing.assert_array_equal(a['propagated'][:18],s[:18])
