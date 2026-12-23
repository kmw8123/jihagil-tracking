"""Check the streaming contract, including missing samples and causal floor switches."""
import unittest
import numpy as np
from walk_graph.live import Fusion,retention
from walk_graph import radio,level
from motion_radius import learn


class Controller(unittest.TestCase):
    def test_retention(self):
        self.assertEqual(0.,retention(0j,[1j],1j,1j,1j,1j))
        self.assertEqual(1.,retention(2j,[1j],1j,1j,1j,1j))
        self.assertAlmostEqual(.25,retention(1j,[1j,3j],2j,1j,3j,3j))

    def test_agree(self):
        a,b=Fusion(),Fusion(True)
        for j in range(30):
            packet=0j,0,0j,10j,10j,10j,.9
            self.assertEqual(a.tick(.5*j,packet),b.tick(.5*j,packet))
        self.assertGreater(a.shown.imag,8.)
        self.assertEqual(len(a.history),10)

    def test_gap_and_switch(self):
        for missing in (True,False):
            f=Fusion(True)
            for j in range(6):
                f.tick(j*.5,(0j,1,0j,8j,8j,8j,.7))
            self.assertGreater(f.offset.imag,0.)
            if missing:
                self.assertIsNone(f.tick(3.,None))
                self.assertEqual(len(f.history),0)
            f.tick(3.5 if missing else 3.,(0j,1 if missing else 2,0j,8j,8j,8j,.7))
            self.assertEqual(f.offset,0j)
            self.assertEqual(len(f.history),1)

    def test_invalid_clock_and_power(self):
        f=Fusion()
        packet=(0j,1,0j,8j,8j,8j,.7)
        f.tick(.5,packet)
        for time,frame in [(1.5,packet),(.5,None),(float('nan'),None),
                           (1.,(*packet[:-1],1.2)),(1.,(0j,1.2,*packet[2:])),
                           (1.,(complex(float('nan')), *packet[1:]))]:
            with self.assertRaises(ValueError):
                f.tick(time,frame)
        self.assertEqual(f.tick(1.,packet),0j)

    def test_batch_and_online(self):
        rng=np.random.default_rng(6)
        n=140
        step=rng.normal(size=n)+1j*rng.normal(size=n)
        a=step.cumsum()
        old=np.c_[a.real,a.imag,np.arange(n)//40]
        old[30:32]=np.nan
        x=a+9
        y=a+10
        p=a+11
        q=rng.random(n)
        reference=radio.merge(dict(v=step),x,y,p,q,old)
        f=Fusion()
        for i in range(n):
            b=old[i]
            frame=None if np.isnan(b[2]) else (a[i],b[2],step[i],x[i],y[i],p[i],q[i])
            shown=f.tick(i*.5,frame)
            if frame is None:
                self.assertIsNone(shown)
            else:
                np.testing.assert_allclose([shown.real,shown.imag],reference[i,:2],atol=1.e-9,rtol=0.)


class RadioHistory(unittest.TestCase):
    keys=[np.array([1,2]),np.array([3])]

    def make(self,when):
        t=np.arange(40)*.5
        n=len(when)
        return dict(t=t,mag=np.zeros((len(t),3)),valid=np.zeros(len(t),bool),
                    source=np.array([1,2,3,1][:n],int),time=np.array(when,float),
                    db=np.full(n,-55.),age=np.zeros(n),kind=np.array([0,0,1,0][:n],int))

    def test_same_floor_and_no_reception(self):
        f=np.zeros(40)
        for times in ([],[0.,2.,9.,14.]):
            w=self.make(times)
            x=learn.features(w,np.ones(40,complex),f,self.keys,'research')
            np.testing.assert_array_equal(level.restarted(w,f,self.keys),x[:,182:])
            if not times:
                self.assertFalse(level.restarted(w,np.arange(40)%2,self.keys).any())

    def test_previous_floor_only(self):
        w=self.make([0.])
        f=np.ones(40)
        f[0]=0
        x=learn.features(w,np.ones(40,complex),f,self.keys,'research')
        self.assertTrue(x[29,182:].any())
        self.assertFalse(x[30,182:].any())
        y=level.restarted(w,f,self.keys)
        self.assertTrue(y[0].any())
        self.assertFalse(y[1:].any())

    def test_tick_boundary_both_radios(self):
        w=self.make([0.,.5,.5])
        f=np.ones(40)
        f[[0,4]]=0
        y=level.restarted(w,f,self.keys)
        self.assertEqual(y[1,0],0.)
        self.assertGreater(y[1,1],0.)
        self.assertGreater(y[1,6],0.)
        self.assertFalse(y[4:].any())
        f[1]=np.nan
        self.assertFalse(level.restarted(w,f,self.keys)[1:].any())

    def test_reject_irregular_times(self):
        w=self.make([1.,.5])
        with self.assertRaises(ValueError):
            level.restarted(w,np.zeros(40),self.keys)
        with self.assertRaises(ValueError):
            level.starts([0,1,np.inf])
