import unittest
import numpy as np
from wall_field import particles as pf,bearing as b,diagnose,velocity,reversal


def data(n):
    z=np.column_stack((np.arange(30),np.zeros(30),np.zeros(30)))
    p=np.zeros((n,30))
    p[np.arange(n),np.minimum(np.arange(n)//2,29)]=1.
    gyro=np.full(n,.5j)
    return dict(arc=gyro,pts=z,p=p)


class Bearings(unittest.TestCase):
    def test_no_future(self):
        r=data(60)
        a=b.infer(np.zeros(60),**r,layers={})
        r['p'][36:]=r['p'][36:,::-1]
        q=b.infer(np.zeros(60),**r,layers={})
        for key in a:
            for x,y in zip(a[key],q[key],strict=True):
                np.testing.assert_allclose(x[:36],y[:36])

    def test_straight_motion(self):
        r=data(60)
        z,ok,v=b.infer(np.zeros(60),**r,layers={})['relative']
        self.assertTrue(ok[-1])
        self.assertLess(abs(z[-1]-29.),2.)
        self.assertGreater(v[-1].real,.35)

    def test_inertial_rotation(self):
        r=data(60)
        a=b.infer(np.zeros(60),**r,layers={})
        r['arc']*=1j
        q=b.infer(np.zeros(60),**r,layers={})
        for k in a:
            for x,y in zip(a[k],q[k],strict=True):
                np.testing.assert_allclose(x,y,atol=1.e-7)

    def test_no_signal_no_position(self):
        r=data(60)
        r['p']*=0.
        for z,ok,v in b.infer(np.zeros(60),**r,layers={}).values():
            self.assertFalse(ok.any())
            np.testing.assert_allclose(v,0j)

    def test_floor_clears(self):
        r=data(60)
        f=np.repeat([0.,1.],30)
        for z,ok,v in b.infer(f,**r,layers={}).values():
            self.assertFalse(ok[30:].any())
            np.testing.assert_allclose(v[30:],0j)

    def test_no_future_index(self):
        with self.assertRaises(ValueError):
            b.shifted(np.ones(5),np.ones(5),np.ones(5,bool),np.arange(5)+1)

    def test_time_bins(self):
        ok=np.zeros(10,bool)
        ok[[1,8]]=True
        for point,key in [(0,'later'),(3,'earlier'),(5,'neither'),(9,'earlier')]:
            self.assertEqual(diagnose.window(ok,point,2),key)
        self.assertEqual(diagnose.window(ok,6,5),'both')


class Filter(unittest.TestCase):
    def test_resampling(self):
        np.testing.assert_array_equal(pf.resample(np.array([.25,0.,.75,0.]),.5),[0,2,2,2])

    def test_no_future(self):
        r=data(60)
        f=np.zeros(60)
        original=pf.propose(0j,f,r,{})
        r['arc'][42:]*=1j
        r['p'][42:]=0.
        other=pf.propose(0j,f,r,{})
        for x,y in zip(original,other,strict=True):
            np.testing.assert_array_equal(x[:42],y[:42])

    def test_hold_duplicate(self):
        r=data(60)
        r['p'][2:]=r['p'][1]
        a=pf.propose(0j,np.zeros(60),r,{})
        self.assertEqual(a[3][-1],59)

    def test_disabled_branch_preserves_screen(self):
        r=data(60)
        f=np.zeros(60)
        s=np.c_[np.arange(60)*.5,f,f]
        a=pf.propose(0j,f,r,{})
        np.testing.assert_array_equal(pf.render(s,a,np.zeros(60,bool)),s)

    def test_cap_and_floor(self):
        r=data(60)
        f=np.repeat([0.,1.],30)
        s=np.c_[np.arange(60)*.5,np.zeros(60),f]
        a=pf.propose(0j,f,r,{})
        self.assertGreater(a[3][30],90)
        for flag in (None,np.ones(60,bool)):
            estimate=pf.render(s,a,flag)
            np.testing.assert_array_equal(estimate[:,2],s[:,2])
            np.testing.assert_array_equal(estimate[0],s[0])
            self.assertLess(np.linalg.norm(np.diff(estimate[:,:2],axis=0),axis=1).max(),1.50001)



class Velocity(unittest.TestCase):
    def test_prior_step(self):
        s=np.c_[np.arange(80,dtype=float),np.zeros((80,2))]
        np.testing.assert_allclose(velocity.render(s,np.ones(80)),s)

    def test_switch(self):
        s=np.zeros((4,3))
        s[2:,2]=1
        y=velocity.render(s,np.full(4,1j))
        self.assertEqual(y[2,1],0.)
        self.assertEqual(y[3,1],.5)
        np.testing.assert_equal(y[:,2],s[:,2])

    def test_limited_observations(self):
        s=np.zeros((10,3))
        v=np.zeros(10,complex)
        np.testing.assert_array_equal(velocity.views(s,v)['step'],s)
        self.assertNotIn('bank',velocity.views(s,v))
        enabled=np.zeros(10,bool)
        enabled[4:]=True
        args=(None,np.ones(10,complex))
        y=velocity.views(s,v,args,enabled)
        np.testing.assert_array_equal(y['fill'][:4],s[:4])
        self.assertGreater(y['fill'][4,0],0.)

    def test_outlier(self):
        s=np.zeros((50,3))
        s[8:,1]=80.
        out=velocity.render(s,np.full(50,-1000.+2.j))
        speed=np.linalg.norm(np.diff(out[:,:2],axis=0),axis=1)
        self.assertLessEqual(speed.max(),1.5000001)


class Reversals(unittest.TestCase):
    def test_aligned_turn(self):
        s=np.zeros((4,3))
        s[:,0]=[0.,1.,0.,1.]
        v=np.array([0.,1.,-1.,1.],complex)
        y=reversal.variants(s,v)
        np.testing.assert_allclose(y['selective'],s)
        self.assertAlmostEqual(y['reverse'][2,0],.7)

    def test_unsupported_jump(self):
        s=np.zeros((4,3))
        s[:,0]=[0.,1.,0.,1.]
        y=reversal.variants(s,np.zeros(4,complex))
        self.assertAlmostEqual(y['selective'][2,0],.7)
        self.assertEqual(y['selective'][0,0],0.)

    def test_no_lead_across_floor(self):
        s=np.c_[.5*np.arange(15),np.zeros(15),np.repeat([0.,1.,0.],5)]
        z=reversal.variants(s,np.full(15,.5+0j))['forward']
        np.testing.assert_array_equal(z[5:9],s[5:9])
        self.assertAlmostEqual(z[9,0],5.)

if __name__=='__main__':
    unittest.main()
