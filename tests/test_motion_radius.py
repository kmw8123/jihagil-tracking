"""Causal features, floor gating, motion cap and public evidence integrity."""
import unittest
import numpy as np
from motion_radius import learn,predict,verify,read


def example(n):
    t=np.arange(n)*.5
    return dict(t=t,mag=np.c_[t+20.,t-35.,t+21.],valid=np.ones(n,bool),
                time=t+.2,kind=np.zeros(n,int),source=np.ones(n,int),
                db=np.full(n,-48.),age=np.zeros(n))


class MotionRadius(unittest.TestCase):
    def test_phone_features_ignore_radio(self):
        w=example(64)
        level=np.zeros(64)
        velocity=np.full(64,.57+.12j)
        ref=learn.features(w,velocity,level,None,'phone')
        self.assertEqual(ref.shape,(64,182))
        a={key:w[key] for key in ('mag','valid','t')}
        np.testing.assert_array_equal(learn.features(a,velocity,level,None,'phone'),ref)

    def test_preceding_only(self):
        w=example(64)
        level=np.zeros(64)
        velocity=np.full(64,.57+.12j)
        keys=(np.array([1]),np.empty(0,int))
        ref=learn.features(w,velocity,level,keys,'research')
        w['mag'][32:]=300.
        velocity[32:]=-.56j
        w['db'][32:]=-98.
        level[32:]=2
        np.testing.assert_array_equal(learn.features(w,velocity,level,keys,'research')[:32],ref[:32])

    def test_floor_gate(self):
        net={'centres':np.array([[1.,1.,2.],[2.,7.,8.],[2.,9.,8.]])}
        p=np.tile([.8,.1,.1],(3,1))
        z,q=predict.local(net,p,np.array([1.,2.,3.]))
        self.assertAlmostEqual(z[0],1.+2j)
        self.assertAlmostEqual(z[1].imag,8.)
        self.assertLess(q[1],.21)
        self.assertTrue(np.isnan(z[2]))
        self.assertEqual(q[2],0.)

    def test_bound_and_change(self):
        obj=predict.Display(True)
        out=[obj.tick(0j,1,0j,18.+0j,.95) for _ in range(16)]
        self.assertEqual(out[:2],[0j,0j])
        self.assertGreater(out[-1].real,3.)
        out.append(obj.tick(1j,2,0j,2j,.8))
        self.assertLessEqual(abs(np.diff(out)).max(),1.500001)
        self.assertEqual(len(obj.history),1)
        self.assertEqual(obj.offset,0j)
        with self.assertRaises(ValueError):
            obj.tick(0j,1,0j,complex(np.nan,1.),.4)

    def test_reject_disagreement(self):
        obj=predict.Display(False)
        for _ in range(20):
            self.assertEqual(obj.tick(0j,0,0j,14j,.999),0j)
        self.assertEqual(obj.count,0)

    def test_smooth_order_and_limits(self):
        from motion_radius import smooth
        base=np.zeros((24,3))
        goal=base.copy()
        goal[:,0]=np.r_[np.zeros(2),np.full(10,14.),np.full(12,-8.)]
        step=np.zeros(len(base),complex)
        out=smooth.emit(base,goal,step)
        prefix=smooth.emit(base[:10],goal[:10],step[:10])
        np.testing.assert_array_equal(prefix,out[:10])
        self.assertLessEqual(abs(np.diff(out[:,0])).max(),1.500001)
        goal[10,2]=1.
        with self.assertRaises(ValueError):
            smooth.emit(base,goal,step)

    def test_source_and_totals(self):
        verify.verify()

    def test_inflate(self):
        r=read('results-research')
        r['values']['guarded']['subsets']['multi']['hit']+=1
        with self.assertRaises(ValueError):
            verify.verify_mode('research',read('fit-research'),r)
