import unittest
import numpy as np
from fix_risk import evidence as e,train


def inputs(n):
    v = np.full(n,.5+.2j)
    prior = v.cumsum()
    target = prior+1.
    f = np.zeros(n)
    obs = np.full((n,4),np.nan)
    obs[::3] = np.column_stack([f,prior.real+.2,prior.imag+.3,np.ones(n)])[::3]
    extra = np.zeros((n,3))
    return f,v,prior,target,obs,extra


class GateTests(unittest.TestCase):
    def test_never_needs_future(self):
        args = inputs(87)
        x,ok = e.build(*args)
        self.assertEqual(int(ok.sum()),29)
        for k in (1,2,5,16,42,53,86):
            row,mask = e.build(*(a[:k] for a in args))
            np.testing.assert_array_equal(x[:k],row)
            np.testing.assert_array_equal(ok[:k],mask)

    def test_rigid_motion(self):
        a = inputs(100)
        x,ok = e.build(*a)
        f,v,p,t,o,z = a
        turn = np.exp(.8j)
        delta = 185-72j
        pos = (o[:,1]+1j*o[:,2])*turn+delta
        o[:,1],o[:,2] = pos.real,pos.imag
        o[:,0] += 3
        b,keep = e.build(f+3,v*turn,p*turn+delta,t*turn+delta,o,z)
        np.testing.assert_array_equal(keep,ok)
        np.testing.assert_allclose(x,b,atol=1.e-5,rtol=0)

    def test_floor_wipes_state(self):
        a = inputs(20)
        a[0][8:] = 1
        a[4][12:,0] = 1
        x,ok = e.build(*a)
        self.assertFalse(ok[9])
        self.assertTrue(ok[12])
        self.assertEqual(x[12,e.FEATURES.index('history')],0)

    def test_missing_and_proba(self):
        class Model:
            def predict_proba(self,x):
                return np.tile([.5,.5],(len(x),1))
        args = inputs(30)
        keep,use,p = e.decision(Model(),*args)
        np.testing.assert_array_equal(keep,~use)
        self.assertEqual(max(p),.5)
        args[1][7] = np.nan
        with self.assertRaises(ValueError):
            e.build(*args)

    def test_observations_transport_only_as_labels(self):
        n=19
        t=np.arange(n)*.5
        f=np.zeros(n)
        v=np.full(n,.5+0j)
        obs=np.column_stack([f,t,np.zeros(n),np.ones(n)])
        y=np.array([[0,0,0,0],[8,0,8/111320,0]],float)
        obs[9,1]+=5.1
        j,bad,weight,count=train.labels(t,f,v,obs,np.ones(n,bool),y,np.zeros(2))
        self.assertEqual(count,1)
        self.assertAlmostEqual(weight.sum(),1)
        self.assertEqual(min(j),6)
        self.assertEqual(max(j),16)
        self.assertEqual(j[bad].tolist(),[9])
        f[10:]=1
        j,bad,_,_=train.labels(t,f,v,obs,np.ones(n,bool),y,np.zeros(2))
        self.assertEqual(min(j),10)

    def test_no_skipping_invalid_row(self):
        a = inputs(30)
        a[-1][22,0] = np.inf
        with self.assertRaises(ValueError):
            e.build(*a)

    def test_display_handoff_only_on_enabled_walk(self):
        from fix_risk.predict import compare_floors
        before=np.zeros((8,3))
        after=before.copy()
        after[1:4,2]=1
        self.assertEqual(compare_floors(before,after,True),3)
        with self.assertRaises(ValueError):
            compare_floors(before,after,False)
        after[1,2]=2
        with self.assertRaises(ValueError):
            compare_floors(before,after,True)
        after[1,2]=np.nan
        with self.assertRaises(ValueError):
            compare_floors(before,after,True)
