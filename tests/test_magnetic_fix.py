import unittest
import numpy as np
from magnetic_fix import CUTS,fit,model as m


def stream(n=42):
    v=np.full(n,.45+.02j)
    t=.5*np.arange(n)
    z=np.cumsum(v)[::2,None]+np.arange(8)*8.
    q=np.tile(np.linspace(.92,.22,8),(len(z),1))
    return dict(t=t,v=v,z=z,q=q,floor=np.zeros(n))


def predict(x):
    return x[:,0]


class Magnetic(unittest.TestCase):
    def test_observation_expires(self):
        from magnetic_fix.availability import trailing
        a=np.zeros(37,bool)
        a[8]=True
        n=20
        y=trailing(a,n)
        np.testing.assert_array_equal(np.flatnonzero(y),np.arange(8,28))
        np.testing.assert_array_equal(trailing(a[:23],n),y[:23])

    def test_reports(self):
        from magnetic_fix import verify
        verify.verify()

    def test_clock_prefix(self):
        w=stream()
        z,q=m.project(w,predict)
        for n in (1,2,13,24,31):
            a,b=m.project(stream(n),predict)
            np.testing.assert_allclose(a,z[:n],atol=1.e-12,rtol=0.)
            np.testing.assert_array_equal(b,q[:n])
        np.testing.assert_allclose(z,w['v'].cumsum())

    def test_no_input(self):
        w=stream()
        w['q'][:]=0
        _,q=m.project(w,predict)
        self.assertTrue((q<0.).all())
        a,b,c=m.candidates(w,np.array([0]))
        self.assertEqual(a.shape,(0,m.WIDTH))

    def test_floor_and_gap(self):
        for key in ('t','floor'):
            w=stream()
            w[key][15:]+=2.
            w['q'][8:]=0.
            _,q=m.project(w,predict)
            self.assertTrue((q[:15]>0.).all())
            self.assertTrue((q[15:]<0.).all())
        w=stream()
        w['floor'][8]=np.nan
        self.assertTrue((m.project(w,predict)[1][8:10]<0.).all())

    def test_rotation_offset(self):
        w=stream()
        alt=dict(w,z=w['z']*1j+11-2j,v=w['v']*1j)
        a,i,z=m.candidates(w,np.array([2,8,14,23,30]))
        b,j,y=m.candidates(alt,np.array([2,8,14,23,30]))
        np.testing.assert_array_equal(i,j)
        np.testing.assert_allclose(a,b,atol=1.1e-5,rtol=0.)
        np.testing.assert_allclose(z*1j+11-2j,y,atol=1.e-12)

    def test_tie_first(self):
        z,q=m.select(np.array([.8,.8,.7]),np.array([0,0,2]),np.array([2j,3j,4j]),3)
        np.testing.assert_array_equal(z,[2j,0j,4j])
        np.testing.assert_array_equal(q,[.8,-1.,.7])

    def test_exact_clocks_for_training(self):
        w=stream()
        idx=np.array([3,6,17,29])
        y=np.zeros((4,4))
        y[:,0]=w['t'][idx]+.12
        truth=w['v'].cumsum()[idx]
        counts,(x,row,errors,weights)=fit.examples(w,y,truth)
        self.assertEqual(counts['available'],len(idx))
        np.testing.assert_allclose(np.bincount(row,weights=weights),1.)
        z,q=m.select(predict(x),row,errors,len(idx))
        np.testing.assert_allclose(z,0.,atol=1.e-12)

    def test_invalid(self):
        w=stream()
        w['q'][5,0]=float('nan')
        with self.assertRaises(ValueError):
            m.project(w,predict)

    def test_choice(self):
        pooled={str(c):dict(pass5=0,accepted=0) for c in CUTS}
        pooled['0.6'].update(accepted=200,pass5=189)
        pooled['0.7'].update(accepted=145,pass5=145)
        self.assertEqual(fit.choose(pooled),1.01)
        pooled['0.7'].update(accepted=200,pass5=190)
        self.assertEqual(fit.choose(pooled),.7)

    def test_display(self):
        w=stream(75)
        base=np.zeros((75,3))
        point=np.full(75,24.+0j)
        scores=np.zeros(75)
        scores[2]=1.
        self.assertFalse(m.follow(w,base,point,scores,.8)[1].any())
        scores[4]=1.
        out,move=m.follow(w,base,point,scores,.8)
        self.assertTrue(move[4] and move[16] and not move[17:].any())
        self.assertLessEqual(abs(np.diff(out[:,0])).max(),1.5)
        self.assertLess(out[-1,0],.001)
        base[:,2]=1.
        np.testing.assert_array_equal(m.follow(w,base,point,scores,.8)[0],base)


class Agreement(unittest.TestCase):
    def fixture(self,n=70):
        w=stream(n)
        point=np.cumsum(w['v'])+10.
        w.update(point=point,confidence=np.full(n,.91))
        base=np.column_stack([point.real-10.,point.imag,w['floor']])
        return w,base,np.zeros(n,bool)

    def test_quiet_window(self):
        from magnetic_fix import gate
        w,b,rx=self.fixture()
        rx[16]=True
        a=gate.features(w,b,rx)
        self.assertEqual(a['row'][0],10)
        self.assertFalse(((a['row']>=16)&(a['row']<56)).any())
        self.assertIn(56,a['row'])

    def test_prefix_without_labels(self):
        from magnetic_fix import gate
        w,b,rx=self.fixture()
        first=gate.features(w,b,rx)
        for n in (4,16,36,55):
            partial=gate.features({k:v[:n] for k,v in w.items()},b[:n],rx[:n])
            for key in ('x','row','target'):
                np.testing.assert_array_equal(first[key][first['row']<n],partial[key])

    def test_competition(self):
        from magnetic_fix import gate
        w,b,rx=self.fixture()
        w['point']=np.arange(len(b))*12.+0j
        a=gate.features(w,b,rx)
        self.assertFalse(len(a['row']))
        w,b,rx=self.fixture()
        w['floor'][:]=1.
        self.assertFalse(len(gate.features(w,b,rx)['row']))

    def test_missing_and_cap(self):
        from magnetic_fix import gate
        w,b,rx=self.fixture()
        b[24]=np.nan
        a=gate.features(w,b,rx)
        p=np.full(len(a['x']),.6)
        off,count=gate.screen(a,p,2.)
        self.assertEqual(count,0)
        np.testing.assert_array_equal(off,b)
        out,count=gate.screen(a,p,.5)
        self.assertGreater(count,0)
        self.assertTrue(np.isnan(out[24]).all())
        self.assertLessEqual(np.nanmax(np.linalg.norm(np.diff(out[:,:2],axis=0),axis=1)),1.5000001)

    def test_cost_and_tie(self):
        from magnetic_fix import gate,train_gate
        a={str(k):dict(marks=20,pass5=15,pass3=14,loss=0) for k in gate.CUTS}
        self.assertEqual(train_gate.choose({'a':a}),2.)
        a['0.2']['pass5']=16
        self.assertEqual(train_gate.choose({'a':a}),.2)
        self.assertTrue((np.diff(gate.utility(np.array([2.,4.,6.])))<0).all())
