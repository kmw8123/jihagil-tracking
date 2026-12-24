"""Regression checks for inertial propagation, label separation and display limits."""
import unittest
import numpy as np
from coast_choice import model as m


def walk(n=90):
    x=np.arange(n)*.5
    old=np.column_stack((x,np.zeros(n),np.ones(n)))
    # The first sample has a large offset so accidental double inclusion is visible.
    v=np.full(n,.5+.1j)
    v[0]=19j
    grid=x[::2,None]+1j*np.arange(8)[None,:]
    a=dict(t=x,s=old.copy(),v=v,z=grid,score=np.ones(grid.shape,dtype='f4')*.42)
    return a,old.copy(),old


class Candidates(unittest.TestCase):
    def test_anchor_not_counted_twice(self):
        a,view,old=walk()
        d=m.candidates(a,old,np.arange(len(old)))
        self.assertFalse(d['valid'][0].any())
        for col,sec in enumerate(m.LAGS):
            tick=int(2*sec)
            self.assertFalse(d['live'][tick-1,col])
            self.assertAlmostEqual(d['points'][tick,col],old[tick,0]+.1j*sec)
            self.assertAlmostEqual(d['points'][tick,col+7],old[tick,0]+.2j*sec)

    def test_resets(self):
        for kind in ('level','missing','v','time'):
            a,view,old=walk()
            if kind=='level':
                a['s'][44:,2]=old[44:,2]=2.
            if kind=='v':
                a['v'][44]=complex(np.nan,0.)
            if kind=='time':
                a['t'][44:]+=4.
            if kind=='missing':
                a['s'][44,:]=old[44,:]=np.nan
            d=m.candidates(a,old,np.arange(len(old)))
            self.assertFalse(d['live'][44].any())
            self.assertFalse(d['live'][46,1:].any())
            self.assertFalse(d['live'][-1,-1])
            self.assertTrue(d['live'][-1,4])

    def test_prefix_and_future_mutation(self):
        a,v,b=walk()
        t=np.arange(37)
        def build():
            d=m.candidates(a,b,t)
            return (d['points'],*m.features(a,v,d))
        baseline=build()
        a['v'][37:]=7j
        a['s'][37:]=np.nan
        a['z'][19:]+=3j
        a['score'][19:]=1.
        b[37:,:2]+=100.
        v[37:,:2]+=100.
        for x,y in zip(baseline,build(),strict=True):
            np.testing.assert_array_equal(x,y)

    def test_supervision_only(self):
        a,v,b=walk()
        labels=np.array([[23.49,0.,0.,1.]])
        def data(truth):
            return m.examples(a,v,b,labels,np.array([truth]))[0]
        x,y,w=data(23.+0j)
        z,q,k=data(23.+6j)
        self.assertEqual(x.shape[1],86)
        np.testing.assert_array_equal(x,z)
        np.testing.assert_array_equal(w,k)
        self.assertAlmostEqual(w.sum(),1.)
        self.assertFalse(np.array_equal(y,q))
        with self.assertRaises(ValueError):
            m.examples(a,v,b,np.array([[100.,0.,0.,1.]]),np.array([10j]))

    def test_no_repeated_self_feedback(self):
        a,v,b=walk()
        original=b.copy()
        predict=lambda x:np.where(x[:,0]==12.,.9,-1.)
        choice=m.rank(a,v,b,predict)
        p,count=m.display(a,b,choice,.05)
        self.assertGreater(count,0)
        self.assertTrue((p[:,2]==1.).all())
        np.testing.assert_array_equal(b,original)
        np.testing.assert_array_equal(p[0],b[0])
        self.assertLessEqual(abs(np.diff(m.coord(p))).max(),1.50001)
        np.testing.assert_array_equal(m.display(a,b,choice,m.HOLD)[0],b)

    def test_confirmation_and_turn(self):
        a,_,b=walk()
        gain=np.zeros(len(b))
        gain[9:11]=1.
        target=m.coord(b)+4j
        col=np.zeros(len(b),int)
        p,n=m.display(a,b,(target,gain,col),.02)
        self.assertEqual(n,1)
        self.assertAlmostEqual(p[10,1],.175)
        target[9]+=6j
        q,n=m.display(a,b,(target,gain,col),.02)
        self.assertEqual(n,0)
        np.testing.assert_array_equal(q,b)


if __name__=='__main__':
    unittest.main()
