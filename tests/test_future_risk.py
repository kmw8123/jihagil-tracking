"""No sensor files or network are required by these regression tests."""
import copy
import unittest
import numpy as np
from future_risk import controller as ctrl,features as ft,trees


def example(n=24):
    view=np.column_stack((np.arange(n)*.5,np.zeros(n),np.ones(n)))
    z=view[::2,:1]+np.arange(8)[None,:]*1j
    a=dict(t=np.arange(n)*.5,v=np.full(n,.5+0j),s=view.copy(),z=z,score=np.ones_like(z.real)*.65)
    return a,view


class Forecast(unittest.TestCase):
    def test_clock(self):
        t=np.arange(24)*.5
        for sec in (4,8):
            k,j=ft.align(t,np.array([.19,8.,8.49]),sec)
            np.testing.assert_array_equal(k,[0,16,16])
            np.testing.assert_array_equal(j,k-2*sec)
        with self.assertRaises(ValueError):
            ft.align(t*2,np.array([8.]),4)

    def test_no_future(self):
        a,view=example()
        ticks=np.arange(11)
        normal=ft.evidence(a,view,True,ticks)
        a['z'][6:]+=100j
        a['score'][6:]=0.
        a['v'][11:]=3j
        a['s'][11:]+=7.
        view[11:]+=11.
        for x,y in zip(normal,ft.evidence(a,view,True,ticks),strict=True):
            np.testing.assert_array_equal(x,y)

    def test_label_is_future_screen(self):
        a,view=example()
        y=np.array([[8.,0.,0.,1.]])
        truth=np.array([8.+0j])
        base,_=ft.examples(a,view,y,truth,True,4)
        view[16,0]+=7.
        changed,stats=ft.examples(a,view,y,truth,True,4)
        self.assertEqual(stats['miss'],1)
        self.assertEqual(base[1][0],0)
        self.assertGreater(changed[3][0],.5)
        for i in (0,2,4):
            np.testing.assert_array_equal(base[i],changed[i])
        a['s'][12,2]=view[12,2]=2.
        reset,row=ft.examples(a,view,y,truth,True,4)
        self.assertEqual(row['reset'],1)
        self.assertTrue((reset[3]==0.).all())

    def test_empty_marks(self):
        a,view=example()
        block,stats=ft.examples(a,view,np.array([[2.,0.,0.,1.]]),np.array([0j]),True,8)
        self.assertEqual(stats['before'],1)
        self.assertTrue(all(len(x)==0 for x in block))

    def test_confirm_reset_and_speed(self):
        a,v=example()
        prob=np.zeros(len(v))
        prob[1:3]=1.
        target=v[:,0]+10j
        self.assertTrue(np.iscomplexobj(target))
        def simulate():
            return ctrl.apply(a['s'],v,a['v'],v,(prob,target,np.ones(len(v))),4,.25)
        p,stats=simulate()
        self.assertEqual(stats['requests'],1)
        self.assertEqual(stats['active'],9)
        self.assertEqual(p[1,1],0.)
        self.assertGreater(p[2,1],0.)
        self.assertLessEqual(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1).max(),1.500001)
        v[5:,2]=a['s'][5:,2]=2.
        p,stats=simulate()
        self.assertEqual(stats['active'],3)
        self.assertEqual(stats['cancel'],1)
        np.testing.assert_array_equal(p[:,2],v[:,2])
        target[1]-=4j
        self.assertEqual(simulate()[1]['requests'],0)
        prob[1]=0.
        np.testing.assert_array_equal(simulate()[0],v)

    def test_export(self):
        doc=trees.load('research')[4]
        invalid=copy.deepcopy(doc)
        invalid['risk']['trees'][0][0]=[0,1.,0,1]
        with self.assertRaises(ValueError):
            trees.validate(invalid)
        bad=np.full((1,127),np.inf)
        with self.assertRaises(ValueError):
            trees.predict(doc['risk'],bad)
        tiny=dict(variant='gain',width=1,bias=.5,trees=[[[0,1.,1,2],0.,2.]])
        np.testing.assert_array_equal(trees.predict(tiny,np.array([[1.],[2.]])),[.5,2.5])


if __name__=='__main__':
    unittest.main()
