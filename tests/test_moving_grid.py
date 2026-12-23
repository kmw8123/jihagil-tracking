"""Cross-check reported development coverage and time-causal receiver schedules."""
import unittest
from unittest.mock import patch
import numpy as np
from moving_grid import read,verify,receiver as r,field,live,follow,ablation


class PacketInput(unittest.TestCase):
    def setUp(self):
        self.w=dict(t=np.arange(0,61,.5),valid=np.zeros(122,bool),mag=np.zeros((122,3)),
                    time=np.array([-.5,0,0,0,3,29.99,30,30,31,31,34,60,61]),
                    age=np.array([0,5,0,0,5.1,0,0,0,0,0,0,0,0]),
                    db=np.array([-70]*9+[-104,-75,-72,-70]),
                    kind=np.array([0,0,0,1,0,0,0,1,0,0,1,0,0]),
                    source=np.array([2,2,4,2,2,4,2,2,3,4,4,4,4]))
        self.keys=(np.array([2,4]),np.array([2]))

    def test_clip_known_and_fresh(self):
        a=r.select(self.w,self.keys,'full')
        np.testing.assert_array_equal(a['time'],[0,0,0,29.99,30,30,60])
        np.testing.assert_array_equal(a['kind'],[0,0,1,0,0,1,0])

    def test_sparse_boundary_and_multi_ap(self):
        a=r.select(self.w,self.keys,'sparse')
        np.testing.assert_array_equal(a['time'],[0,0,30,60])
        np.testing.assert_array_equal(a['source'],[2,4,2,4])
        self.assertFalse(a['kind'].any())

    def test_off_and_no_mutation(self):
        a=r.select(self.w,self.keys,'off')
        self.assertEqual(len(a['time']),0)
        self.assertEqual(len(self.w['time']),13)
        for k in ('mag','valid','t'):
            np.testing.assert_array_equal(a[k],self.w[k])
        with self.assertRaises(ValueError):
            r.select(self.w,self.keys,'invalid')

    def test_one_channel(self):
        for name,value in ablation.KINDS.items():
            selected,valid=ablation.select(self.w,self.keys,name)
            self.assertTrue((selected['kind']==value).all())
            self.assertTrue((valid['kind']==value).all())
            self.assertEqual(len(valid['time']),5 if name=='wifi' else 2)
        with self.assertRaises(ValueError):
            ablation.select(self.w,self.keys,'both')

    def test_cut_future(self):
        for case in r.MODES:
            a=r.select(self.w,self.keys,case)
            b=r.select(self.w|{'t':self.w['t'][:61]},self.keys,case)
            for k in ('time','age','source','db','kind'):
                np.testing.assert_array_equal(a[k][a['time']<=30],b[k])


class Frames(unittest.TestCase):
    def setUp(self):
        centres=np.array([[1.,1.,0.],[2.,1.,0.]])
        grid=field.Grid(centres,[.5,.5])
        net=dict(A=np.zeros((182,2)),B=np.eye(2),C=np.eye(2),b=np.zeros(2),
                 c=np.zeros(2),d=np.zeros(2),centres=centres)
        self.s=live.PhoneTracker(grid,net)

    def test_limit_history_and_levels(self):
        for i in range(85):
            x=self.s.tick(.5*i,[0,0,0],True,0j,[2.,1.,1.])
            self.assertTrue(np.isfinite(x).all())
            self.assertEqual(x[-1],1)
        self.assertEqual(len(self.s.history),82)
        x=self.s.tick(42.5,[np.nan]*3,False,0j,[2,1,2])
        self.assertEqual(x[-1],2)
        self.assertIsNone(self.s.tick(43,[0,0,0],False,0j,[np.nan]*3))

    def test_bad_frame_not_committed(self):
        self.s.tick(0.,[0,0,0],True,0j,[0,0,1])
        for sample in [(1.,[0,0,0],True,0j,[0,0,1]),(.5,[0,0,0],1,0j,[0,0,1]),
                       (.5,[0,0,np.nan],True,0j,[0,0,1]),(.5,[0,0,0],True,0j,[0,0,np.nan])]:
            with self.assertRaises(ValueError):
                self.s.tick(*sample)
        self.assertEqual(self.s.last,0.)
        self.assertEqual(len(self.s.history),1)
        self.s.tick(.5,[0,0,0],False,.25j,[0,0,1])


class Display(unittest.TestCase):
    def test_bound_does_not_teleport(self):
        a=dict(base=np.tile([1,0,1],(5,1)),z=np.full(5,60+0j),v=np.zeros(5,complex),x=np.zeros((5,14)))
        out=follow.apply(a,True)
        np.testing.assert_allclose(out[:,0],1.+np.arange(5)*1.5)
        np.testing.assert_array_equal(follow.apply(a,False),a['base'])

    def test_far_votes_reset(self):
        m=follow.Follow()
        strong=np.ones(14)
        strong[1]=0.
        for _ in range(7):
            self.assertEqual(m.tick([0,0,1],0j,25j,strong),0j)
        self.assertEqual(m.tick([0,0,1],0j,25j,strong),1.5j)
        m.tick([0,0,2],0j,25j,strong)
        self.assertIsNone(m.anchor)
        self.assertEqual(len(m.window),1)
        self.assertIsNone(m.tick([np.nan]*3,0j,25j,strong))
        self.assertEqual(len(m.window),0)
        with self.assertRaises(ValueError):
            m.tick([0,0,1],0j,25j,strong[:-1])


class Reports(unittest.TestCase):
    def test_all(self):
        verify.verify()

    def test_subgroup_inflation(self):
        a=read('schedule-full')
        a['values']['support']['subsets']['multi']['hit']+=1
        with self.assertRaises(ValueError):
            verify.check_values(a['values'],a['stats'])

    def test_bad_cut(self):
        a=read('fit-phone')
        a['cut']+=.00001
        with self.assertRaises(ValueError):
            verify.training('phone',a)

    def test_flip(self):
        a=read('stream')
        a['differences']['flips']['5']=1
        with patch.object(verify,'read',side_effect=lambda s:a if s=='stream' else read(s)):
            with self.assertRaises(ValueError):
                verify.streaming()
