"""Synthetic clock, leakage guards and causal update checks. Needs no measurement files."""
import unittest
import numpy as np
from aihub71420.transfer_data import scans,associate,current_ticks,atlas_for,Events
from aihub71420.transfer_fusion import apply,estimate
from aihub71420.transfer_eval import impact
from aihub71420.transfer_audit import coast
from aihub71420.transfer_context import Confirmation
from aihub71420.transfer_landing import guarded


class Transfer(unittest.TestCase):
    def test_callbacks(self):
        p=dict(kind=np.array([0,0,1,0,0,0]), time=np.array([.1,.1,.2,.3,.3,.6]),
               db=np.array([-73,-68,-64,-80,-78,-69]),age=np.array([0,0,0,6,1,0]),
               source=np.array([7,7,9,4,5,6]))
        field=np.array([[.09,0,3,4,0],[.11,0,0,0,8],[.31,0,0,0,17]])
        e=scans(p,field)
        np.testing.assert_allclose(e.t,[.1,.3,.6])
        np.testing.assert_allclose(e.mag,[5,8,0])
        np.testing.assert_allclose(e.power,[36,26,35])
        ix,sel=current_ticks([.5,1.,1.5],e.t)
        np.testing.assert_equal(ix,[0,1])
        np.testing.assert_equal(sel,[1,2])
        data=e.signal(np.array([5,6,7]))
        np.testing.assert_equal(data.rssi.toarray(),[[0,0,36],[26,0,0],[0,35,0]])
        self.assertEqual(data.rtt.nnz,0)

    def test_train_support(self):
        def make(keys):
            ev=Events(np.array([0.]),np.array(keys),np.zeros(len(keys),int),
                      np.full(len(keys),20.),np.array([43.]))
            return ev,np.array([True]),np.array([[1.,2.,3.]])
        rows=[make([1,2,3]),make([2,3]),make([1,4,5])]
        k,a,n=atlas_for(rows,[0,1])
        np.testing.assert_equal(k,[2,3])
        self.assertEqual(n,2)
        self.assertEqual(len(a['xy']),1)

    def test_nearest_training_mark_window(self):
        a,b=associate(np.array([-1,0,2,2.1,7.9,8,10,11]),np.array([[0],[10]]))
        np.testing.assert_equal(a,[False,True,True,False,False,True,True,False])
        np.testing.assert_equal(b,[0,0,0,0,1,1,1,1])

    def test_reject_reverse_time_and_repeats(self):
        with self.assertRaises(ValueError):current_ticks([1.,2.],[1.,.8])
        indices,t=current_ticks([.5,1.,1.5],[0.,.5,.500001,1.,1.51])
        np.testing.assert_equal(indices,[0,1])
        np.testing.assert_equal(t,[1,3])

    def test_vote_locality_and_zero(self):
        loc=np.array([[[1.,2.,1.],[2.,2.1,1.],[2.,3.,1.]]])
        a=estimate(np.array([[.7,.6,.5]]),loc,np.array([.8,.5,.5]))
        self.assertEqual(a[0,0],1.)
        self.assertEqual(a[0,1],2.)
        self.assertTrue(np.isnan(estimate(np.zeros((1,3)),loc,np.ones(3))[0,0]))

    def test_causality_and_expiry(self):
        n=25
        prior=np.zeros((n,3))
        v=np.zeros(n,complex)
        z=np.ones(n,complex)
        skip=np.zeros(n,bool)
        obs=np.full((n,4),np.nan)
        obs[1]=[0,4,0,.94]
        obs[13]=[1,4,0,.94]
        obs[15]=[0,4,0,.94]
        obs[21]=[0,24,0,.99]
        prior[17:,2]=1.
        x=apply(prior,v,z,skip,obs)
        np.testing.assert_equal(x[0],1.)
        self.assertGreater(x[1].real,1.)
        np.testing.assert_equal(x[12:15],z[12:15])
        np.testing.assert_equal(x[17:],z[17:])
        short=apply(prior[:9],v[:9],z[:9],skip[:9],obs[:9])
        np.testing.assert_equal(x[:9],short)
        skip[1]=True
        self.assertEqual(apply(prior,v,z,skip,obs)[1],1.)
        np.testing.assert_equal(apply(prior,v,z,skip,np.full_like(obs,np.nan)),z)

    def test_metrics_joint_resampling(self):
        v=impact(np.array([1,0,1,1]),np.array([0,1,0,1]),np.array([0,0,1,1]))
        self.assertEqual((v['gain'],v['loss'],v['delta_pp']),(2,1,25.))
        self.assertEqual(v['routes_equal'],1)
        self.assertEqual(v['routes_better'],1)

    def test_no_second_vote_from_cached_scan(self):
        state=Confirmation()
        def walk(obs,p=.75,take=False):
            return state.step(np.array([0.,0.,1.]),0j,take,obs,
                              np.array([1.-p,p]),np.array([[0,0,1],[1,1,2]]))
        first=[2,2,2,.9]
        blank=[np.nan]*4
        self.assertEqual(walk(first),(0j,1.))
        for _ in range(8):
            self.assertEqual(walk(blank),(0j,1.))
        self.assertEqual(walk(first)[1],2.)
        self.assertEqual(walk(blank,take=True),(0j,1.))
        self.assertEqual(walk(first),(0j,1.))
        self.assertEqual(walk([2,-10,-10,.95]),(0j,1.))
        for _ in range(15):
            walk(blank,p=.02)
        self.assertEqual(walk(first,p=.02),(0j,1.))
        self.assertEqual(walk(first,p=.02),(0j,1.))

    def test_propagate_scans_for_five_seconds_only(self):
        a=np.full((14,4),np.nan)
        a[1]=[3,2,4,.8]
        z,f,seen=coast(a,np.ones(14,complex)*.5)
        self.assertFalse(seen[0])
        self.assertTrue(np.isnan(f[0]))
        self.assertEqual(z[1],2+4j)
        self.assertEqual(z[11],7+4j)
        self.assertFalse(seen[12])
        self.assertTrue(np.isnan(z[12]))

    def test_landing_requires_confirmation_and_resets(self):
        n=80
        x=np.ones(n)
        y=np.full(n,2.)
        take=np.zeros(n,bool)
        np.testing.assert_equal(guarded(x,y,x*0.,take),x)
        view=guarded(x,y,x,take)
        self.assertEqual(np.sum(view==2.),30)
        np.testing.assert_equal(view[:25],x[:25])
        self.assertEqual(view[25],2.)
        y[27:]=1.
        short=guarded(x,y,x,take)
        np.testing.assert_equal(short[:27],view[:27])
        np.testing.assert_equal(short[38:],x[38:])
        take[26]=True
        self.assertEqual(guarded(x,y,x,take)[26],1.)
        take[:]=False
        x[26:]=3.
        self.assertEqual(guarded(x,y,x,take)[26],3.)
