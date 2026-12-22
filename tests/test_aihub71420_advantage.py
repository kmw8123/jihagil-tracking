"""Guardrails for the display experiment. No licensed data needed."""
import unittest
import numpy as np
from aihub71420.advantage import features,label,render,decide,recent,consensus
from aihub71420.advantage_data import sessions
from aihub71420.glide import glide
from aihub71420.braking import brake
from aihub71420.live_advantage import Live,INPUTS


def fixture(n=50):
    t=np.arange(n,dtype=float)
    s=np.c_[t*.5,t*0.,t*0.+2.]
    raw=np.full((n,4),np.nan)
    raw[::4]=np.c_[s[::4,2],s[::4,0]+5.,s[::4,1],s[::4,1]+.5]
    return dict(screen=s,active=np.full(n,.5+0j),level=s[:,2].copy(),take=np.zeros(n,bool),
                goal=t*.5+3.+0j,fix=raw)


class Utility(unittest.TestCase):
    def test_one_received_scan_cannot_vote_again(self):
        w=fixture()
        w['fix'][1:]=np.nan
        self.assertFalse(features(w)[1].any())
        self.assertEqual(recent(w)['count'].max(),1)

    def test_expiry_while_stationary(self):
        w=fixture()
        w['active']*=0
        w['fix'][5:]=np.nan
        self.assertTrue(features(w)[1][14].all())
        self.assertFalse(features(w)[1][15:].any())

    def test_inertial_alignment_and_resets(self):
        w=fixture()
        x=recent(w)
        np.testing.assert_allclose(consensus(x),w['screen'][:,0]+5.)
        w['take'][5]=True
        w['level'][17]=1
        w['level'][26:]=w['screen'][26:,2]=1
        active=features(w)[1].any(1)
        self.assertTrue(active[4])
        self.assertFalse(active[5:12].any())
        self.assertTrue(active[12])
        self.assertFalse(active[17:24].any())
        self.assertFalse(active[26:].any())

    def test_later_measurements_cannot_rewrite_history(self):
        w=fixture()
        a=features(w)
        for i in (1,5,31,32,42):
            b=features({k:v[:i] for k,v in w.items()})
            for p,q in zip(a,b,strict=True):
                np.testing.assert_allclose(p[:i],q,rtol=0.,atol=1.e-8)

    def test_same_choice_under_rotation_and_translation(self):
        w=fixture()
        a,ok,x=features(w)
        for name in ('screen','fix'):
            m=w[name]
            i=0 if name=='screen' else 1
            m[:,i:i+2]=np.c_[4.-m[:,i+1],m[:,i]-7.]
        w['goal']=w['goal']*1j+4.-7j
        w['active']*=1j
        b,ok2,y=features(w)
        np.testing.assert_array_equal(ok,ok2)
        np.testing.assert_allclose(a*1j+4.-7j,b)
        np.testing.assert_allclose(x,y,atol=1.e-7)

    def test_loss_counts_displaced_correct_points(self):
        y=label(np.array([6.,0.,5.]),np.array([[4.],[8.],[5.]]),np.zeros(3))
        self.assertGreater(y[0,0],.5)
        self.assertLess(y[1,0],-.5)
        self.assertEqual(y[2,0],0.)

    def test_steering_limits_and_no_unavailable_repair(self):
        class Model:
            def predict(self,x):
                return np.ones(len(x))
        w=fixture()
        w['screen'][25]=np.nan
        w['screen'][31:,2]=1.
        a,g=decide(w,[Model()])
        self.assertFalse(np.isfinite(g[25]))
        y=render(w['screen'],a,g)
        np.testing.assert_array_equal(y[:,2],w['screen'][:,2])
        self.assertTrue(np.isnan(y[25]).all())
        v=np.linalg.norm(np.diff(y[:,:2],axis=0),axis=1)
        self.assertLessEqual(np.nanmax(v),1.500001)

    def test_disjoint_session_maps(self):
        route=np.array([[0.,4.,1.,0.],[1.,3.,1.,0.]])
        visits=[route,route[::-1],route.copy(),route.copy(),route+1.,route+1.]
        used=[]
        for _,ref,q in sessions(visits):
            self.assertTrue(set(ref).isdisjoint(q))
            self.assertEqual(len(ref)+len(q),len(visits))
            self.assertEqual(len(set(q)&set(range(4))),1)
            used.extend(q)
        self.assertEqual(sorted(used),list(range(len(visits))))

    def test_unsupported_uturn_and_missing_fixes(self):
        w=fixture()
        z=w['goal'].copy()
        z[7:]-=50.
        g=np.full(len(z),-np.inf)
        np.testing.assert_allclose(brake(w,z,g),w['screen'])
        g[:]=.7
        p=brake(w,z,g)
        self.assertGreaterEqual(p[7,0],p[6,0])
        np.testing.assert_array_equal(p[:,2],w['screen'][:,2])
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)),1.500001)

    def test_rejected_candidate_does_not_enable_braking(self):
        w=fixture(3)
        w['active']*=0.
        w['screen'][:,0]=np.arange(3.)
        result=brake(w,w['goal'],np.array([-np.inf,-.1,-np.inf]))
        np.testing.assert_array_equal(w['screen'],result)

    def test_live_bounded_memory(self):
        class Model:
            def predict(self,x):
                return np.full(len(x),.35)
        w=fixture()
        models=[Model()]
        machine=Live(models)
        frames=np.array([machine.step(*(w[k][i] for k in INPUTS)) for i in range(50)])
        self.assertEqual(len(machine.history),32)
        np.testing.assert_allclose(frames,glide(w,*decide(w,models)),rtol=0.,atol=1.e-7)

    def test_gradual_offset_returns_without_new_floor_or_jumps(self):
        w=fixture(90)
        w['active']*=0
        w['screen'][30:,2]=w['level'][30:]=1
        z=w['goal']+10j
        score=np.full(len(z),-np.inf)
        np.testing.assert_allclose(glide(w,z,score),w['screen'])
        score[5:15]=1.
        a=glide(w,z,score)
        self.assertGreater(a[13,1],1.)
        self.assertLess(abs(a[-1,1]),1.e-6)
        self.assertLessEqual(np.linalg.norm(np.diff(a[:,:2],axis=0),axis=1).max(),1.000001)
        np.testing.assert_array_equal(a[:,2],w['screen'][:,2])
        np.testing.assert_allclose(a[:12],glide({k:v[:12] for k,v in w.items()},z[:12],score[:12]))


if __name__=='__main__':
    unittest.main()
