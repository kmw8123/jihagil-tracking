"""Small synthetic timing tests. No private sensor data required."""
import unittest
import numpy as np
from field_timing.audit import failures,pursuit,pos
from field_timing.train import simulate,rows,LEADS
from field_timing.evidence import evidence,predict
from field_timing.steer import render,TimedFollow,POLICIES
from field_timing.live import Live,WINDOW,recent_frames,W_KEYS,D_KEYS
from field_timing.rejoin import adjust
from field_timing.joint import local_step
from field_timing.zone_live import ZoneLive


def fixture(n=62):
    v=np.full(n,.5+0j)
    s=np.c_[np.arange(n)*.5,np.zeros(n),np.ones(n)]
    z=pos(s)
    screen=dict(screen=s,goal=z+1.,level=s[:,2],take=np.zeros(n,bool),active=v,route=s.copy())
    a=np.repeat((z+4.+2j)[:,None],16,axis=1)
    data=dict(z=a,route=np.full((n,16),.8),v=v,level=s[:,2].copy())
    return screen,data


class Fake:
    def predict(self,x):
        return np.full(len(x),.4)


def models():
    return {k+'_'+h:Fake() for k in ('route','session') for h in ('now','future')}


class Timing(unittest.TestCase):
    def test_signal_gap_does_not_expose_map_origin(self):
        w,m=fixture()
        m['route'][22:24]=0.
        _,valid,x=evidence(w,m)
        self.assertTrue(valid[22])
        w['goal']+=5000.+900j
        w['screen'][:,:2]+=[5000.,900.]
        m['z']+=5000.+900j
        _,other,y=evidence(w,m)
        np.testing.assert_array_equal(valid,other)
        np.testing.assert_allclose(x,y,atol=.00002,rtol=0.)

    def test_no_future_leak_in_gain(self):
        w,m=fixture()
        full=evidence(w,m)
        t=35
        w['goal'][t:]+=10j
        m['v'][t:]+=3j
        m['z'][t:]-=100.
        m['route'][t:]=0.
        changed=evidence(w,m)
        for j in (1,2):
            np.testing.assert_array_equal(full[j][:t],changed[j][:t])
        self.assertFalse(np.array_equal(changed[2][t:],full[2][t:]))

    def test_subsampled_training_features_equal_dense(self):
        w,m=fixture()
        a,ok,x=evidence(w,m)
        goal=54
        j=goal-LEADS
        samples=goal-np.arange(0,41,2)
        remove=np.ones(len(ok),bool)
        remove[samples]=False
        m['z'][remove]=0j
        m['route'][remove]=0.
        partial,ok2,x2=evidence(w,m)
        self.assertTrue(ok[j].any())
        np.testing.assert_array_equal(ok[j],ok2[j])
        np.testing.assert_allclose(x[j],x2[j],atol=.00001)
        np.testing.assert_allclose(a['position'][j],partial['position'][j])

    def test_loss_uses_the_same_speed_bound(self):
        w,m=fixture()
        a=dict(position=pos(w['screen'])+100.)
        start=np.array([9,17])
        finish=np.array([9,29])
        out=simulate(w,a,start,finish)
        np.testing.assert_allclose(out,pos(w['screen'])[start-1]+1.5*(1+finish-start))
        with self.assertRaises(ValueError):
            simulate(w,a,finish,start)

    def test_missing_past_in_training_must_fail(self):
        w,m=fixture()
        d={'t':np.arange(62)*.5,'origin':np.zeros(2)}
        y=np.array([[-.5,0.,0.,1.],[25.,0.,0.,1.]])
        with self.assertRaisesRegex(ValueError,'Uncomputed past input'):
            rows(d,w,m,y,np.array([50]))

    def test_no_gain_does_not_change_position(self):
        w,m=fixture()
        m['route']*=0.
        a,ok,scores=predict(w,m,models())
        for policy in POLICIES:
            out,fire,take=render(w,w['route'],a,ok,scores,policy)
            self.assertFalse(fire.any() or take.any())
            np.testing.assert_allclose(w['screen'],out)

    def test_small_corrections_and_bounded_release(self):
        # Include enough samples to release a 10.5 m offset after the six-second hold.
        w,m=fixture(90)
        m['z']=np.repeat((pos(w['screen'])+.5j)[:,None],16,axis=1)
        a,ok,_=evidence(w,m)
        for release in (False,True):
            np.testing.assert_allclose(adjust(w,w['route'],a,ok,release),w['route'],atol=1.e-8)
        m['z']+=10j
        m['route'][25:]=0.
        a,ok,_=evidence(w,m)
        for release in (False,True):
            y=adjust(w,w['route'],a,ok,release)
            self.assertGreater(y[:,1].max(),4.)
            self.assertLessEqual(abs(np.diff(pos(y))).max(),1.500001)
            np.testing.assert_array_equal(y[:,2],w['route'][:,2])
            self.assertTrue((np.diff(y[48:,1])<=1.e-6).all())
            self.assertLess(abs(y[70,1]),.01)
            self.assertLess(abs(y[-1,1]),.01)

    def test_reset_across_floor_and_expiry(self):
        control=TimedFollow('future')
        def step(f,act):
            return control.step((0.,0.,f),.1,True,act,10.,.9)
        self.assertFalse(step(1.,True)[1])
        self.assertTrue(step(1.,True)[2])
        for _ in range(12):
            self.assertTrue(step(1.,False)[2])
        self.assertFalse(step(1.,False)[2])
        self.assertTrue(step(1.,True)[2])
        self.assertFalse(step(2.,True)[2])

    def test_speed_reversal_and_unknown(self):
        s=fixture()[0]['screen']
        s[19]=np.nan
        out=pursuit(s,(-1.)**np.arange(len(s))*50.+0j)
        self.assertLessEqual(np.nanmax(abs(np.diff(pos(out)))),1.50001)
        self.assertTrue(np.isnan(out[19]).all())

    def test_actual_recoveries_are_intersections(self):
        w,m=fixture()
        s=w['screen']
        z=pos(s)+10.
        y=w['level']
        a=dict(position=z.copy(),confidence=np.ones(len(z)),level=y,ok=np.ones(len(z),bool))
        a['ok'][1]=False
        route=s.copy()
        route[:2,0]+=10.
        paths=dict(route=route,raw=route,undamped=route)
        c=failures(np.array([0,1,2]),y[:3],z[:3],w,a,m,paths)
        self.assertEqual(c['right_on_miss'],2)
        self.assertEqual(c['recovered'],1)
        self.assertEqual(c['recovered_without_current_match'],1)
        self.assertEqual(c['still_wrong'],1)

    def test_online_all_policies(self):
        w,m=fixture()
        m['route'][20:39]=0.
        m['level'][41:45]=2
        w['route'][:,0]+=.25
        w['take'][54]=True
        a,ok,scores=predict(w,m,models())
        for policy in POLICIES:
            ref,b,c=render(w,w['route'],a,ok,scores,policy)
            live=Live(models(),policy)
            trace=[live.step(recent_frames(w,W_KEYS,i),recent_frames(m,D_KEYS,i)) for i in range(len(ok))]
            x,fire,track=zip(*trace)
            np.testing.assert_allclose(x,ref,atol=.00001)
            np.testing.assert_array_equal(b,fire)
            np.testing.assert_array_equal(c,track)
            self.assertTrue(b.any())
            self.assertLessEqual(np.max(abs(np.diff(pos(ref)))),1.500001)
            np.testing.assert_array_equal(w['screen'][:,2],ref[:,2])
            self.assertEqual(len(live.buffer),WINDOW)

    def test_radio_distance_rule_and_real_time_parity(self):
        w,m=fixture()
        base=w['screen']
        fast=base.copy()
        fast[:,1]=.8
        np.testing.assert_allclose(local_step(base,fast),base)
        fast[9:30,1]=10.
        y=local_step(base,fast)
        self.assertLessEqual(abs(np.diff(pos(y))).max(),1.500001)
        self.assertGreater(y[22,1],8.)
        w['take'][19:22]=True
        w['level'][35:43]=2.
        m['level'][52:57]=3.
        a,ok,_=evidence(w,m)
        expected=adjust(w,w['route'],a,ok,False)
        live=ZoneLive()
        result=np.array([live.step(recent_frames(w,W_KEYS,i),recent_frames(m,D_KEYS,i))[0]
                         for i in range(len(base))])
        self.assertGreater(result[:,1].max(),.5)
        np.testing.assert_allclose(expected,result,atol=.000001)


if __name__=='__main__':
    unittest.main()
