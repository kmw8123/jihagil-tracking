"""Check chronology, source masks, speed and training weights without source data."""
import unittest
import numpy as np
from correction_value.features import prepare,choices,K
from correction_value.train import outcomes,balance
from correction_value.controller import decide,Carry,render
from correction_value.predict import score
from correction_value import bound,sources,adaptive


def example(n=30):
    t=np.arange(n)
    s=np.c_[t*.5,np.zeros(n),np.ones(n)]
    w=dict(screen=s,active=np.full(n,.5+0j),take=np.zeros(n,bool),
           level=np.ones(n),fix=np.full((n,4),np.nan))
    a=dict(z=np.c_[s[:,0]+7j,s[:,0]+11j],route=np.tile([.8,.4],(n,1)),level=np.ones(n))
    return w,a


class Constant:
    def predict_proba(self,x):
        return np.tile([.5,.45,.05],(len(x),1))


class Candidates(unittest.TestCase):
    def test_prefix(self):
        w,a=example()
        models=dict(route=Constant(),session=Constant())
        def run(n):
            return score(prepare(w,a,a),models,batch=n)
        p=run(10)
        w['screen'][15:,0]+=50.
        w['active'][15:]=2j
        a['route'][15:]=0.
        q=run(3)
        for key in p:
            np.testing.assert_array_equal(p[key][:15],q[key][:15])
        self.assertTrue(p['ok'][:,0].all())
        self.assertEqual(p['route'].shape,(30,K,2))
        self.assertTrue(np.allclose(p['route'][:,0,0],.45))

    def test_input_translation(self):
        w,a=example()
        w['fix'][10]=[1,3.,-5.,.7]
        query=np.arange(30)
        z,ok,x=choices(prepare(w,a,a),query)
        w['fix'][:,1:3]+=[17.,22.]
        w['screen'][:,:2]+=[17.,22.]
        a['z']+=17+22j
        other,valid,y=choices(prepare(w,a,a),query)
        np.testing.assert_array_equal(ok,valid)
        np.testing.assert_array_equal(x,y)
        np.testing.assert_allclose(z+17+22j,other)

    def test_odd_radio_tick_and_mask(self):
        w,a=example()
        w['fix'][7]=[1,0.,-4.,.8]
        w['fix'][8]=[3,1.,0.,.99]
        z,ok,_=choices(prepare(w,a,a),np.array([8,24]))
        self.assertEqual(z[0,4],.5-4j)
        self.assertTrue(ok[0,4])
        self.assertFalse(ok[1,4])

    def test_boundary(self):
        w,a=example()
        w['take'][10]=True
        w['fix'][8]=[1,1.,-10.,.8]
        a['route'][10:]=0.
        z,ok,_=choices(prepare(w,a,a),np.array([9,10,12]))
        self.assertTrue(ok[0].any())
        self.assertFalse(ok[1:].any())

    def test_floor_mismatch(self):
        w,a=example()
        w['screen'][:,2]=3.
        self.assertFalse(choices(prepare(w,a,a),np.arange(30))[1].any())
        w['level'][:]=3.
        self.assertFalse(choices(prepare(w,a,a),np.arange(30))[1].any())

    def test_invalid_query(self):
        w,a=example()
        with self.assertRaises(ValueError):
            choices(prepare(w,a,a),np.array([-1]))


class Learning(unittest.TestCase):
    def test_gain_loss_and_speed(self):
        v=np.zeros(10,complex)
        def run():
            return outcomes(np.zeros(3,complex),np.array([[8j],[9j],[12j]]),
                    np.zeros(3,int),np.array([2,6,7]),v,np.cumsum(v),
                    np.array([8j,8j,0j]),np.array([False,False,True]))
        np.testing.assert_array_equal(run().ravel(),[0,1,2])
        v[:]=.2j
        np.testing.assert_array_equal(run().ravel(),[1,1,2])

    def test_balance(self):
        a=np.array([0,0,2])
        b=np.array([0,1,1,1,1])
        x,y,w=balance([(x,x,np.ones(len(x)),x) for x in (a,b)],3)
        np.testing.assert_allclose(np.bincount(y,weights=w),np.ones(3))

    def test_missing_alternatives(self):
        w,a=example()
        a['route'][:]=0.
        p=score(prepare(w,a,a),dict(route=Constant(),session=Constant()))
        self.assertFalse(decide(p,1.)['select'].any())
        for name in ('main','once'):
            np.testing.assert_array_equal(render(w,p,name)[0],w['screen'])

    def test_do_not_promote_runner_up(self):
        w,a=example()
        p=score(prepare(w,a,a),dict(route=Constant(),session=Constant()))
        p['route'][:,1,0]=.55
        index=decide(p,4.)
        self.assertTrue((index['key']==1).all())
        without=sources.subset(p,index,(0,2,3))
        self.assertFalse(decide(without,4.)['select'].any())
        self.assertTrue(decide(p,4.)['select'].all())

    def test_sources_partition(self):
        w,a=example()
        w['fix'][10]=[1,15.,10.,.85]
        p=score(prepare(w,a,a),dict(route=Constant(),session=Constant()))
        p['session'][10,4,0]=.7
        views,c=sources.replays(w,p)
        self.assertEqual(c['main_radio']['selected'],1)
        self.assertEqual(c['main_magnetic']['selected'],29)
        np.testing.assert_array_equal(views['main_external'],render(w,p,'main')[0])

    def test_switch_observes_actual_callbacks(self):
        w,_=example(50)
        other=w['screen'].copy()
        other[:,1]+=3.
        w['fix'][4,3]=0.
        w['fix'][20,3]=0.
        a,on=adaptive.switch(w['fix'],w['screen'],other)
        self.assertFalse(on[:29].any())
        self.assertTrue(on[29:].all())
        w['fix'][31:,3]=0.
        b,after=adaptive.switch(w['fix'],w['screen'],other)
        np.testing.assert_array_equal(a[:31],b[:31])
        self.assertFalse(after[31:].any())
        self.assertLessEqual(np.linalg.norm(np.diff(b[:,:2],axis=0),axis=1).max(),1.50001)

    def test_sustained_weak_reception(self):
        w,_=example(60)
        other=w['screen'].copy()
        other[:,0]+=4.
        on=np.ones(60,bool)
        on[23]=False
        on[50]=False
        v,used=adaptive.persistent(w['screen'],other,on)
        self.assertEqual(np.flatnonzero(used).tolist(),[48,49])
        self.assertLessEqual(np.linalg.norm(np.diff(v[:,:2],axis=0),axis=1).max(),1.50001)
        np.testing.assert_array_equal(v[:48],w['screen'][:48])

    def test_switch_rejects_other_floors(self):
        w,_=example()
        with self.assertRaises(ValueError):
            adaptive.switch(w['fix'],w['screen'],w['screen']+np.array([0.,0.,1.]))

    def test_risk(self):
        w,a=example()
        p=score(prepare(w,a,a),dict(route=Constant(),session=Constant()))
        self.assertTrue(decide(p,4.)['select'].all())
        self.assertFalse(decide(p,8.)['select'].any())

    def test_opportunity_is_not_performance(self):
        w,a=example()
        c,_=next(bound.cases(w,dict(a=a),np.array([20]),np.array([10.+11j]),np.array([1.])))
        self.assertTrue(c['finish'])
        self.assertFalse(c['any_2'])
        self.assertTrue(c['any_4'])


class State(unittest.TestCase):
    def test_latency_ttl(self):
        r=Carry(ttl=4)
        out=[r.step((0.,0.,1.),0j,True,k in (0,2),9j) for k in range(8)]
        self.assertEqual([k for k,u in enumerate(out) if u[1]],[3,4,5,6])
        self.assertEqual(out[3][0][1],1.)
        self.assertEqual(out[6][0][1],4.)
        self.assertTrue(out[2][2])

    def test_crossing(self):
        for f,good in [(2.,True),(1.,False)]:
            r=Carry(confirm=False)
            self.assertTrue(r.step((0.,0.,1.),.4j,True,True,9j)[2])
            self.assertFalse(r.step((0.,0.,f),.4j,good,False,0j)[1])
            self.assertIsNone(r.goal)

    def test_inconsistent_evidence(self):
        r=Carry()
        for k in range(10):
            p,on,start=r.step((0.,0.,1.),.3j,True,True,(-1)**k*10j)
            self.assertFalse(on or start)

    def test_expired_confirmation(self):
        r=Carry()
        for k in range(6):
            r.step((0.,0.,1.),0j,True,k in (0,5),10j)
        self.assertFalse(r.locked)

    def test_speed_and_reset(self):
        r=Carry(confirm=False)
        r.step((0.,0.,1.),.5j,True,True,9j)
        self.assertEqual(r.step((0.,0.,1.),.5j,True,False,9j)[0][1],1.5)
        self.assertFalse(r.step((0.,np.nan,1.),.5j,True,False,9j)[1])
        self.assertIsNone(r.pos)
