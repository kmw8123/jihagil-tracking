import copy
import unittest
import numpy as np
from floor_atlas import gate,graph,replay,sensors,verify,read,joint,repeat
from floor_atlas.evaluate import graph_xy
from floor_atlas.combine import bounded
from floor_atlas import conditional,support


class TestFloorAtlas(unittest.TestCase):
    def walk(self,n=24,other=False):
        t=.5*np.arange(1,n+1)
        mark=np.array([[0,0,0,0],[6,0,0,1],[12,0,0,1]],float)
        v=np.full(n,.35j)
        if other:
            mark[1:,1]=2.
            v*=1j
        return dict(t=t,v=v,turn=np.zeros(n),mag=np.tile([43.,-32.,26.],(n,1)),
             prob=np.tile([.1,.7,.2],(n,1)),valid=np.ones(n,bool),mark=mark,
             z=np.arange(3)*12*v[0],begin=0j,level=0.)

    def test_frozen_results(self):
        self.assertTrue(verify.verify())

    def test_changed_counts_fail(self):
        d=copy.deepcopy(read('results')['conditions']['none'])
        d['groups']['change']['prior']['points']-=1
        with self.assertRaises((AssertionError,ValueError,RuntimeError)):
            verify.check_scores(d)

    def test_missing_and_large_age_fail(self):
        j,good=gate.at(np.array([1.,1.5,2.]),np.array([[0],[.8],[1.4],[2.6]]))
        np.testing.assert_array_equal(good,[False,True,False])
        np.testing.assert_array_equal(j,[-1,0,2])

    def test_train_boundary_only(self):
        for key in [('2018','test',0),('2017','train',0),('2022','validation',24),('2020','train',-1)]:
            with self.assertRaises((AssertionError,ValueError,RuntimeError)):
                sensors.file(*key)

    def test_reversed_routes_excluded(self):
        a,b=self.walk(),self.walk(other=True)
        opposite=dict(a,mark=a['mark'][::-1])
        parts=list(replay.groups([a,b,opposite],True))
        self.assertEqual(sorted(tuple(q) for _,q in parts),[(0,2),(1,)])

    def test_forward_only(self):
        w=self.walk()
        a=graph.Atlas([self.walk(),self.walk(other=True)],np.arange(2))
        self.assertTrue(np.allclose(a.trans.sum(1),1))
        prior=replay.infer(w,a,24)
        w['mag'][13:]=np.nan
        w['v'][13:]*=-1
        w['mark'][:]=np.nan
        w['z'][:]=np.nan
        after=replay.infer(w,a,24)
        for k,x in replay.infer(w,a,13).items():
            np.testing.assert_allclose(x,prior[k][:len(x)],atol=1.e-8)
            np.testing.assert_allclose(x,after[k][:len(x)],atol=1.e-8)
        np.testing.assert_allclose(after['mass'].sum(axis=1),1.,atol=1.e-7)

    def test_no_magnetometer(self):
        w=self.walk()
        w['mag'][:]=np.nan
        a=graph.Atlas([w],np.arange(2))
        r=replay.infer(w,a,21)
        self.assertEqual(graph_xy(r,w['v'][:21],0j).shape,(21,2))
        self.assertTrue(np.isfinite(r['x']).all())

    def test_latch_and_release(self):
        w=dict(base=np.zeros(12),levels=np.arange(2))
        p=np.array([[.1,.9]]*3+[[.9,.1]]*3)
        np.testing.assert_array_equal(gate.infer(w,p,.8),[0]*4+[1]*6+[0]*2)
        np.testing.assert_array_equal(gate.infer(w,p,1.01),w['base'])
        w['base'][5:]=1
        np.testing.assert_array_equal(gate.infer(w,p,.8),[0]*4+[1]*4+[0]*4)

    def test_no_previous_vote_shortcut(self):
        w=dict(base=np.zeros(10),levels=np.arange(2))
        p=np.array([[.1,.9],[.1,.9],[.9,.1],[.1,.9],[.9,.1]])
        np.testing.assert_array_equal(gate.infer(w,p,.8),w['base'])
        self.assertEqual(gate.events(np.array([0]*6+[1]*20+[0])),dict(switches=2,back10=0))
        self.assertEqual(gate.events(np.array([0]*6+[1]*19+[0])),dict(switches=2,back10=1))

    def test_inertial_change_clears_pending(self):
        w=dict(base=np.array([0,0,0,0,1,1,1,1]),levels=np.arange(3))
        p=np.tile([.01,.01,.98],(4,1))
        np.testing.assert_array_equal(gate.infer(w,p,.8),[0,0,0,0,1,1,2,2])

    def test_skip_unobserved_floor(self):
        w=self.walk()
        w['mark'][1:,3]=2.
        w['z'][:]=0.
        w['v'][:]=0.
        levels=np.arange(3)
        _,f,*_=graph.survey(w,levels)
        self.assertEqual(set(f),{0.,2.})
        a=graph.Atlas([w],levels)
        w['mag'][:]=np.nan
        w['valid'][:]=False
        r=replay.infer(w,a,len(w['v']))
        np.testing.assert_array_equal(r['mass'][:,0],np.ones(len(r['mass'])))
        r['levels']=levels
        p=np.tile([.01,.01,.98],(len(r['mass']),1))
        np.testing.assert_array_equal(gate.infer(r,p,.8),np.zeros(len(w['v'])))
        np.testing.assert_array_equal(graph_xy(r,w['v'],0j),np.zeros((len(w['v']),2)))

    def test_confidence_ignores_old_floor(self):
        w=self.walk()
        a=graph.Atlas([w],np.arange(2))
        r=replay.infer(w,a,24)
        r['levels']=a.levels
        x,z,f=joint.measure(w,r)
        r['base'][:]=1.
        r['x'][:,:,:3]=1000.
        np.testing.assert_array_equal(x,joint.measure(w,r)[0])
        self.assertEqual(x.shape,(12,67))

    def test_velocity_cap(self):
        n=100
        base=np.zeros((n,3))
        base[:,0]=np.arange(n)*.8
        z=base[:,0]+15j
        point=(z,np.zeros(n),np.ones(n))
        out=joint.apply(base,point,.8,False)
        self.assertGreater(out[-1,1],1)
        self.assertLessEqual(np.linalg.norm(np.diff(out[:,:2],axis=0),axis=1).max(),1.50001)
        np.testing.assert_allclose(joint.apply(base,point,1.01,False),base)

    def test_pressure_prevents_level_override(self):
        n=20
        base=np.zeros((n,3))
        point=(np.ones(n,dtype=complex),np.ones(n),np.ones(n))
        out=joint.apply(base,point,.8,False)
        self.assertEqual(out[:,2].sum(),8)
        np.testing.assert_array_equal(joint.apply(base,point,.8,True),base)
        np.testing.assert_array_equal(joint.apply(base,point,.8,True,True),base)

    def test_weak_map_cannot_meet_joint_goal(self):
        conservative={str(c):dict(used=100,pass5=93) for c in joint.CUTS}
        good=copy.deepcopy(conservative)
        good['0.7']['pass5']=95
        self.assertEqual(repeat.choose(conservative,good),1.01)
        self.assertEqual(repeat.choose(good,good),.7)

    def test_handoff_cannot_teleport(self):
        base=np.zeros((25,3))
        base[15:,2]=1.
        target=base.copy()
        target[:15,0]=np.minimum(8.,np.arange(15))
        out=bounded(base,target)
        self.assertEqual(out[15,0],6.5)
        np.testing.assert_array_equal(out[:,2],base[:,2])
        self.assertTrue((np.abs(np.diff(out[:,0]))<=1.5).all())
        np.testing.assert_allclose(bounded(base[:16],target[:16]),out[:16])

    def test_sensor_fallback(self):
        base=np.zeros((16,3))
        d=dict(base=base)
        observations=(np.full(16,6j),np.ones(16),np.ones(16))
        absent=conditional.correct(d,False,observations)
        present=conditional.correct(d,True,None)
        for a in present.values():
            np.testing.assert_array_equal(a,base)
        np.testing.assert_array_equal(absent['height'][:,:2],base[:,:2])
        self.assertEqual(absent['height'][-1,2],1)
        self.assertGreater(absent['location'][-1,1],0.)

    def test_known_edge_vs_point(self):
        y=np.column_stack((np.arange(6),np.arange(6),np.zeros((6,2))))
        atlas=support.support([y[[1,0,4,2]]])
        self.assertEqual(list(support.bins(y,atlas)),['edge','point','unseen','point','unseen'])
