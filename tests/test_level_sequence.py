import unittest
import numpy as np
from signal_sequence import history as h,predict
from level_sequence import consensus as c,evaluate as e
from level_sequence.crossfit import replay_proxy,score


def fixture():
    t=np.arange(64)*.5
    w=dict(t=t,valid=np.zeros(64,bool),mag=np.zeros((64,3)),
        time=np.array([.25,.45,1.1,4.,6.,7.,17.,21.,26.]),
        age=np.array([0.,0.,0.,6.,0.,0.,0.,0.,0.]),db=np.full(9,-48.),
        kind=np.array([0,0,0,0,1,0,0,0,0]),source=np.array([3,3,3,3,4,3,5,3,3]),
        selected=np.array([True,False,False,False,False,False,False,False,False]))
    keys=[np.array([3]),np.array([4])]
    v=np.zeros(64,complex)
    s=np.zeros((64,3))
    bank=h.encode(w,v,np.zeros(64),np.array([0,3]),keys,'full')
    return s,v,w,keys,dict(bank,z=np.array([0j,6+8j]),floor=np.array([0.,1.]))


class Inputs(unittest.TestCase):
    def test_distinct_visible_updates(self):
        _,_,w,keys,_=fixture()
        n=c.received(w,keys,'full')
        # Two AP returns in one tick count once. Old, BLE and unknown APs do not count.
        np.testing.assert_array_equal(n[[0,1,2,3,12,14,21,23,34]],[0,1,1,2,2,3,2,1,0])
        self.assertFalse(c.received(w,keys,'none').any())
        self.assertEqual(c.received(w,keys,'sparse').max(),1)

    def test_close_competing_floors(self):
        *_,b=fixture()
        _,_,ok=c.choose(np.array([[1.,1.],[.7,.70002],[.7,.71]]),b)
        np.testing.assert_array_equal(ok,[False,False,True])

    def test_omits_reference_fields(self):
        _,_,w,_,_=fixture()
        x=e.receiver(dict(w,z=True,mark=True,f=True,prior=True,origin=True))
        self.assertEqual(set(x),set(w))

    def test_training_gap_clears_votes_and_counts_as_failure(self):
        s,v,w,keys,b=fixture()
        s[6:9]=np.nan
        r=replay_proxy(s,v,w,keys,b)
        self.assertEqual(r['joint'][5,2],1)
        self.assertEqual(r['joint'][9,2],0)
        marks=np.array([[0.,0.,0.,0.],[3.5,0.,0.,0.],[4.5,0.,0.,0.]])
        (_,table),missing=score(dict(w,mark=marks,z=np.zeros(3)),r)
        self.assertEqual(missing,0)
        for k in r:
            self.assertTrue(np.isnan(r[k][6:9]).all())
            np.testing.assert_array_equal(table[k][:,1],[False,True])

    def test_prefix(self):
        s,v,w,keys,b=fixture()
        a,usage=c.replay(s,v,w,'full',keys,b,False)
        self.assertGreater(usage['joint']['starts'],0)
        self.assertEqual(np.flatnonzero(a['joint'][:,2])[0],5)
        for n in (4,9,20,47):
            prefix,_=c.replay(s[:n],v[:n],predict.truncate(w,n),'full',keys,b,False)
            for k in a:
                np.testing.assert_array_equal(prefix[k],a[k][:n])

    def test_disabled_and_sparse(self):
        s,v,w,keys,b=fixture()
        for mode,pressure,bank in [('full',True,b),('none',False,b),('sparse',False,b),
                                    ('full',False,None),('full',False,dict(b,floor=np.ones(2)))]:
            views,usage=c.replay(s,v,w,mode,keys,bank,pressure)
            for k in c.POLICIES:
                self.assertEqual(usage[k]['active'],0)
                np.testing.assert_array_equal(views[k],s)

    def test_clock_and_values(self):
        s,v,w,keys,b=fixture()
        with self.assertRaises(ValueError):
            c.propose(w,v[:-1],s,'full',keys,b)
        w['t'][8]+=.11
        with self.assertRaises(ValueError):
            c.propose(w,v,s,'full',keys,b)


class Controller(unittest.TestCase):
    @staticmethod
    def tick(ctrl,*,level=0,live=True,f=1,agree=True):
        return ctrl.step((0,0,level),0j,live,f,1+2j,True,agree,6+8j)

    def test_disagreement_and_two_floor_jump(self):
        for option in (dict(f=2),dict(live=False),dict(agree=False)):
            ctrl=c.Controller('joint')
            for _ in range(10):
                self.assertFalse(self.tick(ctrl,**option)[2])
        wifi=c.Controller('wifi')
        for _ in range(3):
            record=self.tick(wifi,agree=False)
        self.assertTrue(record[2])

    def test_persistence_limit_and_return(self):
        ctrl=c.Controller('joint')
        records=[self.tick(ctrl) for _ in range(3)]
        records+=[self.tick(ctrl,live=False) for _ in range(17)]
        self.assertEqual([i for i,r in enumerate(records) if r[1]],[2])
        self.assertEqual([i for i,r in enumerate(records) if r[2]],list(range(2,11)))
        points=np.array([p[:2] for p,_,_ in records])
        self.assertLessEqual(np.linalg.norm(np.diff(points,axis=0),axis=1).max(),1.500001)
        np.testing.assert_allclose(points[-1],0)

    def test_reset_when_baseline_moves(self):
        ctrl=c.Controller('floor')
        for _ in range(4):
            r=self.tick(ctrl)
        self.assertEqual(r[0],(0.,0.,1))
        self.assertFalse(self.tick(ctrl,level=-1)[2])
        self.assertFalse(self.tick(ctrl,level=0)[2])

    def test_opposite_vote_resets_run(self):
        ctrl=c.Controller('joint')
        self.assertEqual([self.tick(ctrl,f=f)[2] for f in [1,1,-1,1,1,1]],
                         [False,False,False,False,False,True])

    def test_paired_loss_is_not_hidden_by_gain(self):
        a=np.array([[1,1,1,1,0],[0,0,0,1,1]],bool)
        b=a[::-1].copy()
        b[:,4]=a[:,4]
        row=e.paired([(None,dict(baseline=a,joint=b))])['joint']
        self.assertEqual(row['5m'],dict(gain=1,loss=1))
        self.assertEqual(row['first_floor'],1)


if __name__=='__main__':
    unittest.main()
