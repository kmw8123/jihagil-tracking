"""Synthetic invariants and saved summaries only."""
import json
import unittest
import numpy as np
from level_trace import model as m,study as s


class TraceTest(unittest.TestCase):
    def test_recent_unique_packets_and_no_future(self):
        t = np.arange(1,11)*.5
        keys = np.array([3,1,2,0])
        raw = dict(t=t,time=np.repeat([.5,1.,2.,2.5,3.],3),
                   source=np.array([0,1,2,2,2,2,2,3,1,3,2,1,3,2,1]),
                   db=np.full(15,-50.),age=np.zeros(15),kind=np.zeros(15))
        raw['age'][-1] = 6.
        ticks,x = m.extract(raw,keys)
        np.testing.assert_array_equal(ticks,[0,3,4])
        np.testing.assert_array_equal(x[:,3],[50.,50.,0.])
        np.testing.assert_array_equal(x[:,0],[0.,50.,50.])
        j,u = m.extract(s.features(raw,4),keys)
        np.testing.assert_array_equal(j,ticks[:2])
        np.testing.assert_array_equal(u,x[:2])
        with self.assertRaises(ValueError):
            m.extract(dict(raw,mark=[]),keys)

    def test_topology_and_no_direct_jump(self):
        marker = np.zeros((3,4))
        marker[:,3] = [1,2,3]
        levels,a = m.topology([dict(mark=marker,f=np.repeat([1,2,3],30))])
        self.assertEqual(a[0,2],0.)
        self.assertGreater(a[2,1],0.)
        np.testing.assert_allclose(a.sum(1),1.)
        net = dict(levels=levels,matrix=a)
        e = np.array([0]),np.array([[0.,0.,1.]])
        filtered = m.track(net,e,1.,5,4)
        self.assertFalse(np.any(filtered==3.))
        self.assertTrue(np.all(m.track(net,e,1.,5,None)==3.))

    def test_last_scan_hold_and_expiry(self):
        net = dict(levels=np.arange(2),matrix=np.array([[.99,.01],[.01,.99]]))
        events = np.array([0,8]),np.array([[.1,.9],[.8,.2]])
        a = m.track(net,events,0,32,None)
        np.testing.assert_array_equal(a[:8],1.)
        np.testing.assert_array_equal(a[8:21],0.)
        self.assertTrue(np.isnan(a[21:]).all())
        with self.assertRaises(ValueError):
            m.track(net,(np.array([1,1]),events[1]),0,32,4)
        empty = m.track(net,(np.array([],int),np.empty((0,2))),0,5,4)
        self.assertTrue(np.isnan(empty).all())

    def test_pressure_priority_and_missing(self):
        t = np.arange(5.)
        base = np.zeros((5,3))
        base[1] = np.nan
        q,n = m.overlay(base,t,np.ones(5),np.array([[3.,1000.]]))
        self.assertEqual(n,2)
        np.testing.assert_array_equal(q[:,2],[1.,np.nan,1.,0.,0.])
        np.testing.assert_array_equal(q[:,:2],base[:,:2])
        self.assertFalse(np.any(base[np.isfinite(base)]))

    def test_penalized_choice(self):
        scores = {str(k):dict(change_hit=1,change=2,same_hit=70,same=100,returns10=1)
                  for k in m.POWERS}
        self.assertEqual(m.choose(scores),1)
        scores['4']['same_hit'] += 1
        self.assertEqual(m.choose(scores),4)
        scores['4']['returns10'] += 1
        self.assertEqual(m.choose(scores),1)

    def test_training_from_disjoint_wifi_groups(self):
        t = np.arange(1,41)/2.
        floors = np.repeat([0.,1.],20)
        key = np.tile([0,1,2],len(t))+3*np.repeat(floors.astype(int),3)
        packets = dict(t=t,time=np.repeat(t,3),source=key,age=np.zeros(len(key)),
                       db=np.full(len(key),-50.),kind=np.zeros(len(key),int))
        marker = np.zeros((2,4))
        marker[1,3] = 1
        row = dict(packets,f=floors,mark=marker)
        net = m.train([row,row])
        calls,votes = m.scans(packets,net)
        self.assertEqual(len(calls),40)
        self.assertGreater(votes[5,0],.9)
        self.assertGreater(votes[-1,1],.9)
        result = m.track(net,(calls,votes),0,len(t),4)
        self.assertEqual(result[-1],1)
        trimmed = m.scans(s.features(row,22),net)
        prefix = m.track(net,trimmed,0,22,4)
        np.testing.assert_array_equal(result[:22],prefix)

    def test_reproduction_and_timing_counts(self):
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        self.assertEqual(doc['training']['power'],4)
        self.assertEqual(doc['counts']['eligible']['scans'],295)
        for arm in ('scan','trace'):
            for k in ('floor','joint3','joint5'):
                self.assertEqual(doc['groups']['all'][arm][k]['gain'],doc['groups']['eligible'][arm][k]['gain'])
                self.assertEqual(doc['groups']['all'][arm][k]['loss'],doc['groups']['eligible'][arm][k]['loss'])
        self.assertEqual(doc['groups']['all']['trace']['joint5'],dict(old=441,new=451,gain=11,loss=1))
        self.assertEqual(doc['groups']['all']['scan']['joint5'],dict(old=441,new=452,gain=12,loss=1))
        self.assertEqual(doc['groups']['eligible_change']['trace']['floor'],dict(old=3,new=3,gain=2,loss=2))
        self.assertEqual([doc['activity']['all'][a]['returns10'] for a in s.ARMS],[22,14,4])

    def test_aggregate_and_scope(self):
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        s.verify(doc)
        doc['groups']['pressure']['trace']['joint5']['gain'] = 1
        with self.assertRaises(ValueError):
            s.verify(doc)
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        doc['source']['study.py'] = ''
        with self.assertRaises(ValueError):
            s.verify(doc)
