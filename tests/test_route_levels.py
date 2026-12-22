import unittest
import numpy as np
from route_transfer import levels,handoff


def crossing():
    s=np.zeros((100,3))
    s[:,0]=np.minimum(np.arange(len(s)),20)
    f=np.ones(len(s))
    live=np.arange(len(s))>=19
    return s,dict(f=f,live=live,agree=live.copy(),target=s[:,0].astype(complex)),{(0,1):np.array([[0j,20.+0j]])}


class FloorEvidence(unittest.TestCase):
    def test_live_handoff(self):
        c=handoff.FloorDisplay()
        self.assertEqual(c.update(-1,-1),-1)
        self.assertEqual([c.update(-2) for _ in range(5)],[-1]*4+[-2])
        self.assertEqual(c.update(-2,-1),-2)
        self.assertIsNone(c.update(None))
        self.assertEqual(c.update(0,-2),0)
        self.assertEqual([c.update(1,0) for _ in range(21)],[0]*20+[1])
        self.assertEqual(c.update(-1,1),-1)

    def test_live_signal_and_mode(self):
        c=handoff.FloorDisplay()
        c.update(0,0)
        self.assertEqual(c.update(1,0),0)
        self.assertEqual(c.update(1,1),1)
        for level,witness in [(np.nan,1),(0,-np.inf)]:
            with self.assertRaises(ValueError):
                c.update(level,witness)
        c=handoff.FloorDisplay(enabled=False)
        c.update(-2,-2)
        self.assertEqual(c.update(-1,-2),-1)

    def test_only_neighbors_and_bidirectional(self):
        w=dict(mark=np.array([[0,0,0,-1],[1,0,0,0],[2,0,0,2]]),z=np.array([1j,2j,3j]))
        links=levels.pairs([w])
        self.assertEqual(set(links),{(-1,0),(0,-1)})
        np.testing.assert_array_equal(links[0,-1],[[2j,1j]])

    def test_need_three_votes(self):
        s,d,p=crossing()
        y=levels.overlay(s,d,p,'main')
        np.testing.assert_array_equal(y[:21],s[:21])
        self.assertTrue((y[21:,2]==1).all())
        self.assertEqual(levels.stats(s,y)['switches'],1)
        self.assertEqual(levels.stats(s,y)['returns'],0)

    def test_wrong_approach_or_destination(self):
        s,d,p=crossing()
        for points in [[[80,20]],[[0,70]]]:
            np.testing.assert_array_equal(s,levels.overlay(s,d,{(0,1):np.array(points)},'main'))
        d['target']+=8j
        np.testing.assert_array_equal(s,levels.overlay(s,d,p,'main'))
        self.assertEqual(levels.overlay(s,d,p,'wider')[21,2],1)
        d['f'][:]=2
        np.testing.assert_array_equal(s,levels.overlay(s,d,p,'no_pair'))

    def test_cannot_use_future_or_cross_gap(self):
        s,d,p=crossing()
        s[20:22]=np.nan
        a=levels.overlay(s,d,p,'main')
        np.testing.assert_array_equal(s,a)
        for i in (1,19,20,21,22,23,40):
            b=levels.overlay(s[:i],{k:x[:i] for k,x in d.items()},p,'main')
            np.testing.assert_array_equal(a[:i],b)

    def test_cooldown(self):
        s,d,p=crossing()
        d['f'][24:27]=0.
        y=levels.overlay(s,d,p,'main')
        self.assertEqual(y[25,2],1)
        self.assertTrue((y[26:46,2]==0).all())
        self.assertEqual(y[46,2],1)
        self.assertEqual(levels.stats(s,y)['returns'],1)

    def test_settle_and_earlier_witness(self):
        s,d,p=crossing()
        for key,t in [('settled',42),('sustained',45)]:
            y=levels.overlay(s,d,p,key)
            np.testing.assert_array_equal(y[:t],s[:t])
            self.assertEqual(y[t,2],1)
        np.testing.assert_array_equal(levels.overlay(s,d,p,'witnessed'),s)
        d['f'][23]=0
        y=levels.overlay(s,d,p,'witnessed')
        self.assertEqual(y[42,2],1)

    def test_handoff_to_original_estimator(self):
        s,d,p=crossing()
        s[47:,2]=1.
        y=levels.overlay(s,d,p,'settled')
        stats=levels.stats(s,y)
        self.assertEqual(stats['altered'],5)
        self.assertEqual(stats['episodes'],1)
        self.assertEqual(stats['confirmed'],1)
        self.assertEqual(stats['switches'],1)

    def test_same_floor_after_gap_must_wait_again(self):
        s,d,p=crossing()
        s[43]=np.nan
        y=levels.overlay(s,d,p,'settled')
        self.assertEqual(y[42,2],1)
        np.testing.assert_array_equal(y[43:],s[43:])

    def test_defer_with_a_continuous_witness(self):
        s,d,p=crossing()
        d['f'][:]=0.
        s[25:,2]=1
        for key,n in [('handoff',20),('brief',6),('delay',4)]:
            a=levels.overlay(s,d,p,key)
            self.assertTrue((a[:25+n,2]==0).all())
            self.assertTrue((a[25+n:,2]==1).all())
        d['f'][28:]=1
        a=levels.overlay(s,d,p,'handoff')
        self.assertTrue((a[:28,2]==0).all())
        self.assertTrue((a[28:,2]==1).all())

    def test_do_not_reactivate_previous_floor(self):
        s,d,p=crossing()
        s[25:,2]=1
        d['f'][26:]=0
        np.testing.assert_array_equal(s,levels.overlay(s,d,p,'handoff'))
        s[25:28]=np.nan
        np.testing.assert_array_equal(s,levels.overlay(s,d,p,'handoff'))
