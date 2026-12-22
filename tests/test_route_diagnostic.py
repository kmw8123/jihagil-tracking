"""Only synthetic forecasts and markers, never read a recording."""
import unittest
import numpy as np
from route_transfer.diagnostic import opportunities


def stream(n):
    return dict(s=np.zeros((n, 3)), t=.5*np.arange(1, n+1), origin=np.zeros(2),
                v=np.zeros(n, complex), z=np.zeros(((n+1)//2, 8), complex),
                score=np.zeros(((n+1)//2, 8)), strength=np.zeros(((n+1)//2, 8)))


def labels(*ticks):
    y=np.zeros((len(ticks)+1, 4))
    y[1:, 0]=.5*(np.asarray(ticks)+1)
    return y


class OpportunityTest(unittest.TestCase):
    def test_baseline_groups_and_floor_identity(self):
        w=stream(5)
        w['s'][1, 0]=5.
        w['s'][2, 0]=6.
        w['s'][3, 2]=1.
        w['s'][4]=np.nan
        groups,data=opportunities(w,labels(0,1,2,3,4))
        np.testing.assert_array_equal(groups['success'], [1,1,0,0,0])
        np.testing.assert_array_equal(groups['xy_miss'], [0,0,1,0,0])
        np.testing.assert_array_equal(groups['wrong_floor'], [0,0,0,1,0])
        np.testing.assert_array_equal(groups['missing'], [0,0,0,0,1])
        # All padding at the true location must not count as a match.
        self.assertFalse(data['history']['stored_near'].any())

    def test_advance_odd_tick_and_no_future(self):
        w=stream(3)
        w['z'][0,0]=-6.
        w['score'][:,0]=[.60,1.]
        w['v'][:]=[12.,1.,-1.]
        _,d=opportunities(w,labels(0,1))
        np.testing.assert_array_equal(d['current']['top60_near'],[False,True])
        np.testing.assert_array_equal(d['current']['top60_far'],[True,False])
        self.assertFalse(d['history']['top80_near'].any())

    def test_invalid_starts_and_no_crossing_gaps(self):
        w=stream(7)
        w['score'][0,0]=.9
        w['score'][2,0]=.9
        w['s'][1,2]=1.
        w['s'][5]=np.nan
        _,d=opportunities(w,labels(0,1,2,3,4,5,6))
        np.testing.assert_array_equal(d['history']['available'],[1,0,0,0,1,0,0])

    def test_window_end_and_highest_over_time(self):
        w=stream(26)
        w['score'][0,0]=.8
        w['score'][1,0]=.7
        w['z'][1,0]=8.
        _,d=opportunities(w,labels(24,25))
        h=d['history']
        np.testing.assert_array_equal(h['any_near'],[True,False])
        np.testing.assert_array_equal(h['top80_near'],[True,False])
        np.testing.assert_array_equal(h['top60_far'],[False,True])
        self.assertTrue(h['any_tick60_far'].all())
        self.assertFalse(d['current']['available'].any())

    def test_eighth_candidate_and_invalid_entries(self):
        w=stream(3)
        w['score'][0,[0,1,7]]=[1.,.8,.45]
        w['z'][0,[0,1,7]]=[np.nan,8.,4.]
        w['z'][1,0]=4.
        _,d=opportunities(w,labels(0,2))
        np.testing.assert_array_equal(d['current']['any_near'],[True,False])
        np.testing.assert_array_equal(d['current']['top80_far'],[True,False])
        self.assertTrue(d['current']['stored_near'].all())
        self.assertFalse(d['current']['top_near'].any())

    def test_reject_unaligned_ticks(self):
        w=stream(3)
        w['t'][1]+=.1
        with self.assertRaises(ValueError):
            opportunities(w,labels(0))
