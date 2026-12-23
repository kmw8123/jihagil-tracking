"""Synthetic measurements for floor preview. No floor truth during inference."""
import unittest
import numpy as np
from radius_trail import landing as m,arrival as a,read,verify


class ArrivalModel(unittest.TestCase):
    def test_only_one_event_per_flight(self):
        n=52
        p=np.tile([.1,.1,.8],(n,1))
        valid=np.ones(n,bool)
        level=np.r_[np.zeros(25),np.ones(27)]
        side,age=m.pending(p,valid,level)
        seq=m.decode(dict(level=level,side=side,age=age),np.full(n,.8),(.3,6))
        np.testing.assert_array_equal(seq,np.r_[np.zeros(14),np.ones(38)])
        self.assertEqual(side[-1],0)
        self.assertEqual(age[-1],0)

    def test_floor_bounds_and_gaps(self):
        p=np.tile([.9,.05,.05],(54,1))
        p[12:28]=[.2,.6,.2]
        level=np.ones(54)
        valid=np.ones(54,bool)
        valid[37]=False
        side,age=m.pending(p,valid,level)
        self.assertEqual((age[28],age[37],age[38]),(1,0,1))
        self.assertEqual(side[-1],-1)
        self.assertFalse(m.pending(p,valid,level*0)[0].any())
        self.assertFalse(m.pending(p[:,::-1],valid,level+1)[0].any())

    def test_lower_score_is_not_a_trigger(self):
        samples=dict(level=np.zeros(24),side=np.ones(24),age=np.arange(1,25))
        self.assertFalse(m.decode(samples,np.full(24,.2999),(.3,2)).any())
        self.assertFalse(m.decode(samples,np.ones(24),m.POLICIES[0]).any())
        self.assertFalse(m.decode(samples,np.arange(24)%2,(.3,2)).any())

    def test_vertical_reversal_restarts_counter(self):
        p=np.tile([.1,.1,.8],(32,1))
        p[15:]=p[15:,::-1]
        side,age=m.pending(p,np.ones(32,bool),np.ones(32))
        self.assertEqual(age[15],1)
        self.assertEqual(side[15],-1)
        d=dict(level=np.ones(32),side=side,age=age)
        seq=m.decode(d,np.ones(32),(.5,6))
        self.assertEqual((seq[14],seq[15],seq[29]),(2.,1.,0.))

    def test_map_filter_is_directed(self):
        w=dict(mark=np.array([[0,0,0,0],[12,0,0,1],[20,0,0,2],
                              [21,0,0,1],[37,0,0,1]]),z=np.array([0j,6j,35j,36j,40j]))
        links=m.links([w])
        self.assertEqual(set(links),{(0,1)})
        np.testing.assert_array_equal(links[0,1],[[0j,6j]])

    def test_speed_cap_and_locality(self):
        n=35
        b=np.zeros((n,3))
        d=dict(level=b[:,2],pos=np.full(n,8j),near=np.full(n,2.),confidence=np.full(n,.75))
        level=np.r_[np.zeros(4),np.ones(19),np.zeros(12)]
        out=a.adjust(b,d,level)
        self.assertGreater(out[12,1],4.)
        self.assertLessEqual(abs(np.diff(out[:,1])).max(),1.500001)
        np.testing.assert_array_equal(out[:,2],level)
        self.assertEqual(out[-1,1],0.)
        for key,bad in [('confidence',.001),('near',20.),('pos',40j)]:
            mute=a.adjust(b,d|{key:np.full(n,bad)},level)
            np.testing.assert_array_equal(mute[:,:2],b[:,:2])

    def test_episode_order_and_weighting(self):
        from radius_trail import flight
        d=dict(index=np.array([24,119]),truth=np.array([1,0]),level=np.zeros(121),
               age=np.zeros(121,int),side=np.ones(121,int),x=np.arange(121)[:,None])
        d['age'][10:26]=12
        d['age'][40:79]=15
        xs,ys,weights=flight.episodes(d)
        self.assertEqual(len(xs),1)
        np.testing.assert_array_equal(xs[0][:,0],np.arange(10,25))
        self.assertAlmostEqual(weights[0].sum(),1.)
        self.assertTrue(ys[0].all())

    def test_event_gate_has_no_lookahead(self):
        from radius_trail import flight
        d=dict(level=np.zeros(26),side=np.ones(26),age=np.arange(1,27))
        score=np.ones(26)
        confidence=np.linspace(0,1,26)
        out=flight.advance(d,score,confidence,.8)
        self.assertEqual(out.sum(),6)
        np.testing.assert_array_equal(out[:18],flight.advance(
            {k:v[:18] for k,v in d.items()},score[:18],confidence[:18],.8))
        self.assertFalse(flight.advance(d,score,confidence,1.1).any())
        np.testing.assert_array_equal(flight.advance(d,score,confidence,0.),m.decode(d,score,(.3,6)))

    def test_event_selection(self):
        verify.flight_check(read('flight-fit'),read('recheck'))

    def test_published_coverage(self):
        verify.arrival_check(read('landing-fit'),read('arrival'))

    def test_fake_floor_success_fails(self):
        metrics=read('arrival')
        metrics['values']['prior_joint']['subsets']['change']['floor']+=1
        with self.assertRaises(ValueError):
            verify.arrival_check(read('landing-fit'),metrics)


if __name__=='__main__':
    unittest.main()
