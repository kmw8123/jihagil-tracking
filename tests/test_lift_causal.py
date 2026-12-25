"""Run without raw sensor files. Synthetic streams and aggregate provenance checks only."""
from unittest import TestCase
from types import SimpleNamespace
import numpy as np

from lift_causal import clock, fusion, run
from lift_inertial import review


def burst(start=1.,direction=1,score=.98,tick=4):
    return [(start+j*.25,tick+j,direction,score) for j in range(3)]


class TestDecision(TestCase):
    def test_no_clip_end_flush(self):
        a=fusion.replay([],burst(),2.9,'observed')
        b=fusion.replay([],burst(),3.,'observed')
        self.assertEqual(len(a['immediate']),3)
        self.assertEqual(a['wait'],[])
        self.assertEqual(b['wait'],[(3.,1)])

    def test_nonconsecutive_or_weak_signals_stay_pending(self):
        with_gap=burst()
        with_gap[-1]=(1.75,7,1,.97)
        for candidate in (burst(score=.82),burst()[:2],with_gap):
            self.assertFalse(fusion.replay([],candidate,8.,'observed')['wait'])

    def test_invalid_late_barometer_does_not_cancel(self):
        q=[(1.1,0,0),(2.,0,0)]
        o=fusion.replay(q,burst(),5.,'observed')
        self.assertEqual(o['wait'],[(3.,1)])
        self.assertEqual(len(o['immediate']),3)

    def test_valid_reading_cancels_pending_even_without_alarm(self):
        for t in (1.,2.,3.):
            a=fusion.replay([(t,1,0)],burst(),5.,'observed')
            self.assertEqual(a['wait'],[])

    def test_delayed_pressure_at_same_instant_as_timer_has_priority(self):
        events=burst()
        q=[(1.,1,-1)]
        early=fusion.replay(q,events,2.5,'delayed')
        self.assertEqual(early['pressure'],[])
        self.assertEqual(early['wait'],[])
        after=fusion.replay(q,events,3.,'delayed')
        self.assertEqual(after['wait'],[(3.,-1)])
        self.assertEqual(after['pressure'],[(3.,-1)])
        self.assertEqual(len(after['immediate']),4)
        self.assertEqual(fusion.replay(q,events,3.,'missing')['wait'],[(3.,1)])

    def test_future_readings_cannot_erase_past_alarms(self):
        q=[(3.01,1,-1)]
        events=burst()
        a=fusion.replay(q,events,4.,'observed')
        self.assertEqual(a['wait'],[(3.,1),(3.01,-1)])

    def test_recent_pressure_timeout_is_causal(self):
        t=fusion.replay([(0.,1,0)],burst(1.)+burst(2.25,tick=9),6.,'observed')
        self.assertEqual(t['wait'],[(4.25,1)])
        self.assertEqual(len(t['immediate']),3)

    def test_highest_score_direction_requires_consistent_support(self):
        events=burst(score=.91)+[(2.,8,-1,.98)]
        self.assertEqual(fusion.replay([],events,4.,'observed')['wait'],[])
        events+=burst(2.25,-1,.95,9)
        self.assertEqual(fusion.replay([],events,4.,'observed')['wait'],[(3.,-1)])

    def test_clock_and_invalid_acceptance_rejected(self):
        d=fusion.Fusion()
        d.update(.5)
        with self.assertRaises(ValueError):
            d.update(.25)
        with self.assertRaises(ValueError):
            d.update(1.,(0,1))

    def test_feature_clock_uses_one_origin_and_waits_for_the_sample(self):
        t=np.array([3.12,3.14,3.41,3.96,4.01])
        a=np.column_stack((t,np.zeros(len(t)),np.zeros(len(t)),np.full(len(t),9.8)))
        g=np.array([[3.,0,0,0]])
        p=np.empty((0,2))
        q,received=clock.timeline(a,g,p,None)
        np.testing.assert_allclose(received,[.41,.96,.96])
        np.testing.assert_allclose(q[:,0],[0.,.5,1.,1.5])
        self.assertFalse(q[:,1:].any())

    def test_only_recent_valid_barometry_activates(self):
        t=np.arange(0,6.01,.05)
        a=np.column_stack((t,np.zeros(len(t)),np.zeros(len(t)),np.full(len(t),9.8)))
        g=np.empty((0,4))
        p=np.column_stack((t[t<3.],np.full(np.sum(t<3.),1010.)))
        q,received=clock.timeline(a,g,p,None)
        self.assertFalse(q[0,1])
        self.assertTrue(q[5,1])
        self.assertFalse(q[-1,1])
        self.assertFalse(q[:,2].any())

    def test_direction_with_repeated_valid_updates(self):
        t=np.arange(0,7.01,.05)
        a=np.column_stack((t,np.zeros(len(t)),np.zeros(len(t)),np.full(len(t),9.8)))
        g=np.empty((0,4))
        p=np.column_stack((t,1010.*np.exp(-2.*t/8434.5)))
        fake=SimpleNamespace(n_features_in_=36,predict=lambda z:np.full(len(z),3))
        q,_=clock.timeline(a,g,p,fake)
        self.assertTrue(np.any(q[:,2]==1))
        first=np.flatnonzero(q[:,2])[0]
        self.assertGreaterEqual(q[first,0],2.)
        self.assertEqual(q[first-1,2],0)

    def test_legacy_pressure_and_inertial_totals(self):
        result=review.read(run.REPORT)
        run.verify(result)
        result['results']['observed']['all']['policies']['pressure']['totals']['omitted']-=1
        with self.assertRaises(ValueError):
            run.verify(result)

    def test_no_station_accuracy_claim(self):
        result=review.read(run.REPORT)
        result['station_accuracy']=True
        with self.assertRaises(ValueError):
            run.verify(result)
