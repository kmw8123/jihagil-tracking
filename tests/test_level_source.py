"""Synthetic marker, timing, and decoder boundary regressions."""
from unittest import TestCase
import numpy as np
from level_source import audit,diagnostics as d


class LevelSource(TestCase):
    def test_alignment_cannot_take_future_position(self):
        t=np.arange(1,5)*.5
        y=np.array([[0],[.99],[1.0],[1.75]])
        np.testing.assert_array_equal(d.indices(t,y),[0,1,2])
        with self.assertRaises(ValueError):
            d.indices(t,np.array([[0.],[.49]]))

    def test_episodes_are_not_seconds(self):
        wrong=np.array([True,True,False,False,True,False,True,True,True])
        np.testing.assert_array_equal(d.streaks(wrong),[2,1,3])
        self.assertEqual(len(d.streaks(np.zeros(3,bool))),0)

    def test_repaired_then_new_source(self):
        stages={k:np.c_[np.zeros((3,2)),f] for k,f in
                [('raw',[0,1,1]),('fixed',[1,1,1]),('end',[0,1,0])]}
        result=audit.trace(stages,list(stages),np.arange(3),np.c_[np.zeros((4,3)),[0,1,1,1]])
        self.assertEqual(result['raw']['unresolved'],0)
        self.assertEqual(result['fixed']['gained'],1)
        self.assertEqual(result['end']['lost'],2)
        self.assertEqual(result['end']['unresolved'],2)

    def test_quiet_grace_period_and_threshold(self):
        for gap in (12,13):
            n=26+gap
            p=np.tile([0.,0.,1.],(n,1))
            p[10:10+gap]=[0.,1.,0.]
            level=np.zeros(n)
            level[-1]=int(gap==12)
            w=dict(start=[0]*4,prob=p,turn=np.zeros(n),flags=dict(valid=np.ones(n,bool)),
                   stages=dict(inertial=np.c_[np.zeros((n,2)),level]))
            np.testing.assert_array_equal(d.state(w)[:,0],level)

    def test_ambiguous_map_checks_both_directions(self):
        links=[d.geometry.Link(0j,0j,1.,dest,12,3) for dest in (0.,2.)]
        screen=np.c_[np.zeros((25,2)),np.ones(25)]
        options=d.gate(links,screen)
        self.assertTrue(np.isnan(options[0]).all())
        np.testing.assert_array_equal(options[-1],[0.,2.])
