"""Public training-split, state-transition and released-model regression tests."""
from dataclasses import replace
import unittest
import numpy as np

from experiments.domestic_anchors.anchor import Sensors
from experiments.domestic_anchors.events import Passage
from experiments.domestic_anchors.matching import Start, match
from .cohort import folds, fit
from .model import predict
from .tracker import DEFAULT, MODES, replay
from .toy import parallel
from .filters import Bank, likelihood


class TestTracker(unittest.TestCase):
    def test_split_isolation(self):
        raw = {str(i):dict(site=s,role=r) for i,(s,r) in enumerate(zip(
            "aabcd", ["train","train","train","val","recent"]))}
        held = []
        for _, train, val, test, primary in folds(raw):
            groups = [{raw[k]["site"] for k in p} for p in (train,val,test)]
            self.assertEqual(sum(map(len,groups)),4)
            if primary:
                held.extend(test)
        self.assertEqual(sorted(held),sorted(raw))
        with self.assertRaises(ValueError):
            fit(raw,{},["0","2"],["1","3"],["4"])

    def test_model_and_no_landmarks(self):
        seconds = np.arange(1001)/100
        time = seconds*1e9
        zero = 0.*time
        acc = np.c_[time,time,zero,zero,9.8+1.3*np.cos(seconds*12)]
        gyro = np.c_[time,time,zero,zero,zero]
        baro = np.c_[time,time,1000.+zero][::10]
        t = np.arange(21)*.5
        signals = (acc,gyro,baro,t,True,{}, {})
        ordinary = predict(*signals, mode="validated")
        self.assertTrue(np.isfinite(ordinary).all())
        self.assertGreater(abs(ordinary[-1]),.5)
        np.testing.assert_array_equal(predict(*signals),ordinary)

    def test_blocked_segment(self):
        plans, frames, *_ = parallel()
        p = plans["L0"]
        a, b = np.array([19-2.2j]), np.array([19+1j])
        self.assertTrue(p.sample(a)[0]>0 and p.sample(b)[0]>0)
        self.assertLess(likelihood(p,a,b,3.2)[0],.01)
        for method in ("pf","hmm"):
            bank = Bank(plans,frames,method)
            for _ in range(20):
                bank.advance(0j)
            np.testing.assert_allclose(bank.mass(),[.5,.5])
            self.assertEqual(bank.estimate(),0j)

    def test_floor_reversal_not_allowed(self):
        _, frames, *_ = parallel()
        f = frames[0]
        step = Passage(23,1,12,-3.,0.,1+0j,1.)
        path = np.arange(13)*.45+0j
        self.assertTrue(match([f.edge],Start("L1"),[],step,path))
        self.assertFalse(match([f.edge],Start("L0"),[],step,path))
        self.assertFalse(match([f.edge],Start(),[f],step,path))
        self.assertFalse(match([f.edge],Start(),[],replace(step,dz=3.),path))

    def test_single_filter_equals_joint_replay(self):
        plans, frames, observed, truth, corner = parallel()
        station = {"stairs":[dict(a=[4-span,3,-f.edge.b.imag],b=[4,0,-f.edge.b.imag],
                              fromFloor="L1",toFloor="L0") for f,span in zip(frames,[4.1,6.1])]}
        u = np.r_[np.arange(11)*.5, observed[1:]+5, np.full(11,observed[-1]+5)]
        events = {21:Passage(21,0,10,-3.,0.,1+0j,1.)}
        sensor = Sensors(u,u,np.ones(len(u)),np.zeros(len(u)),events)
        paths = replay(sensor,station,plans)
        self.assertGreater(abs(paths[DEFAULT]-paths["validated"]).max(),.01)
        for mode in MODES:
            np.testing.assert_array_equal(paths[mode][:21],u[:21])
            np.testing.assert_array_equal(paths[mode],replay(sensor,station,plans,modes=(mode,))[mode])
        for method in ("pf","hmm"):
            bank = Bank(plans,frames,method)
            for step in np.diff(observed):
                bank.advance(step)
            pose = bank.pose()
            self.assertEqual((pose.frame,pose.floor),(0,"L0"))
            self.assertIn(pose.point,bank.xy)
            self.assertLess(abs(pose.point-truth[-1]),3.)
