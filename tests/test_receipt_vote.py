import unittest
import numpy as np
from receipt_vote import read, verify, votes


class ReceiverClock(unittest.TestCase):
    def test_repeated_measurement(self):
        r=votes.Receiver()
        self.assertEqual(r.tick(1.,0,[(2,1.,0.)]),(True,True))
        r.consume()
        self.assertEqual(r.tick(1.5,0,[(2,1.5,.5)]),(True,False))
        self.assertEqual(r.tick(2.,0,[(3,1.9,0.)]),(True,True))
        r.consume()
        self.assertEqual(r.tick(2.5,0,[]),(False,False))

    def test_change_removes_pending(self):
        r=votes.Receiver()
        r.tick(0.,2,[(1,0.,0.)])
        self.assertEqual(r.tick(.5,3,[(1,.5,.4)]),(False,False))
        self.assertEqual(r.count['previous_floor_or_initial'],1)

    def test_future(self):
        with self.assertRaises(ValueError):
            votes.Receiver().tick(.5,3,[(1,.5001,0.)])
        r=votes.Receiver()
        r.tick(1.,2,[])
        with self.assertRaises(ValueError):
            r.tick(2.,2,[])

    def test_schedule(self):
        w=dict(t=np.array([0.,.5,1.]),age=np.array([0.,0.,0.,6.,0.,0.]),
               time=np.array([-.5,.001,.3,.4,.6,1.001]),kind=np.array([0,0,0,0,1,1]),
               source=np.array([1,1,3,1,2,2]),db=np.full(6,-58.))
        self.assertEqual(votes.schedule(w,[[1],[2]]),[[],[(1,.001,0.)],[(2,.6,0.)]])

    def test_verified(self):
        verify.verify()

    def test_corrupt(self):
        r=read('results')
        r['results']['parallel']['subsets']['single']['n']-=1
        with self.assertRaises(ValueError):
            verify.verify(r)
