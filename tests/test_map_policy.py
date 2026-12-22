import unittest
import numpy as np
from map_motion import policy, diagnose, stream, filter as model, surface


class GuardTest(unittest.TestCase):
    def test_selection_rejects_large_drift(self):
        def row(tail):
            return dict(scores=dict(prior=dict(pass3=8,pass5=9,p90_m=20.),
                                    improved=dict(pass3=9,pass5=10,p90_m=tail)),
                        screens={name:dict(reverse_1=1) for name in ('prior','improved')})
        rows = {key:row(20.) for key in ('full','sparse','none','40')}
        t = {'soft':{'modes':rows}}
        rows['40'] = row(100.)
        self.assertEqual(policy.choose(t)['view'], 'improved')
        rows['none'] = row(24.)
        self.assertEqual(policy.choose(t)['view'], 'prior')

    def test_no_teleport_proposals(self):
        out = stream.adjusted(0j, 200j, .6, 14.)
        self.assertLessEqual(abs(out['trust']), 16.)
        self.assertLessEqual(abs(out['limit']), 12.)
        with self.assertRaises(ValueError):
            stream.adjusted(0j, 2j, .6, -1.)

    def test_step_sign(self):
        for step in (.35+.25j, -.7+.4j, .6-.15j, 0j, -1.25j):
            p = model.shape()
            p[42,36] = 1.
            shifted = model.shift(p, step)
            centroid = complex(shifted.sum(0) @ model.AXIS, shifted.sum(1) @ model.AXIS)
            self.assertLess(abs(centroid-(36+42j)-step), 1.e-4)

    def test_mask_violation(self):
        m = surface.Surface(1., np.zeros((4, surface.SIDE, surface.SIDE),'f'), 0j, [])
        guide = stream.Guide(m, 0j, np.ones(5))
        tick = [0., .5, .5, 0., 0., np.zeros(3), np.zeros(3), np.zeros(3),
                np.zeros(12), np.ones(12), np.zeros(3)]
        with self.assertRaises(ValueError):
            guide.tick(tick, 10.)
        tick[-2] *= 0.
        guide.tick(tick, 10.)
        tick[0] = 1
        with self.assertRaises(ValueError):
            guide.tick(tick, 0.)

    def test_candidate_diagnostic_never_uses_unavailable_or_wrong_floor(self):
        y = np.zeros((4,4))
        y[:,0] = [0., .5, 1., 1.5]
        y[-1,3] = 1.
        t = y[1:,0]
        pair = (np.zeros((3,1)),np.array([[.5],[0.],[.9]]))
        flags = diagnose.candidates(t, np.zeros(2), y, np.zeros(3), pair)
        self.assertEqual(flags[:,0].tolist(), [True,False,False])
        with self.assertRaises(ValueError):
            diagnose.candidates(t[:-2], np.zeros(2), y, np.zeros(3), pair)

    def test_two_streams_same_prefix(self):
        m = surface.Surface(1., np.zeros((4,surface.SIDE,surface.SIDE),'f'), 0j, [])
        tick = [0., .55, .5, 0., 0., np.zeros(3), np.zeros(3),np.zeros(3),
                np.zeros(12),np.zeros(12),np.zeros(3)]
        events = [(tick, np.inf)]*7
        args = (m, 0j, np.array([1.,0.,0.,0.,0.]), 'blended')
        a = stream.simulate(*args,events)
        b = stream.simulate(*args,events+[(tick, 0.)])
        for k in stream.VARIANTS:
            np.testing.assert_array_equal(a[0][k], b[0][k][:-1])
        np.testing.assert_array_equal(a[1], b[1][:-1])


if __name__ == '__main__':
    unittest.main()
