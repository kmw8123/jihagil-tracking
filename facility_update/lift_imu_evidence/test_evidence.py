import math
import unittest

import numpy as np

from .detector import Bin, Detector, evidence, inject, replay, summarize
from .run import events, score


def sample(accel=0., height=0., spin=0., spread=0.):
    return Bin(9.81+accel, spread, spin, 1000*math.exp(-height/8434.5))


def ride(d):
    return ([sample()]*16 + [sample(.7*d, .1*d)]*3 +
            [sample(height=d*.3*i) for i in range(1, 10)] +
            [sample(-.7*d, 3*d)]*3+[sample(height=3*d)]*12)


class TestEvidence(unittest.TestCase):
    def test_both_directions(self):
        for d in (-1, 1):
            out = replay(ride(d))
            self.assertEqual([r.departure for r in out if r.departure], [d])
            self.assertEqual([r.braking for r in out if r.braking], [d])
            self.assertLess(next(i for i, r in enumerate(out) if r.departure),
                            next(i for i, r in enumerate(out) if r.braking))

    def test_flat_pressure_or_missing(self):
        for p in [1000., math.nan]:
            out = replay([x._replace(pressure=p) for x in ride(1)])
            self.assertTrue(any(r.pulse for r in out))
            self.assertFalse(any(r.departure or r.braking for r in out))

    def test_pressurized_still(self):
        for d in (-1, 1):
            block, = inject([sample()]*32, d)
            self.assertTrue(any(r.pressure == d for r in block))
            self.assertFalse(any(r.departure or r.braking for r in block))

    def test_no_brake_on_timeout(self):
        out = replay(ride(1)[:28]+[sample(height=3.)]*84+[sample(-.7, 3.)]*3)
        self.assertTrue(any(r.departure for r in out))
        self.assertFalse(any(r.braking for r in out))

    def test_noise_and_rotation(self):
        for s in [sample(.6, spin=.5), sample(.6, spread=.4), sample(), sample(math.nan)]:
            self.assertEqual(evidence(s), 0)
        self.assertEqual(evidence(sample(-.6)), -1)

    def test_prefix_immutable(self):
        full = ride(1)+ride(-1)
        truth = replay(full)
        for n in range(len(full)):
            self.assertEqual(replay(full[:n]), truth[:n])

    def test_latest_observation(self):
        a = np.array([[.1, 1., 0., 0.], [.25, 3., 0., 0.], [.251, 5., 0., 0.]])
        rows = summarize({'ACCE':a, 'GYRO':a, 'PRES':np.empty((0, 2))}, 0., .5)
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0].acceleration, 2.)
        self.assertAlmostEqual(rows[0].dispersion, 1.)
        self.assertTrue(math.isnan(rows[0].pressure))
        self.assertTrue(math.isnan(rows[1].acceleration))

    def test_opposite_never_passes(self):
        labels = np.array([[1., 0., 0., 0.], [2., 0., 0., 3.], [3., 0., 0., 3.]])
        rows = np.zeros((8, 4))
        rows[2, 2], rows[3, 2] = 1, -1
        rows[4, 2] = 1
        items = score(rows, labels, 'lift')
        self.assertEqual(events(items)['departure']['oppositeOrFalse'], 2)
        self.assertEqual(events(items)['braking']['silent'], 2)

    def test_single_tick_not_sustained(self):
        d = Detector()
        self.assertFalse(d.step(sample(.8)).pulse)
        self.assertFalse(d.step(sample()).pulse)
