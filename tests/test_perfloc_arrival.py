"""Regression checks for direction readout, missing channels and temporal isolation."""
import unittest
import numpy as np
from perfloc_track import arrival, evidence, endpoints, coherence


def observations(z):
    length = len(z)
    return dict(p=np.r_[np.nan, 1000*np.exp(-z/8434.5)],
                valid=np.ones(length, bool), turn=np.zeros(length),
                X=np.zeros((length, 88)), t=np.arange(1, length+1)*.5)


class Arrival(unittest.TestCase):
    def test_boundary_and_gaps(self):
        z = np.r_[np.arange(18.), np.nan, np.arange(30.)]
        x, ok = arrival.features(observations(z))
        self.assertEqual(x.shape, (len(z), 49))
        self.assertFalse(ok[18])
        np.testing.assert_allclose(x[:, 7][[16, 19, 20, 35]], [16, 0, 1, 16])
        self.assertEqual(arrival.collect(np.array([1., 1.5]), np.array([-1, 1]),
                                         np.array([0., 1., 1.4, 2.1])).tolist(), [-2, -1, -1, -2])

    def test_real_weights_no_leakage(self):
        _, weights = endpoints.setup()
        z = np.r_[np.linspace(0., 3.8, 51), np.linspace(3.8, -4., 52)]
        obs = observations(z)
        ref = arrival.predict(obs, weights)
        for n in (4, 64, 102):
            short = observations(z[:n])
            partial = arrival.predict(short, weights)
            np.testing.assert_allclose(arrival.features(obs)[0][:n], arrival.features(short)[0])
            for key in ref:
                np.testing.assert_array_equal(ref[key][:n], partial[key])
        for result in arrival.predict(observations(np.full(45, np.nan)), weights).values():
            self.assertTrue((result == arrival.MISSING).all())

    def test_sustained_reading_only(self):
        for direction in (-1, 1):
            z = np.r_[np.zeros(30), np.linspace(0., direction*4., 36)]
            obs = observations(z)
            flat = np.zeros(len(z), int)
            out = evidence.combine(obs['p'], flat)
            self.assertEqual(out[-1], direction)
            self.assertFalse(out[:32].any())
            for n in range(1, len(z)):
                np.testing.assert_array_equal(out[:n], evidence.combine(obs['p'][:n+1], flat[:n]))
            decided = np.full(len(z), -direction)
            np.testing.assert_array_equal(evidence.combine(obs['p'], decided), decided)
            obs['p'][-10] = np.nan
            self.assertEqual(evidence.combine(obs['p'], flat)[-1], 0)
        spike = observations(np.r_[np.zeros(55), 5., np.zeros(28)])
        self.assertFalse(evidence.combine(spike['p'], np.zeros(84, int)).any())

    def test_confirmation_no_change_without_proposal(self):
        level = np.r_[1., np.full(8, 2.)]
        pending = np.r_[np.ones(7), 2., 2.]
        np.testing.assert_array_equal(coherence.hold(level, np.zeros(9)), pending)
        np.testing.assert_array_equal(coherence.hold(level, np.ones(9)), level)
        np.testing.assert_array_equal(coherence.hold(level, np.full(9, -2)), level)
        np.testing.assert_array_equal(coherence.hold(np.ones(9), np.ones(9)), np.ones(9))
        level[4] = np.nan
        np.testing.assert_array_equal(coherence.hold(level, np.zeros(9)),
                                      [1., 1., 1., 1., np.nan, 2., 2., 2., 2.])

    def test_counts(self):
        rows = np.array([[1, -2, -2], [1, 0, 1], [-1, -1, 0], [0, 0, 0]], int)
        cols = [0, 1]+[2]*(len(endpoints.METHODS)-1)
        r = endpoints.summary([rows[:, cols]])['learned']
        self.assertEqual([r[k] for k in ('n','correct','changes','detected','missing',
                                         'unavailable_changes','gain','loss')], [4,2,3,1,1,1,1,1])
