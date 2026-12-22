"""Synthetic tests of the barometer-independent fallback."""
import unittest
from unittest.mock import patch

import numpy as np

from perfloc_track import imu


def observations(n=100):
    return dict(t=.5*np.arange(1, n+1), X=np.zeros((n, 88)), turn=np.zeros(n),
                valid=np.ones(n, bool), p=np.full(n+1, 1010.))


def decode(net, yaw=None):
    rates = np.column_stack((np.maximum(-net, 0.), np.maximum(net, 0.)))
    return imu._direction(rates, np.zeros(len(net)) if yaw is None else yaw)


class Imu(unittest.TestCase):
    def test_both_directions_reversal_and_expiry(self):
        pace = np.full(16, .04)
        signed = np.r_[pace, -pace, np.zeros(38)]
        out = decode(signed)
        self.assertEqual(out[15], 1)
        self.assertEqual(out[31], -1)
        self.assertEqual(out[-1], 0)
        np.testing.assert_array_equal(decode(-signed), -out)

    def test_long_slow_ascent_and_turn_support(self):
        # A slow 32-second excursion is large enough only on the longest window.
        slow = np.full(64, .009)
        self.assertEqual(decode(slow)[47], 0)
        self.assertEqual(decode(slow)[-1], 1)
        borderline = np.full(32, .014)
        yaw = np.r_[np.zeros(30), 1., 1.]
        self.assertEqual(decode(borderline)[-1], 0)
        self.assertEqual(decode(borderline, yaw)[-1], 1)
        self.assertEqual(decode(borderline, -yaw)[-1], 1)
        self.assertTrue((decode(np.zeros(32), yaw) == 0).all())
        self.assertEqual(decode(np.r_[np.zeros(64), borderline],
                                np.r_[yaw, np.zeros(64)])[-1], 0)

    def test_pressure_and_future_blind_with_frozen_model(self):
        o = observations()
        rng = np.random.default_rng(21)
        o['X'][:, :86] = rng.normal(size=(100, 86))
        o['turn'] = rng.normal(0., .2, 100)
        o['valid'][34] = False
        expected = imu.predict(o)
        self.assertTrue(np.isin(expected, [-2, -1, 0, 1]).all())
        o['p'][:] = np.nan
        o['X'][:, 86:] = np.nan
        np.testing.assert_array_equal(imu.predict(o), expected)
        for n in (0, 1, 22, 34, 35, 58, 92):
            short = {k: v[:n] for k, v in o.items() if k != 'p'}
            np.testing.assert_array_equal(imu.predict(short), expected[:n])

    def test_outage_resets_both_model_and_integrals(self):
        o = observations(41)
        o['valid'][20] = False
        def rising(run):
            self.assertEqual(set(run), {'X', 'turn', 'valid'})
            self.assertEqual(run['X'].shape, (20, 86))
            return np.tile([0., .04], (20, 1))
        with patch.object(imu.model, 'rates', side_effect=rising) as rates:
            out = imu.predict(o)
            self.assertEqual(rates.call_count, 2)
        self.assertEqual(out[19], 1)
        self.assertEqual(out[20], -2)
        self.assertEqual(out[21], 0)
        np.testing.assert_array_equal(out[:20], out[21:])

    def test_empty_bad_or_absent_inputs(self):
        o = observations(3)
        o['valid'][0] = False
        o['X'][1, 0] = np.nan
        o['turn'][2] = np.nan
        np.testing.assert_array_equal(imu.predict(o), [-2, -2, -2])
        self.assertEqual(imu.predict(observations(0)).shape, (0,))
        with self.assertRaises(ValueError):
            imu.predict(dict(o, X=np.zeros((3, 85))))
        with self.assertRaises(ValueError):
            imu.predict(dict(o, t=np.arange(3)))


if __name__ == '__main__':
    unittest.main()
