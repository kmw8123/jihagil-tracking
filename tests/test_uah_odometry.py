"""Synthetic streams only. No route file or reference location is used."""
import unittest

import numpy as np

from uah_trial.odometry import motion


def stream(n, *, yaw=0., offset=0j, batch=False, attitude=True, start=10.):
    """A flat phone rotating about gravity, sampled at 50 Hz."""
    rows = []
    for k in range(25*n+1):
        app = start+k/50
        angle = yaw*k/50
        mag = 20j*np.exp(-1j*angle)+offset
        rows.append(f'ACCE;{app:.3f};{k/50:.3f};0;0;9.81;3')
        # A tied callback still has two distinct hardware timestamps.
        receipt = app+.02 if batch and k%25 == 2 else app
        rows.append(f'GYRO;{receipt:.3f};{k/50:.3f};0;0;{yaw};3')
        rows.append(f'MAGN;{app:.3f};{k/50:.3f};{mag.real};{mag.imag};-40;3')
        if attitude:
            rows.append(f'AHRS;{app:.3f};{k/50:.3f};0;0;0;0;0;{np.sin(angle/2)};3')
    return ('\n'.join(rows)+'\n').encode(), start+.5*np.arange(1, n+1)


class OdometryTests(unittest.TestCase):
    def test_enu_and_interval(self):
        raw, t = stream(15, yaw=.2)
        old = np.full(len(t), .6+.0j)
        result = motion(raw, t, old)
        np.testing.assert_allclose(result['turn'], .1, atol=1e-12)
        expected = .6j*np.exp(.2j*(t-10.-.25))
        np.testing.assert_allclose(result['v'], expected, atol=.002)
        self.assertTrue((result['quality'] > .98).all())
        np.testing.assert_array_equal(old, .6)

    def test_rotating_bias_and_prefix(self):
        raw, t = stream(72, yaw=-.45, offset=35.-40j, attitude=False)
        old = np.full(len(t), .5j)
        result = motion(raw, t, old)
        # A true rotating field plus a fixed phone bias. Once several turns
        # have made the offset observable, heading should follow the field.
        expected = .5j*np.exp(-.45j*(t-10.-.25))
        np.testing.assert_allclose(result['v'][-20:], expected[-20:], atol=.015)
        cut = 31
        short, ticks = stream(cut, yaw=-.45, offset=35.-40j, attitude=False)
        prefix = motion(short, ticks, old[:cut])
        for name, values in result.items():
            np.testing.assert_allclose(values[:cut], prefix[name], rtol=0, atol=1e-12)
        self.assertTrue(np.all((result['quality'] >= 0.) & (result['quality'] <= 1.)))

    def test_batched_callbacks_affect_scale_but_not_turn(self):
        raw, t = stream(32, yaw=.1)
        paired, _ = stream(32, yaw=.1, batch=True)
        old = np.full(len(t), .5j)
        old[3] = 0.
        a = motion(raw, t, old)
        b = motion(paired, t, old)
        np.testing.assert_allclose(a['turn'], b['turn'])
        self.assertGreater(abs(b['v'][-1]), abs(a['v'][-1]))
        self.assertLessEqual(abs(b['v'][-1]), .59)
        self.assertEqual(b['v'][3], 0.)

    def test_missing_stream_is_not_an_orientation(self):
        result = motion(b'', np.array([2., 2.5]), np.array([.2j, .3]))
        np.testing.assert_array_equal(result['quality'], 0.)
        np.testing.assert_array_equal(result['v'], [.2j, .3])
        np.testing.assert_array_equal(result['turn'], 0.)
        self.assertFalse(len(motion(b'', np.array([]), np.array([]))['v']))

    def test_forbid_location_or_invalid_clock(self):
        with self.assertRaises(ValueError):
            motion(b'POSI;1;2;3;4;5;6\n', np.array([1.]), np.array([.1j]))
        with self.assertRaises(ValueError):
            motion(b'', np.array([1., 1.2]), np.array([0., 0.]))
        with self.assertRaises(ValueError):
            motion(b'', np.array([1.]), np.array([np.nan]))


if __name__ == '__main__':
    unittest.main()
