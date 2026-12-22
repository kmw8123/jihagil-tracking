"""In-memory magnetic sensor fixtures. No route file or scoring input."""
import unittest

import numpy as np

from field16.magnetic import NAMES, channels


def stream(n=12, speed=0., bias=0j, jump=0., gyro=True, tilt=False):
    rows = []
    for i in range(n*25+1):
        t = i/50.
        z = -40.+(jump if t > 3. else 0.)
        field = 20j*np.exp(-1j*speed*t)+bias
        mx, my = field.real, field.imag
        if tilt:
            rows.append(f'ACCE;{t};{t};9.81;0;0;3')
            rows.append(f'MAGN;{t};{t};{z};{my};{-mx};3')
        else:
            rows.append(f'ACCE;{t};{t};0;0;9.81;3')
            rows.append(f'MAGN;{t};{t};{mx};{my};{z};3')
            rows.append(f'AHRS;{t};{t};0;0;0;0;0;{np.sin(speed*t/2)};3')
        if gyro:
            rows.append(f'GYRO;{t};{t};0;0;{speed};3')
    return ('\n'.join(rows)+'\n').encode(), .5*np.arange(1, n+1)


class MagneticTests(unittest.TestCase):
    def test_units_orientation_and_stationarity(self):
        x = channels(*stream())
        self.assertEqual(x.shape, (12, len(NAMES)))
        np.testing.assert_allclose(x[:, 0], -40.)
        np.testing.assert_allclose(x[:, 1], 20.)
        np.testing.assert_allclose(x[:, 2], np.hypot(40., 20.))
        np.testing.assert_allclose(x[:, 3:], 0., atol=1.e-10)
        np.testing.assert_allclose(channels(*stream(tilt=True, gyro=False)), x)

    def test_rotating_field_and_bias(self):
        spin = channels(*stream(100, speed=1.))
        biased = channels(*stream(100, speed=1., bias=30.-20j))
        np.testing.assert_allclose(spin[:, 1], 20., atol=.10)
        np.testing.assert_allclose(spin[:, 5], 0., atol=.08)
        np.testing.assert_allclose(biased[-12:, 1], 20., atol=1.)
        self.assertLess(biased[-1, 5], 1.)

    def test_prefix_unchanged_by_later_anomaly(self):
        before = channels(*stream(6, speed=.2))
        full = channels(*stream(30, speed=.2, jump=12.))
        np.testing.assert_array_equal(before, full[:6])
        self.assertGreater(full[6, 3], 7.)
        self.assertGreater(full[7, 5], 5.)
        self.assertAlmostEqual(full[-1, 3], 0.)

    def test_stale_or_absent_data_and_clock(self):
        b, _ = stream(4)
        x = channels(b, np.arange(1, 10)*.5)
        self.assertTrue(np.isfinite(x[:4]).all())
        self.assertTrue(np.isnan(x[4:]).all())
        self.assertTrue(np.isnan(channels(b'', [.5])).all())
        self.assertEqual(channels(b'', []).shape, (0, 6))
        with self.assertRaises(ValueError):
            channels(b'POSI;0;0;0;0;0;0\n', [.5])
        with self.assertRaises(ValueError):
            channels(b'', [.5, .7])


if __name__ == '__main__':
    unittest.main()
