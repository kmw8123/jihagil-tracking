"""In-memory checks for camera-free heading and disjoint mounting calibration."""
import unittest
import numpy as np

from axis_walk import bearing


def stream(n=8, spin=0., bias=0j, tilt=False, gyro=True, north=20j, acc=True, mag=True):
    rows = []
    for sample in range(25*n+1):
        t = sample/50.
        m = north*np.exp(-1j*spin*t)+bias
        x, y = m.real, m.imag
        if acc:
            a = '9.81;0;0' if tilt else '0;0;9.81'
            rows.append(f'ACCE;{t};{t};{a};3')
        if mag:
            field = f'-41;{y};{-x}' if tilt else f'{x};{y};-41'
            rows.append(f'MAGN;{t};{t};{field};3')
        if gyro:
            g = f'{spin};0;0' if tilt else f'0;0;{spin}'
            rows.append(f'GYRO;{t};{t};{g};3')
    return ('\n'.join(rows)+'\n').encode(), .5*np.arange(1, n+1)


class HeadingTests(unittest.TestCase):
    def test_east_north_and_roll(self):
        for tilt in (False, True):
            for field, expected in ((20j, 1j), (-20j, -1j), (-20., 1.), (20., -1.)):
                hd, q = bearing.extract(*stream(tilt=tilt, north=field))
                np.testing.assert_allclose(hd, expected, atol=1.e-10)
                # The synthetic stream starts at zero. The interval
                # from -.25 to +.25 therefore lacks half of its gyro.
                self.assertAlmostEqual(q[0], .5)
                self.assertTrue(np.all(q[1:] > .9))

    def test_signed_rotation_and_bias_recovery(self):
        for spin in [-1., 1.]:
            data, t = stream(100, spin, 30.-20j)
            hd, q = bearing.extract(data, t)
            expected = 1j*np.exp(1j*spin*(t-.24))
            self.assertLess(np.max(abs(np.angle(hd[-10:]/expected[-10:]))), .06)
            np.testing.assert_allclose(abs(hd), 1.)
            self.assertTrue(np.all(q > 0.))

    def test_no_future(self):
        for x, y in zip(bearing.extract(*stream(7, .6, 35.-21j)),
                        bearing.extract(*stream(50, .6, 35.-21j)), strict=True):
            np.testing.assert_array_equal(x, y[:7])

    def test_missing_channels(self):
        for kw in [dict(acc=False), dict(mag=False), dict(north=0.)]:
            hd, q = bearing.extract(*stream(**kw))
            self.assertFalse(np.any(hd))
            self.assertFalse(np.any(q))
        hd, q = bearing.extract(*stream(gyro=False))
        np.testing.assert_allclose(hd, 1j)
        np.testing.assert_allclose(q, .5)
        x, _ = stream(3)
        hd, q = bearing.extract(x, np.arange(1, 12)*.5)
        self.assertFalse(np.any(hd[4:]))
        self.assertFalse(np.any(q[4:]))
        self.assertEqual(len(bearing.extract(b'', [])[0]), 0)

    def test_defensive_checks(self):
        with self.assertRaises(ValueError):
            bearing.extract(b'POSI;0;0;0;0;0;0\n', [.5])
        for bad in ([0., .3], [np.nan], [[1.]]):
            with self.assertRaises(ValueError):
                bearing.extract(b'', bad)
        for hd, q in ((0j, 1.), (1j, 0.), (2j, 1.), (1j, -1.), (1j, 1.1), (1j, np.nan)):
            with self.assertRaises(ValueError):
                bearing.check(np.array([hd]), np.array([q]), 1)

    def test_disjoint_routes(self):
        examples = {i: (np.full(8, 1.3 if i[0] == 2 else .2), None)
                    for i in bearing.sv.ALL}
        fold = bearing.fit(examples, 2)
        self.assertEqual(fold['routes'], [1, 4])
        self.assertEqual(fold['chords'], 32)
        self.assertAlmostEqual(fold['radians'], .2)
        for i in bearing.cache.REG:
            with self.assertRaises(ValueError):
                bearing.training(i, None)

    def test_circular_location(self):
        offsets = np.deg2rad([179., -179.]*8)
        self.assertAlmostEqual(abs(bearing.phase(offsets)), np.pi)
        for x in ([1.], [0., np.pi]*8, [np.nan]*20):
            with self.assertRaises(ValueError):
                bearing.phase(x)


if __name__ == '__main__':
    unittest.main()
