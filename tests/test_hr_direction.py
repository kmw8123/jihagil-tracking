import unittest
import numpy as np
from history_rank.direction import Screen, render


class Direction(unittest.TestCase):
    def test_inertial_turn_passes_through(self):
        x = np.array([0., .6, 1.2, .5, .1, .5])
        a = np.c_[x, x*0, x*0]
        np.testing.assert_allclose(render(a, np.diff(x, prepend=0.)), a)

    def test_reversal_suppressed_only_with_history(self):
        s = Screen()
        for x in (0., .6, 1.2):
            self.assertAlmostEqual(s.update([x, 0., 1.], .6)[0], x)
        self.assertAlmostEqual(s.update([.2, 0., 1.], .5)[0], .9)
        self.assertAlmostEqual(s.update([1.2, 0., 0.], -.4)[0], 1.2)
        self.assertTrue(np.isnan(s.update([np.nan]*3, 0.)).all())
        self.assertAlmostEqual(s.update([.4, 0., 0.], 0.)[0], .4)

    def test_stream_prefix_speed_and_floor(self):
        rng = np.random.default_rng(997)
        z = np.cumsum(1.48*np.exp(1j*rng.normal(0, 2, size=128)))
        x = np.c_[z.real, z.imag, np.arange(len(z))//23]
        v = np.full(len(z), .2j)
        result = render(x, v)
        for n in (1, 9, 37, 100):
            np.testing.assert_array_equal(result[:n], render(x[:n], v[:n]))
        np.testing.assert_array_equal(x[:, 2], result[:, 2])
        self.assertLessEqual(np.linalg.norm(np.diff(result[:, :2], axis=0), axis=1).max(), 1.50001)
        self.assertLessEqual(np.linalg.norm(result[:, :2]-x[:, :2], axis=1).max(), 1.20001)


if __name__ == '__main__':
    unittest.main()
