"""Synthetic geometry checks for the UAH estimator, without recorded fixes."""
import unittest
import numpy as np
from map_motion import surface, filter as model, motion


def flat():
    return surface.Surface(np.exp(-.7j), np.zeros((4, surface.SIDE, surface.SIDE), 'f'),
                           -3.+2j, np.array([-10j, 10j]))


def tick(level=0, turn=0., step=.5, rise=0.):
    return (level, step, step, turn, rise, np.zeros(3), np.zeros(3, complex), np.zeros(3),
            np.zeros(12, complex), np.zeros(12))


COEF = np.array([1., 0., 0., 0., 0.])


class MotionTest(unittest.TestCase):
    def test_projection(self):
        m = flat()
        z = np.array([-11-4j, 3+2j, 15j])
        np.testing.assert_allclose(m.metric(m.pixel(z)), z, atol=1e-12)
        self.assertAlmostEqual(m.pixel(m.centre+1./m.angle).real, surface.HALF+1)
        self.assertAlmostEqual(m.pixel(m.centre+1j/m.angle).imag, surface.HALF-1)

    def test_angle_correction_respects_a_turn(self):
        state = motion.Motion(1., COEF)
        for k in range(60):
            a,b = state.tick(.5, .5, 0., 0.)
        self.assertAlmostEqual(a, .5)
        self.assertAlmostEqual(b, .5)
        state.tick(0., 0., np.pi/2, 0.)
        a,b = state.tick(.55, .55j, 0., 0.)
        self.assertGreater(a.imag, .35)
        self.assertAlmostEqual(a, b)

    def test_ridge(self):
        x = np.tile([.84, 0., 0., 0., 0.], (60, 1))
        coef = motion.fit(x)
        self.assertTrue(1.1 < coef[0] < 1./.84)
        with self.assertRaises(ValueError):
            motion.fit(x[:2])

    def test_no_turn_motion(self):
        plane = model.Plane(flat(), 0j, COEF, 'prior')
        for _ in range(36):
            pos, w, step = plane.tick(*tick())
            self.assertAlmostEqual(plane.p.sum(), 1., places=5)
        self.assertLess(abs(pos[0]-18.), 1.3)
        self.assertTrue((np.diff(w) <= 0.).all())

    def test_multimodal(self):
        a = model.shape()
        model.paint(a, 20+35j, 1., 1.)
        model.paint(a, 35+80j, 1., 2.)
        z,c = model.peaks(a/a.sum())
        self.assertLess(abs(z[0]-(35+80j)), .1)
        self.assertLess(abs(z[1]-(20+35j)), .1)
        self.assertGreater(c[0], c[1])

    def test_vertical_landing(self):
        plane = model.Plane(flat(), 0j, COEF)
        plane.tick(*tick())
        plane.p.fill(1./plane.p.size)
        plane.tick(*tick(1, rise=1.))
        self.assertEqual(plane.f, 1)
        self.assertGreater((plane.p*plane.anchor).sum(), plane.anchor.mean()*4)
        self.assertAlmostEqual(plane.p.sum(), 1., places=5)

    def test_ink_is_soft(self):
        m = flat()
        m.walls[1].fill(1.)
        plane = model.Plane(m, 0j, COEF)
        plane.tick(*tick(1))
        self.assertAlmostEqual(plane.p.sum(), 1., places=5)

    def test_speed(self):
        state = model.Display()
        self.assertEqual(state.tick(0j, 0j, 1), (0., 0., 1))
        self.assertLessEqual(abs(complex(*state.tick(100j, 3j, 2)[:2])), 1.5)

    def test_invalid(self):
        for bad in [tick(5), tick(.5), tick(turn=np.inf), tick(rise=-.1)]:
            with self.assertRaises(ValueError):
                model.Plane(flat(), 0j, COEF).tick(*bad)
        with self.assertRaises(ValueError):
            model.Plane(flat(), -600+400j, COEF)


if __name__ == '__main__':
    unittest.main()
