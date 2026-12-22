"""No maps or measured traces required. All coordinates are synthetic."""
from unittest import TestCase
import numpy as np

from . import Context, Link


def link(kind="stairs", target=-2, length=10., uid="s"):
    return Link(uid, uid, kind, 0, target,
                np.array([[0., 0., 0.], [length, 0., 4.*target]]), "synthetic", False)


class Cases(TestCase):
    def test_no_arithmetic_floor_and_release(self):
        e = link()
        back = Link("reverse", "s", "stairs", -2, 0, e.xyz[::-1], "synthetic", False)
        c = Context([e, back], 0)
        events = []
        xs = [*np.arange(0, 11, .5), *([10., 9.95, 10.1] * 6), 11., 12., 13.,
              *np.arange(12., -1., -.5)]
        for i, x in enumerate(xs):
            y = c.step(i * .5, x, 0.)
            if y.changed:
                events.append((y.level, y.direction))
        self.assertEqual(events, [(-2, "down"), (0, "up")])

    def test_middle_stop_does_not_select_destination(self):
        links = [link("elevator", level, 0., str(level)) for level in (-1, -2)]
        c = Context(links, 0)
        heights = [*np.linspace(0, -4, 9), *[-4.]*6, *np.linspace(-4, -8, 9), *[-8.]*6]
        for i, h in enumerate(heights):
            result = c.step(i*.5, max(0., (i-len(heights)+5)*.5), 0., relative_height_m=h)
            if i != len(heights)-1:
                self.assertFalse(result.changed)
                self.assertEqual(result.level, 0)
        self.assertTrue(result.changed)
        self.assertEqual(result.level, -2)

    def test_ambiguous_landings(self):
        c = Context([link(), link(target=-1, uid="b")], 0)
        states = [c.step(i*.5, i*.5, 0.) for i in range(23)]
        self.assertTrue(any(e.phase == "ambiguous" for e in states))
        self.assertTrue(all(e.level == 0 for e in states))

    def test_signal_gap_jump_low_quality_and_reversed_time(self):
        for event in ("gap", "jump", "quality", "missing"):
            c = Context([link()], 0)
            states = []
            for i in range(23):
                t = i*.5 + (4 if event == "gap" and i >= 10 else 0)
                x = i*.5
                if event == "jump" and i == 10:
                    x = 17.
                if event == "missing" and i == 10:
                    x = float("nan")
                states.append(c.step(t, x, 0., horizontal_sigma_m=5. if
                                     event == "quality" and i == 10 else .5))
            self.assertEqual(states[10].phase, "unknown")
            self.assertTrue(all(e.level == 0 for e in states))
            with self.assertRaises(ValueError):
                c.step(1., 0., 0.)

    def test_inconsistent_height(self):
        for sign in (-1., 1.):
            c = Context([link()], 0)
            for i in range(23):
                result = c.step(i*.5, i*.5, 0., relative_height_m=sign*min(8., i*.4))
            self.assertEqual(result.level, -2 if sign < 0 else 0)
