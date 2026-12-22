"""Additional synthetic elevator cases, no device data or station coordinates."""
from unittest import TestCase

import numpy as np

from .links import Link
from .new_lift import LiftContext


def lift(level, rise):
    return Link(str(level), str(level), "elevator", 0, level, np.array([[0., 0., 0.],
                [0., 0., rise]]), "synthetic", False)


def follow(links, h, walk, bias=(-1., 0.), gap=None):
    tracker = LiftContext(links, 0)
    points = [np.zeros(2)]*len(h) + [np.asarray(p) for p in walk]
    heights = list(h) + [h[-1]]*len(walk)
    events = []
    for i, (p, z) in enumerate(zip(points, heights, strict=True)):
        t = i*.5 + (3. if gap is not None and i >= gap else 0.)
        state = tracker.step(t, *(p + bias), relative_height_m=z)
        if state.changed:
            events.append((state.level, state.direction, i))
    return events


class Tests(TestCase):
    def test_two_directions_with_intermediate_stop(self):
        for sign, label in ((1, "up"), (-1, "down")):
            links = [lift(sign, sign*5.), lift(3*sign, sign*11.)]
            # The same shaft serves levels with nonconsecutive numbers.
            for gain in (.85, 1.15):
                h = sign*gain*np.r_[np.linspace(0., 5., 10), [5.]*10,
                                     np.linspace(5., 11., 13), [11.]*7]
                for axis in ((1., 0.), (0., 1.), (-.6, .8)):
                    walk = [d*np.asarray(axis) for d in np.arange(.4, 4.5, .4)]
                    events = follow(links, h, walk)
                    self.assertEqual(len(events), 1)
                    self.assertEqual(events[0][:2], (3*sign, label))
                    self.assertGreaterEqual(events[0][2], len(h))

    def test_stop_and_return_without_exiting(self):
        heights = np.r_[np.linspace(0., 5., 10), [5.]*10, np.linspace(5., 0., 13), [0.]*8]
        self.assertFalse(follow([lift(1, 5.)], heights, [(x*.5, 0.) for x in range(9)]))

    def test_missing_height_and_unknown_target(self):
        for h in ([None]*15, np.r_[np.linspace(0., 8., 12), [8.]*5]):
            events = follow([lift(1, 5.), lift(3, 11.)], h,
                            [(0., x*.4) for x in range(1, 7)])
            self.assertFalse(events)

    def test_single_jump_or_short_motion(self):
        h = np.r_[np.linspace(0, -7, 15), [-7.]*7]
        for walk in ([(2., 0.)]*8, [(.45, 0.), (.85, 0.), (.4, 0.)]*5):
            self.assertFalse(follow([lift(-1, -7.)], h, walk))

    def test_gap_before_exit(self):
        h = np.r_[np.linspace(0, 5, 13), [5.]*7]
        self.assertFalse(follow([lift(1, 5.)], h, [(0., y*.4) for y in range(6)], gap=len(h)))

    def test_indistinguishable_floors(self):
        h = np.r_[np.linspace(0., 5., 15), [5.]*8]
        self.assertFalse(follow([lift(1, 4.8), lift(2, 5.2)], h, [(0., y*.4) for y in range(6)]))
