import unittest
import numpy as np
from perfloc_track.lift import detect
from perfloc_track import coast
from perfloc_track.lift_replay import grade


class PairedAcceleration(unittest.TestCase):
    def test_pairs_only_and_prefix(self):
        t = np.arange(0, 14.01, .01)
        a = ((t > 3.) & (t <= 4.)).astype(float)
        b = ((t > 8.) & (t <= 9.)).astype(float)
        zero = np.zeros_like(t)
        gyro = np.c_[t, zero, zero, zero]
        for sign in (-1, 1):
            acc = np.c_[t, zero, 9.1+sign*.7*(a-b), zero]
            events = detect(acc, gyro)
            self.assertEqual(events.shape, (1, 2))
            self.assertEqual(events[0, 1], sign)
            self.assertGreater(events[0, 0], 9.)
            for end in (450, 833, 910, 1010, 1100):
                np.testing.assert_array_equal(detect(acc[:end], gyro[:end]),
                                              events[events[:, 0] <= t[end-1]])
            self.assertFalse(len(detect(acc, np.c_[t, zero, zero, a+b])))
        self.assertFalse(len(detect(np.c_[t, zero, 9.1+.7*a, zero], gyro)))
        self.assertFalse(len(detect(np.c_[t, zero, 9.1+.7*(a+b), zero], gyro)))

    def test_no_pair_after_dropout_or_no_samples(self):
        empty = np.empty((0, 4))
        self.assertEqual(detect(empty, empty).shape, (0, 2))
        t = np.arange(0, 20., .02)
        t = t[(t < 6.) | (t > 9.)]
        h = 9.8 + .7*(t//1 == 3) - .7*(t//1 == 11)
        acc = np.c_[t, h, t*0, t*0]
        self.assertFalse(len(detect(acc, empty)))
        with self.assertRaises(ValueError):
            detect(acc[::-1], empty)

    def test_clip_at_departure_without_lead_in(self):
        t = np.arange(0, 8.01, .01)
        empty = np.empty((0, 4))
        for sign in (1, -1):
            h = 9.4 + sign*(.6*(t <= 1.)-.55*((t > 5.) & (t <= 6.)))
            acc = np.c_[t, h, t*0, t*0]
            self.assertFalse(len(detect(acc, empty)))
            events = coast.detect(acc, empty)
            self.assertEqual(events.tolist(), [[6., float(sign)]])
            for n in (100, 300, 400, 599, 601, 730):
                np.testing.assert_array_equal(coast.detect(acc[:n], empty),
                                              events[events[:, 0] <= t[n-1]])
            gap = acc[(t < 2.) | (t > 4.)]
            self.assertFalse(len(coast.detect(gap, empty)))
            busy = np.c_[t, t*0, t*0, t*0+2.]
            self.assertFalse(len(coast.detect(acc, busy)))
        self.assertEqual(coast.detect(empty, empty).shape, (0, 2))

    def test_no_best_of_multiple(self):
        y = np.array([[0.,0.,0.,0.], [12.,0.,0.,3.], [24.,0.,0.,0.]])
        events = np.array([[8., 1.], [12., 1.], [20., 1.]])
        self.assertEqual(grade(events, y, True), dict(rides=2, correct=0, wrong=1,
                         duplicate=1, missing=0, onsets=3, outside=0))
        self.assertEqual(grade(events, y, False), dict(onsets=3, outside=3))
