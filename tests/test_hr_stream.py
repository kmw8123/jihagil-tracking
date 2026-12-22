"""No-data parity checks of the history_rank live state machine."""
import unittest

import numpy as np

from history_rank import estimator, stream


class Toy:
    """Piecewise-constant regressor using distances, radio mode and tick phase."""
    def predict(self, x):
        assert x.dtype == np.float32
        return np.where((x[:, 0] > 2.) & (x[:, 0] < 13.),
                        .15+.1*x[:, -1]+.04*x[:, -2], -.04)


def sample(n=119, gaps=False):
    rng = np.random.default_rng(59)
    t = np.arange(n)
    v = (.51+.07*np.cos(t*.07))*np.exp(.125j*t)
    path = v.cumsum()
    raw = path + .12j*t
    shown = path + 1.7*np.sin(t*.3)+.2j*np.cos(t*.7)
    floor = np.where(t < 31, 0., np.where(t < 84, 1., -1.))
    s = np.c_[raw.real, raw.imag, floor]
    view = np.c_[shown.real, shown.imag, floor]
    z = path[::2, None]+np.array([5.33, 2.2j, 1., -2.1, 14., 0., 4., 3.])
    score = rng.random(z.shape).astype(np.float32)
    score[3::6] = 0.
    score[6::11, :3] = np.nan
    z[7::10, 2:4] = np.nan
    if gaps:
        view[:3] = np.nan
        s[8, :2] = np.nan
        s[35:39, 2] = 0.
        view[44:48] = np.nan
        view[50, 2] = np.nan
        v[16] = v[65] = np.nan
        view[67:, 0] += 12.
        view[100:108] = np.nan
    return s, view, v, z, score


def compare(data, mode, model, tracker=None):
    s, view, v, z, score = data
    targets, gains = estimator.rank(model, *data, mode != 'phone')
    control, count = estimator.adjust(s, view, v, targets, gains,
                                      .22 if mode == 'research' else .12)
    tracker = tracker or stream.Tracker(model, mode)
    out, selected, values = [], [], []
    for i in range(len(v)):
        incoming = (z[i//2], score[i//2]) if i % 2 == 0 else None
        out.append(tracker.update(s[i], view[i], v[i], incoming))
        selected.append(tracker.target)
        values.append(tracker.gain)
        assert len(tracker.history) <= 26 and len(tracker.grid) <= 13
        assert len(tracker.history) % 2 == (i+1) % 2
    np.testing.assert_allclose(selected, targets, rtol=0., atol=1.e-10, equal_nan=True)
    np.testing.assert_array_equal(values, gains)
    np.testing.assert_allclose(out, control, rtol=0., atol=1.e-10, equal_nan=True)
    assert count == tracker.active
    return tracker


class Stream(unittest.TestCase):
    def test_all_primary_policies_after_repeated_window_evictions(self):
        for mode in ('research', 'phone', 'external'):
            for gaps in (False, True):
                with self.subTest(mode=mode, gaps=gaps):
                    tracker = compare(sample(gaps=gaps), mode, Toy())
                    self.assertGreater(tracker.active, 0)

    def test_threshold_and_confirmation(self):
        class Fixed:
            def predict(self, x):
                return np.full(len(x), .15)
        for mode in ('research', 'phone', 'external'):
            tracker = stream.Tracker(Fixed(), mode)
            out = [tracker.update([6., 0., 0.], [0., 0., 0.], 0j) for _ in range(4)]
            x = np.array(out)[:, 0]
            np.testing.assert_allclose(x, [0., 0., 0., 0.] if mode == 'research'
                                       else [0., 0., .85, 1.7])
            self.assertEqual(tracker.active, 0 if mode == 'research' else 2)

    def test_masking_partial_grids_and_defensive_copy(self):
        a = stream.Tracker(Toy(), 'external')
        b = stream.Tracker(Toy(), 'external')
        for k in range(35):
            point = np.array([k*.2, 1., 2.])
            z = np.ma.array([k*.2+5., -15., 22.], mask=[0, 0, 1])
            q = np.ma.array([.7, .95, .99], mask=[0, 1, 0])
            use = k % 4 == 0
            padded = (np.r_[z[0], np.zeros(7)], np.r_[.7, np.zeros(7)]) if use else None
            left = a.update(point, point, .2, (z, q) if use else None)
            right = b.update(point, point, .2, padded)
            point[:] = z[:] = q[:] = 900.
            np.testing.assert_array_equal(left, right)
            left[:] = 200.
        self.assertGreater(a.active, 0)

    def test_bad_input_does_not_advance_clock_and_reset_restarts(self):
        model = Toy()
        with self.assertRaises(ValueError):
            stream.Tracker(model, 'unknown')
        tracker = stream.Tracker(model, 'phone')
        row = [0., 0., 0.]
        for invalid in (([1., 2.], [.5]), ([0.]*9, [1.]*9)):
            with self.assertRaises(ValueError):
                tracker.update(row, row, 0., invalid)
            self.assertEqual(tracker.tick, -1)
        tracker.update(row, row, 0.)
        with self.assertRaises(ValueError):
            tracker.update(row, row, 0., ([1.], [.9]))
        self.assertEqual(tracker.tick, 0)
        for i in range(36):
            tracker.update([9., 0., 0.], row, 0.)
        self.assertGreater(tracker.active, 0)
        tracker.reset()
        compare(sample(33), 'phone', model, tracker)

    def test_correction_clears_at_floor_boundary_but_keeps_rate_cap(self):
        tracker = stream.Tracker(Toy(), 'phone')
        out = []
        for k in range(10):
            floor = float(k >= 6)
            out.append(tracker.update([7. if k < 6 else 0., 0., floor], [0., 0., floor], 0.))
        np.testing.assert_allclose(np.array(out)[5:, 0], [3.4, 1.9, .4, 0., 0.], atol=1.e-10)
        self.assertEqual(tracker.active, 4)


if __name__ == '__main__':
    unittest.main()
