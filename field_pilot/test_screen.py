"""Synthetic tests for the offline sustained-disagreement screen."""
import unittest

import numpy as np

from recorder.trajectory.io import S
from recorder.trajectory.windows import pressure_screen
from .screen import suspect_intervals


def make_trace(p_height, ar_height=None, *, period_ms=100, delay_s=0., duration_s=60):
    stamps = np.arange(0, duration_s * S + 1, period_ms * 1_000_000, dtype=np.int64)
    t = np.arange(0, duration_s * S + 1, S // 20, dtype=np.int64)
    pressure = 993. * np.exp(-p_height(stamps / S) / 8434.)
    data = {"baro": np.column_stack((stamps, stamps + delay_s * S, pressure))}
    xyz = np.zeros((len(t), 3))
    xyz[:, 0] = t / S  # a horizontal walk need not imply a correct vertical label
    if ar_height is not None:
        xyz[:, 2] = ar_height(t / S)
    return data, t, xyz, np.zeros_like(t)


class ScreenTests(unittest.TestCase):
    def test_slow_signed_changes_detected_when_short_screen_misses_them(self):
        for direction in (1, -1):
            for period in (100, 1050):
                with self.subTest(direction=direction, period=period):
                    d, t, pos, ids = make_trace(
                        lambda s: direction * .24 * np.clip(s - 15, 0, 25),
                        period_ms=period, delay_s=2.8)
                    x = np.arange(1, 57) * S
                    _, short, _ = pressure_screen(
                        {"t0_ns": x, "t1_ns": x + 2*S}, d, t, pos, ids)
                    self.assertFalse(short.any())
                    (a, b), = suspect_intervals(d, t, pos, ids)
                    self.assertTrue(7*S < a <= 18*S and 37*S <= b < 48*S)
                    self.assertIsInstance(a, int)
                    self.assertIsInstance(b, int)

    def test_different_horizons(self):
        for start, length, amplitude in [(14, 9, 4.), (5, 30, 2.8)]:
            with self.subTest(length=length):
                args = make_trace(lambda s: amplitude * np.clip((s-start)/length, 0, 1))
                self.assertTrue(suspect_intervals(*args))

    def test_aligned_by_measurement_not_arrival_with_different_origins(self):
        def movement(s):
            return 0.04 * np.clip(s-10, 0, 16)**2
        # A large delay would mimic disagreement during acceleration if paired
        # at delivery time. The two recorded heights agree up to a fixed offset.
        args = make_trace(movement, lambda s: 72. + movement(s), period_ms=1040, delay_s=4.)
        self.assertEqual(suspect_intervals(*args), [])

    def test_noise_impulse_step_and_very_slow_drift(self):
        for fn in (lambda s: 0.2 * np.sin(2*s),
                   lambda s: 7. * ((s >= 18) & (s <= 19.2)),
                   lambda s: 5. * (s >= 20),
                   lambda s: .025 * s):
            self.assertEqual(suspect_intervals(*make_trace(fn)), [])

    def test_tracking_cut_even_between_pressure_samples(self):
        d, t, pos, ids = make_trace(lambda s: .18 * s, duration_s=18, period_ms=1050)
        self.assertTrue(suspect_intervals(d, t, pos, ids))
        ids[t > 9*S] = 1
        self.assertEqual(suspect_intervals(d, t, pos, ids), [])

    def test_no_crossing_pressure_gap_or_invalid_ar(self):
        d, t, pos, ids = make_trace(lambda s: .25*s)
        d["baro"] = d["baro"][(d["baro"][:, 0] < 18*S) | (d["baro"][:, 0] > 26*S)]
        ids[(t >= 41*S) & (t <= 43*S)] = -1
        ids[t > 43*S] = 1
        pos[ids < 0] = np.nan
        a, b, c = suspect_intervals(d, t, pos, ids)
        self.assertLess(a[1], 18*S)
        self.assertGreater(b[0], 26*S)
        self.assertLess(b[1], 41*S)
        self.assertGreater(c[0], 43*S)

    def test_missing_or_short_data(self):
        d, t, pos, ids = make_trace(lambda s: .9*s, duration_s=7)
        self.assertEqual(suspect_intervals(d, t, pos, ids), [])
        self.assertEqual(suspect_intervals({}, t, pos, ids), [])
        self.assertEqual(suspect_intervals(d, t[:0], pos[:0], ids[:0]), [])
        self.assertEqual(suspect_intervals(d, t, pos, ids-1), [])


if __name__ == "__main__":
    unittest.main()
