"""Synthetic-only regression tests. Run python -m unittest field_pilot.test_baseline."""
import unittest

import numpy as np

from .baseline import S, _arrival, _pressure, replay


def fake():
    t = np.arange(0, 8 * S, S // 100)
    angle = 2 * np.pi * 1.8 * t / S
    acc = np.c_[t, t + 7_000_000, .2 * np.cos(angle), np.sin(angle),
                9.80665 + 2 * np.sin(angle)]
    gyro = np.c_[t, t + 8_000_000, np.cos(angle), .1 * np.sin(angle), 0 * angle]
    baro_t = np.arange(5) * S
    baro = np.c_[baro_t, baro_t + 2_700_000_000, 1010. + np.arange(5) * .1]
    return dict(acc=acc, gyro=gyro, baro=baro)


class ReplayTest(unittest.TestCase):
    def test_no_late_input_or_label_leakage(self):
        data = fake()
        prefix = {k: a[a[:, 1] <= 4*S] for k, a in data.items()}
        before = replay(prefix, 4*S, "ios")
        # An unreadable pose or location object must never be converted.
        complete = replay(dict(data, pose=object(), location=object()), 8*S, "ios")
        for key, value in before.items():
            np.testing.assert_allclose(value, complete[key][:9], atol=3e-6, rtol=0)
        np.testing.assert_array_equal(complete["t_s"], np.arange(17) * .5)
        self.assertTrue(complete["valid"].all())
        for arm in ("", "gait_"):
            length = complete[arm + "distance_m"]
            self.assertEqual(length[0], 0.)
            self.assertGreater(length[-1], 1.)
            np.testing.assert_allclose(np.diff(length), .5 * complete[arm + "speed_mps"][1:])

    def test_pressure_clock(self):
        t = np.arange(17) * (S // 2)
        baro = fake()["baro"]
        ok = np.isfinite(_pressure(baro, t, "ios"))
        self.assertFalse(ok[:6].any())
        self.assertTrue(ok[6:].all())
        self.assertFalse(np.isfinite(_pressure(baro, t, "android")).any())

    def test_missing_imu_and_backwards_callback(self):
        data = fake()
        data["gyro"] = data["gyro"][:0]
        out = replay(data, 8*S, "android")
        self.assertFalse(out["valid"][1:].any())
        self.assertEqual(out["gait_distance_m"][-1], 0.)
        rows = np.array([[1, 9, 1, 0, 0], [2, 6, 2, 0, 0], [3, 8, 3, 0, 0]])
        np.testing.assert_array_equal(_arrival(rows, S)[:, 1], [2, 3])


if __name__ == "__main__":
    unittest.main()
