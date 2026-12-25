"""Synthetic temporal, label, leakage and published-aggregate checks."""
from hashlib import sha256
import json
from types import SimpleNamespace
import unittest

import numpy as np

from graph_walker.pace import prepare
from .audit import HERE, windows
from .wu import DT, _batch, _features, _labels, batches


def synthetic(duration=8, speed=.43):
    t = np.arange(0, duration + .001, .005)
    return np.column_stack([t, np.sin(t), np.cos(3*t), 9.81 + np.sin(12*t),
                            np.cos(t), np.sin(11*t), np.cos(4*t), t*speed, np.zeros_like(t)])


class LocalSpeed(unittest.TestCase):
    def test_same_24_columns_as_reference(self):
        a = synthetic()
        t, x, ok = _features(a)
        # Synthetic gravity and pose exist only for the reference function in this test.
        sensor = {"TotalAcceleration": a[:, :4], "Gyroscope": a[:, [0, 4, 5, 6]],
                  "Gravity": np.column_stack((a[:, 0], np.tile([0., 0., 9.81], (len(a), 1)))),
                  "Orientation": np.column_stack((a[:, 0], np.zeros(len(a))))}
        original = prepare(SimpleNamespace(sensors=sensor, heading=0., origin=np.zeros(2)))
        np.testing.assert_array_equal(t, original[0])
        np.testing.assert_allclose(x, original[1], rtol=0, atol=1e-10)
        np.testing.assert_array_equal(ok, original[3])

    def test_past_features_do_not_depend_on_future_or_labels(self):
        a = synthetic()
        full = _batch(a, "hand", "normal", 1)
        a[a[:, 0] > 4, 1:7] *= -15
        a[:, 7:9] = 0.
        altered = _batch(a, "pocket", "fast", 5)
        np.testing.assert_array_equal(full.x[:16], altered.x[:16])
        np.testing.assert_array_equal(full.imu_ok, altered.imu_ok)
        np.testing.assert_allclose(full.y, .43)
        np.testing.assert_allclose(altered.y, 0)
        self.assertAlmostEqual(altered.weight.sum(), .2)
        self.assertEqual(set(vars(full)), {"t","x","ok","imu_ok","weight","y","carry","pace"})

    def test_stale_optical_and_jump_do_not_change_sensor_clock(self):
        a = synthetic()
        a[(a[:, 0] >= .95) & (a[:, 0] <= 1.05), 7] = np.nan
        a[a[:, 0] >= 2., 7] += .3
        b = _batch(a, "hand", "slow", 1)
        np.testing.assert_array_equal(b.t, np.arange(1,33) * DT)
        np.testing.assert_array_equal(np.flatnonzero(~b.ok), [3,4,7])
        self.assertTrue(b.imu_ok.all())
        self.assertTrue(np.isnan(b.y[~b.ok]).all())
        self.assertTrue((b.weight[~b.ok] == 0.).all())
        self.assertAlmostEqual(b.weight.sum(), 1)

    def test_nonoverlapping_windows_never_cross_gaps(self):
        a = synthetic(duration=65)
        a[a[:, 0] >= 1.01, 7] += 1
        b = _batch(a, "hand", "slow", 1)
        _, delta, *_ = _labels(a[:, 0], a[:, 7:9], b.t)
        for width, n in ((5, 13), (10, 6), (30, 2)):
            count, speed, straight = windows(b, delta, width)
            self.assertEqual(count, n)
            self.assertEqual(len(speed), n - 1)
            np.testing.assert_allclose(speed, .43)
            self.assertTrue(straight.all())

    def test_prior_test_forbidden(self):
        for name in ("test", "all", "holdout", None):
            with self.assertRaises(ValueError):
                next(batches(name))

    def test_aggregate(self):
        doc = json.loads((HERE / "results.json").read_text("utf8"))
        self.assertEqual(doc["selectedSplits"], ["train", "val"])
        for name, value in doc["source"].items():
            self.assertEqual(sha256((HERE / name).read_text("utf8").encode()).hexdigest(), value)
        for key, people, sessions, slow, ticks, valid in (
                ("train",8,73,19,33396,33396), ("val",2,26,8,8404,8403)):
            groups = doc[key]["groups"]
            self.assertEqual(groups["slow"]["sessions"], slow)
            overall = groups["all"]
            self.assertEqual([overall[k] for k in ("people","sessions","ticks","good")],
                             [people,sessions,ticks,valid])
            for field in ("sessions", "ticks", "good"):
                self.assertEqual(overall[field], sum(groups[k][field] for k in ("slow", "normal", "fast")))
            self.assertEqual(doc["duplicateFullSessions"], 0)
            self.assertEqual(doc["duplicateAligned800RowBlocks"], 0)
