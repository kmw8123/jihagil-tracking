"""Regression checks. Never opens the held-out reference data."""
import hashlib
import json
import unittest

import numpy as np

from motion import OUTPUT, STATIONS, SUMMARY, WEIGHTS, features, predict, read


class Checks(unittest.TestCase):
    def test_disjoint_sites_and_sessions(self):
        self.assertEqual(len(set(place for place, _ in STATIONS.values())), 3)
        sessions = [s for _, names in STATIONS.values() for s in names]
        self.assertEqual(len(sessions), len(set(sessions)))

    def test_model_integrity_and_shapes(self):
        report = read(SUMMARY)
        model = read(WEIGHTS)
        # The benchmark snapshot was saved on Windows. Git can normalize text EOL.
        payload = WEIGHTS.read_bytes().replace(b"\r\n", b"\n")
        allowed = {hashlib.sha256(b).hexdigest()
                   for b in (payload, payload.replace(b"\n", b"\r\n"))}
        self.assertIn(report["weights_sha256"], allowed)
        self.assertEqual(report["selected"], model["type"])
        self.assertEqual(report["selected"], min(report["val"],
                         key=lambda k: report["val"][k]["predicted"]["MAE_m"]))
        self.assertEqual(report["station_splits"], json.loads(json.dumps(STATIONS)))
        # No reference data or orientation needed at inference.
        signal = np.tile([0., 0., 0., 0., -9.80665, 0.], (300, 1))
        x = np.vstack([features(signal[:100]), features(signal)])
        self.assertEqual(x.shape, (2, 76))
        y = predict(x, model)
        self.assertTrue(np.all(np.isfinite(y) & (y >= 0)))

    @unittest.skipUnless((OUTPUT / "coverage.json").exists(), "private cache unavailable")
    def test_features_from_causal_prefix(self):
        name = STATIONS["val"][1][0]
        with np.load(OUTPUT / "val" / (name + ".imu.npz"), allow_pickle=False) as f:
            self.assertEqual(set(f.files), {"x", "imu100"})
            for k in (100, 200, 300, 500, 900):
                np.testing.assert_allclose(features(f["imu100"][:k]), f["x"][k // 100 - 1],
                                           atol=2e-6)


if __name__ == "__main__":
    unittest.main()
