"""Regression checks for split isolation, online features and short-window scoring."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .experiment import read_split, observations, errors, stats, candidates, select
from .test_baseline import fake, S


class ExperimentTests(unittest.TestCase):
    def test_same_building_rejected_even_across_devices(self):
        with TemporaryDirectory() as tmp:
            manifest = Path(tmp)/"manifest.csv"
            manifest.write_text("file,alias,site,split\na.zip,a,Same,train\nb.zip,b,same,val\n"
                                "c.zip,c,other,test\n", encoding="utf8")
            with self.assertRaises(ValueError):
                read_split(manifest)

    def test_future_and_camera_do_not_change_observations(self):
        data = fake()
        x, v = observations(dict(data, pose=None), 8*S, "ios")
        trimmed = {k: a[a[:, 1] <= 5*S] for k, a in data.items()}
        x0, v0 = observations(trimmed, 5*S, "ios")
        np.testing.assert_allclose(x[:5], x0, atol=3e-6, rtol=0)
        np.testing.assert_array_equal(v[:5], v0)

    def test_missing_prediction_is_a_failure_and_label_gap_breaks_windows(self):
        w = dict(x=np.ones((21, 5)), valid=np.ones(21, bool), y=np.ones(21))
        w["y"][10] = np.nan
        w["valid"][2] = False
        s = stats(errors(w, "cnn", {}))
        self.assertEqual((s["n"], s["missing"], s["hits"]), (2, 1, 1))

    def test_candidate_chosen_only_on_validation(self):
        sample = dict(x=np.ones((24, 5)), valid=np.ones(24, bool), y=np.ones(24))
        sample["x"][:, 1] = 0.
        fitted = candidates([sample])
        self.assertEqual(select(fitted, [sample])[0], "cnn")
        self.assertEqual(fitted["ridge_1.0_1.0"]["offset"], 0.)


if __name__ == "__main__":
    unittest.main()
