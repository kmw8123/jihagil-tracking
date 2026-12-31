"""Safety properties of the 2 Hz candidate model, tested on generated features."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .demo import make
from .model import axis_rank, load_weights, TICK, population
from .metrics import errors, summary
from .workflow import sensor, groups


class RealTest(unittest.TestCase):
    def test_predictions_ignore_later_samples(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"sample"
            make(root)
            row, peak = sensor(groups(root)["test"][0][1])
            par = load_weights()
            stop = 89
            early = {k:(v[:stop] if k in TICK else v[row["index"] < stop])
                     for k, v in row.items()}
            def estimate(r):
                base = axis_rank(r, par)
                return population(r["p"], base, peak[:len(base)])
            np.testing.assert_allclose(estimate(early), estimate(row)[:stop], rtol=0, atol=1e-6)
            with self.assertRaises(ValueError):
                axis_rank(dict(row, ground_truth_xy=np.zeros_like(row["p"])), par)

    def test_missed_samples_and_undefined_axes(self):
        ref = np.array([2+0j, 2.2+0j, 6+0j, 9+0j])
        pos = np.r_[0j, ref + [3+4j, 0j, np.nan, 0j]]
        err = errors(np.arange(1,5), ref, {"x":pos}, np.array([False,False,False,True]))
        s = summary(err["x"])
        self.assertEqual((s["n"], s["axis_hits"], s["missing"]), (4,1,2))
        self.assertEqual(s["horizontal5"],2)


if __name__ == "__main__":
    unittest.main()
