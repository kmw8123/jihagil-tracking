"""Offline tests for the two portable map submodels, no station caches."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from demo_map import layout, simulate, track
from map_core import FOLDS, load_weights, observe, guide
from train_map import dataset


class PortableMapTest(unittest.TestCase):
    def setUp(self):
        d = simulate("toy_c", 2)
        self.p, self.s = d["raw"], d["steps"]
        self.obs = {k: d[k] for k in ("index", "z", "acc")}
        self.w = load_weights("ddp")

    def test_native_reference(self):
        # Independent outputs of the original map gait and Windows DLL gate.
        for site, count, speed, gain in [
            ("ddp", 13, .6540026022, -.3350356371),
            ("gangnam", 14, .6486421824, -.3016971427),
            ("wangsimni", 13, .6680414922, -.3639998917),
        ]:
            cfg = FOLDS[site]
            self.assertEqual(len({site, cfg["train"], cfg["valid"]}), 3)
            gait, fixes, gains = observe(self.p, self.s, self.obs, load_weights(site))
            self.assertEqual(len(fixes["index"]), count)
            self.assertAlmostEqual(gait["speed"][42], speed, places=5)
            self.assertAlmostEqual(gains[3], gain, places=6)

    def test_prefix(self):
        nodes = layout("toy_c")[1]
        full = track(nodes, self.p, self.s, self.obs, self.w)
        for stop in [1, 23, 62, 112]:
            mask = self.obs["index"] < stop
            part = {k: x[mask] for k, x in self.obs.items()}
            early = track(nodes, self.p[:stop], self.s[:stop], part, self.w)
            for key in ("xy", "speed", "gains"):
                np.testing.assert_allclose(early[key], full[key][:len(early[key])], atol=1e-6)
            np.testing.assert_array_equal(early["admitted"], full["admitted"][full["admitted"] < stop])

    def test_missing_steps_and_fixes(self):
        pred, accepted, scores = observe(self.p, None, {k: x[:0] for k, x in self.obs.items()}, self.w)
        self.assertEqual((len(scores), len(accepted["index"])), (0, 0))
        self.assertTrue(np.isfinite(pred["speed"]).all())
        self.assertEqual(pred["speed"][0], 0)

    def test_landing(self):
        j = np.arange(len(self.p))
        pos = guide(self.p, self.p, j*0 + .5, self.w[2], (j >= 47)*47)
        self.assertEqual(pos[47], self.p[47])
        self.assertLessEqual(abs(pos - self.p).max(), 8.000001)

    def test_bad_fix_clock(self):
        for i in (0, -1, 12):
            self.obs["index"][0] = i
            with self.assertRaises(ValueError):
                observe(self.p, self.s, self.obs, self.w)

    def test_site_overlap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = root / "manifest.csv"
            manifest.write_text("file,site,split\na.npz,X,train\nb.npz,x,valid\nc.npz,Y,test\n",
                                encoding="utf8")
            with self.assertRaisesRegex(ValueError, "overlapping site"):
                dataset(manifest)


if __name__ == "__main__":
    unittest.main()
