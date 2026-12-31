"""Regression checks with the included station data. Run via unittest map_engine.regression."""

import unittest

import numpy as np
from benchmark.simulate import complex2, donors, footsteps, sensors, stream
from benchmark.stations import ROOT, load_graph, walks

from . import Engine


def example(site):
    walk = next(walks(site))
    t = walk["t"]
    raw, p, _ = sensors(walk, donors(), 0)
    fixes = stream(t, complex2(walk["xy"]), walk["id"], 0, "mixed")
    return t, raw, fixes, p, walk["floor"][0], footsteps(walk, 0)


class Reproduction(unittest.TestCase):
    def test_display_and_prefix(self):
        for site in ("ddp", "gangnam", "wangsimni"):
            with self.subTest(site=site):
                graph = load_graph(site)
                t, raw, obs, p, start, steps = example(site)
                with Engine(site, graph) as md:
                    v = md.track(t, raw, obs, p, start, steps, details=True)
                    base = md.track(t, raw, obs, p, start, steps, use_intake=False, use_gait=False)
                    np.testing.assert_array_equal(v["xy"], graph["xy"][v["ids"]])
                    np.testing.assert_array_equal(v["floor"], graph["floor"][v["ids"]])
                    self.assertTrue(np.isin(v["accepted"], obs["index"]).all())
                    for n in (1, 130, 250):
                        partial = {k: a[obs["index"] < n] for k, a in obs.items()}
                        prefix = md.track(t[:n], raw[:n], partial, p[:n], start, steps[:n])
                        np.testing.assert_array_equal(prefix, v["ids"][:n])
                # Audit arrays are only read after the engine has been closed.
                with np.load(ROOT / site / "oracle.npz", allow_pickle=False) as ref:
                    np.testing.assert_array_equal(ref["estimate"][: len(t)], v["ids"])
                    np.testing.assert_array_equal(ref["base"][: len(t)], base)
                with self.assertRaises(RuntimeError):
                    md.track(t, raw, obs, p, start, steps)

    def test_missing_data_and_bad_inputs(self):
        site = "ddp"
        graph = load_graph(site)
        t, raw, obs, p, start, steps = example(site)
        empty = {k: v[:0] for k, v in obs.items()}
        with Engine(site, graph, threshold=1.0e5) as md:
            a = md.track(t, raw, obs, p, start, None, details=True)
            self.assertEqual(len(a["accepted"]), 0)
            b = md.track(t, raw, empty, p, start, np.full(len(t), np.nan))
            np.testing.assert_array_equal(a["ids"], b)
            with self.assertRaises(ValueError):
                md.track(t, raw, dict(obs, reference=raw), p, start, steps)
            with self.assertRaises(ValueError):
                md.track(t + 0.01, raw, obs, p, start, steps)
            with self.assertRaises(ValueError):
                md.track(t, raw, obs, p, 99999, steps)
            with self.assertRaises(ValueError):
                md.track(t, raw, obs, p * 0, start, steps)
            with self.assertRaises(ValueError):
                md.track(t, raw, dict(obs, index=obs["index"][::-1]), p, start, steps)


if __name__ == "__main__":
    unittest.main()
