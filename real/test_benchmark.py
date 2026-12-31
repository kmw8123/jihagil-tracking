"""Regression boundaries for the shared IPIN packs, without requiring the original ZIPs."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from . import benchmark, import_ipin, model, odometry, workflow


class FieldTests(TestCase):
    def test_partitions_and_labels(self):
        occupied = set()
        for name, items in import_ipin.roster().items():
            group = benchmark.Corpus(name)
            self.assertEqual(group.keys, [k for k, year, i in items])
            sites = {site for site, i in group.group}
            self.assertFalse(occupied & sites)
            occupied.update(sites)
            self.assertIsNone(group.references)
            group.label(0, group.ticks[0]["t"])
            self.assertEqual(sum(len(v["xy"]) for v in group.references), benchmark.EXPECTED[name][1])
            if name != "train":
                with self.assertRaises(ValueError):
                    next(group.train_rows())

    def test_causal_reconstruction_without_answers(self):
        corpus = benchmark.Corpus("val", recompute_motion=True)
        n = 112
        i = max(range(len(corpus.keys)), key=lambda k: len(corpus.raw_fixes[k]["rx"]))
        t = {k: v for k, v in corpus.ticks[i].items() if k != "raw"}
        r = corpus.raw_fixes[i]
        with threadpool_limits(limits=1), patch.object(corpus, "read", side_effect=AssertionError):
            a, h = corpus.sensor(i)
            early, short = odometry.features_for_rank(
                {k: v[:n] for k, v in t.items()}, {k: v[r["rx"] < n] for k, v in r.items()}
            )
            np.testing.assert_array_equal(h[:n], short)
            self.assertEqual(set(a), set(model.TICK + model.FIX))
            for key in a:
                expected = a[key][:n] if key in model.TICK else a[key][a["index"] < n]
                np.testing.assert_allclose(early[key], expected, rtol=0, atol=1e-7)

    def test_export_roundtrip(self):
        group = benchmark.Corpus("val")
        group.group = group.group[:1]
        with TemporaryDirectory() as tmp, threadpool_limits(limits=1):
            group.export(Path(tmp))
            path = Path(tmp) / "val" / group.group[0][0] / "000.npz"
            a, h = workflow.sensor(path)
            expected, peaks = group.sensor(0)
            for key in a:
                np.testing.assert_array_equal(a[key], expected[key])
            np.testing.assert_array_equal(h, peaks)
            ix, y, late = workflow.labels(path, a["t"])
            self.assertEqual(len(y), len(group.references[0]["xy"]))
            self.assertFalse(late.any())

    def test_no_implicit_truth_in_encoder(self):
        with self.assertRaises(ValueError):
            odometry.encode({"POSI": np.ones((2, 4))}, np.zeros(4))
