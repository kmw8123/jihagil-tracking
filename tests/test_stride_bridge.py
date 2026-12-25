"""Portable speed adapter checks, no local model or walk archive required."""
from hashlib import sha256
import json
from pathlib import Path
import struct
from types import SimpleNamespace
import unittest
import zlib

from stride_bridge import packing


HERE = Path(__file__).resolve().parents[1] / "stride_bridge"


def toy():
    tree = SimpleNamespace(node_count=3, max_depth=1,
                           children_left=[1, -1, -1], children_right=[2, -1, -1],
                           feature=[23, -2, -2], threshold=[.25, -2, -2],
                           value={(1, 0, 0): .125, (2, 0, 0): 2.})
    return SimpleNamespace(n_features_in_=24, n_outputs_=1, max_depth=9,
                           estimators_=[SimpleNamespace(tree_=tree)] * 96)


class StrideBridge(unittest.TestCase):
    def test_little_endian_tree(self):
        data = packing.encode(toy())
        self.assertEqual(struct.unpack_from("<8sHHHHH", data), (b"JHPACE01", 24, 96, 9, 0, 3))
        self.assertEqual(struct.unpack_from("<hHd", data, 18), (23, 2, .25))
        self.assertEqual(struct.unpack_from("<hHd", data, 30), (-1, 0, .125))
        self.assertEqual(struct.unpack_from("<hHd", data, 42), (-1, 0, 2.))
        self.assertEqual(len(data), 16 + 96 * 38 + 4)
        self.assertEqual(struct.unpack_from("<I", data, -4)[0], zlib.crc32(data[:-4]))

    def test_tree_constraints(self):
        for field, value in (("children_left", [2, -1, -1]), ("children_right", [2, -1, 1]),
                             ("feature", [24, -2, -2]), ("max_depth", 10),
                             ("threshold", [float("nan"), -2, -2])):
            with self.subTest(field=field):
                model = toy()
                setattr(model.estimators_[0].tree_, field, value)
                with self.assertRaises(ValueError):
                    packing.encode(model)

    def test_ensemble_constraints(self):
        for field, value in (("n_features_in_", 23), ("n_outputs_", 2),
                             ("estimators_", []), ("max_depth", 10)):
            with self.subTest(field=field):
                model = toy()
                setattr(model, field, value)
                with self.assertRaises(ValueError):
                    packing.encode(model)

    def test_sources_and_export_identity(self):
        record = json.loads((HERE / "agreement.json").read_text(encoding="utf8"))
        sources = record["source"]
        self.assertEqual(set(sources), {"../graph_walker/freeze.json", "verify.py", "packing.py",
                                        "replay.mjs", "live.mjs"})
        for relative, digest in sources.items():
            data = (HERE / relative).read_text(encoding="utf8").encode()
            self.assertEqual(sha256(data).hexdigest(), digest, relative)
        model = record["model"]
        self.assertEqual(model["features"], 24)
        self.assertEqual(model["trees"], 96)
        self.assertEqual(model["nodes"], 18466)
        self.assertEqual(model["bytes"], 16 + 2 * model["trees"] + 12 * model["nodes"] + 4)
        self.assertEqual(model["sha256"],
                         "aa1042c36fce4669d483e67fce4e9cd188c42e38291191e8b567de4c35ee2c03")
        self.assertFalse((HERE / packing.NAME).exists())

    def test_full_count_and_boundary_separation(self):
        record = json.loads((HERE / "agreement.json").read_text(encoding="utf8"))
        self.assertEqual(record["area"], "FF_p1")
        self.assertEqual(record["intervalMs"], 250)
        for section, counts in (("measured", [42, 10757, 0, 3, 10754]), ("boundary", [2, 16, 4, 2, 10])):
            values = record[section]
            self.assertEqual([values[k] for k in ("walks", "ticks", "missing", "stopped", "moving")],
                             counts)
            self.assertEqual(values["ticks"], sum(counts[2:]))
            self.assertEqual(values["different"], [0, 0, 0])
            self.assertEqual(values["maxAbsError"], [0, 0, 0])
