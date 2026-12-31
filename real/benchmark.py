"""Replay the public, building-disjoint IPIN feature release. No network required."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

from . import fit, model, odometry, workflow

DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "field"
SITES = {"train": {"2016", "2018", "2022", "2025"}, "val": {"2019", "2024"},
         "test": {"CAR", "UJIUB", "UJITI", "UEX"}}
EXPECTED = {"train": (189, 2636), "val": (13, 191), "test": (32, 801)}


def unpack(data, fields, size, total):
    counts = data.pop(size)
    if counts.shape != (total,) or counts.dtype.kind not in "ui" or (counts < 0).any():
        raise ValueError("Invalid counts for " + size)
    ends = np.r_[0, np.cumsum(counts)]
    arrays = {k: data.pop(k) for k in fields}
    if any(len(v) != ends[-1] for v in arrays.values()):
        raise ValueError("Mismatched lengths for " + size)
    return [{k: v[i:j] for k, v in arrays.items()} for i, j in zip(ends, ends[1:])]


class Corpus:
    """Never open held-out labels while constructing inputs or ranking paths."""

    def __init__(self, split, root=DATA, recompute_motion=False):
        self.split = split
        self.recompute_motion = recompute_motion
        self.root = root
        self.manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))[split]
        self.keys = self.manifest["walks"]
        n = len(self.keys)
        if n != EXPECTED[split][0] or len(set(self.keys)) != n:
            raise ValueError("Wrong number of IPIN walks")
        self.group = [(k.split("-")[0], i) for i, k in enumerate(self.keys)]
        if {s for s, i in self.group} != SITES[split]:
            raise ValueError("Invalid building partition")
        data = self.read("sensors")
        self.ticks = unpack(data, odometry.CHANNELS + ["t", "peaks", "raw"], "n_t", n)
        self.raw_fixes = unpack(data, ["rx", "rxz", "rxa"], "n_rx", n)
        if data:
            raise ValueError("Unknown fields in sensor bundle")
        self.references = None

    def read(self, key):
        path = self.root / f"{self.split}-{key}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.manifest[key]:
            raise ValueError(f"Integrity check failed for {path.name}")
        return workflow.read(path)

    def sensor(self, i):
        row = self.ticks[i]
        if self.recompute_motion:
            row = {k: v for k, v in row.items() if k != "raw"}
        return odometry.features_for_rank(row, self.raw_fixes[i])

    def label(self, i, t):
        if self.references is None:
            a = self.read("labels")
            if len(a["xy"]) != EXPECTED[self.split][1]:
                raise ValueError("Unexpected marker count")
            self.references = unpack(a, ["time_s", "xy"], "n_time_s", len(self.keys))
            if a:
                raise ValueError("Unknown fields in reference bundle")
        row = self.references[i]
        return workflow.align_labels(row["time_s"], row["xy"], t)

    def train_rows(self):
        if self.split != "train":
            raise ValueError("Only the training buildings may be used for fitting")
        for site, i in self.group:
            a, peaks = self.sensor(i)
            ix, y, late = self.label(i, a["t"])
            if late.any() or ix[0] <= 0 or np.any(np.diff(ix) <= 0):
                raise ValueError("Training marker outside of the valid time range")
            yield site, a, peaks, ix, y

    def score(self, net, settings):
        return workflow.evaluate(self.group, net, settings, self.sensor, self.label)

    def export(self, folder):
        for site, i in self.group:
            dest = folder / self.split / site
            dest.mkdir(exist_ok=True, parents=True)
            stem = dest / f"{i:03d}"
            a, peaks = self.sensor(i)
            self.label(i, a["t"])
            np.savez_compressed(stem.with_suffix(".npz"), **a, peaks=peaks)
            np.savez_compressed(stem.with_suffix(".labels.npz"), **self.references[i])


def save_json(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf8")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new results directory")
    parser.add_argument("--data", type=Path, default=DATA, help="IPIN release directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--train", action="store_true", help="refit the field models on 189 walks")
    source.add_argument("--model", type=Path, help="directory with axis_rank.npz and population.json")
    parser.add_argument("--validation-only", action="store_true", help="do not access test walks")
    parser.add_argument("--recompute-motion", action="store_true", help="redo odometry from the cropped sensor streams")
    parser.add_argument("--export", action="store_true", help="also write per-walk workflow files")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    tick = perf_counter()
    splits = ("val",) if args.validation_only else ("val", "test")
    report = dict(splits={}, seconds={}, mode="frozen", recompute_motion=args.recompute_motion)
    with threadpool_limits(limits=1):
        if args.train or args.export:
            train = Corpus("train", args.data, args.recompute_motion)
            if args.export:
                train.export(args.out / "walks")
        if args.train:
            net, settings = fit.fit(train.train_rows)
            dest = args.out / "model"
            dest.mkdir()
            np.savez_compressed(dest / "axis_rank.npz", **net)
            save_json(dest / "population.json", settings)
            report["seconds"]["train"] = round(perf_counter() - tick, 3)
            report["mode"] = "refit"
        elif args.model:
            net = model.load_weights(args.model / "axis_rank.npz")
            settings = json.loads((args.model / "population.json").read_text(encoding="utf8"))
            report["mode"] = "custom"
        else:
            net, settings = model.load_weights(), model.POPULATION
        for split in splits:
            start = perf_counter()
            corpus = Corpus(split, args.data, args.recompute_motion)
            result = corpus.score(net, settings)
            report["splits"][split] = result
            report["seconds"][split] = round(perf_counter() - start, 3)
            if args.export:
                corpus.export(args.out / "walks")
            for name, stats in result["overall"].items():
                print(f"{split} {name} axis3={stats['axis_hits']}/{stats['n']} "
                      f"h3={stats['horizontal3']} h5={stats['horizontal5']}", flush=True)
    report["seconds"]["total"] = round(perf_counter() - tick, 3)
    save_json(args.out / "result.json", report)
    print(report["seconds"])


if __name__ == "__main__":
    run()
