"""Reproducible CLI for exporting, training and scoring the real-field modules."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import fit, metrics, model


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def sensor(path):
    data = read(path)
    if "peaks" in data:
        peaks = data.pop("peaks")
    else:
        accel = data.pop("accel")
        t0 = float(data.pop("start_s"))
        peaks = model.peaks(accel, t0, len(data["t"]))
    if set(data) != set(model.TICK + model.FIX):
        raise ValueError("Invalid feature schema or labels present in inference input")
    return data, peaks


def labels(path, t):
    data = read(path.with_name(path.stem + ".labels.npz"))
    return align_labels(data["time_s"], data["xy"], t)


def align_labels(when, y, t):
    if (when.ndim != 1 or not len(when) or when.shape != y.shape
            or not np.isfinite(when).all() or not np.isfinite(y).all()
            or np.any(np.diff(when) <= 0) or when[0] <= 0):
        raise ValueError("Labels must be increasing, after origin, and in relative coordinates")
    ix = t.searchsorted(when, side="right") - 1
    return ix, y, when - t[ix] >= .5


def groups(root):
    sites = {}
    result = {}
    for split in ("train", "val", "test"):
        result[split] = []
        for path in sorted((root / split).glob("*/*.npz")):
            if path.name.endswith(".labels.npz"):
                continue
            site = path.parent.name.strip().casefold()
            if sites.setdefault(site, split) != split:
                raise ValueError("Building repeated across splits")
            result[split].append((site, path))
        if not result[split]:
            raise ValueError("Missing " + split)
    return result


def train_rows(train):
    for site, path in train:
        a, peaks = sensor(path)
        ix, y, late = labels(path, a["t"])
        if np.any(late) or ix[0] <= 0 or np.any(np.diff(ix) <= 0):
            raise ValueError("Training references require distinct valid sensor ticks")
        yield site, a, peaks, ix, y


def evaluate(group, net, settings, load_sensor=sensor, load_labels=labels):
    frozen = []
    for site, path in group:
        a, peaks = load_sensor(path)
        base = model.axis_rank(a, net)
        pred = model.population(a["p"], base, peaks, settings)
        frozen.append((site, path, a["t"], dict(base=base, population=pred)))
    # Only open targets after every walk is finished.
    results = {}
    for site, path, t, preds in frozen:
        ix, y, late = load_labels(path, t)
        results.setdefault(site, []).append(metrics.errors(ix, y, preds, late))
    return metrics.summarize(results)


def score(group, net, settings):
    print(json.dumps(evaluate(group, net, settings), indent=2, allow_nan=False))


def run():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("train", "score", "predict"):
        p = commands.add_parser(cmd)
        p.add_argument("source", type=Path)
        if cmd in ("train", "predict"):
            p.add_argument("output", type=Path)
        if cmd in ("score", "predict"):
            p.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.cmd == "train":
        data = groups(args.source)
        net, settings = fit.fit(lambda: train_rows(data["train"]))
        args.output.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(args.output / "axis_rank.npz", **net)
        (args.output / "population.json").write_text(json.dumps(settings), encoding="utf-8")
        score(data["val"], net, settings)
        return
    if args.model:
        net = model.load_weights(args.model / "axis_rank.npz")
        settings = json.loads((args.model / "population.json").read_text(encoding="utf-8"))
    else:
        net, settings = model.load_weights(), model.POPULATION
    if args.cmd == "score":
        score(groups(args.source)["test"], net, settings)
        return
    a, peaks = sensor(args.source)
    base = model.axis_rank(a, net)
    pred = model.population(a["p"], base, peaks, settings)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, time_s=a["t"], base=base, population=pred)


if __name__ == "__main__":
    run()
