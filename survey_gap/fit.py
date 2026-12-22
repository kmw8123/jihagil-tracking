"""Refit the site classifier only. Use one CPU and an external cache."""
import json
from pathlib import Path

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from signal_match.train import (LOCAL, YEARS, HERE as OLD, geo, catalogue,
                                file, fit, observations, train_fixes, xy, checksum)
from tracking.source import ROOT
from .survey import ZONES, keep, split, clean_context

HERE = Path(__file__).parent
CACHE = LOCAL / "survey_gap" / "v1"
VARIANTS = ("gap", "strict")


def model_path(year, mode, zone):
    if year not in YEARS or mode not in VARIANTS or zone not in ZONES:
        raise ValueError("Unexpected model key")
    if CACHE.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("JIHAGIL_DATA must be outside the project")
    return CACHE / f"{year}_{mode}_{zone}.npz"


def registered(year):
    points = catalogue(year)
    with np.load(file(year, "combined"), allow_pickle=False) as full:
        valid = full["classes"]
    return points, valid, split(points[valid])


def observed(year, points):
    """Same 0.5 s sampling and nearest label at most 2 s away as signal_match.train."""
    lookup = {tuple(p): i for i, p in enumerate(points)}
    geo_data, _ = geo(year)
    for i, y in enumerate(train_fixes(year)):
        span = y[-1, 0] - y[0, 0]
        t = y[0, 0] + .5 * np.arange(1, 1 + int(2 * span))
        if not len(t):
            continue
        j = y[:, 0].searchsorted(t).clip(1, len(y) - 1)
        j -= (abs(t - y[j-1, 0]) < abs(t - y[j, 0])).astype(int)
        ids = np.array([lookup[tuple(p)] for p in np.c_[xy(y, geo_data["origin"]), y[:, 3]]])
        x, ok = observations((year, "train", i), t)["combined"]
        take = (abs(t - y[j, 0]) <= 2.) & ok
        if take.any():
            yield x[take], ids[j[take]], t[take], y[:, 0], ids


def train(year):
    points, valid, layout = registered(year)
    rows = list(observed(year, points))
    labels = np.concatenate([r[1] for r in rows])
    np.testing.assert_array_equal(np.unique(labels), valid)
    full_path = file(year, "combined")
    if not full_path.is_file():
        raise FileNotFoundError(full_path.name)
    # Existing weights must reproduce exactly. fit compares arrays when a file exists.
    full = fit([r[:2] for r in rows], full_path)
    info = {"axis": "east" if layout[0] == 0 else "north", "full": full, "bands": []}
    for zone in ZONES:
        allowed = keep(points, layout, zone)
        item = {}
        for mode in VARIANTS:
            subset = []
            for x, ids, t, times, ref in rows:
                select = allowed[ids]
                if mode == "strict":
                    select &= clean_context(t, times, allowed[ref])
                if select.any():
                    subset.append((x[select], ids[select]))
            if not subset or len(np.unique(np.concatenate([b for _, b in subset]))) < 2:
                raise ValueError("Too few registered signals")
            dest = model_path(year, mode, zone)
            dest.parent.mkdir(parents=True, exist_ok=True)
            item[mode] = fit(subset, dest)
            with np.load(dest, allow_pickle=False) as m:
                assert allowed[m["classes"]].all()
        info["bands"].append(item)
    return info


def digest():
    paths = [HERE / p for p in ("PLAN.md", "fit.py", "survey.py")]
    paths += [OLD / p for p in ("train.py", "features.py", "tree.py", "gate.npz")]
    return {p.name: checksum(p) for p in paths}


def save_json(name, data):
    out = HERE / name
    if out.exists():
        if data != json.loads(out.read_text(encoding="utf8")):
            raise ValueError("Existing survey result differs")
    else:
        out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                       encoding="utf8", newline="\n")


def main():
    meta = {"source": digest(), "numpy": np.__version__, "sklearn": sklearn.__version__,
            "models": {}}
    with threadpool_limits(limits=1):
        for year in YEARS:
            row = train(year)
            print(year, row["full"]["frames"],
                  [[m[k]["points"] for k in VARIANTS] for m in row["bands"]], flush=True)
            meta["models"][year] = row
    save_json("training.json", meta)


if __name__ == "__main__":
    main()
