"""Replay each fixed omission on complete validation recordings. No held-out sources."""
import json
import numpy as np
from threadpoolctl import threadpool_limits

from heading_drift.arbiter import infer
from signal_match.align import likelihood, shift
from signal_match.baseline import path
from signal_match.confidence import features, FRACTIONS
from signal_match.score import known, seq
from signal_match.train import VAL, observations, source
from tracking.evaluate import evaluate

from .fit import (HERE, OLD, VARIANTS, YEARS, checksum, digest, file, model_path,
                  registered, save_json, xy)
from .metrics import diagnostic, passed, subset, summary
from .survey import BUFFER, ZONES, keep, zone_of


def load_models(year, manifest):
    points, valid, layout = registered(year)
    models = {}

    def read(key, p, info, zone=None):
        if checksum(p) != info["sha256"]:
            raise ValueError("Inconsistent forest")
        with np.load(p, allow_pickle=False) as m:
            w = dict(m)
        classes = w["classes"]
        assert np.isin(classes, valid).all()
        if zone is not None:
            assert keep(points[classes], layout, zone).all()
        models[key] = (w, points[classes])
    read("full", file(year, "combined"), manifest["full"])
    for j in ZONES:
        for mode in VARIANTS:
            read(f"{mode}{j}", model_path(year, mode, j), manifest["bands"][j][mode], j)
    return models, layout


def predict(d, obs, models, gate):
    """The only trajectory available here is plain, with no prior radio correction."""
    out = {"plain": d["plain"]}
    opts = dict(d, prior=d["plain"])
    for key, model in models.items():
        points, p = likelihood(model, obs)
        x, delta, confidence = features(opts, points, p)
        # Same greedy choice as signal_match.confidence.alternatives, with bounded memory.
        values = np.vstack([infer(block.reshape(-1, x.shape[-1]), gate).reshape(block.shape[:2])
                            for block in np.array_split(x, 1 + len(x)//384)])
        weight = FRACTIONS[np.argmax(values, axis=1)] * (confidence > 0.)
        for suffix, fraction in (("", weight), ("_vote", confidence)):
            route = shift(d["plain"], delta, fraction, d["t"], d["start"][0], d["ref"].item())
            assert np.array_equal(route[:, 2], d["plain"][:, 2], equal_nan=True)
            out[key+suffix] = route
    return out


def one(year, index, models, layout, gate):
    if year not in VAL or not 0 <= index < VAL[year]:
        raise ValueError("Expected an existing validation record")
    job = year, "validation", index
    with np.load(path(job), allow_pickle=False) as f:
        d = {k: f[k] for k in ("plain", "t", "v", "ref", "start", "origin")}
    obs = observations(job, d["t"])["combined"]
    paths = predict(d, obs, models, gate)
    # Only now open the scored labels. The model never sees a mask or reference.
    with np.load(source(job), allow_pickle=False) as f:
        y = f["POSI"]
    assert np.array_equal(y[0], d["start"])
    scores = {k: evaluate(d["t"], v, y, d["origin"]) for k, v in paths.items()}
    pos = xy(y[1:], d["origin"])
    bands = zone_of(pos, layout)
    nearest = {}
    for mode in VARIANTS:
        dist = np.empty(len(pos))
        for j in ZONES:
            use = bands == j
            if not use.any():
                continue
            centres = models[f"{mode}{j}"][1][:, :2]
            dist[use] = np.linalg.norm(pos[use, None, :] - centres[None, :, :], axis=2).min(1)
        assert np.all(dist > BUFFER)
        nearest[mode] = dist
    fixes = known(year)[0]
    appeared = np.array([p in fixes for p in seq(y)[1:]])
    return scores, bands, appeared, nearest


def collect(rows):
    all_scores = {k: np.vstack([r[1][k] for r in rows]) for k in rows[0][1]}
    bands = np.concatenate([r[2] for r in rows])
    appeared = np.concatenate([r[3] for r in rows])
    years = np.concatenate([np.full(len(r[2]), r[0]) for r in rows])
    diag = diagnostic(all_scores, bands, VARIANTS)
    change = diag["plain"][:, 2] > 0
    groups = {"known": appeared, "unregistered": ~appeared, "floor_change": change,
              "same_floor": ~change, **{yr: years == yr for yr in YEARS}}
    report = {"sessions": len(rows), "omitted": summary(diag),
              "subgroups": {k: subset(diag, m) for k, m in groups.items() if m.any()},
              "bands": [], "nearest_m": {}}
    for key in VARIANTS:
        values = np.concatenate([r[4][key] for r in rows])
        report["nearest_m"][key] = np.percentile(values, [0, 50, 90]).round(3).tolist()
    for j in ZONES:
        fixed = {k: all_scores[k] for k in ("plain", "full", "full_vote")}
        fixed.update({k+s: all_scores[f"{k}{j}{s}"] for k in VARIANTS for s in ("", "_vote")})
        report["bands"].append({"all": summary(fixed), "inside": subset(fixed, bands == j),
                                "outside": subset(fixed, bands != j)})
    assert len(rows) == 63 and len(bands) == 691 and appeared.sum() == 685
    original = json.loads((OLD / "followup.json").read_text())["all"]["all"]
    for key, ref in [("plain", "plain"), ("full", "plain_greedy"), ("full_vote", "plain_combined")]:
        for metric in ("pass5", "pass3", "median_m", "p90_m", "missing"):
            assert report["omitted"]["vs_plain"][key][metric] == original[ref][metric]
    return report


def main():
    manifest = json.loads((HERE / "training.json").read_text())
    if manifest["source"] != digest():
        raise ValueError("Training inputs changed")
    with np.load(OLD / "gate.npz", allow_pickle=False) as f:
        gate = dict(f)
    rows = []
    with threadpool_limits(limits=1):
        for year in YEARS:
            models, layout = load_models(year, manifest["models"][year])
            for index in range(VAL[year]):
                rows.append((year, *one(year, index, models, layout, gate)))
            print(year, len(rows), flush=True)
    output = collect(rows)
    output["hashes"] = {f.name: checksum(f) for f in (
        HERE / "run.py", HERE / "metrics.py", HERE / "training.json", OLD / "align.py",
        OLD / "confidence.py", OLD / "baseline.py", OLD / "followup.json")}
    save_json("validation.json", output)
    print(output["omitted"], flush=True)


if __name__ == "__main__":
    main()
