"""Train a small causal residual on complete recordings, with a locked site split."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from recorder.trajectory import io, windows
from recorder.trajectory.align import interpolate, segment_poses, local_motion
from recorder.trajectory.io import S
from .baseline import replay, cnn, weights
from .screen import suspect_intervals


def read_split(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    seen, sites = set(), {}
    for r in rows:
        name, site, part = (r[k].strip().casefold() for k in ("alias", "site", "split"))
        if (not site or site == "unknown" or not name or name in seen
                or sites.setdefault(site, part) != part or r["split"] != part):
            raise ValueError("Duplicate walk, unknown site or site leakage")
        seen.add(name)
        r["file"] = path.parent / r["file"]
    if set(sites.values()) != {"train", "val", "test"}:
        raise ValueError("Need distinct train, val and test sites")
    return rows


def observations(data, duration, platform, *, params=None):
    # No AR, session name, station, split or expected path.
    b = replay({k: data[k] for k in ("acc", "gyro", "baro")}, duration, platform, params=params)
    n = int(duration // S)
    def pairs(field):
        return b[field][1:2*n+1].reshape(n, 2)
    speed = pairs("speed_mps").mean(1)
    gait = pairs("gait_speed_mps").mean(1)
    ticks = np.arange(n+1, dtype=np.int64) * S
    ios = platform == "ios"
    p, ok = windows._held(data["baro"], ticks, 4. if ios else 1.,
                          max_receipt_age=1.5 if ios else None)
    i = np.arange(1, n+1)
    j = np.maximum(0, i-4)
    good = ok[i] & ok[j]
    depth = np.zeros(n)
    depth[good] = 8434. * np.abs(np.log(p[i[good], 0].astype(float) / p[j[good], 0])) / 4.
    features = np.c_[speed, gait-speed, pairs("cadence_hz").mean(1),
                     pairs("gait_confidence").mean(1), np.minimum(depth, 1.5)]
    return features, pairs("valid").all(1)


def labels(data, duration, platform):
    """Build independent *offline branch* labels. AR shares IMU, so labels are weak."""
    t, xyz, ids, cuts = segment_poses(data["pose"], [])
    long = suspect_intervals(data, t, xyz, ids)
    inputs = windows.inputs(data, duration, platform)
    short = windows.pressure_screen(inputs, data, t, xyz, ids)[0]
    edges = t[1:][(ids[1:] != ids[:-1]) & (ids[:-1] >= 0)]
    blocked = long + short + [(max(0, int(e-2*S)), min(int(e+2*S), duration)) for e in edges]
    t, xyz, ids, _ = segment_poses(data["pose"], blocked)
    smoothed, _ = local_motion(t, xyz, ids)
    ticks = np.arange(duration//S+1, dtype=np.int64)*S
    points, keys = interpolate(t, smoothed, ids, ticks)
    enough = np.diff(np.searchsorted(t, ticks)) >= 8
    valid = (keys[:-1] >= 0) & (keys[:-1] == keys[1:]) & enough
    dist = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
    dist[~valid] = np.nan
    return dist, dict(cuts=cuts, sustained_s=[[round(a/S, 2), round(b/S, 2)] for a, b in long],
                      baro_samples=int(inputs["baro_valid"].sum()), baro_slots=int(inputs["baro_valid"].size))


def read_walk(row, seen, demo, *, params=None):
    source, = io.sources(row["file"])
    m = io.metadata(source)
    if bool(m.get("synthetic", False)) != demo:
        raise ValueError("Synthetic and real data must be run separately. Check --demo.")
    data, _, signature, approx, _ = io.read(source, m)
    if signature in seen or m["session_id"].casefold() in seen:
        raise ValueError("Repeated recording")
    seen.update([m["session_id"].casefold(), signature])
    if m["status"] != "complete":
        return None
    d, platform = m["duration_ns"], m["platform"]
    if d < 10*S:
        raise ValueError("Complete recordings must be at least 10 seconds")
    x, v = observations(data, d, platform, params=params)
    y, qc = labels(data, d, platform)
    if not np.isfinite(y).any():
        raise ValueError("No usable weak reference in " + row["alias"])
    return dict(x=x, valid=v, y=y, alias=row["alias"], qc=dict(qc, approximate=bool(approx)))


def candidates(train):
    x = np.vstack([w["x"][w["valid"] & np.isfinite(w["y"])] for w in train])
    y = np.concatenate([w["y"][w["valid"] & np.isfinite(w["y"])] for w in train])
    if not len(y):
        raise ValueError("No training pairs")
    mu, sigma = x.mean(0), x.std(0).clip(.05)
    z = (x-mu)/sigma
    r = y-x[:, 0]
    result = {"cnn": {}, "gait": {}}
    for l2 in (.1, 1.):
        coef = np.linalg.solve(z.T@z + l2*len(z)*np.eye(z.shape[1]), z.T@(r-r.mean()))
        for mix in (.5, 1.):
            result[f"ridge_{l2}_{mix}"] = dict(mu=mu.tolist(), sigma=sigma.tolist(),
                beta=coef.tolist(), offset=float(r.mean()), mix=mix)
    return result


def predict(x, name, model):
    if name == "cnn":
        return x[:, 0]
    if name == "gait":
        return x[:, 0] + x[:, 1]
    delta = (x-model["mu"])/model["sigma"] @ model["beta"] + model["offset"]
    return np.clip(x[:, 0] + model["mix"]*delta, 0., 3.)


def errors(w, name, model, width=10):
    actual = w["y"]
    pred = predict(w["x"], name, model)
    have = np.isfinite(actual)
    ok = w["valid"] & np.isfinite(pred)
    def total(x):
        return np.convolve(x, np.ones(width), mode="valid")
    ref = total(have) == width
    complete = total(ok) == width
    e = total(pred-actual)
    e[~complete] = np.nan
    return e[ref]


def stats(e):
    finite = np.isfinite(e)
    return dict(n=len(e), missing=int((~finite).sum()), hits=int((np.abs(e) <= 3.).sum()),
                mae_m=round(float(np.mean(np.abs(e[finite]))), 4) if finite.any() else None,
                bias_m=round(float(e[finite].mean()), 4) if finite.any() else None)


def select(models, val):
    scores = {}
    for name, model in models.items():
        e = np.concatenate([errors(w, name, model) for w in val])
        if not len(e):
            raise ValueError("No 10-second validation windows")
        # An unavailable prediction cannot win by avoiding a difficult window.
        scores[name] = float(np.mean(np.where(np.isfinite(e), np.abs(e), 30.)))
    return min(scores, key=scores.get), scores


def run(manifest, out, demo=False, *, checkpoint=None):
    path = checkpoint or cnn.HERE / "epoch-15.npz"
    checksum = cnn.sha(path)
    params = weights(checkpoint) if checkpoint else None
    rows = read_split(manifest)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    seen, skipped = set(), []
    def load(part):
        walks = []
        for r in rows:
            if r["split"] == part:
                w = read_walk(r, seen, demo, params=params)
                if w is not None:
                    walks.append(w)
                else:
                    skipped.append(r["alias"])
        if not walks:
            raise ValueError("No complete " + part + " walk")
        return walks
    def save(file, obj):
        (out/file).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    train = load("train")
    models = candidates(train)
    val = load("val")
    best, scores = select(models, val)
    residual = min((k for k in scores if k.startswith("ridge")), key=scores.get)
    save("lock.json", dict(cnn_sha256=checksum, selected=best, challenger=residual, validation=scores, models=models,
                           synthetic=demo, feature_order=["cnn", "gait_minus_cnn", "cadence", "confidence", "abs_pressure_rate"]))
    test = load("test")
    arms = ("cnn", "gait", residual)
    result = dict(synthetic=demo, selected=best, skipped=skipped, unit="AR horizontal length over 10 s", splits={})
    for part, walks in zip(("train", "val", "test"), (train, val, test)):
        report = dict(walks={}, total={})
        for w in walks:
            valid = np.isfinite(w["y"])
            summary = dict(qc=w["qc"], usable_s=int(valid.sum()), seconds=len(valid),
                           ref_m=round(float(np.nansum(w["y"])), 3), models={})
            for name in arms:
                d = predict(w["x"], name, models[name])
                summary["models"][name] = dict(stats(errors(w, name, models[name])),
                    length_m=round(float(d[valid].sum()), 3) if w["valid"][valid].all() else None)
            report["walks"][w["alias"]] = summary
        for name in arms:
            report["total"][name] = stats(np.concatenate([errors(w, name, models[name]) for w in walks]))
        result["splits"][part] = report
    save("result.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--demo", action="store_true", help="Accept only synthetic files")
    ap.add_argument("--checkpoint", type=Path, help="Custom CNN weights from inertial.train")
    args = ap.parse_args()
    report = run(args.manifest, args.out, args.demo, checkpoint=args.checkpoint)
    print("Synthetic" if args.demo else "Weak VIO reference", report["selected"], report["splits"]["test"]["total"])
