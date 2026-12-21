"""Causal one-second horizontal displacement magnitude, never a position score."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from sources import CACHE, STATIONS

OUTPUT = CACHE / "prepared"
HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "imu_weights.json"
SUMMARY = HERE / "motion_metrics.json"
SEED = 9057


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, document, indent=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=indent, allow_nan=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def features(block):
    """Features from an aligned 100 Hz history of gyro and acceleration only."""
    if block.ndim != 2 or block.shape[1] != 6 or len(block) < 100:
        raise ValueError("Need >=1s of IMU in rad/s and m/s² at 100 Hz")
    rows = []
    for length in (100, 300):
        hist = block[-length:]
        g, a = hist[:, :3], hist[:, 3:]
        acc_norm = np.linalg.norm(a, axis=1)
        gravity = np.mean(a, axis=0)
        vertical = gravity / max(np.linalg.norm(gravity), 1e-9)
        horizontal = a - (a @ vertical)[:, None] * vertical
        axes = np.column_stack((g, a, np.linalg.norm(g, axis=1), acc_norm,
                                np.linalg.norm(horizontal, axis=1), g @ vertical))
        rms_diff = np.sqrt(np.mean(np.diff(axes, axis=0)**2, axis=0))
        width = np.diff(np.quantile(axes, [.1, .9], axis=0), axis=0)[0]
        rows.extend((axes.std(axis=0), rms_diff, width,
                     np.array([abs(np.mean(g @ vertical)), acc_norm.mean() - 9.80665])))
        # Walking cadence bands. Zero padding changes frequency grid, not observation time.
        mag = acc_norm - acc_norm.mean()
        power = np.abs(np.fft.rfft(mag * np.hanning(len(mag)), n=400))**2 / len(mag)**2
        rows.append(np.sqrt([sum(power[i:j]) for i, j in
                             [(1, 5), (5, 7), (7, 9), (9, 12), (12, 20), (20, 60)]]))
    return np.concatenate(rows)


def prepare():
    hashes = {}
    coverage = {}
    for split, (site, names) in STATIONS.items():
        out = OUTPUT / split
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            path = CACHE / "incrowd" / site / name
            imu_file, truth_file = path / "imu-left_ns.txt", path / "trj_gt_sec_wxyz.txt"
            for file in (imu_file, truth_file):
                hashes[str(file.relative_to(CACHE).as_posix())] = digest(file)
            imu = np.loadtxt(imu_file, delimiter=",")
            # No orientation, video, GT state or GT-derived feature.
            gt = np.loadtxt(truth_file, usecols=(0, 1, 2, 3))
            ti, tg = np.rint(imu[:, 0]).astype(np.int64), np.rint(gt[:, 0] * 1e9).astype(np.int64)
            for t in (ti, tg):
                if np.any(np.diff(t) <= 0):
                    raise ValueError(f"Check sensor time gaps: {name}")
            # Use logging start + 1 second, independent of reference coordinates.
            t0 = ti[0] + 10**9
            n = int((min(ti[-1], tg[-1]) - t0) // 10**9)
            if n <= 0 or tg[0] > t0:
                raise ValueError(f"Insufficient overlap: {name}")
            # Mean of samples in (t-10ms, t] is strictly causal.
            edges = t0 + np.arange(n * 100 + 1, dtype=np.int64) * 10_000_000
            idx = np.searchsorted(ti, edges, side="right")
            if np.min(np.diff(idx)) < 1:
                raise ValueError(f"Empty 10ms bin: {name}")
            cumulative = np.vstack([np.zeros(6), np.cumsum(imu[:, 1:7], axis=0)])
            history = np.diff(cumulative[idx], axis=0) / np.diff(idx)[:, None]
            x = np.array([features(history[max(0, k-300):k]) for k in range(100, len(history)+1, 100)])
            # Score only recorded truth samples at/before boundaries, never interpolated.
            j = np.searchsorted(tg, edges[::100], side="right") - 1
            valid_ref = edges[::100] - tg[j] <= 2_000_000
            paired = valid_ref[:-1] & valid_ref[1:]
            xyz = gt[j, 1:4]
            target = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)
            xyz[~valid_ref] = np.nan
            target[~paired] = np.nan
            np.savez_compressed(out / (name + ".imu.npz"), x=x, imu100=history.astype("f4"))
            np.savez_compressed(out / (name + ".labels.npz"), distance=target, xyz=xyz - xyz[0])
            coverage[name] = {"total_seconds": n, "missing_reference_pairs": int(sum(~paired))}
            print(split, site, name, coverage[name], flush=True)
    write(OUTPUT / "coverage.json", coverage)
    write(OUTPUT / "hashes.json", hashes)


def dataset(split):
    x, y, groups = [], [], []
    for name in STATIONS[split][1]:
        with np.load(OUTPUT / split / (name + ".imu.npz"), allow_pickle=False) as f:
            x.append(f["x"])
        with np.load(OUTPUT / split / (name + ".labels.npz"), allow_pickle=False) as f:
            y.append(f["distance"])
        groups.append(np.repeat(name, len(y[-1])))
    y = np.concatenate(y)
    valid = np.isfinite(y)
    return np.vstack(x)[valid], y[valid], np.concatenate(groups)[valid]


def fit(x, y):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    scale = StandardScaler().fit(x)
    tx = scale.transform(x)
    norm = {"mean": scale.mean_.tolist(), "scale": scale.scale_.tolist()}
    with threadpool_limits(limits=1):
        linear = Ridge(alpha=30.).fit(tx, y)
        yield {"type": "ridge", **norm, "coef": linear.coef_.tolist(), "b": float(linear.intercept_)}
        forest = ExtraTreesRegressor(n_estimators=64, max_leaf_nodes=32,
                                     min_samples_leaf=6, random_state=SEED, n_jobs=1).fit(x, y)
        trees = []
        for est in forest.estimators_:
            t = est.tree_
            trees.append([t.children_left.tolist(), t.children_right.tolist(), t.feature.tolist(),
                          t.threshold.tolist(), t.value[:, 0, 0].tolist()])
        yield {"type": "extra_trees", "trees": trees}
        net = MLPRegressor(hidden_layer_sizes=(24, 12), activation="relu", solver="adam", alpha=.1,
                           random_state=SEED, max_iter=400, batch_size=64,
                           learning_rate_init=.003).fit(tx, y)
        yield {"type": "mlp", **norm, "weights": [w.tolist() for w in net.coefs_],
               "bias": [b.tolist() for b in net.intercepts_]}


def predict(x, model):
    if model["type"] == "extra_trees":
        out = np.zeros(len(x))
        x32 = x.astype("f4")
        for left, right, feature, threshold, value in model["trees"]:
            for i, row in enumerate(x32):
                node = 0
                while left[node] >= 0:
                    node = left[node] if float(row[feature[node]]) <= threshold[node] else right[node]
                out[i] += value[node]
        return np.maximum(0, out / len(model["trees"]))
    a = (x - model["mean"]) / model["scale"]
    if model["type"] == "ridge":
        out = a @ model["coef"] + model["b"]
    elif model["type"] == "mlp":
        for w, b in zip(model["weights"], model["bias"]):
            a = np.maximum(0, a @ w + b)
        out = a[:, 0]
    else:
        raise ValueError("Unknown model")
    return np.maximum(0, out)


def summary(y, groups, predicted, train_median):
    def scores(p):
        error = np.abs(y - p)
        return {"MAE_m": float(error.mean()), "P90_m": float(np.quantile(error, .9)),
                "session_macro_MAE_m": float(np.mean([error[groups == g].mean()
                                                      for g in np.unique(groups)]))}
    if not np.all(np.isfinite(predicted)):
        raise ValueError("Missing prediction")
    return {"seconds": len(y), "sessions": len(np.unique(groups)), "predicted": scores(predicted),
            "always_still": scores(0.), "training_median": scores(train_median)}


def train():
    if (OUTPUT / "test_started.json").exists():
        raise RuntimeError("This benchmark is consumed. Gather another independent test cohort.")
    x, y, _ = dataset("train")
    vx, vy, vg = dataset("val")
    med = float(np.median(y))
    models = list(fit(x, y))
    validation = {m["type"]: summary(vy, vg, predict(vx, m), med) for m in models}
    selected = min(models, key=lambda m: validation[m["type"]]["predicted"]["MAE_m"])
    write(WEIGHTS, selected, indent=None)
    manifest = {"research_task": "1s horizontal displacement magnitude (metres), head-mounted",
                "seed": SEED, "station_splits": STATIONS, "train_seconds": len(y),
                "train_median_m": med, "val": validation, "selected": selected["type"],
                "coverage": read(OUTPUT / "coverage.json"),
                "weights_sha256": digest(WEIGHTS), "script_sha256": digest(Path(__file__)),
                "raw_manifest_sha256": digest(OUTPUT / "hashes.json")}
    write(SUMMARY, manifest)
    print(json.dumps(validation, indent=2), "Selected", manifest["selected"])


def test():
    report = read(SUMMARY)
    if ("test" in report or digest(WEIGHTS) != report["weights_sha256"]
            or digest(Path(__file__)) != report["script_sha256"]
            or digest(OUTPUT / "hashes.json") != report["raw_manifest_sha256"]):
        raise ValueError("Already tested or model, code, inputs changed")
    with (OUTPUT / "test_started.json").open("x", encoding="utf-8") as f:
        json.dump({"model_sha256": report["weights_sha256"]}, f)
    x, y, groups = dataset("test")
    report["test"] = summary(y, groups, predict(x, read(WEIGHTS)), report["train_median_m"])
    write(SUMMARY, report)
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "train", "test"))
    args = parser.parse_args()
    {"prepare": prepare, "train": train, "test": test}[args.action]()
