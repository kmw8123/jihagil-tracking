"""Check timing, gravity, gyro orientation and the existing feature pipeline."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tracking import motion
from .acquire import path, targets, verify
from .source import SITES, require, root, save
from .walk import _read, encode_channels, matrix, reference


def inspect(f):
    channels = encode_channels(f)
    n = len(channels["GYRO"])
    obs = motion.encode(channels, 0.)
    require(np.isfinite(obs["X"]).all() and np.isnan(obs["p"]).all(), "Invalid features")
    q = Rotation.from_quat(matrix(f, "synced/rv", n, 4)[::10, [1, 2, 3, 0]])
    acc = channels["ACCE"][::10, 1:]
    acc_up = q.apply(acc)[:, 2] / np.maximum(1.e-6, np.linalg.norm(acc, axis=1))
    check = {"acc_up": float(np.median(acc_up))}
    if "synced/gravity" in f:
        gravity = matrix(f, "synced/gravity", n, 3)[::10]
        norm = np.linalg.norm(gravity, axis=1)
        up = q.apply(gravity)[:, 2] / norm
        check.update(gravity=float(np.median(norm)), up=float(np.median(up)))
    # 50 ms quaternion increments in device coordinates, compared with gyro.
    omega = (q[:-1].inv() * q[1:]).as_rotvec() / .05
    gyro = channels["GYRO"][::10, 1:]
    corr = [np.corrcoef(x, y)[0, 1] for x, y in zip(omega.T, (gyro[1:] + gyro[:-1]).T)]
    require(np.isfinite(corr).all(), "Undefined gyro agreement")
    diff = np.linalg.norm(omega - (gyro[1:] + gyro[:-1]) * .5, axis=1) * .05
    check.update(steps50=len(diff), discrepant30=int((diff > np.pi / 6).sum()))
    xy = reference(f)
    return {
        "samples": n, "seconds": channels["ACCE"][-1, 0],
        "reference_seconds_after_start": len(xy) - 1,
        "features": obs["X"].shape[1],
        "windows": len(obs["valid"]), "valid": int(obs["valid"].sum()),
        **check,
        "gyro_worst_axis_correlation": float(min(corr)),
        "horizontal_m": float(np.linalg.norm(np.diff(xy[:, 1:], axis=0), axis=1).sum()),
    }


def summarize(site, pilot):
    records = []
    selection = targets(site)
    for number, row in enumerate(selection[:1] if pilot else selection, 1):
        require(verify(path(site, number), row), "Bad training file CRC")
        with _read(site, number) as f:
            records.append(inspect(f))
    out = {"records": len(records)}
    for name in ("samples", "reference_seconds_after_start", "windows", "valid", "steps50", "discrepant30"):
        out[name] = sum(r[name] for r in records)
    out["feature_columns"] = sorted(set(r["features"] for r in records))
    for name in ("seconds", "horizontal_m"):
        out[name] = round(sum(r[name] for r in records), 3)
    out["gravity_available"] = sum("gravity" in r for r in records)
    out["gyro_worst_axis_below_0.8"] = sum(r["gyro_worst_axis_correlation"] < .8 for r in records)
    for name in ("gravity", "up", "acc_up", "gyro_worst_axis_correlation"):
        out[name + "_min_median_max"] = np.round(
            np.percentile([r[name] for r in records if name in r], [0, 50, 100]), 6).tolist()
    if not pilot:
        out["selection"] = json.loads((root() / site / "selection.json").read_text(
            encoding="utf-8"))["summary"]
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    result = {s: summarize(s, args.pilot) for s in SITES}
    if not args.pilot:
        save(Path(__file__).with_name("training.json"), result)
    print(json.dumps(result, indent=2))
