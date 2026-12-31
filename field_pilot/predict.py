"""Infer horizontal distances on walk.v2 sensor streams without using AR labels."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from recorder.trajectory import io
from .experiment import observations, predict
from .baseline import cnn, weights


def estimate(data, duration_ns, platform, config, checkpoint=None):
    if cnn.sha(checkpoint or cnn.HERE / "epoch-15.npz") != config["cnn_sha256"]:
        raise ValueError("Expected the same CNN checkpoint used when fitting this correction")
    x, valid = observations(data, duration_ns, platform, params=weights(checkpoint) if checkpoint else None)
    name = config["selected"]
    meters = predict(x, name, config["models"][name])
    return np.where(valid, meters, np.nan)


def run(source, output, model, checkpoint=None):
    src, = io.sources(source)
    meta = io.metadata(src)
    if meta["status"] != "complete" or meta["duration_ns"] < io.S:
        raise ValueError("Need one complete walk of at least 1 s")
    config = json.loads(model.read_text(encoding="utf8"))
    if config["synthetic"] and not meta.get("synthetic", False):
        raise ValueError("Demo weights cannot be used for real recordings")
    data = io.read(src, meta)[0]
    sensors = {k: data[k] for k in ("acc", "gyro", "baro")}
    meters = estimate(sensors, meta["duration_ns"], meta["platform"], config, checkpoint)
    with output.open("x", encoding="utf8", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["end_s", "distance_1s_m", "valid"])
        for i, d in enumerate(meters, 1):
            rows.writerow([i, round(float(d), 6) if np.isfinite(d) else "", int(np.isfinite(d))])
    print(dict(synthetic=bool(meta.get("synthetic", False)), seconds=len(meters),
               valid=int(np.isfinite(meters).sum()), valid_distance_m=round(float(np.nansum(meters)), 3)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--model", type=Path, default=Path(__file__).with_name("model.json"))
    cli.add_argument("--checkpoint", type=Path)
    args = cli.parse_args()
    run(args.source, args.output, args.model, args.checkpoint)
