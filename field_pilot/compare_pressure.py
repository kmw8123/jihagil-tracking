"""Controlled replay of the old one-second limit on the fixed iOS test split."""
import argparse
import json
from pathlib import Path

import numpy as np

from recorder.trajectory import io
from .baseline import cnn, weights
from .experiment import read_split, read_walk, observations, errors, stats


def compare(manifest, lock, checkpoint=None):
    config = json.loads(Path(lock).read_text(encoding="utf8"))
    if cnn.sha(checkpoint or cnn.HERE / "epoch-15.npz") != config["cnn_sha256"]:
        raise ValueError("CNN mismatch")
    params = weights(checkpoint) if checkpoint else None
    seen, groups = set(), {}
    for row in read_split(manifest):
        source, = io.sources(row["file"])
        m = io.metadata(source)
        # Check all splits including IDs and duplicate measurements.
        walk = read_walk(row, seen, config["synthetic"], params=params)
        if walk is None or row["split"] != "test" or m["platform"] != "ios":
            continue
        data = io.read(source, m)[0]
        # In this module the only platform difference is barometer validity.
        old, valid = observations(data, m["duration_ns"], "android", params=params)
        np.testing.assert_array_equal(valid, walk["valid"])
        for name in dict.fromkeys(["cnn", config["selected"]]):
            for setting, x in [("1s", old), ("4s_recent_receipt", walk["x"])]:
                e = errors(dict(walk, x=x), name, config["models"][name])
                groups.setdefault(f"{name}_{setting}", []).append(e)
    if not groups:
        raise ValueError("No complete iOS recordings on the test split")
    return {k: stats(np.concatenate(v)) for k, v in groups.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("lock", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    args = cli.parse_args()
    print(json.dumps(compare(args.manifest, args.lock, args.checkpoint), indent=2))
