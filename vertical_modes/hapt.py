"""Single external evaluation of the frozen classifier, using raw HAPT intervals."""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

import joblib
import numpy as np

from .prepare import CACHE, features, sha, write
from .experiment import MODEL, hashes, predict, stats

URL = ("https://archive.ics.uci.edu/static/public/341/"
       "smartphone+based+recognition+of+human+activities+and+postural+transitions.zip")
SOURCE_SHA = "4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09"
ARCHIVE = CACHE / "hapt.zip"
STARTED = CACHE / "hapt_opened.json"
REPORT = CACHE / "hapt_results.json"
PUBLIC = Path(__file__).with_name("hapt_metrics.json")


def fetch():
    if not ARCHIVE.exists():
        tmp = ARCHIVE.with_suffix(".partial")
        with urllib.request.urlopen(URL, timeout=60) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if sha(tmp) != SOURCE_SHA:
            raise ValueError("Dataset checksum mismatch")
        tmp.replace(ARCHIVE)
    if sha(ARCHIVE) != SOURCE_SHA:
        raise ValueError("Dataset checksum mismatch")


def acquisitions(rows):
    """Merge adjacent same-activity labels within a recording regardless of the gap."""
    groups = defaultdict(list)
    for exp, user, label, start, end in rows.tolist():
        seq = groups[(exp, user)]
        assert start >= 1 and end >= start and 1 <= label <= 12
        if seq:
            assert start >= seq[-1][2]
        if seq and seq[-1][0] == label:
            seq[-1] = (label, seq[-1][1], end)
        else:
            seq.append((label, start, end))
    return groups


def evaluate():
    fetch()
    original = json.loads(PUBLIC.with_name("metrics.json").read_text(encoding="utf8"))
    saved = original["experiment"]["hashes"]
    if hashes() != saved:
        raise ValueError("Expected original model, labels and code")
    with zipfile.ZipFile(ARCHIVE) as z:
        rows = np.loadtxt(io.BytesIO(z.read("RawData/labels.txt")), dtype=int)
        groups = acquisitions(rows)
        assert len(groups) == 61 and len(set(rows[:, 1])) == 30
        labels = [r[0] for seq in groups.values() for r in seq]
        assert labels.count(2) == 181 and labels.count(3) == 180
        protocol = dict(dataset_sha256=SOURCE_SHA, model=saved["model"],
                        script=sha(Path(__file__)), participants=30, recordings=61,
                        labels=int(len(rows)), raw_up=int(sum(rows[:, 2] == 2)),
                        raw_down=int(sum(rows[:, 2] == 3)),
                        upstairs=labels.count(2), downstairs=labels.count(3),
                        other=len(labels) - labels.count(2) - labels.count(3))
        with STARTED.open("x", encoding="utf8") as handle:
            json.dump(protocol, handle)
        model = joblib.load(MODEL)
        x, y = [], []
        for (exp, user), seq in groups.items():
            data = []
            for key in ("acc", "gyro"):
                stem = f"RawData/{key}_exp{exp:02}_user{user:02}.txt"
                signal = np.loadtxt(io.BytesIO(z.read(stem)))
                if key == "acc":
                    signal *= 9.80665  # UCI documents acceleration in g.
                data.append(np.column_stack((np.arange(len(signal)) / 50, signal)))
            for action, start, end in seq:
                # Interpret sample indices as 1-based, inclusive. Unknown when data is missing.
                sensor = [s[start-1:end] for s in data]
                x.append(features(*sensor, np.empty((0, 2))))
                y.append({2: 1, 3: 2}.get(action, 0))
    pred = predict(model, np.array(x))
    protocol["results"] = stats(y, pred)
    write(REPORT, protocol)
    print(protocol["results"])


def export():
    from .audit import check
    data = json.loads(REPORT.read_text(encoding="utf8"))
    check(data["results"])
    assert data["results"]["detection"][1] == data["upstairs"] + data["downstairs"]
    assert data["results"]["false_alarm"][1] == data["other"]
    assert {k: v for k, v in data.items() if k != "results"} == json.loads(STARTED.read_text())
    write(PUBLIC, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("fetch", "evaluate", "export"))
    {"fetch": fetch, "evaluate": evaluate, "export": export}[parser.parse_args().action]()
