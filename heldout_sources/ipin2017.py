"""IPIN 2017 Track 3, official training and validation logs only."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request
import zipfile

import numpy as np

from .ipin2018 import ROOT, parse

SITE = ROOT / "2017"
PACKAGE = "2017_IPIN_Competition_Track03"
SOURCE = "https://doi.org/10.5281/zenodo.2823924"
URL = "https://zenodo.org/records/2823924/files/" + PACKAGE + ".zip?download=1"
SIZE = 169751873
SHA256 = "4c5c5c890a66760c9d809b0054cc401443f22c75731adfa327cb4545ff700377"


def verify(path):
    if path.stat().st_size != SIZE:
        raise ValueError("Unexpected archive size")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Archive checksum failed")


def archive():
    """Keep a single original ZIP outside the repository. Never unpack the archive."""
    path = ROOT / (PACKAGE + ".zip")
    if not path.exists():
        ROOT.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            tmp = Path(folder) / path.name
            with urllib.request.urlopen(URL, timeout=180) as incoming, tmp.open("xb") as f:
                while data := incoming.read(512 * 1024):
                    if f.tell() + len(data) > SIZE:
                        raise ValueError("Download exceeded expected size")
                    f.write(data)
            verify(tmp)
            tmp.replace(path)
    else:
        verify(path)
    return zipfile.ZipFile(path)


BASE = PACKAGE + "/01-Logfiles/"
FOLDERS = {"train": "01-Training/", "validation": "02-Validation/", "test": "03-Evaluation/"}
COUNTS = {"train": {"CAR": 9, "UJITI": 4, "UJIUB": 12},
          "validation": {"CAR": 3, "UJITI": 2, "UJIUB": 4}}


def split_members(names):
    """Only inspect names. Validate the full layout before opening any log."""
    names = tuple(names)
    parts = {k: sorted(n for n in names if n.startswith(BASE + token) and n.endswith(".txt"))
             for k, token in FOLDERS.items()}
    gt = {PACKAGE + f"/03-Evaluation/GT/GT_evaluation_logfile_{i:02}.csv" for i in range(1, 8)}
    if len(names) != len(set(names)) or len(parts["test"]) != 7 or not gt.issubset(names):
        raise ValueError("Unrecognized IPIN 2017 layout")
    for part, counts in COUNTS.items():
        expected = [b for b, count in counts.items() for _ in range(count)]
        if len(parts[part]) != len(expected) or not all(
            n.startswith(BASE + FOLDERS[part] + "logfile_" + b + "_") and
            "/" not in n[len(BASE + FOLDERS[part]):] and "\\" not in n
            for n, b in zip(parts[part], expected)
        ):
            raise ValueError("Unexpected development members")
    return parts


def building_of(name):
    """Look up building for an anonymized training/validation id."""
    part, _, suffix = name.partition("-")
    if part not in COUNTS or len(suffix) != 3 or not suffix.isdecimal():
        raise ValueError("Expected a development id")
    index = int(suffix)
    for building, count in COUNTS[part].items():
        if index < count:
            return building
        index -= count
    raise ValueError("Unknown development id")


def development(z, part):
    if part not in COUNTS:
        raise ValueError("Only training and validation are permitted")
    for i, member in enumerate(split_members(z.namelist())[part]):
        blob = z.read(member)
        yield f"{part}-{i:03}", parse(blob), hashlib.sha256(blob).digest()


def read_local(part, building=None):
    """As in ipin2018, optionally restricted to one venue. Do not mix local frames."""
    if part not in COUNTS or (building is not None and building not in COUNTS[part]):
        raise ValueError("Expected a development split and a known building")
    for i in range(sum(COUNTS[part].values())):
        name = f"{part}-{i:03}"
        if building is None or building == building_of(name):
            with np.load(SITE / part / (name + ".npz"), allow_pickle=False) as local:
                yield name, dict(local)


def prepare():
    """Materialize only six numeric arrays per recording in a private cache."""
    seen = set()
    summary = {}
    with archive() as z:
        for part in COUNTS:
            dest = SITE / part
            dest.mkdir(parents=True, exist_ok=True)
            stats = {b: dict(files=0, multilevel=0, levels=[], present=Counter(),
                             totals=Counter(), tied_times=0) for b in COUNTS[part]}
            for name, rows, digest in development(z, part):
                if digest in seen:
                    raise ValueError("Duplicate development recording")
                seen.add(digest)
                refs = rows["POSI"]
                if len(refs) < 2 or not np.array_equal(refs[:, 3], np.round(refs[:, 3])):
                    raise ValueError("Invalid POSI")
                building = building_of(name)
                record = stats[building]
                record["files"] += 1
                record["multilevel"] += int(np.ptp(refs[:, 3]) > 0)
                record["levels"] = sorted(set(record["levels"]) | set(map(int, refs[:, 3])))
                record["tied_times"] += int(np.sum(np.diff(refs[:, 0]) == 0))
                for key, values in rows.items():
                    record["present"][key] += int(len(values) > 0)
                    record["totals"][key] += len(values)
                target = dest / (name + ".npz")
                tmp = target.with_suffix(".partial")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, **rows)
                tmp.replace(target)
            summary[part] = stats
            print(part, json.dumps(stats), flush=True)
    result = dict(doi=SOURCE, archive_sha256=SHA256, splits=summary)
    (SITE / "development_counts.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    prepare()
