"""IPIN 2018 Track 3. Development parser only. No evaluation/GT reader."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile

import numpy as np

from tracking.source import parse as parse_base


REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("JIHAGIL_DATA", REPO.parent / "station-guide/research/tracking-95-cache")).resolve() / "heldout_sources"
if ROOT == REPO or REPO in ROOT.parents:
    raise ValueError("Use a private JIHAGIL_DATA directory outside the repository")
YEAR = "2018"
SITE = ROOT / YEAR
PACKAGE = "2018_IPIN_Competition_Track03"
URL = "https://zenodo.org/records/2823964/files/" + PACKAGE + ".zip?download=1"
SIZE = 81310838
SHA256 = "328f7f547ec2fe9aa6cebdbb83c1f300e131be861ffeb081441d54e9a864d4be"
SOURCE = "https://doi.org/10.5281/zenodo.2823964"
BASE = PACKAGE + "/01-Logfiles/"
GT_PATH = PACKAGE + "/03-Evaluation/GT/GroundTruth_Track3.csv"
FOLDERS = {"train": "01 - Training/", "validation": "02 - Validation/", "test": "03 - Test/"}


def verify(path):
    if path.stat().st_size != SIZE:
        raise ValueError("Unexpected package size")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected package checksum")


def archive():
    """Verify the published ZIP as bytes. Do not extract members to disk."""
    path = ROOT / (PACKAGE + ".zip")
    if not path.exists():
        ROOT.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".partial")
        with urllib.request.urlopen(URL, timeout=150) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        verify(tmp)
        tmp.replace(path)
    else:
        verify(path)
    return zipfile.ZipFile(path)


def split_members(names):
    """Inspect names only. The name of an evaluation trial is not its contents."""
    names = tuple(names)
    parts = {k: sorted(n for n in names if n.startswith(BASE + token) and n.endswith(".txt"))
             for k, token in FOLDERS.items()}
    if (len(names) != len(set(names)) or list(map(len, parts.values())) != [22, 15, 1]
            or names.count(GT_PATH) != 1):
        raise ValueError("Unrecognized release layout")
    return parts


def parse(blob):
    """Use app receipt times. The published raw file headers define the columns."""
    rows = parse_base(blob)
    rot = []
    for line in blob.splitlines():
        if not line.startswith(b"AHRS;"):
            continue
        fields = line.split(b";")
        try:
            rot.append([float(fields[i]) for i in (1, 6, 7, 8)])
        except (ValueError, IndexError):
            continue
    a = np.asarray(rot, float).reshape(-1, 4)
    a = a[np.isfinite(a).all(axis=1) & ((a[:, 1:]**2).sum(axis=1) < 1.003)]
    rows["AHRS"] = a[np.argsort(a[:, 0], kind="stable")]
    return rows


def development(z, part):
    if part not in ("train", "validation"):
        raise ValueError("Only training and validation are permitted")
    for i, member in enumerate(split_members(z.namelist())[part]):
        blob = z.read(member)
        yield f"{part}-{i:03}", parse(blob), hashlib.sha256(blob).digest()


def read_local(part):
    if part not in ("train", "validation"):
        raise ValueError("Only training and validation are permitted")
    for name in sorted((SITE/part).glob(f"{part}-*.npz")):
        with np.load(name, allow_pickle=False) as z:
            yield name.stem, dict(z)


def prepare():
    seen = set()
    result = {"doi": SOURCE, "archive_sha256": SHA256, "splits": {}}
    with archive() as z:
        for part in ("train", "validation"):
            dest = SITE / part
            dest.mkdir(parents=True, exist_ok=True)
            present, totals, levels = {}, {}, set()
            files = multi = nonmonotonic = 0
            for name, rows, digest in development(z, part):
                if digest in seen:
                    raise ValueError("Repeated input in development recordings")
                seen.add(digest)
                refs = rows["POSI"]
                if not len(refs) or not np.array_equal(refs[:,3], np.round(refs[:,3])):
                    raise ValueError("Check POSI column mapping")
                nonmonotonic += int(np.any(np.diff(refs[:,0]) <= 0))
                multi += int(np.ptp(refs[:,3]) > 0)
                levels.update(map(int, refs[:,3]))
                for key, arr in rows.items():
                    totals[key] = totals.get(key, 0) + len(arr)
                    present[key] = present.get(key, 0) + bool(len(arr))
                target = dest / (name + ".npz")
                tmp = target.with_suffix(".partial")
                with tmp.open("wb") as f:
                    np.savez(f, **rows)
                tmp.replace(target)
                files += 1
            result["splits"][part] = dict(files=files, levels=sorted(levels), multilevel=multi,
                                        files_with_tied_reference_times=nonmonotonic,
                                        totals=totals, present=present)
            print(part, result["splits"][part], flush=True)
    (SITE/"development_counts.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    prepare()
