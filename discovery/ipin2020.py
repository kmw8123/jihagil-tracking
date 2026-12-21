"""UJI Library 2020. Training and validation ingestion with a separate scorer API."""
from pathlib import Path
import hashlib
import os
import re
import shutil
import urllib.request
import zipfile

import numpy as np

from tracking.source import dump, parse, sha, ROOT

YEAR = "2020"
CACHE = Path(os.getenv("JIHAGIL_DATA", ROOT.parent / "station-guide/research/tracking-95-cache")).resolve()
if CACHE == ROOT or ROOT in CACHE.parents:
    raise ValueError("Set JIHAGIL_DATA outside the repository")
SITE = CACHE / YEAR
PACKAGE = "2020_IPIN_Competition_Track03"
URL = f"https://zenodo.org/records/4314992/files/{PACKAGE}.zip"
SHA256 = "d8d15b51e440eb53b86e575fa809bd8acde7521cee4af77851201dfe9e714411"
BASE = PACKAGE + "/01-Logfiles/"
GT_PATH = PACKAGE + "/03-Evaluation/GT/GT_Track03.csv"


def archive():
    filename = CACHE / (PACKAGE + ".zip")
    if not filename.exists():
        filename.parent.mkdir(parents=True, exist_ok=True)
        partial = filename.with_suffix(".partial")
        with urllib.request.urlopen(URL, timeout=180) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        if sha(partial) != SHA256:
            raise ValueError("Downloaded 2020 archive checksum mismatch")
        partial.replace(filename)
    if sha(filename) != SHA256:
        raise ValueError("Local 2020 archive checksum mismatch")
    return zipfile.ZipFile(filename)


def split_members(names):
    paths = set(names)
    by_part = {k:sorted(n for n in paths if n.startswith(BASE + token) and n.lower().endswith(".txt"))
               for k, token in (("train", "01-Training/"), ("validation", "02-Validation/"),
                                ("test", "03-Evaluation/"))}
    if [len(by_part[k]) for k in ("train","validation","test")] != [78, 13, 1] or GT_PATH not in paths:
        raise ValueError("Unexpected 2020 split layout")
    return by_part


def prepare():
    manifest = {"year": YEAR, "source": "https://doi.org/10.5281/zenodo.4314992",
                "archive_sha256": SHA256, "splits": {}}
    counts = {}
    with archive() as z:
        parts = split_members(z.namelist())
        for part in ("train", "validation"):
            dst = SITE / part
            dst.mkdir(parents=True, exist_ok=True)
            rows = manifest["splits"][part] = []
            levels = set()
            totals = dict.fromkeys(("ACCE", "GYRO", "PRES", "GNSS", "POSI"), 0)
            present = dict.fromkeys(totals, 0)
            multilevel = 0
            for i,n in enumerate(parts[part]):
                ident = f"{part}-{i:03}"
                blob = z.read(n)
                source_hash = hashlib.sha256(blob).hexdigest()
                data = parse(blob)
                refs = data["POSI"]
                if len(refs)<2 or not np.all(np.isfinite(refs)) or not np.all(np.diff(refs[:,0])>0):
                    raise ValueError(f"Check original POSI format for {ident}")
                rows.append({"id": ident, "source_id": hashlib.sha256(n.encode()).hexdigest(),
                             "sha256": source_hash, "samples": {k:len(t) for k,t in data.items()}})
                levels.update(refs[:,3].tolist())
                multilevel += int(np.ptp(refs[:,3])>0)
                for k,v in data.items():
                    totals[k] += len(v)
                    present[k] += int(bool(len(v)))
                target = dst / (ident + ".npz")
                temp = target.with_suffix(".partial")
                with temp.open("wb") as f:
                    np.savez(f, **data)
                temp.replace(target)
                if i % 16 == 0:
                    print(ident, rows[-1]["samples"], flush=True)
            counts[part] = {"files":len(rows), "totals":totals, "present":present,
                            "levels":sorted(levels), "multilevel":multilevel}
            print(part,counts[part],flush=True)
        left, right = [{v["sha256"] for v in manifest["splits"][k]} for k in ("train","validation")]
        if left.intersection(right):
            raise ValueError("Overlap between training and validation")
        manifest["splits"]["test"] = [{"id": "test-000",
            "source_id": hashlib.sha256(parts["test"][0].encode()).hexdigest()}]
    dump(SITE/"splits.json", manifest)
    dump(SITE/"development_counts.json", counts)
    return counts


def scoring_refs(archive, n):
    """For the frozen model only. Not called during preparation or validation."""
    if n not in split_members(archive.namelist())["test"]:
        raise ValueError("Not the designated 2020 evaluation member")
    text = archive.read(GT_PATH).decode("utf-8-sig")
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = re.split(r"[,;\s]+", line.strip())
        try:
            values = [float(v) for v in fields[:4]]
        except ValueError:
            if not rows and re.search("time|longitude|latitude",line,re.I):
                continue
            raise
        if len(values)<4:
            raise ValueError("Missing evaluation columns")
        rows.append(values)
    q = np.array(rows, dtype=float)
    if len(q)!=82 or not np.isfinite(q).all() or not np.all(np.diff(q[:,0])>0):
        raise ValueError("Check GT count, timestamps or column layout")
    # Official evaluateCompetitor2020.m computes the 2 Hz index using this epoch.
    q[:,0] = (q[:,0] - 1594203133000.) / 1000.
    if q[0,0] < 0 or q[-1,0] > 86400:
        raise ValueError('Unexpected GT clock')
    return q[:, [0,2,1,3]]


if __name__ == "__main__":
    prepare()
