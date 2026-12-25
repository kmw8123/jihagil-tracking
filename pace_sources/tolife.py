"""TOLIFE pilot schema only. Remaining participants and pooled reference tables stay sealed."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .fetch_tolife import SIZE, archive

HERE = Path(__file__).resolve().parent
PACES = ("slow", "medium", "fast")
HEADERS = {
    "accelerometer.csv": "Time,Acc_X,Acc_Y,Acc_Z",
    "orientation.csv": "Time,Azimuth,Pitch,Roll",
    "ref_speed.csv": "Time,Speed",
}


def require(ok):
    if not ok:
        raise ValueError("Unexpected pilot format")


@dataclass(frozen=True, repr=False)
class Pilot:
    pace: str
    acceleration: np.ndarray
    orientation: np.ndarray
    reference: np.ndarray


def _development_keys(z):
    # Parse ZIP directory metadata only. The pooled distance file is never opened.
    people = set()
    items = {}
    for info in z.infolist():
        if info.is_dir():
            continue
        fields = info.filename.split("/")
        if len(fields) < 5 or fields[0] != "data" or not fields[2].isdigit():
            continue
        if fields[1] == "wearables" and fields[3] == "Phone":
            require(len(fields) == 6 and fields[-1] in ("accelerometer.csv", "orientation.csv"))
        elif fields[1] == "reference":
            require(len(fields) == 5 and fields[-1] == "ref_speed.csv")
        else:
            continue
        person = int(fields[2])
        people.add(person)
        require(fields[-2] in [pace + "_pace" for pace in PACES])
        key = (person, fields[-2][:-5], fields[-1])
        require(key not in items)
        items[key] = info
    require(len(people) == 20 and len(items) == 20 * len(PACES) * len(HEADERS))
    for person in sorted(people)[:2]:
        for pace in PACES:
            yield pace, [items[(person, pace, name)] for name in HEADERS]


def _read(z, info, header):
    require(info.file_size < 10_000_000)
    with z.open(info) as f:
        require(f.readline().decode("utf8").strip() == header)
        values = np.loadtxt(f, delimiter=",")
    require(values.ndim == 2 and values.shape[1] == len(header.split(",")) and
            np.isfinite(values).all() and values[0, 0] == 0 and np.all(np.diff(values[:, 0]) > 0))
    return values


def _pilot(z):
    for pace, keys in _development_keys(z):
        yield Pilot(pace, *(_read(z, info, head) for info, head in zip(keys, HEADERS.values())))


def pilot():
    """Only 2 prespecified development participants. Columns are untouched, clocks unaligned."""
    with ZipFile(archive()) as z:
        yield from _pilot(z)


def bounds(v):
    return [round(float(min(v)), 6), round(float(max(v)), 6)]


def scan(records):
    require(len(records) == 6)
    doc = {"archiveBytes": SIZE, "developmentPeople": 2, "developmentWalks": 6,
           "sealedPeople": 18, "sealedWalks": 54, "phoneGyroscope": False}
    for name in ("acceleration", "orientation", "reference"):
        times = [getattr(b, name)[:, 0] for b in records]
        intervals = [np.diff(clock) for clock in times]
        doc[name] = {
            "rows": bounds([len(t) for t in times]),
            "endSeconds": bounds([t[-1] for t in times]),
            "medianStepMs": bounds([np.median(d) * 1000 for d in intervals]),
            "maxStepMs": bounds([np.max(d) * 1000 for d in intervals]),
            "gapsOver50ms": sum(int((d > .0500001).sum()) for d in intervals)}
    doc["medianAccelNorm"] = bounds([np.median(np.linalg.norm(b.acceleration[:, 1:], axis=1))
                                     for b in records])
    doc["accelEndMinusReferenceEndS"] = bounds([b.acceleration[-1, 0] - b.reference[-1, 0]
                                                for b in records])
    doc["source"] = {f: sha256((HERE / f).read_text("utf8").encode()).hexdigest()
                     for f in ("TOLIFE_PLAN.md", "tolife.py", "fetch_tolife.py")}
    return doc


if __name__ == "__main__":
    report = scan(list(pilot()))
    out = HERE / "pilot.json"
    if out.exists():
        require(json.loads(out.read_text("utf8")) == report)
    else:
        with out.open("x", encoding="utf8", newline="\n") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    print(report)
