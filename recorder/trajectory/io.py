"""Local reader. CSV and ZIP members are streamed without extraction."""
import csv
import hashlib
import io
import json
import math
import re
import zipfile
from array import array
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import numpy as np

FILES = {"session.json": 1, "imu.csv": 512, "pose.csv": 256, "location.csv": 32}
OPTIONAL = {"pose_clock.csv": 128, "events.csv": 2, "wifi_summary.csv": 16}
HEADERS = {
    "imu.csv": "t_ns,recv_ns,kind,x,y,z",
    "pose.csv": "t_ns,recv_ns,state,x,y,z,qx,qy,qz,qw,reason",
    "location.csv": "t_ns,recv_ns,provider,lat,lon,accuracy_m",
}
S = 1_000_000_000


def identifier(x):
    if not isinstance(x, str) or not re.fullmatch(r"[\w-][\w.-]{0,119}", x) or x.endswith("."):
        raise ValueError("Invalid session/station ID")
    return x


def records(path, header):
    if path is None:
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not rows.fieldnames or not set(header.split(",")) <= set(rows.fieldnames):
            raise ValueError("Expected metadata columns " + header)
        return list(rows)


def sources(path):
    path = Path(path)
    if path.is_dir():
        for meta in sorted(path.rglob("session.json")):
            yield meta.parent, None
        for archive in sorted(path.rglob("*")):
            if archive.is_file() and archive.suffix.lower() == ".zip":
                yield from sources(archive)
    else:
        try:
            with zipfile.ZipFile(path) as z:
                names = sorted(n[:-12] for n in z.namelist()
                               if PurePosixPath(n).name == "session.json")
        except (OSError, zipfile.BadZipFile):
            names = []
        for name in names or [""]:
            yield path, name


@contextmanager
def opened(source):
    path, prefix = source
    if prefix is None:
        for key, limit in {**FILES, **OPTIONAL}.items():
            p = path / key
            if key in OPTIONAL and not p.exists():
                continue
            if not p.is_file() or p.is_symlink() or p.stat().st_size > limit * 2**20:
                raise ValueError("Missing, linked or oversize " + key)
        yield lambda name: (path / name).open("rb")
    else:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if ".." in PurePosixPath(prefix).parts or prefix.startswith("/") or "\\" in prefix:
                raise ValueError("Unsafe archive prefix")
            for key, limit in {**FILES, **OPTIONAL}.items():
                item = prefix + key
                if key in OPTIONAL and item not in names:
                    continue
                if names.count(item) != 1 or z.getinfo(item).file_size > limit * 2**20:
                    raise ValueError("Duplicate, missing or oversize " + key)
            yield lambda name: z.open(prefix + name)


def metadata(source):
    with opened(source) as op, op("session.json") as f:
        m = json.loads(f.read().decode("utf-8-sig"))
    if not isinstance(m, dict) or m.get("schema") != "jihagil.walk.v2":
        raise ValueError("Expected jihagil.walk.v2")
    if m.get("platform") not in ("android", "ios") or m.get("status") not in (
            "complete", "interrupted", "error"):
        raise ValueError("Invalid platform/status")
    identifier(m.get("session_id"))
    d = m.get("duration_ns")
    if type(d) is not int or not (0 < d <= 12 * 3600 * S or (d == 0 and m["status"] == "interrupted")):
        raise ValueError("Invalid duration or over 12h")
    return m


def _rows(op, name, duration):
    with io.TextIOWrapper(op(name), encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        expected = HEADERS[name].split(",")
        header = next(rows, [])
        if header != expected and not (name == "pose.csv" and header == expected[:-1]):
            raise ValueError("Header mismatch " + name)
        for i, row in enumerate(rows, start=2):
            if len(row) != len(header):
                raise ValueError(f"{name} line {i}: width")
            try:
                t, recv = int(row[0]), int(row[1])
                if not 0 <= t <= recv <= duration:
                    raise ValueError
            except ValueError:
                raise ValueError(f"{name} line {i}: clock") from None
            yield t, recv, row[2], row[3:]


def _finite(values):
    v = [float(x) for x in values]
    if not all(map(math.isfinite, v)):
        raise ValueError("Nonfinite sensor measurement")
    return v


def _realtime(op, poses):
    try:
        with io.TextIOWrapper(op("pose_clock.csv"), encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f)
            n = 0
            for row in rows:
                if (n >= len(poses) or row["source"].lower() != "realtime"
                        or int(row["t_ns"]) != poses[n, 0] or int(row["recv_ns"]) != poses[n, 1]):
                    return False
                n += 1
            return 0 < n == len(poses)
    except (FileNotFoundError, KeyError, TypeError, AttributeError, ValueError):
        return False


def _marks(op, duration):
    try:
        with io.TextIOWrapper(op("events.csv"), encoding="utf-8-sig", newline="") as f:
            marks = [int(r["t_ns"]) for r in csv.DictReader(f) if r["kind"] == "waypoint"]
    except (FileNotFoundError, KeyError):
        return []
    if any(t < 0 or t > duration for t in marks):
        raise ValueError("Waypoint outside session")
    return marks


def _wifi(op, duration):
    # Optional aggregate snapshots only. Do not import identifiers or fills for iOS.
    rows = []
    try:
        f = op("wifi_summary.csv")
    except (FileNotFoundError, KeyError):
        return {}
    with io.TextIOWrapper(f, encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != "t_ns,recv_ns,count_24,count_5,count_6,strongest_dbm".split(","):
            raise ValueError("Invalid Wi-Fi summary")
        for row in reader:
            t, recv, a, b, c, best = map(int, row)
            if not (0 <= t <= recv <= duration and min(a,b,c) >= 0 and max(a,b,c) < 100000
                    and -128 <= best < 0 and (not rows or t > rows[-1][0])):
                raise ValueError("Invalid Wi-Fi snapshot")
            rows.append((t,recv,a,b,c,best))
    return dict(wifi_summary=np.array(rows,dtype=np.int64).reshape(-1,6))


def read(source, meta):
    d = meta["duration_ns"] or 12*3600*S
    buf = {k: array("d") for k in ("acc", "gyro", "mag", "baro", "pose")}
    loc = []
    with opened(source) as op:
        marks = _marks(op, d)
        wifi = _wifi(op, d)
        for t, recv, kind, v in _rows(op, "imu.csv", d):
            if kind not in ("acc", "gyro", "mag", "baro"):
                raise ValueError("Unknown IMU kind")
            vals = _finite(v[:1] if kind == "baro" else v)
            if (kind == "baro" and not 200 < vals[0] < 1200) or max(map(abs, vals)) > 1e6:
                raise ValueError("Sensor units/range")
            buf[kind].extend((t, recv, *vals))
        for t, recv, provider, v in _rows(op, "location.csv", d):
            lat, lon, acc = _finite(v)
            if provider not in ("gps", "network", "fused", "corelocation") or (
                    abs(lat) > 90 or abs(lon) > 180 or acc < 0):
                raise ValueError("Location metadata")
            loc.append((t, recv, lat, lon, acc, provider))
        for t, recv, state, vals in _rows(op, "pose.csv", d):
            if state not in ("tracking", "paused", "stopped"):
                raise ValueError("Unknown pose state")
            reason = vals[7].lower() if len(vals) > 7 else ""
            good = state == "tracking" and not any(x in reason for x in (
                "relocal", "reset", "interrupt", "lost", "initializ", "limited"))
            try:
                v = _finite(vals[:7]) if good else [math.nan] * 7
            except ValueError:
                good, v = False, [math.nan] * 7
            buf["pose"].extend((t, recv, int(good), *v))
        poses = np.frombuffer(buf["pose"], dtype="<f8").reshape(-1, 10)
        approximate = meta["platform"] == "android" and not _realtime(op, poses)
    data = {k: np.frombuffer(b, dtype="<f8").reshape(-1, {"pose": 10, "baro": 3}.get(k, 5))
            for k, b in buf.items()}
    for name, v in data.items():
        if (np.diff(v[:, 0]) <= 0).any():
            raise ValueError("Nonmonotonic measurement time " + name)
    # Fingerprint numerical measurements, independent of formatting and receipt lag.
    digest = hashlib.sha256()
    for k in ("acc", "gyro"):
        digest.update(data[k][:, (0, 2, 3, 4)].tobytes())
    locations = np.array([v[:5] for v in loc], np.float64).reshape(-1, 5)
    signals = dict(location_t_ns=locations[:, 0].astype(np.int64),
                   location_recv_ns=locations[:, 1].astype(np.int64),
                   location=locations[:, 2:], provider=np.array([v[5] for v in loc], dtype="U12"))
    signals.update(wifi)
    return data, signals, digest.hexdigest(), approximate, marks
