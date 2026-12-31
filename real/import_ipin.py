"""Offline rebuild of the de-identified IPIN 2 Hz corpus from eight official ZIPs."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from inertial import import_ipin as ipin
from . import benchmark, odometry
from .phone import align

EXTRA = {
    "2016": ("2791530", "9b78ab0aee9544450dc6351a0dad56dfa0b8e0b6f290fced05bbd8318f4a2791"),
    "2017": ("2823924", "4c5c5c890a66760c9d809b0054cc401443f22c75731adfa327cb4545ff700377"),
    "2019": ("3606765", "8bb47133b49b31c81f154d26e370546f65c3814ce8cd7bb00059741f19da1074"),
    "2021": ("5948678", "d27b04d8419d0c76f029e4a4f46d7eb068c7e6362249db77b0f22793c126dc30"),
    "2024": ("13931119", "1e340a7843af321f82aeb6272a200f1a0451355ecfa52fcd8f8e5262b1ef4572"),
}
YEARS = sorted(set(EXTRA) | set(ipin.SOURCES))


def verify(path, year):
    if year in ipin.SOURCES:
        return ipin.verify_archive(path, year)
    record, expected = EXTRA[year]
    if not path.is_file():
        raise FileNotFoundError(f"Need {path.name} from https://doi.org/10.5281/zenodo.{record}")
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"Wrong archive for IPIN {year}")


def roster():
    groups = {"train": [], "val": [], "test": []}
    for site, start, count in (("2018", 0, 22), ("2022", 22, 89),
                               ("2025", 111, 72), ("2016", 183, 6)):
        for i in range(count):
            groups["train"].append((f"{site}-{start+i}", site, i))
    for site, count in (("2019", 9), ("2024", 4)):
        groups["val"] += [(f"{site}-{i}", site, i) for i in range(count)]
    for site, start, count in (("CAR", 0, 3), ("UJITI", 3, 2), ("UJIUB", 5, 4)):
        groups["test"] += [(f"{site}-{i}", "2017", i) for i in range(start, start+count)]
    groups["test"] += [(f"UEX-{i}", "2021", i) for i in range(23)]
    return {name: sorted(items) for name, items in groups.items()}


def member(z, year, i):
    folder = ipin.archive_name(year)[:-4] + "/"
    if year in ipin.SOURCES:
        return ipin.members(z, year)[i], None
    if year == "2016":
        run, phone = (1, 2, 4)[i//2], 3 + i%2
        return folder + f"01-Logifles/01-Training/logfile_UAH_R{run}_S{phone}.txt", None
    if year == "2021":
        if i < 20:
            return folder + f"01-Logfiles/02-Validation/V{i//5+1:02d}_{i%5+1:02d}.txt", None
        j = i - 19
        return (folder + f"01-Logfiles/03-Evaluation/EvaluationRun{j:02d}.txt",
                folder + f"03-Evaluation/GT/GT_Track03_2021_Trial{j:02d}.csv")
    token = "(validation)/" if year == "2024" else "/02-Validation/"
    names = sorted(n for n in z.namelist() if token in n and n.endswith(".txt"))
    if len(names) != (4 if year == "2024" else 9):
        raise ValueError(f"IPIN {year} roster mismatch")
    return names[i], None


def parse(z, year, i):
    name, csv = member(z, year, i)
    blob = z.read(name)
    # These versions used the same norm test as 2018 for AHRS packets.
    schema = "2018" if year in {"2016", "2017", "2021", "2024"} else year
    raw = ipin.parse(blob, schema)
    y = raw.pop("POSI")
    if year == "2017" and not len(raw["AHRS"]):
        magnet = []
        for line in blob.splitlines():
            if line.startswith(b"MAGN;"):
                v = line.split(b";")
                try:
                    magnet.append([float(v[j]) for j in (1, 3, 4, 5)])
                except (ValueError, IndexError):
                    continue
        mag = np.array(magnet).reshape(-1, 4)
        mag = mag[np.isfinite(mag).all(1)]
        raw["MAGN"] = mag[np.argsort(mag[:, 0], kind="stable")]
    if csv:
        rows = (line.split(b",") for line in z.read(csv).splitlines() if line.strip())
        y = np.array([[float(v[j]) for j in (0, 2, 1, 3)] for v in rows if float(v[4]) > 0])
    return raw, y


def transform(raw, markers, year, params=None):
    """The encoder sees the known start only. No later target enters a sensor transform."""
    start = markers[0].copy()
    ticks = odometry.encode(raw, start, params)
    # Reconstruct the full sensor trace before cropping the historical training window.
    ticks["raw"] = odometry.trajectory(ticks)
    t = ticks["t"]
    dt = markers[:, 0] - start[0]
    xy = ((markers[:, 2] - start[2]) * (111320*np.cos(np.deg2rad(start[1])))
          + 1j * (markers[:, 1] - start[1])*111320)
    if year not in {"2017", "2021"}:
        # Match historical training folds. Keep the last marker per closed sensor tick.
        idx = (t + start[0]).searchsorted(markers[:, 0], side="right") - 1
        keep = np.r_[np.diff(idx) > 0, True]
        dt, xy = t[idx[keep]], xy[keep]
        if year != "2024":
            ticks = {k: v[:idx[-1]+1] for k, v in ticks.items()}
            ticks["t"] = np.arange(idx[-1]+1)*.5
    fixes, _ = align(ticks["t"], raw["GNSS"], start)
    sensors = dict(**ticks, rx=fixes["index"], rxz=fixes["z"], rxa=fixes["acc"])
    return sensors, {"time_s": dt[1:], "xy": xy[1:]}


def pack(out, split, records):
    """Allowed fields only. Never serialize absolute clocks, positions, devices or radio IDs."""
    keys, sensors, labels = [], {}, {}
    for key, a, y in records:
        if set(a) != set(odometry.CHANNELS + ["peaks", "rx", "rxz", "rxa", "t", "raw"]):
            raise ValueError("Invalid sensor schema")
        if set(y) != {"time_s", "xy"}:
            raise ValueError("Invalid label schema")
        for data, bundle in ((a, sensors), (y, labels)):
            for k, v in data.items():
                if v.dtype.kind not in "bciuf" or not np.isfinite(v).all():
                    raise ValueError(f"Bad field {k}")
                bundle.setdefault(k, []).append(v)
                if k in ("t", "rx", "time_s"):
                    bundle.setdefault("n_"+k, []).append(np.array([len(v)], np.int32))
        keys.append(key)
    result = dict(walks=keys)
    for name, data in [("sensors", sensors), ("labels", labels)]:
        path = out / f"{split}-{name}.npz"
        np.savez_compressed(path, **{k: np.concatenate(data[k]) for k in sorted(data)})
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def generate(archives, items, params=None):
    for n, (key, year, i) in enumerate(items):
        if n % 10 == 0:
            print(f"{n+1}/{len(items)} {key}", flush=True)
        raw, markers = parse(archives[year], year, i)
        yield key, *transform(raw, markers, year, params)


def convert(root, out, params=None):
    if out.exists():
        raise FileExistsError(f"Use a new directory: {out}")
    sources = {year: root / ipin.archive_name(year) for year in YEARS}
    for year, path in sources.items():
        verify(path, year)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp, ExitStack() as stack, threadpool_limits(limits=1):
        archives = {k: stack.enter_context(ZipFile(p)) for k, p in sources.items()}
        work = Path(tmp) / "field"
        work.mkdir()
        manifest = {}
        for split, items in roster().items():
            manifest[split] = pack(work, split, generate(archives, items, params))
        benchmark.save_json(work / "manifest.json", manifest)
        for name in manifest:
            group = benchmark.Corpus(name, work)
            group.label(0, group.ticks[0]["t"])
        work.rename(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archives", type=Path, help="directory with eight unmodified Zenodo ZIPs")
    cli.add_argument("destination", type=Path, help="new feature directory")
    cli.add_argument("--encoder", type=Path, help="optional replacement CNN-GRU weights")
    args = cli.parse_args()
    params = None if args.encoder is None else odometry.infer.weights(args.encoder)
    convert(args.archives, args.destination, params)
