"""Local training records only, with an independently pinned selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import zlib

from .source import MAX_DISK, MAX_NETWORK, Ranges, SITES, member, require, root


PIN = {
    "universityB": "1c9b02b1ef0073c7b49a5f3e1ebdb0a3dbfd316dcab5f719087ac29a9e6b95e0",
    "officeC": "249a7423e2b9ae7bb6d16317eb8f18a34178671878acb08eacb81e8b8fe9b40c",
}


def targets(site):
    rows = json.loads((root() / site / "selection.json").read_text(encoding="utf-8"))["targets"]
    require(hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() == PIN[site],
            "Unexpected selection, stop before accessing data")
    return rows


def path(site, ordinal):
    return root() / site / "train" / f"{ordinal:03d}.hdf5"


def verify(file, row):
    return file.stat().st_size == row["size"] and zlib.crc32(file.read_bytes()) == row["crc"]


def acquire(pair):
    site, rows = pair
    stream = Ranges(site)
    for ordinal, row in enumerate(rows, 1):
        file = path(site, ordinal)
        file.parent.mkdir(exist_ok=True)
        if file.exists():
            require(verify(file, row), "Stored record corrupted")
            continue
        data = member(stream, row)
        tmp = file.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(file)
        print(site, ordinal, len(data), flush=True)
    return stream.spent


def run(all_train=False):
    groups = {s: targets(s) for s in SITES}
    flat = [r for rows in groups.values() for r in rows]
    require(sum(r["size"] for r in flat) < MAX_DISK, "Disk budget")
    require(sum(r["span"] for r in flat) < MAX_NETWORK, "Network budget")
    if not all_train:
        groups = {s: rows[:1] for s, rows in groups.items()}
    with ThreadPoolExecutor(2) as executor:
        print("Acquired bytes", sum(executor.map(acquire, groups.items())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--all-train", action="store_true")
    run(cli.parse_args().all_train)
