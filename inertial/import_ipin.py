"""Build only the official IPIN Track 3 train NPZs from local Zenodo ZIPs.

Python >= 3.10 and NumPy. No downloads, Wi-Fi, BLE, validation or scoring data.
See docs/IPIN.md for sources and column definitions.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np


# (Zenodo record, training folder, count, archive SHA-256, reference array SHA-256)
SOURCES = {
    "2018": ("2823964", "01-Logfiles/01 - Training/", 22,
             "328f7f547ec2fe9aa6cebdbb83c1f300e131be861ffeb081441d54e9a864d4be",
             "572b98916ff6747d954d251ea91009f2d87f5cabd48e2d0a7e6af80c5d8f3cf4"),
    "2022": ("7612915", "01 Logfiles/01 IPIN2022_T3_TrainingData (training)/", 89,
             "9da6177ad77fd9cbc97c7cb499e94c7cd673251d3697ff02c189446a90def183",
             "8bb9d5ecd4dcde7201a34616bb815bf5c27b225d09ea21c915c682160074b2f3"),
    "2025": ("17087349", "01 Logfiles/01 - Training/", 72,
             "120049c79f0e75bb8de5cb01ce50e299b7b0c29e5b75bad7d88655bd167f2d77",
             "ea732a9f4718eb700c802e6c805d645cdaa4e18c314299d7d0932fb4f6f14f0f"),
}
COLUMNS = {
    b"ACCE": (1, 3, 4, 5), b"GYRO": (1, 3, 4, 5), b"PRES": (1, 3),
    b"POSI": (1, 3, 4, 5), b"GNSS": (1, 3, 4, 7), b"AHRS": (1, 6, 7, 8),
}


def archive_name(year):
    return f"{year}_IPIN_Competition_Track03.zip"


def verify_archive(path, year):
    record, _, _, expected, _ = SOURCES[year]
    if not path.is_file():
        raise FileNotFoundError(f"Need {path.name} from https://doi.org/10.5281/zenodo.{record}")
    h = sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"Unexpected ZIP checksum for {year}. Check the version and do not rezip.")


def members(z, year):
    _, folder, count, _, _ = SOURCES[year]
    prefix = archive_name(year)[:-4] + "/" + folder
    names = sorted(n for n in z.namelist() if n.startswith(prefix) and n.lower().endswith(".txt"))
    if len(names) != count or len(set(names)) != count:
        raise ValueError(f"Unexpected IPIN training split for {year}")
    return names


def parse(blob, year):
    rows = {tag: [] for tag in COLUMNS}
    for line in blob.splitlines():
        tag = line[:4]
        if tag not in COLUMNS or line[4:5] != b";":
            continue
        fields = line.split(b";")
        try:
            row = [float(fields[i]) for i in COLUMNS[tag]]
        except (ValueError, IndexError):
            continue
        rows[tag].append(row)
    result = {}
    for tag, records in rows.items():
        a = np.asarray(records, dtype=np.float64).reshape(-1, len(COLUMNS[tag]))
        a = a[np.isfinite(a).all(axis=1)]
        if tag == b"PRES":
            a = a[a[:, 1] > 0]
        elif tag == b"GNSS":
            a = a[(a[:, 3] > 0) & (np.abs(a[:, 1]) <= 90) & (np.abs(a[:, 2]) <= 180)]
        elif tag == b"AHRS" and year == "2018":
            a = a[(a[:, 1:] ** 2).sum(axis=1) < 1.003]
        result[tag.decode("ascii")] = a[np.argsort(a[:, 0], kind="stable")]
    return result


def records(path, year):
    """Fingerprint the floats themselves, independent of NPZ compression and metadata."""
    digest = sha256()
    with ZipFile(path) as z:
        for i, member in enumerate(members(z, year)):
            data = parse(z.read(member), year)
            for values in data.values():
                digest.update(len(values).to_bytes(8, "little"))
                digest.update(values.astype("<f8", copy=False).tobytes())
            yield f"train-{i:03}.npz", data
    if digest.hexdigest() != SOURCES[year][4]:
        raise ValueError(f"{year} training arrays differ from reference")


def convert(archives, out):
    """Validate inputs before conversion. Never overwrite an existing dataset."""
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    for year in SOURCES:
        verify_archive(archives / archive_name(year), year)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".ipin-") as scratch:
        staged = Path(scratch) / "train"
        for year in SOURCES:
            dest = staged / year
            dest.mkdir(parents=True)
            for name, arrays in records(archives / archive_name(year), year):
                with (dest / name).open("xb") as file:
                    np.savez(file, **arrays)
            print(year, SOURCES[year][2], "verified", flush=True)
        if out.exists():
            raise FileExistsError(out)
        staged.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True, help="Directory of three original ZIPs")
    parser.add_argument("--out", type=Path, required=True, help="New private output directory")
    args = parser.parse_args()
    convert(args.archives.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
