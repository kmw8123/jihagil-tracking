"""Explicit opt-in download of the original CC BY 4.0 research archive, outside the project."""
import argparse
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

URL = "https://zenodo.org/api/records/11091279/files/data.zip/content"
EXPECTED = "c9633d14fef3b82f5fb4719697822635"
SIZE = 100_128_496


def verify(path):
    if not path.is_file() or path.stat().st_size != SIZE:
        raise ValueError("Expected the complete local TOLIFE archive")
    with path.open("rb") as fp:
        checksum = hashlib.file_digest(fp, lambda: hashlib.md5(usedforsecurity=False))
    if checksum.hexdigest() != EXPECTED:
        raise ValueError("Unexpected TOLIFE release")


def archive(download=False):
    path = Path(os.environ["LOCALAPPDATA"]) / "Jihagil" / "pace-11091279" / "data.zip"
    if path.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Local storage must be outside the research repository")
    if download and not path.exists():
        with urlopen(URL, timeout=100) as response:
            payload = response.read(SIZE + 1)
        if len(payload) != SIZE or hashlib.md5(payload, usedforsecurity=False).hexdigest() != EXPECTED:
            raise ValueError("Unexpected download size or checksum")
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as handle:
            handle.write(payload)
    verify(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    archive(parser.parse_args().download)
    print("Verified public archive", SIZE)
