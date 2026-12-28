"""Audit only. Never open PING arrays, inspect drop-in labels or print series."""
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import zlib

import requests

ROOT = Path(os.environ["LOCALAPPDATA"]) / "Jihagil" / "walk-search-dec28b"
PING = "https://raw.githubusercontent.com/eshed1/PING/master/data.mat"
PING_SIZE = 3_518_721
PING_SHA = "45e36ddfb9a1c876b135233b9f3a215c61df133cba2e87116a9f3807eb26760e"
LAB = "https://zenodo.org/api/records/15046577/files/data.mat/content"
PREFIX = 12 * 1024 * 1024
PREFIX_SHA = "0a438738c622afdb18d66ab0b2d9448f974ed7ceb904a662dd7c9436973a42b2"
TOTAL = 164_549_874


def check(ok):
    if not ok:
        raise ValueError("source identity, size, or structure changed")


def fetch(name, url, size, partial=False):
    target = ROOT / name
    h = hashlib.sha256()
    if target.exists():
        check(target.stat().st_size == size)
        if not partial:
            # No access to a previously sealed archive.
            check((ROOT / "receipt.json").is_file())
            check(json.loads((ROOT / "receipt.json").read_text("utf8"))["ping_sha256"] == PING_SHA)
            return target, PING_SHA
        check(hashlib.sha256(target.read_bytes()).hexdigest() == PREFIX_SHA)
        return target, PREFIX_SHA
    headers = {"Accept-Encoding": "identity"}
    if partial:
        headers["Range"] = f"bytes=0-{size-1}"
    with requests.get(url, timeout=50, headers=headers, stream=True) as r:
        check(r.status_code == (206 if partial else 200))
        if partial:
            check(r.headers.get("Content-Range") == f"bytes 0-{size-1}/{TOTAL}")
        written = 0
        created = False
        try:
            with target.open("xb") as out:
                created = True
                for block in r.iter_content(65536):
                    written += len(block)
                    check(written <= size)
                    h.update(block)
                    out.write(block)
            check(written == size)
            check(h.hexdigest() == (PREFIX_SHA if partial else PING_SHA))
        except Exception:
            if created:
                target.unlink(missing_ok=True)
            raise
    return target, h.hexdigest()


def tag(raw, pos):
    typ, n = struct.unpack_from("<II", raw, pos)
    if typ >> 16:
        return typ & 65535, typ >> 16, pos + 4, pos + 8
    return typ, n, pos + 8, pos + 8 + ((n + 7) // 8) * 8


def matrix(raw, pos):
    typ, _, j, _ = tag(raw, pos)
    check(typ == 14)
    _, _, flags, j = tag(raw, j)
    _, n, shape, j = tag(raw, j)
    check(n == 8)
    _, _, _, j = tag(raw, j)
    return raw[flags], struct.unpack_from("<ii", raw, shape), j


def fields(raw, pos, masked=False):
    cls, dims, j = matrix(raw, pos)
    check(cls == 2 and dims == (1, 1))
    _, _, k, j = tag(raw, j)
    length = struct.unpack_from("<I", raw, k)[0]
    _, n, k, start = tag(raw, j)
    if masked:
        return n // length, start
    lookup = {}
    for offset in range(k, k+n, length):
        field = raw[offset:offset+length].split(b"\0", 1)[0].decode("ascii")
        lookup[field] = start
        start = tag(raw, start)[3]
    return lookup


def audit_lab(raw):
    check(raw.startswith(b"MATLAB 5.0") and struct.unpack_from("<I", raw, 128)[0] == 15)
    decoded = zlib.decompressobj().decompress(raw[136:], 18 * 1024 * 1024)
    count, first = fields(decoded, 0, masked=True)
    check(count == 20)
    acquisitions = fields(decoded, first)
    check(set(acquisitions) == {"TEST1", "TEST2"})
    required = ("Acceleration", "Gyroscope", "referenceHeight", "barometerRaw", "referenceTransitions")
    for trial in acquisitions.values():
        signals = fields(decoded, trial)
        cls, shape, j = matrix(decoded, signals["time"])
        check(cls == 6 and shape[0] == 1)
        n = shape[1]
        dtype, total, start, stop = tag(decoded, j)
        check(dtype == 9 and total == 8*n and stop <= len(decoded))
        # Only the relative cadence is checked. Do not read any signal or reference value.
        previous = None
        for (t,) in struct.iter_unpack("<d", memoryview(decoded)[start:start+total]):
            if previous is not None:
                check(math.isclose(t-previous, .01, abs_tol=1e-8))
            previous = t
        for key in required:
            _, dims, _ = matrix(decoded, signals[key])
            if key != "referenceTransitions":
                check(dims == (n, 3 if key in required[:2] else 1))
    return {"trial_headers_checked": len(acquisitions), "cadence_ms": 10,
            "participant_slots": count, "aligned_lengths": True}


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    part, digest = fetch("lab.mat.prefix", LAB, PREFIX, partial=True)
    info = audit_lab(part.read_bytes())
    _, ping_sha = fetch("ping-sealed.mat", PING, PING_SIZE)
    out = {"lab": info, "lab_prefix_sha256": digest, "ping_sha256": ping_sha,
           "ping_decoded_by_script": False, "stored_bytes": PING_SIZE + PREFIX}
    (ROOT / "receipt.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
