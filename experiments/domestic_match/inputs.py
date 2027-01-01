"""Read a private, explicit local walk manifest. Keep the CSV and ZIPs off Git.

Use a trusted UTF-8 CSV with the exact HEADER below. Paths may be absolute or
relative to the manifest. One ZIP per recording, one row per alias. Blank start
fields mean unknown. The digest is SHA-256 of the entire original ZIP. Always
preserve alias-to-record assignments when moving files. File and row order do
not determine that assignment. Registration times are in seconds.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import re
from zipfile import BadZipFile
from zlib import error as ZlibError

from recorder.trajectory import io
from experiments.domestic_anchors.matching import Start


HEADER = ("alias", "site", "file", "sha256", "start_floor", "start_group",
          "register_at", "role")
ROLES = frozenset({"train", "val", "test", "recent", "interrupted"})


@dataclass(frozen=True)
class Record:
    site: str = field(repr=False)
    path: Path = field(repr=False)
    start: Start = field(repr=False)
    register_at: float
    role: str


def _archive(base: Path, filename: str, digest: str):
    # Local files only. Never pass an input through a shell or fetch a URL.
    name = filename.replace("\\", "/")
    if not name or name.startswith("//") or "://" in name:
        raise ValueError
    path = (base / name).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".zip":
        raise ValueError
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError
    source, = io.sources(path)
    return path, io.metadata(source)


def read_inputs(csv_path: str | Path) -> dict[str, Record]:
    """Verify local bytes, recording IDs and split isolation. Return alias order.

    Recent walks belong to the test split. Interrupted controls are checked
    but take no part in a split. Exceptions omit paths and private metadata.
    """
    records = {}
    sites = {}
    aliases, digests, sessions = set(), set(), set()
    try:
        manifest = Path(csv_path).resolve(strict=True)
        stream = manifest.open(encoding="utf-8-sig", newline="")
    except (OSError, RuntimeError, ValueError):
        raise ValueError("Cannot open private input manifest") from None
    with stream:
        reader = csv.reader(stream, strict=True)
        try:
            if tuple(next(reader, ())) != HEADER:
                raise ValueError("Expected columns " + ",".join(HEADER))
            for row in reader:
                if not row:
                    continue
                where = f"Private manifest line {reader.line_num}"
                if len(row) != len(HEADER):
                    raise ValueError(where + " has incorrect field count")
                alias, site, name, digest, floor, group, seconds, role = (
                    value.strip() for value in row)
                try:
                    io.identifier(alias)
                    io.identifier(site)
                    register_at = float(seconds)
                    if not math.isfinite(register_at) or register_at < 0:
                        raise ValueError
                    if role not in ROLES or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                        raise ValueError
                    if not (floor + group).isprintable():
                        raise ValueError
                except ValueError:
                    raise ValueError(where + " has invalid metadata") from None
                digest = digest.lower()
                if alias.casefold() in aliases or digest in digests:
                    raise ValueError(where + " repeats an alias or recording")
                try:
                    path, meta = _archive(manifest.parent, name, digest)
                except (OSError, BadZipFile, KeyError, ValueError, RuntimeError, EOFError, ZlibError):
                    raise ValueError(where + " failed ZIP, SHA-256 or session checks") from None
                session = meta["session_id"].casefold()
                if session in sessions:
                    raise ValueError(where + " repeats a recording ID")
                if role == "interrupted":
                    if meta["status"] != "interrupted":
                        raise ValueError(where + " is not an interrupted control")
                else:
                    if meta["status"] != "complete" or register_at >= meta["duration_ns"] / 1e9:
                        raise ValueError(where + " has invalid status or registration time")
                    split = "test" if role == "recent" else role
                    if sites.setdefault(site.casefold(), (site, split)) != (site, split):
                        raise ValueError(where + " has inconsistent site spelling or split overlap")
                aliases.add(alias.casefold())
                digests.add(digest)
                sessions.add(session)
                records[alias] = Record(site, path, Start(floor or None, group or None),
                                        register_at, role)
        except (OSError, UnicodeError, csv.Error):
            raise ValueError("Invalid private manifest encoding or CSV format") from None
    if not records:
        raise ValueError("Empty private input manifest")
    return dict(sorted(records.items()))
