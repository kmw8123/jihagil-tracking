"""Exact byte ranges only. No signed URL or dataset record is published."""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import struct
import zipfile
import zlib

import requests


SITES = {"universityB": 2677207427, "officeC": 2031862181}
PREFIX = "https://www.dropbox.com/scl/fo/uux0twqk7gsgwdpljkahd/h/"
QUERY = "?dl=1&rlkey=0g8qi66jsl14ffbx6r7nfn3rx"
PARTS = ("train", "val", "test")
MAX_NETWORK = 2_900_000_000
MAX_DISK = 2_300_000_000


def root():
    return Path(os.environ['LOCALAPPDATA']) / "Jihagil" / "niloc"


def require(value, message):
    if not value:
        raise ValueError(message)


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class Ranges:
    """Never read a full archive when the remote server ignores Range."""
    def __init__(self, site):
        self.size = SITES[site]
        self.session = requests.Session()
        self.link = PREFIX + site + ".zip" + QUERY
        self.etag = None
        self.spent = 0

    def read(self, start, length):
        end = start + length - 1
        require(0 <= start <= end < self.size and length < 200_000_000, "Range outside archive")
        self.spent += length
        require(self.spent <= MAX_NETWORK, "Network limit")
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        try:
            with self.session.get(self.link, stream=True, headers=headers, timeout=(10, 60)) as r:
                require(r.status_code == 206, f"Range not honored ({r.status_code})")
                require(r.headers.get("Content-Range") == f"bytes {start}-{end}/{self.size}",
                        "Archive size or range changed")
                require(r.headers.get("Content-Encoding", "identity") == "identity", "Unexpected encoding")
                if self.etag is not None:
                    require(self.etag == r.headers.get("ETag"), "Archive changed during acquisition")
                self.etag = r.headers.get("ETag")
                # Dropbox redirects can be single use. Always use the official public link.
                buf = r.content
        except requests.RequestException:
            raise RuntimeError("Download failed. No full-file fallback.") from None
        require(len(buf) == length, "Truncated range")
        return buf


def index(stream):
    eocd = stream.read(stream.size - 22, 22)
    marker, disk, d2, count, count2, size, start, comment = struct.unpack("<4s4H2IH", eocd)
    require(marker == b"PK\x05\x06" and disk == d2 == comment == 0 and count == count2 and
            start + size + 22 == stream.size and size < 1_000_000, "Unexpected ZIP layout")
    metadata = stream.read(start, size) + eocd
    with zipfile.ZipFile(io.BytesIO(metadata)) as z:
        items = z.infolist()
        # ZIP metadata was read without the preceding file payloads.
        for item in items:
            item.header_offset += start
    require(len(items) == count and len({f.filename for f in items}) == count, "Ambiguous ZIP")
    return {f.filename: f for f in items}, hashlib.sha256(metadata).hexdigest()


def member(stream, f):
    # Offsets are checked against the original directory. End before the next
    # local header, including this entry's optional data descriptor only.
    offset, span, filename = f["offset"], f["span"], f["name"]
    require(0 < span - f["packed"] < 65536 and 0 < f["size"] < 200_000_000,
            "Unsupported ZIP member size")
    packed = stream.read(offset, span)
    h = struct.unpack("<4s5H3I2H", packed[:30])
    require(h[0] == b"PK\x03\x04" and not h[2] & 1 and h[3] == f["method"] and
            h[3] in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED), "Unsupported ZIP member")
    require(packed[30:30 + h[-2]].decode("utf8") == filename, "Header filename mismatch")
    begin = 30 + h[-2] + h[-1]
    require(0 <= span - begin - f["packed"] <= 24, "Bad data descriptor size")
    compressed = packed[begin:begin + f["packed"]]
    if h[3] == zipfile.ZIP_DEFLATED:
        decoder = zlib.decompressobj(-15)
        result = decoder.decompress(compressed, f["size"] + 1)
        require(decoder.eof and not decoder.unused_data, "Unexpected compressed stream")
    else:
        result = compressed
    require(len(result) == f["size"] and zlib.crc32(result) == f["crc"], "Integrity failure")
    return result


SIGNATURE = {
    "universityB": "352432ab9c30863be4bef75877567f6bc12afa8ff1f9466baeab0555a677c194",
    "officeC": "6e6890e0cb666d4449422bf1619f723acef30cfac3b4993789ca8b4a79084701",
}


def plan(entries, lists):
    names = {PurePosixPath(k).stem: f for k, f in entries.items() if k.endswith(".hdf5")}
    require(len(names) == len(entries) - len(PARTS), "Ambiguous HDF5 basenames")
    require(set(lists) == set(PARTS) and all(lists.values()), "Missing split")
    for label in list(names) + sum(lists.values(), []):
        require(re.fullmatch(r"[A-Za-z0-9]+_[it]", label), "Unknown sequence convention")
    groups = {part: set(labels) for part, labels in lists.items()}
    reserved = {k[:-2] for part in ("val", "test") for k in groups[part]}
    phones = {k for k in groups["train"] if k.endswith("_i") and k in names}
    selected = sorted(k for k in phones if k[:-2] not in reserved)
    sizes = [names[k] for k in selected]
    stats = dict(
        split_rows={p: len(labels) for p, labels in lists.items()},
        split_absent={p: len(groups[p] - names.keys()) for p in groups},
        train_devices_in_archive=len(phones),
        train_phone_exact_repeat=len(phones & (groups["val"] | groups["test"])),
        train_phone_only_paired_repeat=len({k for k in phones - groups["val"] - groups["test"]
                                            if k[:-2] in reserved}),
        excluded_same_session_as_val_or_test=len(phones) - len(selected),
        selected_training_phones=len(selected),
        bytes_download=sum(f["span"] for f in sizes),
        bytes_local=sum(f["size"] for f in sizes),
    )
    return sizes, stats


def prepare(site):
    stream = Ranges(site)
    entries, sha = index(stream)
    require(sha == SIGNATURE[site], "ZIP directory has changed")
    table = sorted(entries.values(), key=lambda i: i.header_offset)
    ends = [i.header_offset for i in table[1:]] + [stream.size - 22 - sum(
        46 + len(i.filename.encode("utf8")) + len(i.extra) + len(i.comment) for i in table)]
    specs = {i.filename: dict(name=i.filename, offset=i.header_offset, span=end-i.header_offset,
                              size=i.file_size, packed=i.compress_size, method=i.compress_type, crc=i.CRC)
             for i, end in zip(table, ends)}
    splits = {}
    for name, f in specs.items():
        if name.endswith(".txt"):
            split = PurePosixPath(name).stem
            require(split in PARTS and split not in splits and f["size"] < 50000, "Unexpected split")
            splits[split] = member(stream, f).decode("utf8").splitlines()
    targets, stats = plan(specs, splits)
    require(targets, "No train-only phone sequences")
    local = root() / site
    local.mkdir(parents=True, exist_ok=True)
    save(local / "selection.json", dict(directory=sha, targets=targets, summary=stats))
    print(site, stats, flush=True)
    return stats


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as executor:
        runs = list(executor.map(prepare, SITES))
    require(sum(r["bytes_local"] for r in runs) <= MAX_DISK, "Local limit")
    require(sum(r["bytes_download"] for r in runs) <= MAX_NETWORK, "Network limit")
