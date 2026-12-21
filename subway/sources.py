"""Station measurements. Partition by site before creating windows or labels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import io
import os
import struct
import time
import zipfile
import zlib
import argparse

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("JIHAGIL_SUBWAY_CACHE",
             ROOT.parent / "station-guide/research/tracking-95-cache/subway")).resolve()
if CACHE == ROOT or ROOT in CACHE.parents:
    raise ValueError("Choose a cache outside the Git repository")

INCROWD = "https://vault.cloudlab.zhaw.ch/vaults/InCrowd-VI/data/"
# Participants are not individually identified in this subset. Site holdout only.
STATIONS = {
    "train": ("Zurich_HB", ("Cafe_exit", "G8_cafe", "Ground_53", "Kiko_loop",
                            "Main_entrance_reservation_office", "Orell_straight",
                            "Reservation_G17", "Short_Loop")),
    "val": ("Oerlikon_Bahnhof", ("Oerlikon_entrance_G7",)),
    "test": ("Winterthur_HB", ("G6_exit", "G6_loop", "Getofftrain_pharmacy")),
}
# Nantes is a single site and subject. Reserve the entire set for signal diagnostics.
# A5 has no Android phone. Both phones of each walk share the same physical motion.
NANTES = {"A1": ("pocket", "swing"), "A2": ("pocket", "texting"),
          "A3": ("swing", "pocket"), "A4": ("texting", "pocket"),
          "A6": ("texting", "pocket")}
NANTES_URL = "https://zenodo.org/records/12566912/files/Android_GNSS_Dataset_Nantes.zip"
NANTES_BYTES = 5596780847


def request(url, span=None, limit=60_000_000):
    headers = {"Accept-Encoding": "identity"}
    if span:
        headers["Range"] = f"bytes={span[0]}-{span[1]}"
    for retry in range(4):
        try:
            with requests.get(url, timeout=(20, 90), stream=True, headers=headers) as r:
                r.raise_for_status()
                if span and (r.status_code != 206 or r.headers.get("Content-Range") !=
                             f"bytes {span[0]}-{span[1]}/{NANTES_BYTES}"):
                    raise ValueError("Range not honored. Skipping large download")
                buf = bytearray()
                for chunk in r.iter_content(128 * 1024):
                    buf.extend(chunk)
                    if len(buf) > limit:
                        raise ValueError("Unexpectedly large response")
                if span and len(buf) != span[1] - span[0] + 1:
                    raise IOError("Truncated range")
                if (not span and buf[:1] == b"<") or not buf:
                    raise IOError("Unexpected content")
                return bytes(buf)
        except (IOError, requests.RequestException):
            if retry == 3:
                raise
            time.sleep(3 * (retry + 1))


def store(path, get):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".partial")
        tmp.write_bytes(get())
        tmp.replace(path)
    print(path.relative_to(CACHE), path.stat().st_size,
          hashlib.sha256(path.read_bytes()).hexdigest()[:12], flush=True)


def fetch_incrowd():
    def fetch(key):
        store(CACHE / "incrowd" / key, lambda: request(INCROWD + key))
    todo = [f"{site}/{sequence}/{file}" for site, seqs in STATIONS.values()
            for sequence in seqs for file in ("imu-left_ns.txt", "trj_gt_sec_wxyz.txt")]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, todo))


def fetch_nantes():
    # Read just the 1 MiB ZIP directory and requested local members via HTTP Range.
    tail = CACHE / "tail.bin"
    start = NANTES_BYTES - 2**20
    store(tail, lambda: request(NANTES_URL, (start, NANTES_BYTES - 1)))
    with zipfile.ZipFile(io.BytesIO(tail.read_bytes())) as z:
        members = {x.filename: x for x in z.infolist()}

    def download(key):
        member = members["Android_GNSS_Dataset_Nantes/dataset/S3/" + key]
        pos = start + member.header_offset
        raw = request(NANTES_URL, (pos, pos + member.compress_size + 1024))
        if not raw.startswith(b"PK\x03\x04"):
            raise ValueError("Invalid ZIP header")
        begin = 30 + sum(struct.unpack_from("<HH", raw, 26))
        data = raw[begin:begin + member.compress_size]
        if member.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
            raise ValueError(f"Invalid checksum for {key}")
        return data

    def fetch(key):
        store(CACHE / "nantes" / key, lambda: download(key))
    todo = [f"{walk}/{phone}/{file}.csv" for walk in NANTES
            for phone in ("A52", "GP7") for file in ("ACC_UNCAL", "GYR_UNCAL", "Fix")]
    todo += [f"{walk}/U1/pressure.csv" for walk in NANTES]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, todo))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("incrowd", "nantes", "all"), default="all")
    source = parser.parse_args().source
    if source in ("all", "incrowd"):
        fetch_incrowd()
    if source in ("all", "nantes"):
        fetch_nantes()
