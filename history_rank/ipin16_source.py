"""Stage the public IPIN 2016 Track 3 release as opaque bytes. No ZIP reader.

Jimenez Ruiz, Mendoza-Silva, Montoliu, Seco and Torres-Sospedra,
Datasets and Supporting Materials for the IPIN 2016 Competition Track 3
(Smartphone-based, off-site), v1.0, https://doi.org/10.5281/zenodo.2791530
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . Archive unchanged.

Run python -B -S -m history_rank.ipin16_source --fetch once. Without --fetch
only checks existing local files. No test member or answer file is accessed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('LOCALAPPDATA', Path.home() / '.cache')) / 'Jihagil' / 'ipin16'
RECORD = 'https://zenodo.org/api/records/2791530'
DOI = '10.5281/zenodo.2791530'
META = '2791530.json'
NAME = '2016_IPIN_Competition_Track03.zip'
URL = RECORD + '/files/' + NAME + '/content'
SIZE = 147199585
MD5 = 'f5b7a6efaf4614ef394413bdcb7e36f7'  # Published by Zenodo.
# Independently computed on the first size- and MD5-verified release.
SHA256 = '9b78ab0aee9544450dc6351a0dad56dfa0b8e0b6f290fced05bbd8318f4a2791'
MAX_RECORD = 1024 * 1024


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate metadata key')
    return obj


def check_record(raw):
    if len(raw) > MAX_RECORD:
        raise ValueError('Oversized metadata')
    doc = json.loads(raw, object_pairs_hook=_unique)
    metadata = doc['metadata']
    if (doc['id'] != 2791530 or doc['doi'] != DOI or metadata['doi'] != DOI
            or metadata['access_right'] != 'open' or metadata['version'] != '1.0'
            or metadata['license']['id'] != 'cc-by-4.0'):
        raise ValueError('Unexpected record, version or license')
    entry, = doc['files']
    if (entry['key'] != NAME or entry['size'] != SIZE or entry['checksum'] != 'md5:' + MD5
            or entry['links']['self'] != URL):
        raise ValueError('Unexpected Zenodo file metadata')


def verify(path):
    """Stream the whole-file digests. Never inspect or extract any members."""
    if path.stat().st_size != SIZE:
        raise ValueError('Wrong archive size')
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    with path.open('rb') as f:
        while data := f.read(1024 * 1024):
            md5.update(data)
            sha.update(data)
    if md5.hexdigest() != MD5 or sha.hexdigest() != SHA256:
        raise ValueError('Archive digest mismatch')
    return sha.hexdigest()


def _path(name):
    path = OUT / name
    if (name not in (NAME, META) or not OUT.is_absolute() or OUT.resolve() != OUT
            or OUT.is_relative_to(ROOT) or path.is_symlink() or path.resolve() != path):
        raise ValueError('Expected external cache without links')
    return path


def _check(file, name):
    if name == NAME:
        return verify(file)
    if file.stat().st_size > MAX_RECORD:
        raise ValueError('Oversized metadata')
    check_record(file.read_bytes())


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('Unexpected redirect from Zenodo')


def _fetch(name):
    target = _path(name)
    url, size = (RECORD, MAX_RECORD) if name == META else (URL, SIZE)
    opener = urllib.request.build_opener(_NoRedirect())
    with NamedTemporaryFile(dir=OUT, delete=False) as tmp:
        scratch = Path(tmp.name)
    try:
        with opener.open(url, timeout=150) as src, scratch.open('wb') as dst:
            if src.status != 200 or src.geturl() != url:
                raise ValueError('Unrecognized Zenodo response')
            remaining = size
            while block := src.read(min(1024 * 1024, remaining + 1)):
                remaining -= len(block)
                if remaining < 0:
                    raise ValueError('Response exceeds size limit')
                dst.write(block)
        _check(scratch, name)
        # Hard-linking a completed local temporary file is atomic and fails
        # if another process has already published the destination.
        os.link(scratch, _path(target.name))
    finally:
        scratch.unlink(missing_ok=True)


def stage(fetch=False):
    """Fetch missing files only if explicitly requested. Never replace a file."""
    if fetch:
        _path(META).parent.mkdir(parents=True, exist_ok=True)
    for name in (META, NAME):
        path = _path(name)
        if fetch and not path.exists():
            _fetch(name)
        result = _check(path, name)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch', action='store_true', help='Stage missing files from Zenodo.')
    print(NAME, SIZE, stage(fetch=cli.parse_args().fetch))
