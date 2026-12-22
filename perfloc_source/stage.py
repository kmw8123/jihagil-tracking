"""Verify NIST metadata and stage two public files. Never inspect Pixel ZIP members."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import urllib.request
from urllib.parse import urlsplit


REPO = Path(__file__).resolve().parents[1]
DEFAULT = REPO.parent / 'station-guide/research/tracking-95-cache'
RECORD = 'https://data.nist.gov/rmm/records/mds2-3145'
DOWNLOAD = 'https://data.nist.gov/od/ds/mds2-3145/'
META = 'mds2-3145.json'
SUMS = 'SHA256SUMS'
FOUR_PHONES = (374145985,'782afd223d53e6e27002f24ac4c6f6c4bf442333b27632d642b1b35010f7c240')
FILES = {
    'Protocol_Buffers.zip': (7168, 'f15164706ffeffa9fa7ab0eddcbc8ee1a93b6d1bde6cf20b463658884a0a4514'),
    'Google_Pixel_XL.zip': (72494677, '07fa7b63c9b24d765b9a5e2e882c509bd622785e869fd5e21d7488a41309febd'),
}


def destination():
    root = Path(os.environ.get('JIHAGIL_DATA', DEFAULT)).resolve()
    folder = root / 'perfloc01'
    if root.is_relative_to(REPO) or folder.resolve() != folder:
        raise ValueError('Use an external cache directory without redirection')
    for name in (*FILES, META, SUMS):
        path = folder / name
        if path.is_symlink() or path.resolve() != path:
            raise ValueError('Unexpected link in staging area')
    return folder


def check_record(raw):
    result = json.loads(raw)
    data, = result['ResultData']
    if (data['doi'] != 'doi:10.18434/mds2-3145' or data['version'] != '1.0.1'
            or data['accessLevel'] != 'public' or data['status'] != 'available'
            or data['license'] != 'https://www.nist.gov/open/license'):
        raise ValueError('Unexpected NIST record or release')
    for name, (size, sha) in FILES.items():
        entry, = (x for x in data['components'] if x.get('filepath') == name)
        if (entry['downloadURL'] != DOWNLOAD + name or entry['size'] != size
                or entry['checksum']['algorithm']['tag'] != 'sha256'
                or entry['checksum']['hash'] != sha):
            raise ValueError(f'Published metadata changed for {name}')


def verify(path, name):
    size, expected = FOUR_PHONES if name == 'Four_Phones.zip' else FILES[name]
    if path.stat().st_size != size:
        raise ValueError(f'Wrong file size for {name}')
    with path.open('rb') as src:
        if hashlib.file_digest(src, 'sha256').hexdigest() != expected:
            raise ValueError(f'Checksum mismatch for {name}')


def fetch(path, url, limit):
    """Bound each download. Check bytes before publishing a complete file."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
    try:
        with urllib.request.urlopen(url, timeout=120) as src, tmp.open('wb') as dst:
            final = urlsplit(src.geturl())
            if (final.scheme != 'https' or final.netloc not in
                    ('data.nist.gov', 'nist-oar-cache.s3.amazonaws.com')):
                raise ValueError('Unexpected download host')
            left = limit
            while chunk := src.read(min(1024 * 1024, left + 1)):
                left -= len(chunk)
                if left < 0:
                    raise ValueError('Download too large')
                dst.write(chunk)
        if path.name == META:
            check_record(tmp.read_bytes())
        else:
            verify(tmp, path.name)
        if path.exists():
            raise FileExistsError(path)
        tmp.rename(path)
    finally:
        tmp.unlink(missing_ok=True)


def stage(offline=False):
    root = destination()
    if not offline:
        root.mkdir(parents=True, exist_ok=True)
    meta = root / META
    if not offline and not meta.exists():
        fetch(meta, RECORD, 1024 * 1024)
    raw = meta.read_bytes()
    check_record(raw)
    lines = [f'{hashlib.sha256(raw).hexdigest()}  {META}\n']
    for name, (size, sha) in FILES.items():
        path = root / name
        if not offline and not path.exists():
            fetch(path, DOWNLOAD + name, size)
        verify(path, name)
        lines.append(f'{sha}  {name}\n')
        print(name, size, sha, flush=True)
    checks = root / SUMS
    content = ''.join(lines).encode('ascii')
    if not offline and not checks.exists():
        with checks.open('xb') as f:
            f.write(content)
    if checks.read_bytes() != content:
        raise ValueError('Changed local checksums')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verify', action='store_true', help='Only verify existing files, offline.')
    stage(offline=cli.parse_args().verify)
