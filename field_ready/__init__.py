"""Local-only recording readiness checks. Never publish input files or visit tables."""
from hashlib import sha256
from pathlib import Path

HERE=Path(__file__).resolve().parent


class Invalid(ValueError):
    """Fixed, non-identifying message for command-line reports."""


def check(ok,text):
    if not ok:
        raise Invalid(text)


def hashes():
    files=('__init__.py','audit.py','__main__.py','../field_eval/points.py',
           '../field_eval/score.py','../recorder/recording.py','../recorder/bridge.py',
           '../tracking/motion.py','../tracking/evaluate.py','../stationmap/adapter.py',
           '../stationmap/projection.py','../recorder/AndroidManifest.xml')
    return {k:sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for k in files}
