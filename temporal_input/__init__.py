"""Replay from existing locations and top-eight evidence, in memory."""
from pathlib import Path
from hashlib import sha256
import json
from temporal_live import MODES,HEAD_ATOL,DISPLAY_ATOL,check,hashes as previous_hashes

HERE=Path(__file__).resolve().parent
FEATURE_ATOL=1.e-6
LOC_ATOL=1.e-8


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def hashes():
    prior=previous_hashes()
    check(prior==read('../temporal_live/parity')['source'],'Prior model or replay changed')
    files=['__init__.py','parity.py','check.mjs','stream.mjs','../temporal_live/parity.json']
    files.extend('../temporal_live/'+k if not k.startswith('../') else k for k in prior)
    return {f:sha256((HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in files}
