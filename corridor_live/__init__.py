"""Online corridor display parity. No local credentials or private data required to verify."""
from pathlib import Path
from hashlib import sha256
import json

HERE=Path(__file__).resolve().parent
MODES=('research','external')
ARMS=('ordinary','augmented','blend')
ATOL=1.e-8


def check(ok,message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def hashes():
    paths=['__init__.py','live.mjs','check.mjs','parity.py',
           '../survey_reverse/replay.py','../survey_reverse/fusion.py','../survey_reverse/cross.py',
           '../route_transfer/online.py','../route_transfer/evaluate.py','../yaw_anchor/motion.py',
           '../corridor_posterior/inputs.py','../corridor_posterior/inputs.json',
           '../corridor_posterior/evaluate.py','../corridor_posterior/field.py']
    for mode in MODES:
        paths.extend('../survey_reverse/'+stage+'-'+mode+'.json' for stage in ('freeze','cross'))
    return {path:sha256((HERE/path).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for path in paths}
