"""Differential test of the temporal candidate model and cautious controller."""
from pathlib import Path
from hashlib import sha256
import json

HERE=Path(__file__).resolve().parent
HEAD_ATOL=1.e-5
DISPLAY_ATOL=1.e-7
MODES=('research','external')


def check(ok,text):
    if not ok:
        raise ValueError(text)


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def hashes():
    files=['__init__.py','parity.py','live.mjs','check.mjs',
           '../corridor_posterior/inputs.py','../corridor_posterior/field.py',
           '../corridor_posterior/inputs.json','../route_transfer/online.py']
    files+=['../temporal_vote/'+f for f in
             ('frames.py','network.py','controller.py','fit.py','fit.json','time.json',
              'replay.py','freeze.json')]
    return {f:sha256((HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in files}
