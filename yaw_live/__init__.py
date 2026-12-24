"""Parity checks for the online heading gate and display controls."""
from pathlib import Path
from hashlib import sha256
import json

HERE=Path(__file__).resolve().parent
ARMS=('replace','lowpass','brake')
MODES={'missing':('none','sparse','full','research'),'stress':('gps','sparse','radio','combined')}
ATOL=1.e-8


def check(condition,text):
    if not condition:
        raise ValueError(text)


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


def hashes():
    files=('__init__.py','live.mjs','check.mjs','parity.py',
           '../yaw_anchor/motion.py','../yaw_anchor/switch.py','../yaw_anchor/motion.json',
           '../yaw_anchor/switch.json','../yaw_anchor/freeze.py','../yaw_anchor/freeze.json',
           '../floor_atlas/conditional.py','../floor_atlas/conditional.json')
    return {f:sha256((HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in files}
